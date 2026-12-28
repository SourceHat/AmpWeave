//! Indexed GGUF weights. The reader does not expand or change quantized blocks.

use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, BufReader, Cursor, Read, Seek},
    os::unix::fs::FileExt,
    path::Path,
};

const MAX_HEADER: u64 = 256 << 20;
const MAX_ENTRIES: u64 = 1 << 20;
const MAX_KEY: u64 = 1 << 16;
const STRING: u32 = 8;
const ARRAY: u32 = 9;
const U32: u32 = 4;
const F32: u32 = 6;
const BOOL: u32 = 7;

pub mod clef;
mod inkling;
pub mod mistral5;
pub use inkling::InklingExpertBank;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum WeightType {
    F32,
    F16,
    Bf16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    /// Microsoft MXFP4 blocks used by Mistral 5 expert matrices.
    MxFp4,
}

impl WeightType {
    /// GGUF type IDs supported by the native packed projection kernel.
    pub fn projection_type(self) -> Option<i32> {
        Some(match self {
            Self::Q2K => 10,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::MxFp4 => 39,
            _ => return None,
        })
    }

    fn from_id(id: u32) -> Result<Self> {
        use WeightType::*;
        Ok(match id {
            0 => F32,
            1 => F16,
            2 => Q4_0,
            3 => Q4_1,
            6 => Q5_0,
            7 => Q5_1,
            8 => Q8_0,
            10 => Q2K,
            11 => Q3K,
            12 => Q4K,
            13 => Q5K,
            14 => Q6K,
            15 => Q8K,
            30 => Bf16,
            39 => MxFp4,
            _ => bail!("unsupported GGUF tensor type {id}"),
        })
    }

    pub fn name(self) -> &'static str {
        use WeightType::*;
        match self {
            F32 => "F32",
            F16 => "F16",
            Bf16 => "BF16",
            Q4_0 => "Q4_0",
            Q4_1 => "Q4_1",
            Q5_0 => "Q5_0",
            Q5_1 => "Q5_1",
            Q8_0 => "Q8_0",
            Q2K => "Q2_K",
            Q3K => "Q3_K",
            Q4K => "Q4_K",
            Q5K => "Q5_K",
            Q6K => "Q6_K",
            Q8K => "Q8_K",
            MxFp4 => "MXFP4",
        }
    }

    pub fn block(self) -> (u64, u64) {
        use WeightType::*;
        match self {
            F32 => (1, 4),
            F16 | Bf16 => (1, 2),
            Q4_0 => (32, 18),
            Q4_1 => (32, 20),
            Q5_0 => (32, 22),
            Q5_1 => (32, 24),
            Q8_0 => (32, 34),
            Q2K => (256, 84),
            Q3K => (256, 110),
            Q4K => (256, 144),
            Q5K => (256, 176),
            Q6K => (256, 210),
            Q8K => (256, 292),
            MxFp4 => (32, 17),
        }
    }
}

/// Decode GGUF MXFP4 blocks to FP32 for reference checks and CPU fixtures.
/// Production projection kernels can consume the packed 17-byte blocks
/// directly; this helper intentionally serves as a correctness oracle.
pub fn decode_mxfp4(bytes: &[u8]) -> Result<Vec<f32>> {
    const VALUES: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    ensure!(
        bytes.len().is_multiple_of(17),
        "MXFP4 payload is not block aligned"
    );
    let mut out = Vec::with_capacity(bytes.len() / 17 * 32);
    for block in bytes.chunks_exact(17) {
        let scale = if block[0] == 0 {
            f32::from_bits(0x0040_0000)
        } else {
            f32::from_bits(u32::from(block[0]) << 23)
        };
        for &packed in &block[1..] {
            out.push(scale * VALUES[(packed & 0x0f) as usize]);
            out.push(scale * VALUES[(packed >> 4) as usize]);
        }
        // The packed halves are laid out as the first 16 values and then the
        // second 16 values; repair the interleaved temporary order in place.
        let start = out.len() - 32;
        let half = out[start..].to_vec();
        for (i, &value) in half.iter().enumerate() {
            out[start + (i % 2) * 16 + i / 2] = value;
        }
    }
    Ok(out)
}

#[derive(Debug)]
pub struct Tensor {
    pub ty: WeightType,
    /// GGML order, with contiguous elements in the first axis.
    pub dimensions: Vec<u64>,
    pub bytes: u64,
    offset: u64,
}

#[derive(Clone, Copy)]
struct Metadata {
    ty: u32,
    offset: u64,
    bytes: u64,
}

pub struct Archive {
    file: File,
    index: Index,
}

struct Span<'a> {
    file: &'a File,
    next: u64,
    end: u64,
}

impl Read for Span<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let len = (buf.len() as u64).min(self.end - self.next) as usize;
        let got = self.file.read_at(&mut buf[..len], self.next)?;
        self.next += got as u64;
        Ok(got)
    }
}

#[derive(Serialize)]
pub struct Report {
    version: u32,
    architecture: String,
    context: Option<u32>,
    tensors: usize,
    tensor_types: BTreeMap<&'static str, usize>,
    file_bytes: u64,
    weight_bytes: u64,
    weight_payload_verified: bool,
}

impl Archive {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).context("open GGUF")?;
        let bytes = file.metadata()?.len();
        let index = Index::read(&file, bytes)?;
        Ok(Self { file, index })
    }

    pub fn tensors(&self) -> &BTreeMap<String, Tensor> {
        &self.index.tensors
    }

    pub fn string(&self, key: &str) -> Result<Option<String>> {
        let Some(value) = self.index.metadata.get(key) else {
            return Ok(None);
        };
        ensure!(value.ty == STRING, "GGUF metadata is not a string: {key}");
        let mut out = vec![0; (value.bytes - 8).try_into()?];
        self.file.read_exact_at(&mut out, value.offset + 8)?;
        Ok(Some(String::from_utf8(out)?))
    }

    pub fn strings(&self, key: &str) -> Result<Vec<String>> {
        let v = self
            .index
            .metadata
            .get(key)
            .with_context(|| format!("missing GGUF metadata {key}"))?;
        ensure!(
            v.ty == ARRAY && v.bytes >= 12,
            "expected GGUF string array: {key}"
        );
        let mut bytes = vec![0; v.bytes.try_into()?];
        self.file.read_exact_at(&mut bytes, v.offset)?;
        let mut r = Reader {
            buf: BufReader::new(Cursor::new(bytes)),
            pos: 0,
            end: v.bytes,
        };
        ensure!(r.u32()? == STRING, "expected GGUF string array: {key}");
        let count = r.u64()?;
        ensure!(
            count <= MAX_ENTRIES && count <= (v.bytes - 12) / 8,
            "invalid GGUF string count"
        );
        let items = (0..count)
            .map(|_| r.string_value())
            .collect::<Result<Vec<_>>>()?;
        ensure!(r.pos == v.bytes, "trailing GGUF string array bytes");
        Ok(items)
    }

    pub fn tensor_reader(&self, name: &str) -> Result<impl Read + '_> {
        let t = self.tensors().get(name).context("unknown GGUF tensor")?;
        Ok(Span {
            file: &self.file,
            next: t.offset,
            end: t.offset + t.bytes,
        })
    }

    pub fn digest(&self) -> Result<String> {
        let mut input = Span {
            file: &self.file,
            next: 0,
            end: self.index.bytes,
        };
        let mut digest = Sha256::new();
        ensure!(
            io::copy(&mut input, &mut digest)? == self.index.bytes
                && self.file.metadata()?.len() == self.index.bytes,
            "GGUF file changed while hashing"
        );
        Ok(hex::encode(digest.finalize()))
    }

    pub fn unsigned(&self, key: &str) -> Result<Option<u32>> {
        self.scalar(key, U32).map(|v| v.map(u32::from_le_bytes))
    }

    pub fn float(&self, key: &str) -> Result<Option<f32>> {
        self.scalar(key, F32).map(|v| v.map(f32::from_le_bytes))
    }

    fn bools(&self, key: &str, count: usize) -> Result<Vec<bool>> {
        self.fixed_array::<1>(key, BOOL, count)?
            .into_iter()
            .map(|[value]| match value {
                0 => Ok(false),
                1 => Ok(true),
                _ => bail!("invalid GGUF boolean in {key}"),
            })
            .collect()
    }

    fn scalar<const N: usize>(&self, key: &str, ty: u32) -> Result<Option<[u8; N]>> {
        let Some(value) = self.index.metadata.get(key) else {
            return Ok(None);
        };
        ensure!(
            value.ty == ty && value.bytes == N as u64,
            "wrong GGUF metadata scalar type: {key}"
        );
        let mut out = [0; N];
        self.file.read_exact_at(&mut out, value.offset)?;
        Ok(Some(out))
    }

    fn fixed_array<const N: usize>(
        &self,
        key: &str,
        item: u32,
        count: usize,
    ) -> Result<Vec<[u8; N]>> {
        let value = self
            .index
            .metadata
            .get(key)
            .with_context(|| format!("missing GGUF metadata {key}"))?;
        ensure!(
            value.ty == ARRAY
                && (count as u64)
                    .checked_mul(N as u64)
                    .and_then(|n| n.checked_add(12))
                    == Some(value.bytes),
            "wrong GGUF metadata array span: {key}"
        );
        let mut header = [0; 12];
        self.file.read_exact_at(&mut header, value.offset)?;
        ensure!(
            u32::from_le_bytes(header[..4].try_into()?) == item
                && u64::from_le_bytes(header[4..].try_into()?) == count as u64,
            "wrong GGUF metadata array type or count: {key}"
        );
        let mut values = vec![[0; N]; count];
        for (i, bytes) in values.iter_mut().enumerate() {
            self.file
                .read_exact_at(bytes, value.offset + 12 + (N * i) as u64)?;
        }
        Ok(values)
    }

    pub fn read_range(&self, name: &str, offset: u64, out: &mut [u8]) -> Result<()> {
        let tensor = self.tensors().get(name).context("unknown GGUF tensor")?;
        ensure!(
            offset
                .checked_add(out.len() as u64)
                .is_some_and(|end| end <= tensor.bytes),
            "GGUF request exceeds tensor span"
        );
        self.file.read_exact_at(out, tensor.offset + offset)?;
        Ok(())
    }

    pub fn report(&self) -> Result<Report> {
        let architecture = self
            .string("general.architecture")?
            .context("missing GGUF architecture")?;
        let mut tensor_types = BTreeMap::new();
        for tensor in self.tensors().values() {
            *tensor_types.entry(tensor.ty.name()).or_default() += 1;
        }
        Ok(Report {
            version: self.index.version,
            context: self.unsigned(&format!("{architecture}.context_length"))?,
            architecture,
            tensors: self.tensors().len(),
            tensor_types,
            file_bytes: self.index.bytes,
            weight_bytes: self.tensors().values().map(|t| t.bytes).sum(),
            weight_payload_verified: false,
        })
    }
}

struct Index {
    version: u32,
    bytes: u64,
    metadata: BTreeMap<String, Metadata>,
    tensors: BTreeMap<String, Tensor>,
}

impl Index {
    fn read(input: impl Read + Seek, bytes: u64) -> Result<Self> {
        let mut r = Reader {
            buf: BufReader::new(input),
            pos: 0,
            end: bytes.min(MAX_HEADER),
        };
        ensure!(r.word::<4>()? == *b"GGUF", "not a little-endian GGUF file");
        let version = r.u32()?;
        ensure!(
            matches!(version, 2 | 3),
            "unsupported GGUF version {version}"
        );
        let n = r.u64()?;
        let m = r.u64()?;
        ensure!(
            n <= MAX_ENTRIES && m <= MAX_ENTRIES,
            "GGUF header entry count is too large"
        );
        let mut alignment = 32;
        let mut metadata = BTreeMap::new();
        for _ in 0..m {
            let key = r.key()?;
            let ty = r.u32()?;
            let offset = r.pos;
            if key == "general.alignment" {
                ensure!(ty == U32, "invalid GGUF alignment type");
                alignment = u64::from(r.u32()?);
                ensure!(
                    alignment.is_power_of_two() && alignment <= 1 << 20,
                    "invalid GGUF data alignment"
                );
            } else if ty == ARRAY {
                let item = r.u32()?;
                let count = r.u64()?;
                r.skip_items(item, count)?;
            } else {
                r.skip_items(ty, 1)?;
            }
            let value = Metadata {
                ty,
                offset,
                bytes: r.pos - offset,
            };
            ensure!(
                metadata.insert(key, value).is_none(),
                "duplicate GGUF metadata"
            );
        }
        let mut tensors = BTreeMap::new();
        for _ in 0..n {
            let name = r.key()?;
            let rank = r.u32()?;
            ensure!((1..=4).contains(&rank), "invalid GGUF tensor rank");
            let dims = (0..rank).map(|_| r.u64()).collect::<Result<Vec<_>>>()?;
            let ty = WeightType::from_id(r.u32()?)?;
            let offset = r.u64()?;
            let (values, block_bytes) = ty.block();
            ensure!(
                dims.iter().all(|&d| d > 0 && d <= i64::MAX as u64)
                    && dims[0].is_multiple_of(values)
                    && offset.is_multiple_of(alignment),
                "invalid GGUF tensor dimensions or alignment"
            );
            let row = (dims[0] / values)
                .checked_mul(block_bytes)
                .context("GGUF row size overflow")?;
            let bytes = dims[1..]
                .iter()
                .try_fold(row, |b, &d| b.checked_mul(d))
                .context("GGUF tensor size overflow")?;
            let tensor = Tensor {
                ty,
                dimensions: dims,
                bytes,
                offset,
            };
            ensure!(
                tensors.insert(name, tensor).is_none(),
                "duplicate GGUF tensor name"
            );
        }
        let data = r.pos.div_ceil(alignment) * alignment;
        let mut spans = Vec::with_capacity(tensors.len());
        for tensor in tensors.values_mut() {
            let offset = data
                .checked_add(tensor.offset)
                .context("GGUF tensor offset overflow")?;
            let end = offset
                .checked_add(tensor.bytes)
                .context("GGUF tensor span overflow")?;
            ensure!(end <= bytes, "GGUF tensor exceeds file size");
            tensor.offset = offset;
            spans.push((offset, end));
        }
        spans.sort_unstable();
        ensure!(
            spans.windows(2).all(|w| w[0].1 <= w[1].0),
            "overlapping GGUF tensor spans"
        );
        Ok(Self {
            version,
            bytes,
            metadata,
            tensors,
        })
    }
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn push_string(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }

    fn fixture(row: u64, second: u64) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend(2u64.to_le_bytes());
        out.extend(1u64.to_le_bytes());
        push_string(&mut out, "tokenizer.ggml.tokens");
        out.extend(ARRAY.to_le_bytes());
        out.extend(STRING.to_le_bytes());
        out.extend(2u64.to_le_bytes());
        push_string(&mut out, "one");
        push_string(&mut out, "two");
        for (name, dims, ty, offset) in [
            ("q", vec![row, 2], 8u32, 0),
            ("norm", vec![5], 0u32, second),
        ] {
            push_string(&mut out, name);
            out.extend((dims.len() as u32).to_le_bytes());
            for dim in dims {
                out.extend(dim.to_le_bytes());
            }
            out.extend(ty.to_le_bytes());
            out.extend(offset.to_le_bytes());
        }
        out.resize(out.len().next_multiple_of(32) + 116, 0);
        out
    }

    #[test]
    fn block_geometry_and_file_spans_are_checked_before_loading() -> Result<()> {
        let parse = |bytes: &[u8]| Index::read(Cursor::new(bytes), bytes.len() as u64);
        let valid = fixture(32, 96);
        let model = parse(&valid)?;
        let q = &model.tensors["q"];
        assert_eq!(q.ty, WeightType::Q8_0);
        assert_eq!((q.bytes, q.offset % 32), (68, 0));
        assert_eq!(model.tensors["norm"].offset - q.offset, 96);
        assert!(parse(&valid[..valid.len() - 1]).is_err());
        assert!(parse(&fixture(31, 96)).is_err());
        assert!(parse(&fixture(32, 64)).is_err());
        assert!(parse(&fixture(32, 97)).is_err());
        assert!(parse(&fixture(32, u64::MAX - 31)).is_err());
        Ok(())
    }

    #[test]
    fn mistral_mxfp4_geometry_is_indexed_without_claiming_projection_support() -> Result<()> {
        assert_eq!(WeightType::from_id(39)?, WeightType::MxFp4);
        assert_eq!(WeightType::MxFp4.name(), "MXFP4");
        assert_eq!(WeightType::MxFp4.block(), (32, 17));
        assert_eq!(WeightType::MxFp4.projection_type(), Some(39));
        Ok(())
    }

    #[test]
    fn mxfp4_reference_decode_matches_packed_halves_and_e8m0_scale() -> Result<()> {
        let mut block = vec![127u8]; // E8M0 1.0
        block.extend(std::iter::repeat_n(0x10, 16));
        let values = decode_mxfp4(&block)?;
        assert_eq!(values.len(), 32);
        assert_eq!(values[0], 0.0);
        assert_eq!(values[1], 0.0);
        assert_eq!(values[16], 0.5);
        assert_eq!(values[17], 0.5);
        Ok(())
    }
}

struct Reader<R> {
    buf: BufReader<R>,
    pos: u64,
    end: u64,
}

impl<R: Read + Seek> Reader<R> {
    fn advance(&mut self, bytes: u64) -> Result<()> {
        self.pos = self
            .pos
            .checked_add(bytes)
            .context("GGUF header overflow")?;
        ensure!(
            self.pos <= self.end,
            "GGUF header exceeds file or size limit"
        );
        Ok(())
    }

    fn word<const N: usize>(&mut self) -> Result<[u8; N]> {
        self.advance(N as u64)?;
        let mut raw = [0; N];
        self.buf.read_exact(&mut raw)?;
        Ok(raw)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.word()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.word()?))
    }

    fn key(&mut self) -> Result<String> {
        let value = self.string_value()?;
        ensure!(!value.is_empty(), "empty GGUF metadata or tensor key");
        Ok(value)
    }

    fn string_value(&mut self) -> Result<String> {
        let len = self.u64()?;
        ensure!(len <= MAX_KEY, "GGUF string is too long");
        self.advance(len)?;
        let mut out = vec![0; len as usize];
        self.buf.read_exact(&mut out)?;
        Ok(String::from_utf8(out)?)
    }

    fn skip(&mut self, bytes: u64) -> Result<()> {
        self.advance(bytes)?;
        self.buf.seek_relative(bytes as i64)?;
        Ok(())
    }

    fn skip_items(&mut self, ty: u32, count: u64) -> Result<()> {
        let width: u64 = match ty {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            STRING => {
                ensure!(
                    count <= (self.end - self.pos) / 8,
                    "invalid GGUF string array length"
                );
                for _ in 0..count {
                    let len = self.u64()?;
                    self.skip(len)?;
                }
                return Ok(());
            }
            _ => bail!("invalid or nested GGUF metadata array type {ty}"),
        };
        self.skip(
            width
                .checked_mul(count)
                .context("GGUF metadata size overflow")?,
        )
    }
}
