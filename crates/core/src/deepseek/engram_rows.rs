use super::{EngramTable, GROUP, TableScales};
use anyhow::{Context, Result, ensure};
use half::{bf16, f16};
use rayon::{ThreadPool, prelude::*};
use std::{
    collections::BTreeMap,
    os::unix::fs::FileExt,
    sync::{Arc, OnceLock, mpsc},
    thread,
};

pub(super) const PARALLEL_ROWS: usize = 2048;
const MAX_COALESCED_ROWS: usize = 256;
type Row<'a> = (usize, &'a mut [u16]);

/// A single forward owns one pending gather per Engram layer.
pub struct EngramRead(mpsc::Receiver<Result<Vec<u16>>>);

impl EngramRead {
    pub fn finish(self) -> Result<Vec<u16>> {
        self.0.recv().context("DeepSeek Engram reader stopped")?
    }
}

fn io_pool() -> Option<&'static ThreadPool> {
    static IO: OnceLock<Option<ThreadPool>> = OnceLock::new();
    IO.get_or_init(|| {
        let n = thread::available_parallelism().ok()?.get().min(16);
        if n < 2 {
            return None;
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("ds-engram-{i}"))
            .build()
            .ok()
    })
    .as_ref()
}

impl EngramTable {
    fn submit(self: &Arc<Self>, ids: Vec<usize>) -> Result<EngramRead> {
        let words = self.checked_words(&ids)?;
        let (tx, rx) = mpsc::sync_channel(1);
        let table = Arc::clone(self);
        let pool = io_pool();
        let gather = move || {
            let mut out = vec![0; words];
            let result = match pool {
                Some(p) if ids.len() >= 24 => table.read_parallel(&ids, &mut out, p, Decode::Half),
                _ => table.read_serial(&ids, &mut out, Decode::Half),
            };
            let _ = tx.send(result.map(|()| out));
        };
        if let Some(pool) = pool {
            pool.spawn_fifo(gather);
        } else {
            gather();
        }
        Ok(EngramRead(rx))
    }

    pub fn prefetch_fp16<'a>(
        self: &Arc<Self>,
        queries: impl Iterator<Item = super::EngramQuery<'a>>,
    ) -> Result<EngramRead> {
        let mut ids = Vec::new();
        for q in queries {
            self.check_hash(q.hash)?;
            q.hash
                .append_rows(self.geometry.layer, q.preceding, q.tokens, &mut ids)?;
        }
        self.submit(ids)
    }

    /// Decode only the requested rows, preserving order and duplicate lookups.
    pub fn read_bf16(&self, indices: &[usize]) -> Result<Vec<u16>> {
        let mut output = vec![0; self.checked_words(indices)?];
        self.read_into(indices, &mut output, Decode::Bfloat)?;
        Ok(output)
    }

    /// Write FP16 projection words with the same intermediate BF16 rounding as read_bf16.
    pub fn read_fp16_into(&self, indices: &[usize], output: &mut [u16]) -> Result<()> {
        ensure!(
            output.len() == self.checked_words(indices)?,
            "invalid Engram output span"
        );
        self.read_into(indices, output, Decode::Half)
    }

    fn checked_words(&self, indices: &[usize]) -> Result<usize> {
        ensure!(
            indices.iter().all(|&row| row < self.geometry.rows),
            "DeepSeek Engram row out of bounds"
        );
        indices
            .len()
            .checked_mul(self.geometry.width)
            .context("Engram row batch overflow")
    }

    fn read_into(&self, indices: &[usize], output: &mut [u16], decode: Decode) -> Result<()> {
        if indices.len() >= PARALLEL_ROWS
            && let Some(pool) = crate::engram_io::readers()
        {
            self.read_parallel(indices, output, pool, decode)
        } else {
            self.read_serial(indices, output, decode)
        }
    }

    fn read_serial(&self, indices: &[usize], output: &mut [u16], decode: Decode) -> Result<()> {
        let width = self.geometry.width;
        let (stride, groups) = self.strides();
        let mut codes = vec![0; stride];
        let mut scales = vec![0; groups];
        let mut seen = BTreeMap::<usize, usize>::new();
        for (request, &row) in indices.iter().enumerate() {
            let dest = request * width;
            if let Some(&src) = seen.get(&row) {
                output.copy_within(src..src + width, dest);
                continue;
            }
            seen.insert(row, dest);
            self.read_span(row, &mut codes, &mut scales)?;
            self.decode_row(decode, &codes, &scales, &mut output[dest..dest + width])?;
        }
        Ok(())
    }

    fn read_parallel(
        &self,
        indices: &[usize],
        output: &mut [u16],
        pool: &ThreadPool,
        decode: Decode,
    ) -> Result<()> {
        let mut sorted = indices
            .iter()
            .copied()
            .zip(output.chunks_exact_mut(self.geometry.width))
            .collect::<Vec<_>>();
        sorted.sort_unstable_by_key(|r| r.0);
        let grain = sorted.len().div_ceil(2 * pool.current_num_threads());
        let mut chunks = Vec::new();
        let mut rest = sorted.as_mut_slice();
        while rest.len() > grain {
            let mut end = grain;
            while end < rest.len() && rest[end].0 == rest[end - 1].0 {
                end += 1;
            }
            let (chunk, remaining) = rest.split_at_mut(end);
            chunks.push(chunk);
            rest = remaining;
        }
        if !rest.is_empty() {
            chunks.push(rest);
        }
        pool.install(|| {
            chunks
                .into_par_iter()
                .try_for_each(|rows| self.read_sorted(rows, decode))
        })
    }

    fn read_sorted(&self, sorted: &mut [Row<'_>], decode: Decode) -> Result<()> {
        let (width, groups) = self.strides();
        let mut codes = Vec::new();
        let mut scales = Vec::new();
        let mut at = 0;
        while at < sorted.len() {
            let first = sorted[at].0;
            let mut last = first;
            let mut end = at + 1;
            while let Some((row, _)) = sorted.get(end) {
                if *row > last + 1 || *row - first >= MAX_COALESCED_ROWS {
                    break;
                }
                last = *row;
                end += 1;
            }
            let span = last - first + 1;
            codes.resize(span * width, 0);
            scales.resize(span * groups, 0);
            self.read_span(first, &mut codes, &mut scales)?;
            for equal in sorted[at..end].chunk_by_mut(|a, b| a.0 == b.0) {
                let ((row, dest), copies) = equal.split_first_mut().expect("nonempty run");
                let row = *row - first;
                self.decode_row(
                    decode,
                    &codes[row * width..(row + 1) * width],
                    &scales[row * groups..(row + 1) * groups],
                    dest,
                )?;
                for (_, to) in copies {
                    to.copy_from_slice(dest);
                }
            }
            at = end;
        }
        Ok(())
    }

    fn strides(&self) -> (usize, usize) {
        match self.packed {
            Some((code, _)) => (code.words() * 4, 2),
            None => (self.geometry.width, self.geometry.width / GROUP),
        }
    }

    fn decode_row(
        &self,
        decode: Decode,
        codes: &[u8],
        scales: &[u8],
        output: &mut [u16],
    ) -> Result<()> {
        let Some((code, unit)) = self.packed else {
            return decode.row(codes, scales, output);
        };
        let scale = f16::from_le_bytes(scales.try_into()?).to_f32();
        ensure!(scale.is_finite() && scale != 0., "invalid FITQ row scale");
        let mut words = [0u32; 48];
        for (dst, src) in words.iter_mut().zip(codes.chunks_exact(4)) {
            *dst = u32::from_le_bytes(src.try_into()?);
        }
        let mut q = [0; 256];
        code.decode(&words, &mut q)?;
        for (dst, v) in output.iter_mut().zip(q) {
            let x = bf16::from_f32((v as f32 - code.centre()) * unit * scale);
            *dst = match decode {
                Decode::Bfloat => x.to_bits(),
                Decode::Half => {
                    let h = f16::from_f32(x.to_f32());
                    ensure!(h.is_finite(), "FITQ row overflows FP16");
                    h.to_bits()
                }
            };
        }
        Ok(())
    }

    fn read_span(&self, first: usize, codes: &mut [u8], scales: &mut [u8]) -> Result<()> {
        let (stride, groups) = self.strides();
        let width = stride as u64;
        self.codes
            .0
            .read_exact_at(codes, self.codes.1 + first as u64 * width)?;
        let start = first * groups;
        match &self.scales {
            TableScales::File(file, offset) => file.read_exact_at(scales, offset + start as u64)?,
            TableScales::Memory(data) => scales.copy_from_slice(
                data.get(start..start + scales.len())
                    .context("invalid Engram scale span")?,
            ),
        }
        Ok(())
    }
}

const NONFINITE_CODE: u16 = 0x7fc0;

const fn scale_value(scale: u8) -> f32 {
    // E8M0 code zero represents 2^-127.
    f32::from_bits(if scale == 0 {
        1 << 22
    } else {
        (scale as u32) << 23
    })
}

const fn decode_word(code: u8, scale: f32) -> u16 {
    if code & 0x7f == 0x7f {
        return NONFINITE_CODE;
    }
    let exp = (code >> 3) & 0xf;
    let fraction = (code & 7) as u32;
    let value = if exp == 0 {
        fraction as f32 * (1.0 / 512.0)
    } else {
        f32::from_bits((((exp as u32) + 120) << 23) | (fraction << 20))
    };
    let signed = if code & 0x80 == 0 { value } else { -value };
    bf16::from_f32_const(signed * scale).to_bits()
}

// Exclude the reserved E8M0 scale and keep the original FP32-to-BF16 rounding.
static DECODE: [[u16; 256]; 255] = {
    let mut table = [[0; 256]; 255];
    let mut s = 0;
    while s < table.len() {
        let scale = scale_value(s as u8);
        let mut code = 0;
        while code < table[s].len() {
            table[s][code] = decode_word(code as u8, scale);
            code += 1;
        }
        s += 1;
    }
    table
};

const HALF_NONFINITE_CODE: u16 = 0x7e00;
const HALF_BFLOAT_OVERFLOW: u16 = 0x7e01;
static PROJECTION: [[u16; 256]; 255] = {
    let mut table = [[0; 256]; 255];
    let mut s = 0;
    while s < table.len() {
        let mut code = 0;
        while code < table[s].len() {
            let word = DECODE[s][code];
            let value = bf16::from_bits(word);
            table[s][code] = if word == NONFINITE_CODE {
                HALF_NONFINITE_CODE
            } else if !value.is_finite() {
                HALF_BFLOAT_OVERFLOW
            } else {
                f16::from_f32_const(value.to_f32_const()).to_bits()
            };
            code += 1;
        }
        s += 1;
    }
    table
};

#[derive(Clone, Copy)]
enum Decode {
    Bfloat,
    Half,
}

impl Decode {
    fn row(self, codes: &[u8], scales: &[u8], output: &mut [u16]) -> Result<()> {
        let (table, exponent) = match self {
            Self::Bfloat => (&DECODE, 0x7f80),
            Self::Half => (&PROJECTION, 0x7c00),
        };
        for ((src, dst), &scale) in codes
            .chunks_exact(GROUP)
            .zip(output.chunks_exact_mut(GROUP))
            .zip(scales)
        {
            let lookup = table.get(scale as usize).context("invalid Engram scale")?;
            let mut invalid = false;
            for (&code, word) in src.iter().zip(dst.iter_mut()) {
                *word = lookup[code as usize];
                invalid |= *word & exponent == exponent;
            }
            if invalid {
                let word = dst.iter().copied().find(|w| w & exponent == exponent);
                anyhow::bail!(match (self, word) {
                    (Self::Bfloat, Some(NONFINITE_CODE))
                    | (Self::Half, Some(HALF_NONFINITE_CODE)) => "nonfinite Engram value",
                    (Self::Half, Some(HALF_BFLOAT_OVERFLOW)) | (Self::Bfloat, _) =>
                        "Engram value overflows BF16",
                    _ => "Engram embedding does not fit projection dtype",
                });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deepseek::TableGeometry;
    use std::io::Write;

    #[test]
    fn conversion_table_matches_every_code_and_scale() -> Result<()> {
        let mut output = [0; GROUP];
        for scale in 0..=u8::MAX {
            for code in 0..=u8::MAX {
                let src = [code; GROUP];
                let expected = bf16::from_f32(crate::ampweave::e4m3(code) * scale_value(scale));
                let decoded = Decode::Bfloat.row(&src, &[scale], &mut output);
                if scale == u8::MAX || !expected.is_finite() {
                    assert!(decoded.is_err(), "scale={scale} code={code}");
                } else {
                    decoded?;
                    assert_eq!(
                        output,
                        [expected.to_bits(); GROUP],
                        "scale={scale} code={code}"
                    );
                }
                let half = f16::from_f32(expected.to_f32());
                let decoded = Decode::Half.row(&src, &[scale], &mut output);
                if scale == u8::MAX || !expected.is_finite() || !half.is_finite() {
                    assert!(decoded.is_err(), "scale={scale} code={code}");
                } else {
                    decoded?;
                    assert_eq!(output, [half.to_bits(); GROUP], "scale={scale} code={code}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn fitq_cached_scales_match_positional_reads() -> Result<()> {
        let mut file = tempfile::tempfile()?;
        let scale_bytes = [0.125, -0.25, 0.5, 0.0625]
            .into_iter()
            .flat_map(|x| f16::from_f32(x).to_le_bytes())
            .collect::<Vec<_>>();
        file.write_all(&[0; 17])?;
        file.write_all(&scale_bytes)?;
        for word in 0..4 * 48u32 {
            file.write_all(&word.wrapping_mul(0x9e3779b9).to_le_bytes())?;
        }
        let mut table = EngramTable {
            packed: Some((crate::fitq::Code::Fq6, 0.25)),
            geometry: TableGeometry {
                layer: 1,
                rows: 4,
                width: 256,
                scale_group: 256,
                bytes: 4 * 194,
            },
            codes: (file.try_clone()?, 25),
            scales: TableScales::File(file, 17),
        };
        let ids = [2, 0, 3, 1, 1, 0, 3];
        let original = table.read_bf16(&ids)?;
        table.scales = TableScales::Memory(scale_bytes.into_boxed_slice());
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let mut out = vec![0; original.len()];
        table.read_parallel(&ids, &mut out, &pool, Decode::Bfloat)?;
        assert_eq!(out, original);
        assert_ne!(out[..256], out[256..512]);
        assert_eq!(out[3 * 256..4 * 256], out[4 * 256..5 * 256]);
        Ok(())
    }

    #[test]
    fn parallel_rows_keep_serial_values_and_request_order() -> Result<()> {
        const WIDTH: usize = 64;
        const ROWS: usize = 4096;
        let mut codes = tempfile::tempfile()?;
        let mut scales = tempfile::tempfile()?;
        codes.write_all(&[42; 13])?;
        scales.write_all(&[1; 7])?;
        for row in 0..ROWS {
            let mut packed = std::array::from_fn::<_, WIDTH, _>(|i| {
                (((row + i * 11) % 127) as u8) | (if row % 2 == 0 { 0x80 } else { 0 })
            });
            packed[0] = 0x80;
            codes.write_all(&packed)?;
            scales.write_all(&[126 + (row % 2) as u8, if row % 5 == 0 { 0 } else { 127 }])?;
        }
        let table = EngramTable {
            packed: None,
            geometry: TableGeometry {
                layer: 1,
                rows: ROWS,
                width: WIDTH,
                scale_group: GROUP,
                bytes: (ROWS * (WIDTH + WIDTH / GROUP)) as u64,
            },
            codes: (codes, 13),
            scales: TableScales::File(scales, 7),
        };
        let mut ids: Vec<_> = (0..PARALLEL_ROWS).map(|i| (i * 1597) % ROWS).collect();
        // Include an adjacent run longer than the coalescing window and duplicate rows.
        ids.extend((719..1600).rev());
        ids.extend([0, ROWS - 1, 0, 719, 1024, 719]);
        let mut reference = vec![0; ids.len() * WIDTH];
        let mut candidate = reference.clone();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
        table.read_serial(&ids, &mut reference, Decode::Bfloat)?;
        table.read_parallel(&ids, &mut candidate, &pool, Decode::Bfloat)?;
        assert_eq!(candidate, reference);
        table.read_parallel(&ids, &mut candidate, &pool, Decode::Half)?;
        assert!(
            candidate
                .iter()
                .zip(reference)
                .all(|(&a, b)| { a == f16::from_f32(bf16::from_bits(b).to_f32()).to_bits() })
        );
        assert!(table.read_bf16(&[ROWS]).is_err());
        let table = Arc::new(table);
        let full = table.submit(ids.clone())?;
        let short = table.submit(ids[..24].to_vec())?;
        assert_eq!(short.finish()?, candidate[..24 * WIDTH]);
        assert_eq!(full.finish()?, candidate);
        assert!(table.submit(vec![ROWS]).is_err());
        Ok(())
    }
}
