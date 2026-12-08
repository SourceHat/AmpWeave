//! The frozen normalized token vocabulary and host-backed HY4 memory rows.
use super::{Text, json, sha};
use crate::{
    engram_io::readers,
    model::{Dtype, WeightArchive},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use rayon::{ThreadPool, prelude::*};
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::Read,
    os::unix::fs::{FileExt, MetadataExt},
    path::{Component, Path, PathBuf},
    sync::Arc,
};

const FORMAT: &str = "hy4-engram-e4m3-bf16-scale-v1";
const PARALLEL_READS: usize = 2048;

type GatherRow<'a> = (u64, &'a mut [u8]);

#[derive(Deserialize)]
struct Manifest {
    status: String,
    source_revision: String,
    directory: Option<PathBuf>,
    format: Option<String>,
    file_bytes: Option<u64>,
    payload_bytes: Option<u64>,
    parts: Vec<Part>,
}

#[derive(Deserialize)]
struct Part {
    file: Option<String>,
    path: Option<PathBuf>,
    bytes: u64,
    sha256: String,
    output_fingerprint: Option<[i64; 5]>,
    identity: Identity,
    rows_committed: u64,
}

#[derive(Deserialize)]
struct Identity {
    revision: String,
    tensor: String,
    format: String,
    rank: usize,
    width: usize,
    start: u64,
    end: u64,
}

#[derive(Deserialize)]
struct Header {
    #[serde(rename = "__metadata__")]
    metadata: BTreeMap<String, String>,
    rows: Rows,
}

#[derive(Deserialize)]
struct Rows {
    dtype: Dtype,
    shape: [u64; 2],
    data_offsets: [u64; 2],
}

struct Shard {
    file: File,
    offset: u64,
    start: u64,
    end: u64,
}

pub struct Store {
    pub layers: BTreeMap<usize, Arc<Layer>>,
    pub file_bytes: u64,
}

pub struct Layer {
    pub hash: HashPlan,
    pub table: Table,
}

pub struct Table {
    shards: Vec<Shard>,
    pub rows: u64,
    pub width: usize,
}

pub struct HashPlan {
    lookup: Vec<u32>,
    pad: u32,
    heads_per_order: usize,
    heads: Vec<(i64, u64)>,
    multipliers: Vec<i64>,
    context: usize,
}

fn layer_prefix(i: usize) -> String {
    format!("model.layers.{i}.engram_layer")
}

pub(super) fn check_layer(text: &Text, weights: &WeightArchive, i: usize) -> Result<()> {
    let prefix = layer_prefix(i);
    let lookup = weights.tensor(&format!("{prefix}.lookup_table"))?;
    ensure!(
        lookup.dtype == Dtype::I32
            && lookup.shape.len() == 1
            && (text.engram_pad_id as usize) < lookup.shape[0]
            && lookup.shape[0] <= text.vocab_size,
        "invalid HY4 Engram token vocabulary at layer {}",
        i + 1
    );
    let heads = (text.engram_max_ngram_size - 1) * text.engram_n_head_per_ngram;
    let width = text.engram_n_embed_per_ngram / text.engram_n_head_per_ngram;
    let h = text.hidden_size;
    let bf = |name: &str, shape: &[usize]| {
        weights.require(&format!("{prefix}.{name}"), Dtype::Bf16, shape)
    };
    for n in 0..heads {
        bf(&format!("lookup_per_head_norms.{n}.weight"), &[width])?;
    }
    bf("value_proj.weight", &[h, heads * width])?;
    bf("value_proj.bias", &[h])?;
    bf("unified_pre_gamma", &[h])?;
    for stream in 0..text.hc_mult {
        bf(&format!("key_projs.{stream}.weight"), &[h, heads * width])?;
        bf(&format!("key_projs.{stream}.bias"), &[h])?;
        bf(&format!("norm_key.{stream}.weight"), &[h])?;
        bf(&format!("norm_query.{stream}.weight"), &[h])?;
        bf(&format!("unified_per_hc_scales.{stream}"), &[h])?;
    }
    Ok(())
}

fn portable_file(root: &Path, file: &str) -> Result<PathBuf> {
    let mut parts = Path::new(file).components();
    ensure!(
        matches!(parts.next(), Some(Component::Normal(_)))
            && parts.next().is_none()
            && file.ends_with(".safetensors"),
        "invalid HY4 Engram part name"
    );
    Ok(root.join(file))
}

impl Store {
    pub(super) fn open(
        manifest: &Path,
        a: &WeightArchive,
        text: &Text,
        revision: &str,
    ) -> Result<Self> {
        let records: Manifest = json(manifest)?;
        let portable = records.status == "verified_standard_portable_engram";
        ensure!(
            records.source_revision == revision
                && (portable || records.status == "verified")
                && records.format.as_deref().is_none_or(|v| v == FORMAT),
            "invalid HY4 Engram manifest identity"
        );
        let root = if portable {
            manifest
                .parent()
                .context("missing HY4 Engram package root")?
                .canonicalize()?
        } else {
            records
                .directory
                .as_ref()
                .context("missing HY4 Engram backing path")?
                .canonicalize()?
        };
        let mut parts = BTreeMap::<String, Vec<Part>>::new();
        let mut file_bytes = 0;
        for part in records.parts {
            file_bytes += part.bytes;
            parts
                .entry(part.identity.tensor.clone())
                .or_default()
                .push(part);
        }
        let mut payload = 0;
        let mut layers = BTreeMap::new();
        for &layer in &text.engram_layer_ids {
            let prefix = layer_prefix(layer - 1);
            let key = format!("{prefix}.lookup_table");
            let mut lookup = Vec::with_capacity(a.tensor(&key)?.shape[0]);
            for raw in a.read(&key)?.chunks_exact(4) {
                lookup.push(u32::from_le_bytes(raw.try_into()?));
            }
            ensure!(
                lookup.iter().all(|&id| (id as usize) < lookup.len()),
                "invalid normalized HY4 token ID"
            );
            let mut end = 0;
            let heads = text.engram_layer_head_vocab_sizes[&layer]
                .iter()
                .flatten()
                .map(|&size| {
                    let pair = (size as i64, end);
                    end += size;
                    pair
                })
                .collect::<Vec<_>>();
            let hash = HashPlan {
                multipliers: multipliers(
                    text.engram_seed
                        .checked_add(10007 * layer as u64)
                        .context("HY4 hash seed overflow")?,
                    lookup.len(),
                    text.engram_max_ngram_size,
                )?,
                lookup,
                pad: text.engram_pad_id,
                heads_per_order: text.engram_n_head_per_ngram,
                heads,
                context: text.max_position_embeddings,
            };
            let tensor = format!("{prefix}.multi_head_embedding.embedding.weight");
            let mut group = parts
                .remove(&tensor)
                .context("missing HY4 Engram backing table")?;
            group.sort_by_key(|r| r.identity.rank);
            let width = text.engram_n_embed_per_ngram / text.engram_n_head_per_ngram;
            let mut start = 0;
            let mut shards = Vec::new();
            for (rank, part) in group.into_iter().enumerate() {
                let id = &part.identity;
                ensure!(
                    id.revision == revision
                        && id.format == FORMAT
                        && id.width == width
                        && id.rank == rank
                        && id.start == start
                        && id.end > start
                        && id.end <= end
                        && part.rows_committed == id.end - start
                        && sha(&part.sha256, 64),
                    "HY4 Engram rows are incomplete or have a different identity"
                );
                let path = if portable {
                    portable_file(
                        &root,
                        part.file
                            .as_deref()
                            .context("missing HY4 Engram part name")?,
                    )?
                } else {
                    let path = part
                        .path
                        .as_ref()
                        .context("missing HY4 Engram backing file")?;
                    let expected = portable_file(
                        &root,
                        path.file_name()
                            .and_then(|s| s.to_str())
                            .context("missing Engram file name")?,
                    )?;
                    ensure!(
                        *path == expected,
                        "HY4 Engram backing file does not live in its recorded directory"
                    );
                    expected
                };
                let bytes = (id.end - start) * (width as u64 + 2);
                shards.push(Shard::open(&path, &part, bytes, !portable)?);
                start = id.end;
                payload += bytes;
            }
            ensure!(
                start == end,
                "HY4 Engram table does not cover its hash ranges"
            );
            layers.insert(
                layer - 1,
                Arc::new(Layer {
                    hash,
                    table: Table {
                        shards,
                        rows: end,
                        width,
                    },
                }),
            );
        }
        ensure!(
            parts.is_empty()
                && records.file_bytes.is_none_or(|v| v == file_bytes)
                && records.payload_bytes.is_none_or(|v| v == payload),
            "HY4 Engram manifest has unexpected rows or byte totals"
        );
        Ok(Self { layers, file_bytes })
    }
}

impl Shard {
    fn open(path: &Path, record: &Part, bytes: u64, check_fingerprint: bool) -> Result<Self> {
        let meta = fs::symlink_metadata(path)?;
        ensure!(
            meta.is_file() && meta.len() == record.bytes,
            "not the recorded HY4 Engram file"
        );
        if check_fingerprint {
            let fingerprint = [
                i64::try_from(meta.dev())?,
                i64::try_from(meta.ino())?,
                i64::try_from(meta.len())?,
                meta.mtime() * 1_000_000_000 + meta.mtime_nsec(),
                meta.ctime() * 1_000_000_000 + meta.ctime_nsec(),
            ];
            ensure!(
                record.output_fingerprint == Some(fingerprint),
                "HY4 Engram backing fingerprint changed"
            );
        }
        let mut file = File::open(path)?;
        let mut length = [0; 8];
        file.read_exact(&mut length)?;
        let len = u64::from_le_bytes(length);
        ensure!(
            (2..=1 << 20).contains(&len) && 8 + len + bytes == record.bytes,
            "invalid HY4 Engram header or payload length"
        );
        let mut data = vec![0; len as usize];
        file.read_exact(&mut data)?;
        let h: Header = serde_json::from_slice(&data)?;
        let id = &record.identity;
        ensure!(
            h.rows.dtype == Dtype::U8
                && h.rows.shape == [id.end - id.start, id.width as u64 + 2]
                && h.rows.data_offsets == [0, bytes],
            "invalid HY4 Engram row layout"
        );
        for (key, value) in [
            ("format", id.format.clone()),
            ("source_revision", id.revision.clone()),
            ("source_tensor", id.tensor.clone()),
            ("rank", id.rank.to_string()),
            ("row_start", id.start.to_string()),
            ("row_end", id.end.to_string()),
            ("width", id.width.to_string()),
        ] {
            ensure!(
                h.metadata.get(key) == Some(&value),
                "HY4 Engram shard header differs at {key}"
            );
        }
        Ok(Self {
            file,
            offset: len + 8,
            start: id.start,
            end: id.end,
        })
    }
}

impl Table {
    pub fn shard_bounds(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.shards.iter().map(|s| (s.start, s.end))
    }

    /// Preserve lookup order and avoid repeated reads of the same row, without loading a shard.
    pub fn gather(&self, ids: &[Option<u64>]) -> Result<Vec<u8>> {
        self.gather_with(ids, readers)
    }

    fn gather_with<'a>(
        &self,
        ids: &[Option<u64>],
        readers: impl FnOnce() -> Option<&'a ThreadPool>,
    ) -> Result<Vec<u8>> {
        ensure!(
            (1..=65536).contains(&ids.len()),
            "invalid HY4 Engram gather size"
        );
        let stride = self.width + 2;
        let mut output = vec![0; ids.len() * stride];
        let mut sorted = ids
            .iter()
            .zip(output.chunks_exact_mut(stride))
            .filter_map(|(row, to)| row.map(|id| (id, to)))
            .collect::<Vec<_>>();
        sorted.sort_unstable_by_key(|r| r.0);
        ensure!(
            sorted.last().is_none_or(|(n, _)| *n < self.rows),
            "HY4 Engram lookup outside table"
        );
        if sorted.len() >= PARALLEL_READS
            && sorted
                .windows(2)
                .filter(|w| w[1].0 > w[0].0 + 1)
                .take(PARALLEL_READS - 1)
                .count()
                == PARALLEL_READS - 1
            && let Some(pool) = readers()
        {
            let grain = sorted.len().div_ceil(pool.current_num_threads() * 2);
            let mut chunks = Vec::new();
            let mut remaining = sorted.as_mut_slice();
            while remaining.len() > grain {
                let mut end = grain;
                let mut last = remaining[end - 1].0;
                let limit = self.shard(last).end;
                // Keep a coalesced read with one worker, including its duplicate destinations.
                while let Some(&(row, _)) = remaining.get(end) {
                    if row >= limit || row > last + 1 {
                        break;
                    }
                    last = row;
                    end += 1;
                }
                let (chunk, rest) = remaining.split_at_mut(end);
                chunks.push(chunk);
                remaining = rest;
            }
            if !remaining.is_empty() {
                chunks.push(remaining);
            }
            pool.install(|| {
                chunks
                    .into_par_iter()
                    .try_for_each(|rows| self.read_rows(rows))
            })?;
        } else {
            self.read_rows(&mut sorted)?;
        }
        Ok(output)
    }

    fn shard(&self, row: u64) -> &Shard {
        &self.shards[self.shards.partition_point(|p| p.end <= row)]
    }

    fn read_rows(&self, sorted: &mut [GatherRow<'_>]) -> Result<()> {
        let stride = self.width + 2;
        let mut scratch = Vec::new();
        let mut at = 0;
        while at < sorted.len() {
            let first = sorted[at].0;
            let part = self.shard(first);
            let mut last = first;
            let mut end = at + 1;
            while let Some(&(row, _)) = sorted.get(end) {
                if row >= part.end || row > last + 1 {
                    break;
                }
                last = row;
                end += 1;
            }
            scratch.resize((last - first + 1) as usize * stride, 0);
            part.file.read_exact_at(
                &mut scratch,
                part.offset + (first - part.start) * stride as u64,
            )?;
            for (id, to) in &mut sorted[at..end] {
                let from = (*id - first) as usize * stride;
                to.copy_from_slice(&scratch[from..from + stride]);
            }
            at = end;
        }
        Ok(())
    }

    pub fn decode_bf16(&self, packed: &[u8]) -> Result<Vec<u16>> {
        let stride = self.width + 2;
        ensure!(
            packed.len().is_multiple_of(stride),
            "invalid HY4 Engram packed row span"
        );
        let lut = std::array::from_fn::<_, 256, _>(|i| e4m3(i as u8));
        let mut out = Vec::with_capacity(packed.len() / stride * self.width);
        for row in packed.chunks_exact(stride) {
            let scale = bf16::from_bits(u16::from_le_bytes(row[self.width..].try_into()?)).to_f32();
            ensure!(scale.is_finite() && scale >= 0., "invalid HY4 Engram scale");
            for &code in &row[..self.width] {
                let value = lut[code as usize];
                ensure!(value.is_finite(), "nonfinite HY4 Engram code");
                out.push(bf16::from_f32(value * scale).to_bits());
            }
        }
        Ok(out)
    }
}

fn e4m3(code: u8) -> f32 {
    let exp = (code >> 3) & 15;
    let mantissa = f32::from(code & 7);
    if code & 127 == 127 {
        return f32::NAN;
    }
    let value = if exp == 0 {
        mantissa / 512.
    } else {
        (1. + mantissa / 8.) * f32::from_bits((u32::from(exp) + 120) << 23)
    };
    if code & 128 == 0 { value } else { -value }
}

impl HashPlan {
    pub fn heads(&self) -> usize {
        self.heads.len()
    }
    pub fn lookbehind(&self) -> usize {
        self.multipliers.len() - 1
    }

    pub fn select(
        &self,
        preceding: &[u32],
        start: usize,
        tokens: &[u32],
    ) -> Result<Vec<Option<u64>>> {
        ensure!(
            (1..=4096).contains(&tokens.len())
                && start
                    .checked_add(tokens.len())
                    .is_some_and(|end| end <= self.context)
                && preceding.len() <= start
                && preceding.len() >= start.min(self.lookbehind()),
            "invalid HY4 Engram token span"
        );
        let compress = |id| {
            i64::from(
                *self
                    .lookup
                    .get(id as usize)
                    .unwrap_or(&self.lookup[self.pad as usize]),
            )
        };
        let mut rows = Vec::with_capacity(tokens.len() * self.heads());
        for (i, &id) in tokens.iter().enumerate() {
            if id == self.pad || id as usize >= self.lookup.len() {
                rows.extend(std::iter::repeat_n(None, self.heads()));
                continue;
            }
            let mut acc = compress(id).wrapping_mul(self.multipliers[0]);
            for shift in 1..self.multipliers.len() {
                let token = if shift <= i {
                    tokens[i - shift]
                } else if shift <= start + i {
                    preceding[preceding.len() - (shift - i)]
                } else {
                    self.pad
                };
                acc ^= compress(token).wrapping_mul(self.multipliers[shift]);
                let from = (shift - 1) * self.heads_per_order;
                rows.extend(
                    self.heads[from..from + self.heads_per_order]
                        .iter()
                        .map(|&(modulus, offset)| Some(offset + acc.rem_euclid(modulus) as u64)),
                );
            }
        }
        Ok(rows)
    }
}

/// Reproduce the released checkpoint's NumPy SeedSequence -> PCG64 -> bounded draw.
fn multipliers(seed: u64, vocab: usize, n: usize) -> Result<Vec<i64>> {
    ensure!(vocab > 0, "empty HY4 normalized vocabulary");
    let mut mix_key = 0x43b0_d7e5u32;
    let mut hash = |value| {
        let v: u32 = value ^ mix_key;
        mix_key = mix_key.wrapping_mul(0x931e_8875);
        let v = v.wrapping_mul(mix_key);
        v ^ (v >> 16)
    };
    let mut pool = [seed as u32, (seed >> 32) as u32, 0, 0].map(&mut hash);
    for src in 0..4 {
        for dst in 0..4 {
            if dst == src {
                continue;
            }
            let v = pool[dst]
                .wrapping_mul(0xca01_f9dd)
                .wrapping_sub(hash(pool[src]).wrapping_mul(0x4973_f715));
            pool[dst] = v ^ (v >> 16);
        }
    }
    let mut words = [0; 8];
    let mut key = 0x8b51_f9ddu32;
    for (i, out) in words.iter_mut().enumerate() {
        let v = pool[i % 4] ^ key;
        key = key.wrapping_mul(0x58f3_8ded);
        let v = v.wrapping_mul(key);
        *out = v ^ (v >> 16);
    }
    let word = |i: usize| u64::from(words[i * 2]) | u64::from(words[2 * i + 1]) << 32;
    let wide = |i| u128::from(word(i)) << 64 | u128::from(word(i + 1));
    let inc = (wide(2) << 1) | 1;
    let next = |state: u128| {
        state
            .wrapping_mul(0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645)
            .wrapping_add(inc)
    };
    let mut state = next(inc.wrapping_add(wide(0)));
    let bound = (i64::MAX as u64 / vocab as u64 / 2).max(1);
    let threshold = bound.wrapping_neg() % bound;
    Ok((0..n)
        .map(|_| {
            loop {
                state = next(state);
                let value =
                    ((state >> 64) as u64 ^ state as u64).rotate_right((state >> 122) as u32);
                let product = u128::from(value) * u128::from(bound);
                if product as u64 >= threshold {
                    break ((product >> 64) as i64) * 2 + 1;
                }
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::ThreadPoolBuilder;
    use std::cell::Cell;
    use std::io::Write;

    #[test]
    fn bulk_gather_preserves_order_across_shards() -> Result<()> {
        const ROWS: u64 = 12_288;
        let mut shards = Vec::new();
        for (start, end) in [(0, ROWS / 2), (ROWS / 2, ROWS)] {
            let mut file = tempfile::tempfile()?;
            file.write_all(&[7; 13])?;
            let payload: Vec<_> = (start..end).flat_map(|id| (id + 1).to_le_bytes()).collect();
            file.write_all(&payload)?;
            shards.push(Shard {
                file,
                offset: 13,
                start,
                end,
            });
        }
        let table = Table {
            shards,
            rows: ROWS,
            width: 6,
        };
        let mut ids: Vec<_> = (0..4096)
            .map(|i| (i % 17 != 0).then_some((i * 1327 % 4096) * 3))
            .collect();
        ids.extend([Some(6143), Some(6144), Some(6145), Some(6144), None]);
        let readers = ThreadPoolBuilder::new().num_threads(4).build()?;
        let used = Cell::new(false);
        let bytes = table.gather_with(&ids, || {
            used.set(true);
            Some(&readers)
        })?;
        assert!(used.get());
        for (words, id) in bytes.chunks_exact(8).zip(ids) {
            assert_eq!(words, id.map_or(0, |id| id + 1).to_le_bytes());
        }
        Ok(())
    }

    #[test]
    fn numpy_hash_parameters_match_the_checkpoint_recipe() -> Result<()> {
        assert_eq!(
            multipliers(20014, 120818, 3)?,
            [62749575316035, 30426722171175, 18574837598557]
        );
        assert_eq!(
            multipliers(320224, 120818, 3)?,
            [22330137526737, 12836963598171, 17229190754683]
        );
        assert_eq!(
            multipliers(0x5afffffff, 120818, 3)?,
            [75547867377293, 19384776969119, 22992543390983]
        );
        Ok(())
    }
    #[test]
    fn e4m3_handles_subnormal_largest_and_reserved_words() {
        assert_eq!(e4m3(1), 1. / 512.);
        assert_eq!(e4m3(0x7e), 448.);
        assert_eq!(e4m3(0xfe), -448.);
        assert_eq!(e4m3(0x80).to_bits(), (-0f32).to_bits());
        assert!(e4m3(0x7f).is_nan());
    }
}
