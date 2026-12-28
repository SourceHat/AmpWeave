//! Checkpoint and state layout for the original DeepSeek V4.1 model.
mod attention;
mod batch;
mod draft;
mod engram_hash;
mod engram_rows;
mod experts;
mod index;
mod latent_pages;
pub mod placement;
mod residual;
mod window;

pub use attention::{
    AttentionLayout, CandidateBlocks, CompressedSpan, Compression, LayerAttention, SharedAttention,
    StateRows,
};
pub use batch::{CacheBatch, CachePool, CacheSequence};
pub use draft::{DraftLayout, DraftRequest};
pub use engram_hash::EngramHash;
pub use engram_rows::EngramRead;
pub use experts::ExpertLayout;
pub use index::{Fp8IndexPages, IndexPlan, IndexRow, IndexSequence};
pub use latent_pages::{Fp8MlaPages, Rotary};
pub use residual::ResidualLayout;
pub use window::{WindowPlan, WindowSequence, WindowShape};

use crate::{
    exl3::LinearSpec,
    model::{Dtype, WeightArchive},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fs::File, io::BufReader, path::Path};

const GROUP: usize = 32;

#[derive(Deserialize)]
struct Model {
    model_type: String,
    text_config: Text,
}

#[derive(Deserialize)]
struct Text {
    hidden_size: usize,
    hc_mult: usize,
    rms_norm_eps: f32,
    num_hidden_layers: usize,
    engram_layer_ids: Vec<usize>,
    engram_num_embeddings: Vec<usize>,
    engram_head_dim: usize,
    engram_max_ngram_size: usize,
    engram_vocab_size: u64,
    engram_n_heads: usize,
    engram_pad_token_id: u32,
    engram_compressed_vocab_size: usize,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct EngramProjection {
    pub layer: usize,
    pub hidden: usize,
    pub streams: usize,
    pub eps: f32,
    pub wkv: ProjectionShape,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct ProjectionShape {
    pub input: usize,
    pub output: usize,
}

impl EngramProjection {
    pub fn inspect(model_dir: &Path, weights: &WeightArchive, layer: usize) -> Result<Self> {
        let model = Model::open(model_dir)?;
        let c = model.text_config;
        ensure!(
            c.engram_layer_ids.contains(&layer)
                && c.hidden_size > 0
                && c.hc_mult > 0
                && c.rms_norm_eps.is_finite()
                && c.rms_norm_eps > 0.0,
            "invalid DeepSeek Engram projection geometry"
        );
        let input = c
            .engram_max_ngram_size
            .checked_sub(1)
            .and_then(|n| n.checked_mul(c.engram_n_heads))
            .and_then(|n| n.checked_mul(c.engram_head_dim))
            .context("Engram projection input overflow")?;
        let output = c
            .hc_mult
            .checked_add(1)
            .and_then(|streams| streams.checked_mul(c.hidden_size))
            .context("Engram projection output overflow")?;
        let prefix = format!("layers.{layer}.engram");
        for kind in ["q", "k"] {
            let tensor = weights.tensor(&format!("{prefix}.{kind}_weight"))?;
            ensure!(
                matches!(tensor.dtype, Dtype::F32 | Dtype::Bf16)
                    && tensor.shape == [c.hc_mult, c.hidden_size],
                "invalid DeepSeek Engram norm weight"
            );
        }
        if let Some(m) = weights.fitq() {
            let projection = m.get(&format!("{prefix}.wkv.weight"))?;
            ensure!(
                projection.matrix()? == (output, input)
                    && matches!(
                        projection.kind,
                        crate::fitq::Kind::Plain8 | crate::fitq::Kind::Packed
                    ),
                "invalid FITQ Engram projection"
            );
        } else {
            LinearSpec::inspect(weights, &format!("{prefix}.wkv"), input, output)?;
        }
        let wkv = ProjectionShape { input, output };
        Ok(Self {
            layer,
            hidden: c.hidden_size,
            streams: c.hc_mult,
            eps: c.rms_norm_eps,
            wkv,
        })
    }
}

impl Model {
    fn open(model_dir: &Path) -> Result<Self> {
        let model: Self = serde_json::from_reader(File::open(model_dir.join("config.json"))?)?;
        let c = &model.text_config;
        ensure!(
            model.model_type == "deepseek_v41"
                && !c.engram_layer_ids.is_empty()
                && c.engram_layer_ids.len() == c.engram_num_embeddings.len()
                && c.engram_layer_ids.iter().all(|&i| i < c.num_hidden_layers)
                && c.engram_layer_ids.windows(2).all(|p| p[0] < p[1]),
            "invalid DeepSeek V4.1 Engram layers"
        );
        Ok(model)
    }
}

#[derive(Deserialize)]
struct Index {
    weight_map: BTreeMap<String, String>,
}

#[derive(Serialize)]
pub struct TableGeometry {
    pub layer: usize,
    pub rows: usize,
    pub width: usize,
    pub scale_group: usize,
    pub bytes: u64,
}

pub struct EngramTable {
    pub geometry: TableGeometry,
    packed: Option<(crate::fitq::Code, f32)>,
    codes: (File, u64),
    scales: TableScales,
}

enum TableScales {
    File(File, u64),
    Memory(Box<[u8]>),
}

pub struct EngramQuery<'a> {
    pub hash: &'a EngramHash,
    pub preceding: &'a [Option<u32>],
    pub tokens: &'a [Option<u32>],
}

impl EngramTable {
    /// A separate directory explicitly selects the original FP8 tables.
    /// The hash geometry and projections always come from the target model.
    pub fn for_checkpoint(
        model_dir: &Path,
        table_dir: &Path,
        weights: &WeightArchive,
    ) -> Result<Vec<Self>> {
        if weights.fitq().is_some() && model_dir.canonicalize()? == table_dir.canonicalize()? {
            Self::open_fitq(model_dir, weights)
        } else {
            Self::open(model_dir, table_dir)
        }
    }

    pub fn open_fitq(model_dir: &Path, weights: &WeightArchive) -> Result<Vec<Self>> {
        let manifest = weights.fitq().context("missing FITQ manifest")?;
        let c = Model::open(model_dir)?.text_config;
        let width = c.engram_head_dim;
        ensure!(width == 256, "unsupported FITQ Engram width");
        // One scalar per row: 1.43 GiB combined on 1214, avoiding a second
        // random disk read for each lookup. Never preload the packed rows.
        let mut remaining = 2_u64 << 30;
        c.engram_layer_ids
            .iter()
            .zip(&c.engram_num_embeddings)
            .map(|(&layer, &rows)| {
                let r = manifest.get(&format!("layers.{layer}.engram.embed.weight"))?;
                ensure!(
                    r.kind == crate::fitq::Kind::PackedRow
                        && r.shape == [rows, width]
                        && r.code == Some(crate::fitq::Code::Fq6),
                    "invalid FITQ Engram table"
                );
                let codes = &r.parts["streams"];
                let scales = &r.parts["scale"];
                let bytes = weights.tensor(scales)?.byte_len();
                let source = if bytes <= remaining {
                    remaining -= bytes;
                    TableScales::Memory(weights.read(scales)?.into_boxed_slice())
                } else {
                    let (file, offset) = weights.open_tensor_file(scales)?;
                    TableScales::File(file, offset)
                };
                Ok(Self {
                    geometry: TableGeometry {
                        layer,
                        rows,
                        width,
                        scale_group: width,
                        bytes: weights.tensor(codes)?.byte_len()
                            + weights.tensor(scales)?.byte_len(),
                    },
                    codes: weights.open_tensor_file(codes)?,
                    scales: source,
                    packed: Some((r.code.unwrap(), r.unit.unwrap())),
                })
            })
            .collect()
    }

    pub fn open(model_dir: &Path, table_dir: &Path) -> Result<Vec<Self>> {
        let model = Model::open(model_dir)?;
        let c = &model.text_config;
        ensure!(
            (GROUP..=4096).contains(&c.engram_head_dim) && c.engram_head_dim.is_multiple_of(GROUP),
            "invalid DeepSeek V4.1 Engram geometry"
        );
        // The original index may also name trunk shards not present in this directory.
        let index: Index = serde_json::from_reader(BufReader::new(File::open(
            table_dir.join("model.safetensors.index.json"),
        )?))?;
        let width = c.engram_head_dim;
        let mut archives = BTreeMap::new();
        let mut out = Vec::with_capacity(c.engram_layer_ids.len());
        for (&layer, &rows) in c.engram_layer_ids.iter().zip(&c.engram_num_embeddings) {
            ensure!(rows > 0, "empty DeepSeek Engram table");
            let name = format!("layers.{layer}.engram.embed");
            let w = format!("{name}.weight");
            let s = format!("{name}.scale");
            let mut open = |key: &str, dtype, shape: &[usize]| -> Result<_> {
                let shard = index
                    .weight_map
                    .get(key)
                    .context("unindexed Engram tensor")?;
                if !archives.contains_key(shard) {
                    archives.insert(shard.clone(), WeightArchive::open_shard(table_dir, shard)?);
                }
                let archive = &archives[shard];
                archive.require(key, dtype, shape)?;
                Ok((
                    archive.open_tensor_file(key)?,
                    archive.tensor(key)?.byte_len(),
                ))
            };
            let (codes, code_bytes) = open(&w, Dtype::F8E4M3, &[rows, width])?;
            let (scales, scale_bytes) = open(&s, Dtype::F8E8M0, &[rows, width / GROUP])?;
            out.push(Self {
                packed: None,
                geometry: TableGeometry {
                    layer,
                    rows,
                    width,
                    scale_group: GROUP,
                    bytes: code_bytes + scale_bytes,
                },
                codes,
                scales: TableScales::File(scales.0, scales.1),
            });
        }
        Ok(out)
    }

    /// Fetch all Engram heads for a chunk in one request, in token order.
    pub fn lookup(
        &self,
        hash: &EngramHash,
        preceding: &[Option<u32>],
        chunk: &[Option<u32>],
    ) -> Result<Vec<u16>> {
        self.read_bf16(&self.lookup_ids(hash, preceding, chunk)?)
    }

    pub fn lookup_fp16_into(
        &self,
        hash: &EngramHash,
        preceding: &[Option<u32>],
        chunk: &[Option<u32>],
        output: &mut [u16],
    ) -> Result<()> {
        self.read_fp16_into(&self.lookup_ids(hash, preceding, chunk)?, output)
    }

    /// Gather one table for several independent sequences into their original order.
    pub fn lookup_fp16_batch_into<'a>(
        &self,
        queries: impl Iterator<Item = EngramQuery<'a>> + Clone,
        output: &mut [u16],
    ) -> Result<()> {
        let width = self.geometry.width;
        let total = output.len() / width;
        // Combine when individually serial requests can share a parallel gather.
        if total < engram_rows::PARALLEL_ROWS
            || queries.clone().any(|q| {
                q.tokens.len().saturating_mul(q.hash.columns()) >= engram_rows::PARALLEL_ROWS
            })
        {
            let mut remaining = output;
            for q in queries {
                let words = q
                    .tokens
                    .len()
                    .checked_mul(q.hash.columns())
                    .and_then(|rows| rows.checked_mul(width))
                    .context("Engram row batch overflow")?;
                let (span, rest) = remaining
                    .split_at_mut_checked(words)
                    .context("invalid Engram output span")?;
                self.lookup_fp16_into(q.hash, q.preceding, q.tokens, span)?;
                remaining = rest;
            }
            ensure!(remaining.is_empty(), "invalid Engram output span");
            return Ok(());
        }
        let mut ids = Vec::with_capacity(total);
        for query in queries {
            self.check_hash(query.hash)?;
            query
                .hash
                .append_rows(self.geometry.layer, query.preceding, query.tokens, &mut ids)?;
        }
        self.read_fp16_into(&ids, output)
    }

    fn lookup_ids(
        &self,
        hash: &EngramHash,
        preceding: &[Option<u32>],
        chunk: &[Option<u32>],
    ) -> Result<Vec<usize>> {
        self.check_hash(hash)?;
        hash.rows(self.geometry.layer, preceding, chunk)
    }

    fn check_hash(&self, hash: &EngramHash) -> Result<()> {
        ensure!(
            hash.rows_in_layer(self.geometry.layer) == Some(self.geometry.rows),
            "DeepSeek Engram hash and table disagree"
        );
        Ok(())
    }
}
