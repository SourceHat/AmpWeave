//! Shared decoder and per-layer embeddings for Flash Next and Qwen4 MoE.
use crate::{
    model::{Dtype, WeightArchive},
    qwen_hybrid::{Architecture, Rope, TEXT, TextConfig},
};
use anyhow::{Context, Result, ensure};
use rayon::{ThreadPool, prelude::*};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    fs::File,
    os::unix::fs::FileExt,
    path::Path,
    sync::{Arc, mpsc},
};
use zerocopy::IntoBytes;

#[cfg(test)]
mod ple_dispatch_test;
pub mod prefix;

#[derive(Deserialize)]
struct Config {
    model_type: String,
    text_config: Text,
}

#[derive(Deserialize)]
struct Text {
    ple_layer_ids: Vec<usize>,
    num_hidden_layers: usize,
    ple_embed_dim: usize,
    heads_per_ngram: usize,
    ngram_size: usize,
    eos_token_id: u32,
    #[serde(default)]
    split_ngram_parts: usize,
}

fn qwen4_family(model_type: &str) -> bool {
    matches!(model_type, "qwen4_exp" | "qwen4_moe")
}

#[derive(Serialize)]
pub struct NgramLayout {
    pub layer: usize,
    pub rows: u64,
    pub channels_per_head: usize,
    pub heads: usize,
    pub ngram_size: usize,
    pub bits_per_channel: usize,
    pub stored_bytes: u64,
}

#[derive(Clone, Copy, Deserialize)]
pub struct ExpertLayout {
    #[serde(rename = "hidden_size")]
    pub hidden: usize,
    #[serde(rename = "moe_intermediate_size")]
    pub width: usize,
    #[serde(rename = "shared_expert_intermediate_size")]
    pub shared_width: usize,
    #[serde(rename = "num_experts")]
    pub experts: usize,
    #[serde(rename = "num_experts_per_tok")]
    pub top: usize,
    #[serde(rename = "num_hidden_layers")]
    pub layers: usize,
}

impl ExpertLayout {
    pub fn read(dir: &Path) -> Result<Self> {
        #[derive(Deserialize)]
        struct Header {
            model_type: String,
            text_config: ExpertLayout,
        }
        let config: Header = serde_json::from_reader(File::open(dir.join("config.json"))?)?;
        ensure!(
            qwen4_family(&config.model_type),
            "expected Qwen4 MoE expert configuration"
        );
        Ok(config.text_config)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IndexLayout {
    pub hidden: usize,
    pub heads: usize,
    pub width: usize,
    pub group: usize,
    pub blocks: usize,
    pub rotary: usize,
    pub theta: f32,
    pub eps: f32,
}

pub struct DecoderLayout {
    pub text: TextConfig,
    pub index: IndexLayout,
    pub experts: ExpertLayout,
    pub streams: usize,
    pub ple_layer: usize,
    pub ple_taps: usize,
}

/// The original Flash Next release puts its draft output mixer beside the index.
pub fn open_draft_mixer(dir: &Path) -> Result<WeightArchive> {
    WeightArchive::open_shard(dir, "mtp_hyper_connection_mixer_patch.safetensors")
}

impl DecoderLayout {
    pub fn is_qwen4_moe(&self) -> bool {
        self.text.model_type == "qwen4_moe_text"
    }

    pub fn open_weights(&self, dir: &Path) -> Result<WeightArchive> {
        if self.is_qwen4_moe() {
            WeightArchive::open_model_view(dir)
        } else {
            WeightArchive::open(dir)
        }
    }

    pub fn read(dir: &Path) -> Result<Self> {
        #[derive(Deserialize)]
        struct Header {
            model_type: String,
            architectures: Vec<String>,
            text_config: Value,
        }
        #[derive(Deserialize)]
        struct Flash {
            hc_count: usize,
            ple_layer_ids: Vec<usize>,
            ple_conv_kernel_size: usize,
            output_gate_type: String,
        }
        let h: Header = serde_json::from_reader(File::open(dir.join("config.json"))?)?;
        ensure!(
            (h.model_type == "qwen4_exp"
                && h.architectures == ["Qwen4ExpForConditionalGeneration"])
                || (h.model_type == "qwen4_moe"
                    && h.architectures == ["Qwen4MoeForConditionalGeneration"]),
            "expected a Qwen4 MoE conditional generation checkpoint"
        );
        let f = Flash::deserialize(&h.text_config)?;
        let mut text = TextConfig::deserialize(&h.text_config)?;
        let index = IndexLayout::read(dir)?;
        let experts = ExpertLayout::deserialize(&h.text_config)?;
        let [layer] = f.ple_layer_ids.as_slice() else {
            anyhow::bail!("expected one Flash Next PLE site");
        };
        ensure!(
            text.model_type.strip_suffix("_text") == Some(h.model_type.as_str())
                && f.output_gate_type == "sigmoid"
                && !text.attention_bias
                && !text.use_sliding_window
                && !text.tie_word_embeddings
                && text.hidden_act == "silu"
                && text.hidden_size == index.hidden
                && text.hidden_size == experts.hidden
                && text.num_hidden_layers == experts.layers
                && (1..=8).contains(&f.hc_count)
                && (2..=16).contains(&f.ple_conv_kernel_size)
                && (1..=text.num_hidden_layers).contains(layer)
                && text.head_dim == 256
                && text.num_key_value_heads > 0
                && text.num_attention_heads / text.num_key_value_heads <= 16
                && (1..=512).contains(&experts.experts)
                && (1..=16.min(experts.experts)).contains(&experts.top)
                && (128..=8192).contains(&experts.width)
                && (128..=8192).contains(&experts.shared_width),
            "unsupported Flash Next decoder layout"
        );
        // The architecture fixes both attention gates and uses expert width.
        text.attn_output_gate = true;
        text.intermediate_size = experts.width;
        text.validate_geometry(Architecture::Qwen)?;
        Ok(Self {
            text,
            index,
            experts,
            streams: f.hc_count,
            ple_layer: layer - 1,
            ple_taps: f.ple_conv_kernel_size,
        })
    }

    /// Original tensor payloads, including residual mixers and the PLE site,
    /// but excluding the separately indexed CPU embedding table.
    pub fn trunk_weight_bytes(&self, archive: &WeightArchive) -> Result<Vec<u64>> {
        (0..self.text.num_hidden_layers)
            .map(|layer| {
                let root = format!("{TEXT}.layers.{layer}.");
                let bytes = archive
                    .tensors
                    .range(root.clone()..)
                    .take_while(|(name, _)| name.starts_with(&root))
                    .filter(|(name, _)| !name.contains(".ple.ple_embedding.ngram_embedding."))
                    .map(|(_, tensor)| tensor.byte_len())
                    .sum::<u64>();
                ensure!(bytes > 0, "missing Flash Next trunk layer {layer}");
                Ok(bytes)
            })
            .collect()
    }

    pub fn place_text_trunk(
        &self,
        archive: &WeightArchive,
        pool: usize,
        slots: usize,
        rewind: usize,
        extra_recurrent_bytes: usize,
        devices: &[crate::glm5::placement::Budget],
    ) -> Result<Vec<crate::glm5::placement::Stage>> {
        use crate::{ampweave::PAGE, glm5::placement, qwen_hybrid::LayerKind};
        ensure!(
            !devices.is_empty()
                && (PAGE..=i32::MAX as usize).contains(&pool)
                && pool.is_multiple_of(PAGE)
                && (1..=prefix::MAX_STATE_SLOTS).contains(&slots)
                && rewind <= 64,
            "invalid Flash Next placement geometry"
        );
        let mut layers = self.trunk_weight_bytes(archive)?;
        let t = &self.text;
        let attention = pool
            * (t.q8_bytes_per_attention_visit() + self.index.pooled_bytes_per_token())
            + slots * (self.index.group - 1 + rewind) * self.index.width * 2;
        let recurrent = slots * t.recurrent_bytes_per_visit() + extra_recurrent_bytes;
        for (bytes, kind) in layers.iter_mut().zip(&t.layer_types) {
            *bytes += match kind {
                LayerKind::FullAttention => attention,
                LayerKind::LinearAttention => recurrent,
            } as u64;
        }
        let mut devices = devices.to_vec();
        devices[0].fixed += archive
            .tensor(&format!("{TEXT}.embed_tokens.weight"))?
            .byte_len();
        let head = |prefix: &str| {
            archive
                .tensors
                .range(prefix.to_owned()..)
                .take_while(|(name, _)| name.starts_with(prefix))
                .map(|(_, tensor)| tensor.byte_len())
                .sum::<u64>()
        };
        devices.last_mut().unwrap().fixed +=
            head("lm_head.") + head(&format!("{TEXT}.hyper_connection_mixer."));
        placement::partition(&layers, &devices).context("place Flash Next text trunk")
    }
}

impl IndexLayout {
    pub fn read(dir: &Path) -> Result<Self> {
        #[derive(Deserialize)]
        struct Header {
            model_type: String,
            text_config: Text,
        }
        #[derive(Deserialize)]
        struct Text {
            hidden_size: usize,
            indexer_n_heads: usize,
            indexer_kv_heads: usize,
            indexer_head_dim: usize,
            indexer_compress_ratio: usize,
            indexer_budget: usize,
            head_dim: usize,
            rope_parameters: Rope,
            rms_norm_eps: f32,
        }
        let header: Header = serde_json::from_reader(File::open(dir.join("config.json"))?)?;
        let c = header.text_config;
        let rope = c.rope_parameters;
        let rotary = rope.partial_rotary_factor * c.head_dim as f64;
        ensure!(
            qwen4_family(&header.model_type)
                && c.indexer_kv_heads == 1
                && c.indexer_compress_ratio > 0
                && c.indexer_budget.is_multiple_of(c.indexer_compress_ratio)
                && rotary == rotary as usize as f64
                && rope.rope_type == "default",
            "unsupported Flash Next indexer configuration"
        );
        let out = Self {
            hidden: c.hidden_size,
            heads: c.indexer_n_heads,
            width: c.indexer_head_dim,
            group: c.indexer_compress_ratio,
            blocks: c.indexer_budget / c.indexer_compress_ratio,
            rotary: rotary as usize,
            theta: rope.rope_theta as f32,
            eps: c.rms_norm_eps,
        };
        out.validate()?;
        Ok(out)
    }

    pub fn validate(self) -> Result<()> {
        ensure!(
            (128..=16384).contains(&self.hidden)
                && (1..=16).contains(&self.heads)
                && self.width == 128
                && matches!(self.group, 2 | 4 | 8)
                && (1..=512).contains(&self.blocks)
                && (2..=self.width).contains(&self.rotary)
                && self.rotary.is_multiple_of(2)
                && self.theta > 0.
                && self.theta.is_finite()
                && self.eps > 0.
                && self.eps.is_finite(),
            "unsupported Flash Next indexer geometry"
        );
        Ok(())
    }

    pub fn pooled_bytes_per_token(self) -> usize {
        2 * self.width / self.group
    }

    /// Size a loaded rank from the bytes remaining after fixed arenas and
    /// deferred work. Each visit replaces its own one-page seed before the
    /// resident page tables are replaced, including on recurrent-only ranks.
    pub fn live_kv_tokens(
        self,
        room: u64,
        visits: usize,
        q8_bytes_per_token: usize,
        slots: usize,
        rewind: usize,
        context: usize,
    ) -> usize {
        use crate::{ampweave::PAGE, scheduler::MAX_PAGED_KV_TOKENS};
        let page = (q8_bytes_per_token + self.pooled_bytes_per_token()) * PAGE;
        let duplicate = if visits == 0 {
            0
        } else {
            page + slots * (self.group - 1 + rewind) * self.width * 2
        };
        let mut low = 0;
        let mut high = MAX_PAGED_KV_TOKENS / PAGE;
        while low < high {
            let pages = (low + high).div_ceil(2);
            let grown = (pages - 1) * visits * page;
            let tables = pages.min(context.div_ceil(PAGE)) * slots * size_of::<u32>();
            if (grown + duplicate.max(tables)) as u64 <= room {
                low = pages;
            } else {
                high = pages - 1;
            }
        }
        low * PAGE
    }
}

pub struct NgramTable {
    pub layout: NgramLayout,
    pub bias: Vec<u16>,
    parts: Vec<RowPart>,
    row_words: usize,
    hash: NgramHash,
}

struct RowPart {
    end: u64,
    file: File,
    offset: u64,
}

pub struct PackedRows {
    /// Deduplicated packed rows, in file order.
    pub words: Vec<u16>,
    /// One index into the deduplicated rows for each requested row.
    pub inverse: Vec<u32>,
}

const PACKED_PLE_PARALLEL_RUNS: usize = 2048;
const BF16_PLE_PARALLEL_RUNS: usize = 512;

#[derive(PartialEq, Eq)]
struct PrefillWindow {
    history: Arc<[u32]>,
    preceding: usize,
}

struct PendingRows {
    window: PrefillWindow,
    result: mpsc::Receiver<Result<PackedRows>>,
}

/// Keep at most one speculative disk read on the existing reader pool.
pub struct PleReadAhead {
    table: Arc<NgramTable>,
    next: Option<PrefillWindow>,
    pending: Option<PendingRows>,
}

impl PleReadAhead {
    pub fn new(table: NgramTable) -> Self {
        Self {
            table: Arc::new(table),
            next: None,
            pending: None,
        }
    }

    pub fn table(&self) -> &NgramTable {
        &self.table
    }

    pub fn prepare_prefill(&mut self, hint: Option<(&[u32], usize)>) {
        self.next = hint.and_then(|(history, count)| {
            let preceding = history.len().checked_sub(count)?;
            (self.table.layout.bits_per_channel == 16
                && count.saturating_mul(self.table.layout.heads) >= BF16_PLE_PARALLEL_RUNS
                && preceding < self.table.layout.ngram_size)
                .then(|| PrefillWindow {
                    history: history.into(),
                    preceding,
                })
        });
    }

    pub fn start_prepared(&mut self) {
        let next = self.next.take();
        if let Some(pending) = self.pending.as_ref()
            && (next.as_ref() == Some(&pending.window)
                || matches!(pending.result.try_recv(), Err(mpsc::TryRecvError::Empty)))
        {
            return;
        }
        self.pending = None;
        if let Some(window) = next
            && let Some(pool) = crate::engram_io::readers()
        {
            self.queue(window, pool);
        }
    }

    fn queue(&mut self, window: PrefillWindow, pool: &ThreadPool) {
        let table = Arc::clone(&self.table);
        let history = Arc::clone(&window.history);
        let count = history.len() - window.preceding;
        let (tx, result) = mpsc::sync_channel(1);
        pool.spawn(move || {
            let _ = tx.send(
                table
                    .indices(&history, count)
                    .and_then(|rows| table.fetch(&rows)),
            );
        });
        self.pending = Some(PendingRows { window, result });
    }

    /// Match the literal input window so the serving thread never hashes it twice.
    pub fn take_prefill(&mut self, preceding: &[u32], tokens: &[u32]) -> Option<PackedRows> {
        let window = &self.pending.as_ref()?.window;
        let (prefix, chunk) = window.history.split_at(window.preceding);
        if prefix != preceding || chunk != tokens {
            return None;
        }
        self.pending.take()?.result.recv().ok()?.ok()
    }
}

struct NgramHash {
    eos: u32,
    heads_per_ngram: usize,
    multipliers: Vec<i64>,
    heads: Vec<(u64, i64)>,
}

impl NgramHash {
    fn rows(&self, history: &[u32], count: usize) -> Result<Vec<u64>> {
        let mut out = Vec::new();
        self.append_rows(history, count, &mut out)?;
        Ok(out)
    }

    fn append_rows(&self, history: &[u32], count: usize, out: &mut Vec<u64>) -> Result<()> {
        ensure!(
            count <= history.len(),
            "Flash Next history is shorter than the requested suffix"
        );
        let start = history.len() - count;
        let first = start.saturating_sub(self.multipliers.len() - 1);
        let mut segment = first;
        out.reserve(
            count
                .checked_mul(self.heads.len())
                .context("Flash Next hash size overflow")?,
        );
        for (pos, &token) in history.iter().enumerate().skip(first) {
            if pos >= start {
                let mut mixed = i64::from(token).wrapping_mul(self.multipliers[0]);
                for (shift, &multiplier) in self.multipliers.iter().enumerate().skip(1) {
                    let prior = if pos - segment >= shift {
                        history[pos - shift]
                    } else {
                        self.eos
                    };
                    // The original hash wraps signed int64 and uses a nonnegative remainder.
                    mixed ^= i64::from(prior).wrapping_mul(multiplier);
                    let head = (shift - 1) * self.heads_per_ngram;
                    out.extend(
                        self.heads[head..head + self.heads_per_ngram]
                            .iter()
                            .map(|&(offset, size)| offset + mixed.rem_euclid(size) as u64),
                    );
                }
            }
            if token == self.eos {
                segment = pos + 1;
            }
        }
        Ok(())
    }
}

impl NgramTable {
    pub fn open(dir: &Path) -> Result<Self> {
        Self::open_inner(dir, None)
    }

    /// Reuse the indexed model archive when the PLE table lives inside it.
    pub fn open_with_model(dir: &Path, archive: &WeightArchive) -> Result<Self> {
        Self::open_inner(dir, Some(archive))
    }

    fn open_inner(dir: &Path, model: Option<&WeightArchive>) -> Result<Self> {
        let config: Config = serde_json::from_reader(File::open(dir.join("config.json"))?)?;
        let c = config.text_config;
        let [layer] = c.ple_layer_ids.as_slice() else {
            anyhow::bail!("expected one PLE layer in the packed Flash Next checkpoint");
        };
        ensure!(
            qwen4_family(&config.model_type)
                && (1..=c.num_hidden_layers).contains(layer)
                && (2..=16).contains(&c.ngram_size)
                && (1..=64).contains(&c.heads_per_ngram),
            "unsupported Flash Next PLE geometry"
        );
        let heads = c.heads_per_ngram * (c.ngram_size - 1);
        ensure!(
            c.ple_embed_dim > 0 && c.ple_embed_dim.is_multiple_of(heads),
            "invalid Flash Next PLE width"
        );
        let width = c.ple_embed_dim / heads;
        ensure!(
            (16..=4096).contains(&width),
            "unsupported Flash Next embedding row width"
        );
        let layer = layer - 1;
        let parent = format!("{TEXT}.layers.{layer}.ple.ple_embedding");
        let root = format!("{parent}.ngram_embedding");
        let key = |name: &str| format!("{root}.{name}");
        let native = config.model_type == "qwen4_moe";
        let owned;
        let archive = if native {
            if let Some(model) = model {
                model
            } else {
                owned = WeightArchive::open_model_view(dir)?;
                &owned
            }
        } else {
            owned = WeightArchive::open_shard(dir, "ngram_embedding.safetensors")?;
            &owned
        };
        let (bits, row_words, rows, parts, bias, offsets, sizes, multipliers) = if native {
            let parts_count = c.split_ngram_parts;
            let names = if archive.tensors.contains_key(&key("weight")) {
                vec![key("weight")]
            } else {
                ensure!(
                    (1..=1024).contains(&parts_count),
                    "invalid Qwen4 PLE shard count"
                );
                (0..parts_count)
                    .map(|i| key(&format!("shard_{i}.weight")))
                    .collect()
            };
            let mut parts = Vec::with_capacity(names.len());
            let mut rows = 0u64;
            for name in names {
                let t = archive.tensor(&name)?;
                let [length, channels] = t.shape.as_slice() else {
                    anyhow::bail!("invalid Qwen4 PLE row shape");
                };
                ensure!(
                    t.dtype == Dtype::Bf16 && *channels == width,
                    "invalid Qwen4 PLE weights"
                );
                rows = rows
                    .checked_add(*length as u64)
                    .context("Qwen4 PLE row overflow")?;
                let (file, offset) = archive.open_tensor_file(&name)?;
                parts.push(RowPart {
                    end: rows,
                    file,
                    offset,
                });
            }
            (
                16,
                width,
                rows,
                parts,
                Vec::new(),
                format!("{parent}.ngram_heads_offsets"),
                format!("{parent}.ngram_heads_vocab_sizes"),
                format!("{parent}.layer_multipliers"),
            )
        } else {
            let table = key("trellis");
            let packed = archive.tensor(&table)?;
            let &[rows, row_words] = packed.shape.as_slice() else {
                anyhow::bail!("invalid Flash Next packed row shape");
            };
            let bits = row_words
                .saturating_sub(1)
                .checked_mul(16)
                .context("Flash Next row overflow")?
                / width;
            ensure!(
                packed.dtype == Dtype::I16
                    && (2..=8).contains(&bits)
                    && (bits * width).div_ceil(16) + 1 == row_words,
                "invalid Flash Next trellis layout"
            );
            let bias = key("head_bias");
            archive.require(&bias, Dtype::F16, &[heads, width])?;
            let (file, offset) = archive.open_tensor_file(&table)?;
            let rows = rows as u64;
            (
                bits,
                row_words,
                rows,
                vec![RowPart {
                    end: rows,
                    file,
                    offset,
                }],
                archive.read_u16(&bias)?,
                key("head_offsets"),
                key("head_vocab_sizes"),
                key("layer_multipliers"),
            )
        };
        let read = |name: &str, count| {
            archive.require(name, Dtype::I64, &[count])?;
            Ok::<_, anyhow::Error>(
                archive
                    .read(name)?
                    .chunks_exact(8)
                    .map(|word| i64::from_le_bytes(word.try_into().unwrap()))
                    .collect::<Vec<_>>(),
            )
        };
        let mut spans = Vec::with_capacity(heads);
        for (offset, size) in read(&offsets, heads)?.into_iter().zip(read(&sizes, heads)?) {
            ensure!(
                offset >= 0
                    && size > 0
                    && offset
                        .checked_add(size)
                        .is_some_and(|end| end as u64 <= rows),
                "Flash Next hash head outside the table"
            );
            spans.push((offset as u64, size));
        }
        let mut sorted = spans.clone();
        sorted.sort_unstable();
        ensure!(
            sorted
                .windows(2)
                .all(|pair| pair[0].0 + pair[0].1 as u64 <= pair[1].0),
            "overlapping Flash Next hash heads"
        );
        let stored_bytes = rows
            .checked_mul(row_words as u64 * 2)
            .context("PLE byte size overflow")?;
        Ok(Self {
            layout: NgramLayout {
                layer,
                rows,
                channels_per_head: width,
                heads,
                ngram_size: c.ngram_size,
                bits_per_channel: bits,
                stored_bytes,
            },
            row_words,
            bias,
            hash: NgramHash {
                eos: c.eos_token_id,
                heads_per_ngram: c.heads_per_ngram,
                multipliers: read(&multipliers, c.ngram_size)?,
                heads: spans,
            },
            parts,
        })
    }

    pub fn indices(&self, history: &[u32], count: usize) -> Result<Vec<u64>> {
        self.hash.rows(history, count)
    }

    pub fn append_indices(&self, history: &[u32], count: usize, out: &mut Vec<u64>) -> Result<()> {
        self.hash.append_rows(history, count, out)
    }

    /// Fetch only requested rows. Consecutive rows share a positional read,
    /// and repeated rows occupy one staging slot.
    pub fn fetch(&self, indices: &[u64]) -> Result<PackedRows> {
        let minimum = if self.layout.bits_per_channel == 16 {
            BF16_PLE_PARALLEL_RUNS
        } else {
            PACKED_PLE_PARALLEL_RUNS
        };
        self.fetch_with(indices, minimum, crate::engram_io::readers)
    }

    fn fetch_with<'a>(
        &self,
        indices: &[u64],
        minimum_runs: usize,
        readers: impl FnOnce() -> Option<&'a ThreadPool>,
    ) -> Result<PackedRows> {
        ensure!(
            indices.iter().all(|&i| i < self.layout.rows) && indices.len() <= u32::MAX as usize,
            "packed Flash Next row outside the table"
        );
        let mut indexed = indices
            .iter()
            .copied()
            .enumerate()
            .map(|(i, row)| (row, i))
            .collect::<Vec<_>>();
        indexed.sort_unstable();
        let mut unique = Vec::new();
        let mut inverse = vec![0; indices.len()];
        for (row, index) in indexed {
            if unique.last() != Some(&row) {
                unique.push(row);
            }
            inverse[index] = (unique.len() - 1) as u32;
        }
        let mut words = vec![
            0u16;
            unique
                .len()
                .checked_mul(self.row_words)
                .context("packed Flash Next read overflow")?
        ];
        if unique.len() >= minimum_runs
            && unique
                .windows(2)
                .filter(|w| w[1] > w[0] + 1)
                .take(minimum_runs - 1)
                .count()
                == minimum_runs - 1
            && let Some(pool) = readers()
        {
            let grain = unique.len().div_ceil(pool.current_num_threads() * 2);
            let mut remaining = unique.as_slice();
            let mut output = words.as_mut_slice();
            let mut jobs = Vec::new();
            while !remaining.is_empty() {
                let mut end = remaining.len().min(grain);
                // Keep adjacent rows in one read even across a worker boundary.
                while end < remaining.len() && remaining[end] == remaining[end - 1] + 1 {
                    end += 1;
                }
                let (rows, rest) = remaining.split_at(end);
                let (dst, next) = output.split_at_mut(end * self.row_words);
                jobs.push((rows, dst));
                remaining = rest;
                output = next;
            }
            pool.install(|| {
                jobs.into_par_iter()
                    .try_for_each(|(rows, dst)| self.read_runs(rows, dst))
            })?;
        } else {
            self.read_runs(&unique, &mut words)?;
        }
        for word in &mut words {
            *word = u16::from_le(*word);
        }
        Ok(PackedRows { words, inverse })
    }

    fn read_runs(&self, rows: &[u64], mut output: &mut [u16]) -> Result<()> {
        let mut rows = rows;
        while let Some(&first) = rows.first() {
            let at = self.parts.partition_point(|p| p.end <= first);
            let part = &self.parts[at];
            let start = at.checked_sub(1).map_or(0, |i| self.parts[i].end);
            let (here, later) = rows.split_at(rows.partition_point(|&r| r < part.end));
            for run in here.chunk_by(|a, b| *a + 1 == *b) {
                let (dst, tail) = output.split_at_mut(run.len() * self.row_words);
                part.file.read_exact_at(
                    dst.as_mut_bytes(),
                    part.offset + (run[0] - start) * self.row_words as u64 * 2,
                )?;
                output = tail;
            }
            rows = later;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ampweave::PAGE, scheduler::MAX_PAGED_KV_TOKENS};
    use serde_json::{Value, json};
    use std::{cell::Cell, collections::BTreeMap, fs, io::Write};

    #[test]
    fn live_kv_accounts_for_seed_overlap_draft_and_recurrent_only_page_tables() {
        let index = IndexLayout {
            hidden: 2048,
            heads: 8,
            width: 128,
            group: 4,
            blocks: 64,
            rotary: 64,
            theta: 10000.,
            eps: 1e-6,
        };
        let page = (544 + 64) * PAGE as u64;
        let seed = page + 8 * (3 + 2) * 128 * 2;
        let fit = |room, visits| index.live_kv_tokens(room, visits, 544, 8, 2, 8192);
        assert_eq!(fit(seed - 1, 1), 0);
        assert_eq!(fit(seed + 6 * page, 1), 7 * PAGE);
        assert_eq!(fit(seed + 6 * page, 2), 4 * PAGE);
        assert_eq!(fit(32 * 32 - 1, 0), 31 * PAGE);
        assert_eq!(fit(32 * 32, 0), MAX_PAGED_KV_TOKENS);
        let tables = 8192 * 8 * 4;
        let room = (8192 - 1) * page + tables;
        let long = |room| index.live_kv_tokens(room, 1, 544, 8, 2, 8192 * PAGE);
        assert_eq!(long(room), 8192 * PAGE);
        assert_eq!(long(room - 1), 8191 * PAGE);
    }

    #[test]
    fn parallel_ple_reads_keep_file_order_and_inverse_indices() -> Result<()> {
        let mut file = tempfile::tempfile()?;
        file.write_all(&[19; 5])?;
        let rows = 12_288;
        let payload = (0..rows)
            .flat_map(|row| {
                [row as u16, !row as u16, (row / 13) as u16]
                    .into_iter()
                    .flat_map(u16::to_le_bytes)
            })
            .collect::<Vec<_>>();
        file.write_all(&payload)?;
        let table = NgramTable {
            layout: NgramLayout {
                layer: 1,
                rows,
                channels_per_head: 16,
                heads: 4,
                ngram_size: 3,
                bits_per_channel: 2,
                stored_bytes: payload.len() as u64,
            },
            bias: vec![],
            parts: vec![RowPart {
                end: rows,
                file,
                offset: 5,
            }],
            row_words: 3,
            hash: NgramHash {
                eos: 0,
                heads_per_ngram: 0,
                multipliers: vec![],
                heads: vec![],
            },
        };
        let mut ids = (0..4096).map(|n| (n * 1597 % 4096) * 3).collect::<Vec<_>>();
        ids.extend(6000..6150);
        ids.extend([rows - 1, 0, 6001, rows - 1]);
        let serial = table.fetch_with(&ids, PACKED_PLE_PARALLEL_RUNS, || None)?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
        let parallel = Cell::new(false);
        let merged = table.fetch_with(&ids, PACKED_PLE_PARALLEL_RUNS, || {
            parallel.set(true);
            Some(&pool)
        })?;
        assert!(parallel.get());
        assert_eq!(merged.words, serial.words);
        assert_eq!(merged.inverse, serial.inverse);
        assert!(table.fetch(&[rows]).is_err());
        Ok(())
    }

    #[test]
    fn native_ple_reads_consecutive_rows_across_linked_parts() -> Result<()> {
        let source = tempfile::tempdir()?;
        let view = tempfile::tempdir()?;
        let root = "model.language_model.layers.1.ple.ple_embedding";
        let shard = |file: &str, entries: Vec<(String, &str, Vec<usize>, Vec<u8>)>| -> Result<_> {
            let mut header = BTreeMap::new();
            let mut data = Vec::new();
            for (name, dtype, shape, values) in entries {
                let begin = data.len();
                data.extend(values);
                header.insert(
                    name,
                    json!({"dtype":dtype,"shape":shape,"data_offsets":[begin,data.len()]}),
                );
            }
            let header_bytes = serde_json::to_vec(&header)?;
            let mut bytes = (header_bytes.len() as u64).to_le_bytes().to_vec();
            bytes.extend(header_bytes);
            bytes.extend(data);
            fs::write(source.path().join(file), bytes)?;
            std::os::unix::fs::symlink(source.path().join(file), view.path().join(file))?;
            Ok(header
                .into_keys()
                .map(|name| (name, file.to_owned()))
                .collect::<Vec<_>>())
        };
        let mut index = BTreeMap::new();
        for part in 0..2u16 {
            let name = format!("{root}.ngram_embedding.shard_{part}.weight");
            let words = (part * 32..(part + 1) * 32)
                .flat_map(u16::to_le_bytes)
                .collect();
            index.extend(shard(
                &format!("rows-{part}.safetensors"),
                vec![(name, "BF16", vec![2, 16], words)],
            )?);
        }
        let ints = |name, values: &[i64]| {
            (
                format!("{root}.{name}"),
                "I64",
                vec![values.len()],
                values.iter().copied().flat_map(i64::to_le_bytes).collect(),
            )
        };
        index.extend(shard(
            "hash.safetensors",
            vec![
                ints("ngram_heads_offsets", &[0, 2]),
                ints("ngram_heads_vocab_sizes", &[2, 2]),
                ints("layer_multipliers", &[1, 3]),
            ],
        )?);
        fs::write(
            view.path().join("model.safetensors.index.json"),
            serde_json::to_vec(&json!({"weight_map":index}))?,
        )?;
        fs::write(
            view.path().join("config.json"),
            serde_json::to_vec(&json!({
                "model_type":"qwen4_moe", "text_config": {
                    "ple_layer_ids":[2],"num_hidden_layers":3,"ple_embed_dim":32,
                    "heads_per_ngram":2,"ngram_size":2,"eos_token_id":2,"split_ngram_parts":2
                }
            }))?,
        )?;

        assert!(WeightArchive::open(view.path()).is_err());
        let table = NgramTable::open(view.path())?;
        assert_eq!(table.layout.stored_bytes, 128);
        assert_eq!(table.indices(&[3, 2, 1], 3)?, [1, 3, 1, 3, 1, 3]);
        let rows = table.fetch(&[2, 1, 3, 2])?;
        assert_eq!(rows.words, (16..64).collect::<Vec<u16>>());
        assert_eq!(rows.inverse, [1, 0, 2, 1]);

        let count = BF16_PLE_PARALLEL_RUNS / table.layout.heads;
        let history: Vec<_> = (0..=count).map(|i| (i % 3 + 3) as u32).collect();
        let expected = table.fetch(&table.indices(&history, count)?)?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let mut reader = PleReadAhead::new(table);
        reader.prepare_prefill(Some((&history, count)));
        let queued = reader.next.take().context("missing lookahead input")?;
        reader.queue(queued, &pool);
        assert!(reader.take_prefill(&[1], &history[1..]).is_none());
        assert!(reader.take_prefill(&history[..1], &history[2..]).is_none());
        let reused = reader
            .take_prefill(&history[..1], &history[1..])
            .context("missing lookahead rows")?;
        assert_eq!(reused.words, expected.words);
        assert_eq!(reused.inverse, expected.inverse);

        let (tx, result) = mpsc::sync_channel(1);
        reader.pending = Some(PendingRows {
            window: PrefillWindow {
                history: history.as_slice().into(),
                preceding: 1,
            },
            result,
        });
        reader.prepare_prefill(Some((&history[1..], count)));
        reader.start_prepared();
        assert_eq!(reader.pending.as_ref().unwrap().window.preceding, 1);
        tx.send(Err(anyhow::anyhow!("synthetic read failure")))?;
        assert!(reader.take_prefill(&history[..1], &history[1..]).is_none());
        assert!(reader.pending.is_none());
        Ok(())
    }

    #[test]
    fn hashes_across_eos_and_reads_packed_rows_in_file_order() -> Result<()> {
        let fixture = tempfile::tempdir()?;
        fs::write(
            fixture.path().join("config.json"),
            serde_json::to_vec(&json!({
                "model_type": "qwen4_exp", "text_config": {
                    "ple_layer_ids": [2], "num_hidden_layers": 3, "ple_embed_dim": 64,
                    "heads_per_ngram": 2, "ngram_size": 3, "eos_token_id": 2
                }
            }))?,
        )?;
        let mut header = BTreeMap::<String, Value>::new();
        let mut payload = Vec::new();
        let root = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
        let mut add = |name: &str, dtype: &str, shape: &[usize], bytes: Vec<u8>| {
            let start = payload.len();
            payload.extend(bytes);
            header.insert(
                format!("{root}.{name}"),
                json!({"dtype": dtype, "shape": shape, "data_offsets": [start, payload.len()]}),
            );
        };
        let ints = |values: &[i64]| values.iter().flat_map(|&v| v.to_le_bytes()).collect();
        add("head_offsets", "I64", &[4], ints(&[0, 8, 16, 24]));
        add("head_vocab_sizes", "I64", &[4], ints(&[7, 5, 7, 8]));
        add(
            "layer_multipliers",
            "I64",
            &[3],
            ints(&[i64::MAX - 1, -19, 17741]),
        );
        add("head_bias", "F16", &[4, 16], vec![0; 128]);
        add(
            "trellis",
            "I16",
            &[32, 7],
            (0..224u16).flat_map(u16::to_le_bytes).collect(),
        );
        let header = serde_json::to_vec(&header)?;
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        file.extend(payload);
        fs::write(fixture.path().join("ngram_embedding.safetensors"), file)?;

        let table = NgramTable::open(fixture.path())?;
        assert_eq!(table.layout.bits_per_channel, 6);
        let history = [51, 127, 2, 97, 201, 2, 123];
        let expected = [
            0, 9, 22, 26, 1, 11, 17, 31, 0, 8, 19, 24, 3, 8, 21, 30, 4, 9, 16, 25, 2, 10, 22, 28,
            4, 8, 18, 26,
        ];
        assert_eq!(table.indices(&history, history.len())?, expected);
        assert_eq!(table.indices(&history, 3)?, expected[16..]);
        assert!(table.indices(&history, history.len() + 1).is_err());
        let packed = table.fetch(&[30, 0, 3, 0, 31, 30])?;
        assert_eq!(packed.inverse, [2, 0, 1, 0, 3, 2]);
        assert_eq!(
            packed.words,
            (0..7).chain(21..28).chain(210..224).collect::<Vec<_>>()
        );
        assert!(table.fetch(&[32]).is_err());
        Ok(())
    }
}
