use crate::model::{Dtype, SnapshotSeal, Tensor, WeightArchive};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs::{File, OpenOptions},
    io::{BufWriter, Read, Write},
    path::Path,
};

pub mod stock;
pub mod vision;

pub const FORMAT: &str = "ampweave-v1";
pub const TILE: usize = 32;
pub const MAX_WEIGHT_BYTES: u64 = 28_650_000_000;
pub const PAGE: usize = 256;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct Experts {
    pub count: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub top_k: usize,
}

impl Experts {
    pub fn validate(self) -> Result<Self> {
        ensure!(
            (1..=512).contains(&self.count)
                && (64..=16384).contains(&self.hidden)
                && (32..=16384).contains(&self.intermediate)
                && self.hidden.is_multiple_of(TILE)
                && self.intermediate.is_multiple_of(TILE)
                && (1..=self.count.min(16)).contains(&self.top_k),
            "unsupported AmpWeave expert geometry"
        );
        Ok(self)
    }

    pub fn packed_bytes(self) -> u64 {
        let n = self.count as u64;
        let h = self.hidden as u64;
        let i = self.intermediate as u64;
        n * (3 * i * h + 2 * i * TILE as u64 + 4 * (2 * i + h)) + 4 * h
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct Inkling {
    pub model_type: String,
    pub text_config: TextConfig,
    pub eos_token_id: u32,
    pub vision_config: Option<vision::Vision>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct LoopConfig {
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct TextConfig {
    pub model_max_length: usize,
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub num_key_value_heads: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub swa_num_key_value_heads: usize,
    pub swa_num_attention_heads: usize,
    pub swa_head_dim: usize,
    pub sliding_window_size: usize,
    pub sconv_kernel_size: usize,
    pub local_layer_ids: Vec<usize>,
    pub loop_config: LoopConfig,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub route_scale: f32,
    pub rms_norm_eps: f32,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub qk_l2_clip_threshold: f32,
    pub rel_l2_clip_threshold: f32,
    pub log_scaling_alpha: f32,
    pub log_scaling_n_floor: f32,
    pub n_layers_per_attn_res_block: usize,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub final_logit_softcapping: f32,
}

impl Inkling {
    pub fn read(dir: &Path) -> Result<Self> {
        let inkling: Self = serde_json::from_reader(File::open(dir.join("config.json"))?)?;
        ensure!(
            inkling.model_type == "inkling2_loop",
            "expected Inkling 2 Loop"
        );
        inkling.text_config.validate()?;
        Ok(inkling)
    }
}

impl TextConfig {
    pub fn experts(&self) -> Experts {
        Experts {
            count: self.n_routed_experts,
            hidden: self.hidden_size,
            intermediate: self.intermediate_size,
            top_k: self.num_experts_per_tok,
        }
    }

    pub fn visits(&self) -> impl Iterator<Item = usize> {
        let LoopConfig {
            core_start,
            core_end,
            num_passes,
            ..
        } = self.loop_config;
        (0..core_start)
            .chain((0..num_passes).flat_map(move |_| core_start..core_end))
            .chain(core_end..self.num_hidden_layers)
    }

    pub fn validate(&self) -> Result<()> {
        self.experts().validate()?;
        let l = &self.loop_config;
        ensure!(
            (1..=2_097_152).contains(&self.model_max_length)
                && (1..=256).contains(&self.num_hidden_layers)
                && l.core_start < l.core_end
                && l.core_end <= self.num_hidden_layers
                && (1..=16).contains(&l.num_passes)
                && self.local_layer_ids.windows(2).all(|p| p[0] < p[1])
                && self
                    .local_layer_ids
                    .iter()
                    .all(|&p| p < self.num_hidden_layers)
                && (1..=64).contains(&self.num_key_value_heads)
                && (1..=64).contains(&self.swa_num_key_value_heads)
                && (32..=256).contains(&self.head_dim)
                && (32..=256).contains(&self.swa_head_dim)
                && self.head_dim.is_multiple_of(TILE)
                && self.swa_head_dim.is_multiple_of(TILE)
                && (1..=8192).contains(&self.sliding_window_size)
                && (1..=32).contains(&self.sconv_kernel_size)
                && self.mlp_gate_softcap.is_finite()
                && self.mlp_gate_softcap > 0.0
                && self.mlp_up_softcap.is_finite()
                && self.mlp_up_softcap > 0.0,
            "invalid Inkling geometry"
        );
        Ok(())
    }

    pub fn global_kv_bytes_per_token(&self) -> u64 {
        let visits = self
            .visits()
            .filter(|i| self.local_layer_ids.binary_search(i).is_err());
        visits.count() as u64
            * 2
            * self.num_key_value_heads as u64
            * (self.head_dim / TILE * (TILE + 2)) as u64
    }

    pub fn heads(&self, layer: usize) -> (usize, usize, usize) {
        if self.is_local(layer) {
            (
                self.swa_num_attention_heads,
                self.swa_num_key_value_heads,
                self.swa_head_dim,
            )
        } else {
            (
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
            )
        }
    }

    pub fn is_local(&self, layer: usize) -> bool {
        self.local_layer_ids.binary_search(&layer).is_ok()
    }

    pub fn validate_serving(&self) -> Result<()> {
        self.validate()?;
        let (g, l) = (self.num_key_value_heads, self.swa_num_key_value_heads);
        ensure!(
            self.head_dim == 128
                && self.swa_head_dim == 128
                && g == l
                && self.num_attention_heads == self.swa_num_attention_heads
                && self.num_attention_heads.is_multiple_of(g)
                && (1..=8).contains(&(self.num_attention_heads / g))
                && (1..=64).contains(&self.d_rel)
                && (1..=4096).contains(&self.rel_extent)
                && (2..=262144).contains(&self.vocab_size)
                && (2..=self.vocab_size).contains(&self.unpadded_vocab_size)
                && (1..=256).contains(&self.loop_config.gate_rank)
                && (1..=self.num_hidden_layers).contains(&self.n_layers_per_attn_res_block)
                && self
                    .num_hidden_layers
                    .is_multiple_of(self.n_layers_per_attn_res_block)
                && self.num_hidden_layers / self.n_layers_per_attn_res_block < 16
                && self
                    .loop_config
                    .core_start
                    .is_multiple_of(self.n_layers_per_attn_res_block)
                && self
                    .loop_config
                    .core_end
                    .is_multiple_of(self.n_layers_per_attn_res_block)
                && [
                    self.rms_norm_eps,
                    self.qk_l2_clip_threshold,
                    self.rel_l2_clip_threshold,
                    self.log_scaling_n_floor,
                    self.final_logit_softcapping,
                    self.route_scale
                ]
                .into_iter()
                .all(|x| x.is_finite() && x > 0.0)
                && self.log_scaling_alpha.is_finite()
                && self.log_scaling_alpha >= 0.0,
            "unsupported Inkling serving layout"
        );
        Ok(())
    }
}

#[derive(Debug, Deserialize, Serialize)]
pub struct Manifest {
    pub format: String,
    pub source_repo: String,
    pub source_revision: String,
    pub calibration_sha256: String,
    pub experts: Experts,
    pub layers: Vec<usize>,
    pub weight_bytes: u64,
}

pub struct Checkpoint {
    pub config: Inkling,
    pub manifest: Manifest,
    pub archive: WeightArchive,
    deferred: Option<StreamSeal>,
    host_visual_bytes: u64,
}

struct StreamSeal {
    target: BTreeMap<String, String>,
    draft: Option<(std::path::PathBuf, String)>,
}

impl Checkpoint {
    pub fn is_inkling_dir(dir: &Path) -> bool {
        dir.join("ampweave.json").is_file() || dir.join(stock::FILE).is_file()
    }

    pub fn is_stock_exl3(&self) -> bool {
        self.manifest.format == stock::FORMAT
    }

    pub fn open(dir: &Path, lock: &SnapshotSeal) -> Result<Self> {
        lock.verify(dir)?;
        Self::layout(dir, lock, false)
    }

    pub fn prepare_streaming(dir: &Path, lock: &SnapshotSeal) -> Result<Self> {
        lock.verify_metadata(dir)?;
        Self::layout(dir, lock, true)
    }

    fn layout(dir: &Path, lock: &SnapshotSeal, streaming: bool) -> Result<Self> {
        let config = Inkling::read(dir)?;
        config.text_config.validate_serving()?;
        let archive = WeightArchive::open(dir)?;
        let external = !dir.join("ampweave.json").is_file();
        let manifest: Manifest = if external {
            stock::inspect(dir, &config.text_config, &archive, lock)?
        } else {
            let manifest: Manifest =
                serde_json::from_reader(File::open(dir.join("ampweave.json"))?)?;
            ensure!(
                manifest.format == FORMAT
                    && manifest.source_repo == lock.repo
                    && manifest.source_revision == lock.revision,
                "AmpWeave seal identity mismatch"
            );
            manifest
        };
        let e = config.text_config.experts();
        ensure!(
            e == manifest.experts
                && manifest
                    .layers
                    .iter()
                    .copied()
                    .eq(0..config.text_config.num_hidden_layers),
            "incomplete AmpWeave checkpoint"
        );
        let format_files: &[&str] = if external {
            &[stock::FILE]
        } else {
            &["ampweave.json", "calibration.json"]
        };
        for name in archive
            .files
            .iter()
            .map(String::as_str)
            .chain([
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
                "processor_config.json",
            ])
            .chain(format_files.iter().copied())
        {
            ensure!(
                lock.sha256.contains_key(name),
                "unsealed AmpWeave file {name}"
            );
        }
        ensure!(
            manifest.weight_bytes <= MAX_WEIGHT_BYTES
                && (external
                    || manifest.weight_bytes
                        == archive.tensors.values().map(|t| t.byte_len()).sum::<u64>()),
            "AmpWeave payload size differs from its manifest"
        );
        let deferred = if streaming {
            let target = lock
                .sha256
                .iter()
                .filter(|(name, _)| {
                    name.ends_with(".safetensors") && !(external && *name == stock::DRAFT_SHARD)
                })
                .map(|(name, digest)| (name.clone(), digest.clone()))
                .collect::<BTreeMap<_, _>>();
            ensure!(
                archive
                    .files
                    .iter()
                    .filter(|name| name.ends_with(".safetensors"))
                    .eq(target.keys()),
                "sealed weight shards differ from the index"
            );
            let draft = external.then(|| {
                (
                    dir.join(stock::DRAFT_SHARD),
                    lock.sha256[stock::DRAFT_SHARD].clone(),
                )
            });
            Some(StreamSeal { target, draft })
        } else {
            None
        };
        Ok(Self {
            config,
            manifest,
            archive,
            deferred,
            host_visual_bytes: 0,
        })
    }

    pub fn is_streaming(&self) -> bool {
        self.deferred.is_some()
    }

    pub fn load_host_vision(&mut self, threads: usize) -> Result<crate::vision_cpu::Encoder> {
        let cfg = self
            .config
            .vision_config
            .as_ref()
            .context("missing Inkling visual config")?;
        let tower = crate::vision_cpu::Inkling::load(&self.archive, cfg)?;
        self.host_visual_bytes = self
            .archive
            .tensors
            .iter()
            .filter(|(key, _)| key.starts_with("model.visual."))
            .map(|(_, t)| t.byte_len())
            .sum();
        ensure!(
            self.host_visual_bytes > 0 && self.host_visual_bytes <= self.manifest.weight_bytes,
            "invalid Inkling vision weight count"
        );
        crate::vision_cpu::Encoder::new(tower, threads)
    }

    pub fn host_visual_bytes(&self) -> u64 {
        self.host_visual_bytes
    }

    pub fn host_tensor(&self, name: &str) -> bool {
        self.host_visual_bytes != 0 && name.starts_with("model.visual.")
    }

    pub fn stream_weights(
        &self,
        load: impl FnMut(&str, &Tensor, &mut dyn Read) -> Result<()>,
    ) -> Result<()> {
        let seal = self.deferred.as_ref().context("no deferred weight seal")?;
        if let Some((file, digest)) = &seal.draft {
            ensure!(
                crate::sha256_file(file)? == *digest,
                "Inkling EXL3 draft digest mismatch"
            );
        }
        self.archive.stream_verified(&seal.target, load)
    }
}

#[derive(Debug, Serialize)]
pub struct Budget {
    pub weights: u64,
    pub global_kv: u64,
    pub local_kv: u64,
    pub convolution: u64,
    pub workspace: u64,
}

impl Budget {
    pub fn new(
        t: &TextConfig,
        weights: u64,
        context: usize,
        pool: usize,
        slots: usize,
        extra_rings: usize,
        workspace: u64,
    ) -> Result<Self> {
        t.validate_serving()?;
        ensure!(
            (1..=8).contains(&slots)
                && (1..=t.model_max_length).contains(&context)
                && pool.is_multiple_of(PAGE)
                && pool >= context
                && pool <= slots * t.model_max_length
                && extra_rings <= 8
                && weights <= MAX_WEIGHT_BYTES,
            "invalid AmpWeave context, pool, or slot count"
        );
        let rings = (slots + extra_rings) as u64;
        let global_kv = pool as u64 * t.global_kv_bytes_per_token();
        let local_visits = t.visits().filter(|&layer| t.is_local(layer)).count() as u64;
        let local_row = 2 * t.swa_num_key_value_heads * (t.swa_head_dim / TILE) * (TILE + 2);
        let local_kv = rings * local_visits * t.sliding_window_size as u64 * local_row as u64;
        let convolution = rings
            * t.visits()
                .map(|layer| {
                    let (_, heads, width) = t.heads(layer);
                    let channels = 2 * t.hidden_size + 2 * heads * width;
                    2 * (t.sconv_kernel_size - 1) as u64 * channels as u64
                })
                .sum::<u64>();
        Ok(Self {
            weights,
            global_kv,
            local_kv,
            convolution,
            workspace,
        })
    }

    pub fn required(&self) -> u64 {
        self.weights + self.global_kv + self.local_kv + self.convolution + self.workspace
    }

    pub fn fit(&self, free: u64, limit: Option<u64>) -> Result<()> {
        let usable = free.min(limit.unwrap_or(free));
        ensure!(
            self.required() <= usable,
            "AmpWeave needs {} MiB (weights {}, global KV {}, local KV {}, convolution {}, workspace {}), \
             but only {} MiB is available within the device budget",
            self.required().div_ceil(1 << 20),
            self.weights.div_ceil(1 << 20),
            self.global_kv.div_ceil(1 << 20),
            self.local_kv.div_ceil(1 << 20),
            self.convolution.div_ceil(1 << 20),
            self.workspace.div_ceil(1 << 20),
            usable / (1 << 20)
        );
        Ok(())
    }
}

#[derive(Debug)]
pub struct PackedTensor {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

pub fn expert_prefix(layer: usize) -> String {
    format!("model.llm.layers.{layer}.mlp.experts")
}

/// The original columns in packed order: two sorted runs, with protected columns last.
pub fn check_permutation(order: &[u32], hidden: usize) -> Result<()> {
    ensure!(
        hidden >= TILE && order.len() == hidden,
        "invalid column permutation length"
    );
    let mut check = vec![false; hidden];
    for &column in order {
        let seen = check
            .get_mut(column as usize)
            .context("column outside the input")?;
        ensure!(!*seen, "duplicate column");
        *seen = true;
    }
    let (body, kept) = order.split_at(hidden - TILE);
    ensure!(
        body.windows(2).chain(kept.windows(2)).all(|p| p[0] < p[1]),
        "noncanonical column order"
    );
    Ok(())
}

pub(crate) fn e4m3(raw: u8) -> f32 {
    let value = raw & 0x7f;
    let exponent = i32::from(value >> 3);
    let mantissa = f32::from(value & 7);
    let magnitude = match exponent {
        0 => mantissa * (1.0 / 512.0),
        15 if value == 127 => f32::NAN,
        _ => (1.0 + mantissa / 8.0) * f32::from_bits(((exponent + 120) as u32) << 23),
    };
    if raw & 0x80 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

fn unpack_e2m1(n: u8) -> f32 {
    const CODE: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = CODE[(n & 7) as usize];
    if n & 8 != 0 { -v } else { v }
}

fn f32_words(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
}

struct SourceExperts<'a> {
    archive: &'a WeightArchive,
    name: String,
    rows: usize,
    cols: usize,
    outer_scales: Option<Vec<f32>>,
    interleave: bool,
}

impl<'a> SourceExperts<'a> {
    fn open(
        archive: &'a WeightArchive,
        name: String,
        experts: usize,
        rows: usize,
        cols: usize,
        interleave: bool,
    ) -> Result<Self> {
        let outer_scales = if archive.tensor(&name)?.dtype == Dtype::U8 {
            archive.require(&name, Dtype::U8, &[experts, rows, cols / 2])?;
            archive.require(
                &format!("{name}_scale"),
                Dtype::F8E4M3,
                &[experts, rows, cols / 16],
            )?;
            archive.require(&format!("{name}_amax"), Dtype::F32, &[experts])?;
            let denominator = format!("{name}_outer_scale_denominator");
            archive.require(&denominator, Dtype::F32, &[1])?;
            let denom = f32_words(&archive.read(&denominator)?).next().unwrap();
            ensure!(
                denom.is_finite() && denom > 0.0,
                "invalid NVFP4 scale denominator"
            );
            let values = f32_words(&archive.read(&format!("{name}_amax"))?)
                .map(|amax| amax / denom)
                .collect::<Vec<_>>();
            ensure!(
                values.iter().all(|x| x.is_finite() && *x >= 0.0),
                "invalid NVFP4 outer scale"
            );
            Some(values)
        } else {
            archive.require(&name, Dtype::F8E4M3, &[experts, rows, cols])?;
            archive.require(
                &format!("{name}_scale"),
                Dtype::U8,
                &[experts, rows, cols / 32],
            )?;
            None
        };
        Ok(Self {
            archive,
            name,
            rows,
            cols,
            outer_scales,
            interleave,
        })
    }

    fn expert(&self, index: usize) -> Result<Vec<f32>> {
        let plane = self.rows * self.cols;
        let divisor = if self.outer_scales.is_some() { 2 } else { 1 };
        let group_size = if self.outer_scales.is_some() { 16 } else { 32 };
        let raw = self.archive.read_slice(
            &self.name,
            (index * plane / divisor) as u64,
            plane / divisor,
        )?;
        let scales = self.archive.read_slice(
            &format!("{}_scale", self.name),
            (index * plane / group_size) as u64,
            plane / group_size,
        )?;
        let table: [f32; 256] = std::array::from_fn(|i| e4m3(i as u8));
        let outer = self.outer_scales.as_ref().map(|outer| outer[index]);
        // E8M0 stores the power-of-two exponent with bias 127.
        let powers: [f32; 256] = std::array::from_fn(|i| match i {
            0 => f32::from_bits(1 << 22),
            255 => f32::NAN,
            _ => f32::from_bits((i as u32) << 23),
        });
        let mut result = Vec::with_capacity(plane);
        for r in 0..self.rows {
            let src = if self.interleave {
                (r % (self.rows / 2)) * 2 + r / (self.rows / 2)
            } else {
                r
            };
            for group in 0..self.cols / group_size {
                let code = scales[src * (self.cols / group_size) + group] as usize;
                let length = group_size / divisor;
                let offset = src * self.cols / divisor + group * length;
                if let Some(outer) = outer {
                    let s = table[code];
                    ensure!(s.is_finite() && s >= 0.0, "invalid NVFP4 group scale");
                    for &q in &raw[offset..offset + length] {
                        result.push(bf16::from_f32((unpack_e2m1(q) * s) * outer).to_f32());
                        result.push(bf16::from_f32((unpack_e2m1(q >> 4) * s) * outer).to_f32());
                    }
                } else {
                    let scale = powers[code];
                    ensure!(scale.is_finite(), "invalid MXFP8 scale");
                    for &q in &raw[offset..offset + length] {
                        let value = table[q as usize] * scale;
                        ensure!(value.is_finite(), "invalid MXFP8 weight");
                        result.push(bf16::from_f32(value).to_f32());
                    }
                }
            }
        }
        Ok(result)
    }
}

fn quantize(value: f32, scale: f32) -> i8 {
    (value / scale).round_ties_even().clamp(-127.0, 127.0) as i8
}

fn row_scale(maximum: f32) -> f32 {
    if maximum == 0.0 {
        1.0
    } else {
        (maximum / 127.0).max(f32::MIN_POSITIVE)
    }
}

fn protected_order(w13: &SourceExperts<'_>, moments: &[f32], shape: Experts) -> Result<Vec<u32>> {
    let mut scores = vec![0.0_f64; shape.hidden];
    for (e, moment) in moments.chunks_exact(shape.hidden).enumerate() {
        if moment.iter().all(|&x| x == 0.0) {
            continue;
        }
        let weight = w13.expert(e)?;
        for row in weight.chunks_exact(shape.hidden) {
            let scale = row_scale(row.iter().fold(0.0_f32, |m, &x| m.max(x.abs())));
            for ((score, &value), &activation) in scores.iter_mut().zip(row).zip(moment) {
                let error = f64::from(value - f32::from(quantize(value, scale)) * scale);
                *score += f64::from(activation) * error * error;
            }
        }
    }
    let mut order = (0..shape.hidden as u32).collect::<Vec<_>>();
    order.sort_by(|&a, &b| {
        scores[a as usize]
            .total_cmp(&scores[b as usize])
            .then_with(|| b.cmp(&a))
    });
    let (quantized, kept) = order.split_at_mut(shape.hidden - TILE);
    quantized.sort_unstable();
    kept.sort_unstable();
    Ok(order)
}

#[derive(Default)]
struct Matrix {
    q: Vec<u8>,
    scales: Vec<u8>,
    kept: Vec<u8>,
}

impl Matrix {
    fn append(&mut self, decoded: &[f32], columns: usize, order: &[u32], keep: usize) {
        let quantized = columns - keep;
        let rows = decoded.len() / columns;
        let offset = self.q.len();
        self.q.resize(offset + rows * quantized, 0);
        for (r, row) in decoded.chunks_exact(columns).enumerate() {
            let scale = row_scale(
                order[..quantized]
                    .iter()
                    .fold(0.0_f32, |m, &c| m.max(row[c as usize].abs())),
            );
            self.scales.extend_from_slice(&scale.to_le_bytes());
            for (c, &original) in order[..quantized].iter().enumerate() {
                let index = ((r / TILE * (quantized / TILE) + c / TILE) * TILE + r % TILE) * TILE
                    + c % TILE;
                self.q[offset + index] = quantize(row[original as usize], scale) as u8;
            }
            for &original in &order[quantized..] {
                self.kept.extend_from_slice(
                    &bf16::from_f32(row[original as usize])
                        .to_bits()
                        .to_le_bytes(),
                );
            }
        }
    }
}

pub fn pack_layer(
    source: &WeightArchive,
    e: Experts,
    layer: usize,
    moments: &[f32],
) -> Result<BTreeMap<String, PackedTensor>> {
    e.validate()?;
    let Experts {
        count,
        hidden,
        intermediate,
        ..
    } = e;
    ensure!(
        moments.len() == count * hidden
            && moments.iter().all(|x| x.is_finite() && *x >= 0.0)
            && moments.iter().any(|x| *x > 0.0),
        "missing or invalid routed calibration moments"
    );
    let prefix = expert_prefix(layer);
    let w13 = SourceExperts::open(
        source,
        format!("{prefix}.w13_weight"),
        count,
        2 * intermediate,
        hidden,
        true,
    )?;
    let w2 = SourceExperts::open(
        source,
        format!("{prefix}.w2_weight"),
        count,
        hidden,
        intermediate,
        false,
    )?;
    let order = protected_order(&w13, moments, e)?;
    let identity = (0..intermediate as u32).collect::<Vec<_>>();
    let mut gate_up = Matrix::default();
    let mut down = Matrix::default();
    for expert in 0..count {
        gate_up.append(&w13.expert(expert)?, hidden, &order, TILE);
        down.append(&w2.expert(expert)?, intermediate, &identity, 0);
    }
    let mut result = BTreeMap::new();
    let mut add = |name, dtype, shape: Vec<usize>, bytes| {
        result.insert(
            format!("{prefix}.{name}"),
            PackedTensor {
                dtype,
                shape,
                bytes,
            },
        );
    };
    add(
        "gate_up.q",
        Dtype::I8,
        vec![count, 2, intermediate / TILE, hidden / TILE - 1, TILE, TILE],
        gate_up.q,
    );
    add(
        "gate_up.scale",
        Dtype::F32,
        vec![count, 2, intermediate],
        gate_up.scales,
    );
    add(
        "gate_up.kept",
        Dtype::Bf16,
        vec![count, 2, intermediate, TILE],
        gate_up.kept,
    );
    add(
        "gate_up.columns",
        Dtype::I32,
        vec![hidden],
        order.into_iter().flat_map(u32::to_le_bytes).collect(),
    );
    add(
        "down.q",
        Dtype::I8,
        vec![count, hidden / TILE, intermediate / TILE, TILE, TILE],
        down.q,
    );
    add("down.scale", Dtype::F32, vec![count, hidden], down.scales);
    Ok(result)
}

pub fn check_layer_layout(archive: &WeightArchive, layer: usize, e: Experts) -> Result<()> {
    e.validate()?;
    let Experts {
        count: n,
        hidden: h,
        intermediate: i,
        ..
    } = e;
    let p = expert_prefix(layer);
    for (name, dtype, shape) in [
        (
            "gate_up.q",
            Dtype::I8,
            vec![n, 2, i / TILE, h / TILE - 1, TILE, TILE],
        ),
        ("gate_up.scale", Dtype::F32, vec![n, 2, i]),
        ("gate_up.kept", Dtype::Bf16, vec![n, 2, i, TILE]),
        ("gate_up.columns", Dtype::I32, vec![h]),
        ("down.q", Dtype::I8, vec![n, h / TILE, i / TILE, TILE, TILE]),
        ("down.scale", Dtype::F32, vec![n, h]),
    ] {
        archive.require(&format!("{p}.{name}"), dtype, &shape)?;
    }
    Ok(())
}

pub fn check_expert_scales(bytes: &[u8]) -> Result<()> {
    ensure!(
        bytes.len().is_multiple_of(4) && f32_words(bytes).all(|x| x.is_finite() && x > 0.0),
        "invalid expert scale"
    );
    Ok(())
}

pub fn expert_columns(bytes: &[u8], hidden: usize) -> Result<Vec<u32>> {
    ensure!(bytes.len() == hidden * 4, "wrong expert column count");
    let order = bytes
        .chunks_exact(4)
        .map(|p| u32::from_le_bytes(p.try_into().unwrap()))
        .collect::<Vec<_>>();
    check_permutation(&order, hidden)?;
    Ok(order)
}

pub fn check_layer(archive: &WeightArchive, layer: usize, e: Experts) -> Result<Vec<u32>> {
    check_layer_layout(archive, layer, e)?;
    let p = expert_prefix(layer);
    for suffix in ["gate_up.scale", "down.scale"] {
        let name = format!("{p}.{suffix}");
        check_expert_scales(&archive.read(&name)?).with_context(|| name)?;
    }
    expert_columns(&archive.read(&format!("{p}.gate_up.columns"))?, e.hidden)
}

/// Write contiguous safetensors payloads in lexicographic tensor order.
pub fn write_shard(
    path: &Path,
    specs: &BTreeMap<String, (Dtype, Vec<usize>)>,
    mut write_data: impl FnMut(&str, &mut dyn Write) -> Result<u64>,
) -> Result<u64> {
    let mut offset = 0_u64;
    let mut lengths = Vec::with_capacity(specs.len());
    let mut headers = BTreeMap::new();
    for (name, (dtype, shape)) in specs {
        let bytes = shape
            .iter()
            .try_fold(dtype.bytes(), |v, &x| v.checked_mul(x as u64))
            .context("tensor size overflow")?;
        ensure!(bytes > 0, "empty tensor {name}");
        let end = offset.checked_add(bytes).context("shard offset overflow")?;
        headers.insert(
            name,
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}),
        );
        lengths.push(bytes);
        offset = end;
    }
    let mut header = serde_json::to_vec(&headers)?;
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut file = BufWriter::with_capacity(
        1 << 20,
        OpenOptions::new().write(true).create_new(true).open(path)?,
    );
    file.write_all(&(header.len() as u64).to_le_bytes())?;
    file.write_all(&header)?;
    for (name, expected) in specs.keys().zip(lengths) {
        ensure!(
            write_data(name, &mut file)? == expected,
            "short tensor write for {name}"
        );
    }
    file.flush()?;
    Ok(offset)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvfp4_and_fp8_known_values() {
        assert_eq!(unpack_e2m1(7), 6.0);
        assert_eq!(unpack_e2m1(11), -1.5);
        assert_eq!(e4m3(0x38), 1.0);
        assert_eq!(e4m3(0x7e), 448.0);
        assert_eq!(e4m3(1), 1.0 / 512.0);
        assert!(e4m3(0xff).is_nan());
    }

    #[test]
    fn protected_columns_replace_quantized_values() {
        let order = (32..64).chain(0..32).collect::<Vec<u32>>();
        check_permutation(&order, 64).unwrap();
        let mut w = vec![0.0; 32 * 64];
        w[0] = -4.0;
        w[32] = 1.0;
        w[63] = -0.5;
        let mut m = Matrix::default();
        m.append(&w, 64, &order, 32);
        assert_eq!(m.q.len(), 1024);
        assert_eq!(m.q[0] as i8, 127);
        assert_eq!(m.q[31] as i8, -64);
        assert_eq!(
            bf16::from_bits(u16::from_le_bytes(m.kept[..2].try_into().unwrap())).to_f32(),
            -4.0
        );
        assert!(check_permutation(&[0; 64], 64).is_err());
    }
}
