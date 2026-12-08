use super::{Gpu, LayerExperts, Tensor, Vocabulary, Weights, loader::Stager};
use crate::native::{Const, Ptr, gguf::PackedLinear, status};
use ampweave_core::{
    ampweave::{Experts, TextConfig},
    gguf::{Archive, InklingExpertBank, WeightType},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::{collections::BTreeMap, io::Read, rc::Rc};

unsafe extern "C" {
    fn ampweave_gguf_expert_workspace(rows: i32, e: i32, h: i32, i: i32, top: i32) -> usize;
    fn ampweave_gguf_experts(
        stream: Ptr,
        gate: Const,
        gate_type: i32,
        down: Const,
        down_type: i32,
        input: Const,
        ids: Const,
        route: Const,
        output: Ptr,
        workspace: Ptr,
        bytes: usize,
        rows: i32,
        e: i32,
        h: i32,
        i: i32,
        top: i32,
        gc: f32,
        uc: f32,
        int8_decode: i32,
    ) -> i32;
}

pub(super) struct Layer {
    cfg: Experts,
    gate: CudaSlice<u8>,
    gate_type: i32,
    down: CudaSlice<u8>,
    down_type: i32,
    int8_decode: bool,
}

impl Layer {
    pub(super) fn workspace_bytes(rows: usize, e: Experts) -> Result<usize> {
        let bytes = unsafe {
            ampweave_gguf_expert_workspace(
                rows.try_into()?,
                e.count.try_into()?,
                e.hidden.try_into()?,
                e.intermediate.try_into()?,
                e.top_k.try_into()?,
            )
        };
        ensure!(bytes != 0, "unsupported GGUF expert batch");
        Ok(bytes)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward(
        &self,
        gpu: &Gpu,
        input: &CudaSlice<u16>,
        ids: &CudaSlice<i32>,
        route: &CudaSlice<f32>,
        output: &mut CudaSlice<u16>,
        workspace: &mut CudaSlice<u8>,
        rows: usize,
        gc: f32,
        uc: f32,
    ) -> Result<()> {
        let e = self.cfg;
        let bytes = workspace.len();
        ensure!(
            rows <= input.len().min(output.len()) / e.hidden
                && rows <= ids.len().min(route.len()) / e.top_k
                && Self::workspace_bytes(rows, e)? <= bytes,
            "invalid GGUF expert buffers"
        );
        status(
            unsafe {
                ampweave_gguf_experts(
                    gpu.raw(),
                    gpu.read(&self.gate),
                    self.gate_type,
                    gpu.read(&self.down),
                    self.down_type,
                    gpu.read(input),
                    gpu.read(ids),
                    gpu.read(route),
                    gpu.write(output),
                    gpu.write(workspace),
                    bytes,
                    rows.try_into()?,
                    e.count.try_into()?,
                    e.hidden.try_into()?,
                    e.intermediate.try_into()?,
                    e.top_k.try_into()?,
                    gc,
                    uc,
                    self.int8_decode as i32,
                )
            },
            "GGUF routed experts",
        )
    }
}

#[derive(Clone, Copy)]
enum Arrangement {
    Direct,
    Relative,
    Dynamic,
    LoopQueries,
}

struct Link {
    from: String,
    to: String,
    shape: Vec<usize>,
    ty: WeightType,
    bytes: usize,
    arrange: Arrangement,
}

pub(super) struct Layout {
    links: Vec<Link>,
    vocabulary: [Link; 2],
    experts: Vec<[InklingExpertBank; 2]>,
    pub resident_bytes: u64,
    pub upload_workspace: u64,
}

impl Layout {
    pub(super) fn read(a: &Archive, t: &TextConfig) -> Result<Self> {
        let h = t.hidden_size;
        let mut bytes = 0u64;
        let mut upload_workspace = 0u64;
        let mut link = |from: String, to: String, shape: &[usize], packed: bool, arrange| {
            let meta = a
                .tensors()
                .get(&from)
                .with_context(|| format!("missing GGUF tensor {from}"))?;
            ensure!(
                meta.dimensions
                    .iter()
                    .copied()
                    .eq(shape.iter().map(|&n| n as u64))
                    || (shape.len() == 1 && meta.dimensions == [shape[0] as u64, 1]),
                "incorrect GGUF tensor shape: {from}"
            );
            let original = meta.bytes;
            let device = if packed {
                ensure!(
                    meta.ty.projection_type().is_some(),
                    "unsupported GGUF vocabulary type"
                );
                original
            } else if meta.ty == WeightType::F32 {
                original
            } else {
                ensure!(
                    shape.len() == 2
                        && meta.ty.projection_type().is_some()
                        && matches!(arrange, Arrangement::Direct),
                    "unsupported GGUF support format: {from}"
                );
                upload_workspace = upload_workspace.max(original);
                shape.iter().product::<usize>() as u64 * 2
            };
            bytes += device;
            Ok(Link {
                from,
                to,
                shape: shape.to_vec(),
                ty: meta.ty,
                bytes: original.try_into()?,
                arrange,
            })
        };
        let vocabulary = [
            link(
                "token_embd.weight".into(),
                String::new(),
                &[h, t.vocab_size],
                true,
                Arrangement::Direct,
            )?,
            link(
                "output.weight".into(),
                String::new(),
                &[h, t.vocab_size],
                true,
                Arrangement::Direct,
            )?,
        ];
        let mut links = Vec::new();
        for (from, to) in [
            ("token_embd_norm", "embed_norm.weight"),
            ("output_norm", "norm.weight"),
            ("output_res_query", "attn_res.output_query"),
        ] {
            links.push(link(
                format!("{from}.weight"),
                format!("model.llm.{to}"),
                &[h],
                false,
                Arrangement::Direct,
            )?);
        }
        for layer in 0..t.num_hidden_layers {
            let (q, k, d) = t.heads(layer);
            let (q_width, k_width) = (q * d, k * d);
            let (kernel, rank, local) = (
                t.sconv_kernel_size,
                t.loop_config.gate_rank,
                t.is_local(layer),
            );
            let extent = if local {
                t.sliding_window_size
            } else {
                t.rel_extent
            };
            ensure!(
                extent == t.rel_extent,
                "GGUF local and global relative extents must match"
            );
            let p = format!("model.llm.layers.{layer}");
            let mut add = |from: &str, to: String, shape: &[usize], arrange| -> Result<()> {
                links.push(link(
                    format!("blk.{layer}.{from}"),
                    to,
                    shape,
                    false,
                    arrange,
                )?);
                Ok(())
            };
            for (from, to, input, output) in [
                ("attn_q.weight", "wq_du.weight", h, q_width),
                ("attn_k.weight", "wk_dv.weight", h, k_width),
                ("attn_v.weight", "wv_dv.weight", h, k_width),
                ("attn_gate.weight", "gate_attn.weight", h, q_width),
                ("attn_sink_proj.weight", "attn_sink_proj.weight", h, q),
                ("attn_output.weight", "wo_ud.weight", q_width, h),
                ("attn_rel.weight", "wr_du.weight", h, q * t.d_rel),
            ] {
                add(
                    from,
                    format!("{p}.attn.{to}"),
                    &[input, output],
                    Arrangement::Direct,
                )?;
            }
            add(
                "attn_rel_bias.weight",
                format!("{p}.attn.rel_logits_proj.proj"),
                &[t.d_rel, extent],
                Arrangement::Relative,
            )?;
            for (from, to, width) in [
                ("attn_q_clip.weight", "q_l2_clip.scale", d),
                ("attn_rel_clip.weight", "rel_l2_clip.scale", t.d_rel),
            ] {
                add(
                    from,
                    format!("{p}.attn.{to}"),
                    &[width, q],
                    Arrangement::Direct,
                )?;
            }
            for (from, to) in [
                ("attn_post_conv", "attn_sconv"),
                ("ffn_post_conv", "mlp_sconv"),
            ] {
                add(
                    &format!("{from}.weight"),
                    format!("{p}.{to}.weight"),
                    &[kernel, h],
                    Arrangement::Direct,
                )?;
            }
            for part in ["k", "v"] {
                let (suffix, arrange) = if local {
                    ("weight", Arrangement::Direct)
                } else {
                    ("static_w", Arrangement::Dynamic)
                };
                add(
                    &format!("attn_{part}_conv.weight"),
                    format!("{p}.attn.{part}_sconv.{suffix}"),
                    &[kernel, k_width],
                    arrange,
                )?;
                if !local {
                    add(
                        &format!("attn_{part}_conv_proj.weight"),
                        format!("{p}.attn.{part}_sconv.weight_proj"),
                        &[h, k * kernel],
                        Arrangement::Direct,
                    )?;
                }
            }
            if local {
                add(
                    "attn_norm.weight",
                    format!("{p}.attn_norm.weight"),
                    &[h],
                    Arrangement::Direct,
                )?;
            } else {
                for part in ["q", "k", "v"] {
                    add(
                        &format!("attn_{part}_inp_norm.weight"),
                        format!("{p}.{part}_input_norm.weight"),
                        &[h],
                        Arrangement::Direct,
                    )?;
                }
            }
            if layer != 0 {
                let shape: &[usize] = if local { &[h] } else { &[h, 3] };
                add(
                    "attn_res_query.weight",
                    format!("model.llm.attn_res.attn_queries.{}", layer - 1),
                    shape,
                    Arrangement::Direct,
                )?;
            }
            add(
                "ffn_res_query.weight",
                format!("model.llm.attn_res.mlp_queries.{layer}"),
                &[h],
                Arrangement::Direct,
            )?;
            add(
                "ffn_norm.weight",
                format!("{p}.mlp_norm.weight"),
                &[h],
                Arrangement::Direct,
            )?;
            add(
                "ffn_gate_inp.weight",
                format!("{p}.mlp.gate.weight"),
                &[h, t.n_routed_experts],
                Arrangement::Direct,
            )?;
            add(
                "exp_probs_b.bias",
                format!("{p}.mlp.gate.bias"),
                &[t.n_routed_experts],
                Arrangement::Direct,
            )?;
            if (t.loop_config.core_start..t.loop_config.core_end).contains(&layer) {
                add(
                    "loop_msg_query.weight",
                    String::new(),
                    &[h, 4],
                    Arrangement::LoopQueries,
                )?;
                for (from, to) in [("q", "attn"), ("k", "k"), ("v", "v"), ("ffn", "mlp")] {
                    for (part, width, height) in [
                        ("down", 2 * h, rank),
                        ("forget", rank, h),
                        ("gain", rank, h),
                    ] {
                        add(
                            &format!("loop_{from}_ctrl_{part}.weight"),
                            format!("{p}.controllers.{to}.{part}_weight"),
                            &[width, height],
                            Arrangement::Direct,
                        )?;
                    }
                }
            }
        }
        let experts = a.inkling_expert_banks(t)?;
        ensure!(
            links.len() + vocabulary.len() + experts.len() * 2 == a.tensors().len(),
            "Inkling GGUF has unrecognized tensors"
        );
        bytes += experts
            .iter()
            .flatten()
            .map(|x| x.expert_bytes * t.n_routed_experts as u64)
            .sum::<u64>();
        Ok(Self {
            links,
            vocabulary,
            experts,
            resident_bytes: bytes,
            upload_workspace,
        })
    }

    pub(super) fn upload(
        self,
        a: &Archive,
        gpu: &Gpu,
        cfg: &TextConfig,
        int8_decode: bool,
    ) -> Result<(Vec<LayerExperts>, Weights)> {
        ensure!(
            cfg!(target_endian = "little"),
            "GGUF loading requires little endian"
        );
        let mut stager = Stager::new(gpu)?;
        let mut load =
            |name: &str, bytes| stager.upload::<u8>(&mut a.tensor_reader(name)?, bytes, |_| Ok(()));
        let [embed, head] = self.vocabulary;
        let mut linear = |l: &Link| {
            PackedLinear::from_blocks(l.ty, l.shape[0], l.shape[1], load(&l.from, l.bytes)?)
        };
        let vocabulary = Vocabulary {
            embed: linear(&embed)?,
            head: linear(&head)?,
            int8_decode,
        };
        let mut experts = Vec::with_capacity(self.experts.len());
        for [gate, down] in self.experts {
            let n = cfg.n_routed_experts as u64;
            experts.push(LayerExperts::Gguf(Layer {
                cfg: cfg.experts(),
                int8_decode,
                gate: load(&gate.tensor, (gate.expert_bytes * n).try_into()?)?,
                gate_type: gate
                    .weight_type
                    .projection_type()
                    .context("GGUF gate type")?,
                down: load(&down.tensor, (down.expert_bytes * n).try_into()?)?,
                down_type: down
                    .weight_type
                    .projection_type()
                    .context("GGUF down type")?,
            }));
        }
        let mut q_ffn = Vec::new();
        let mut k_v = Vec::new();
        let mut weights = BTreeMap::new();
        for l in self.links {
            let tensor = if l.ty == WeightType::F32 {
                let mut source = a.tensor_reader(&l.from)?;
                if matches!(l.arrange, Arrangement::Direct) {
                    Tensor::from(stager.upload::<f32>(&mut source, l.bytes, |_| Ok(()))?)
                } else {
                    let mut raw = vec![0u8; l.bytes];
                    source.read_exact(&mut raw)?;
                    let values = raw
                        .chunks_exact(4)
                        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                        .collect::<Vec<_>>();
                    if matches!(l.arrange, Arrangement::LoopQueries) {
                        let h = cfg.hidden_size;
                        q_ffn.extend_from_slice(&values[..h]);
                        q_ffn.extend_from_slice(&values[3 * h..4 * h]);
                        k_v.extend_from_slice(&values[h..3 * h]);
                        continue;
                    }
                    let (n, m) = (l.shape[0], l.shape[1]);
                    let mut transposed = vec![0f32; values.len()];
                    for row in 0..m {
                        for col in 0..n {
                            let dest = if matches!(l.arrange, Arrangement::Dynamic) {
                                n - 1 - col
                            } else {
                                col
                            };
                            transposed[dest * m + row] = values[row * n + col];
                        }
                    }
                    Tensor::from(gpu.upload(&transposed)?)
                }
            } else {
                let packed = PackedLinear::from_blocks(
                    l.ty,
                    l.shape[0],
                    l.shape[1],
                    stager.upload::<u8>(&mut a.tensor_reader(&l.from)?, l.bytes, |_| Ok(()))?,
                )?;
                let mut half = gpu.zeros(l.shape.iter().product())?;
                packed.dequant(gpu, &mut half)?;
                Tensor::Half(Rc::new(half))
            };
            weights.insert(l.to, tensor);
        }
        weights.insert(
            "model.llm.middle_cycle_cross_pass_queries".into(),
            gpu.upload(&q_ffn)?.into(),
        );
        weights.insert(
            "model.llm.middle_cycle_cross_pass_kv_queries".into(),
            gpu.upload(&k_v)?.into(),
        );
        gpu.synchronize()?;
        Ok((
            experts,
            Weights {
                dense: weights,
                vocabulary: Some(vocabulary),
            },
        ))
    }
}
