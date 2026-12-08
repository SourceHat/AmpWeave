use super::block::{CacheAction, PrefixKv};
use super::{DenoiserAttention, DenoiserBlock, project_rows};
use crate::native::{Const, Gpu, Ptr, inkling::loader::Stager, status};
use ampweave_core::{
    model::Dtype,
    qwen_image::{Checkpoint, FlowMatch, JointLayout, JointSource, timestep_embedding},
};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;
use half::bf16;
use std::{ops::Range, ptr};

type Words = CudaSlice<u16>;

unsafe extern "C" {
    fn ampweave_qwen_image_text_norm(
        stream: Ptr,
        x: Const,
        gamma: Const,
        out: Ptr,
        rows: i32,
        width: i32,
        eps: f32,
    ) -> i32;
    fn ampweave_qwen_image_activation(stream: Ptr, x: Ptr, count: i32, gelu: i32) -> i32;
    fn ampweave_qwen_image_joint(
        stream: Ptr,
        text: Const,
        images: Const,
        map: Const,
        out: Ptr,
        rows: i32,
        width: i32,
    ) -> i32;
    fn ampweave_qwen_image_layer_scale(
        stream: Ptr,
        x: Const,
        modulation: Const,
        out: Ptr,
        rows: i32,
        width: i32,
        prefix: i32,
        stage: i32,
        eps: f32,
    ) -> i32;
    fn ampweave_qwen_image_euler(
        stream: Ptr,
        sample: Ptr,
        velocity: Const,
        count: i32,
        dt: f32,
    ) -> i32;
}

pub struct DenoiserInput {
    plan: DenoiserAttention,
    rotary: CudaSlice<f32>,
    row_map: CudaSlice<i32>,
    text: Option<Words>,
    image_rows: usize,
}

pub struct DenoiserPrefix<'model, 'input> {
    engine: &'model Denoiser,
    input: &'input DenoiserInput,
    blocks: Vec<Option<PrefixKv>>,
}

pub struct Denoiser {
    width: usize,
    heads: usize,
    image_in: usize,
    image_out: usize,
    text_in: usize,
    rotary_axes: [usize; 3],
    eps: f32,
    img_proj: Words,
    txt_norm: Words,
    txt_in: Words,
    txt_out: Words,
    time_in: Words,
    time_out: Words,
    modulate: Words,
    final_scale: Words,
    image_velocity: Words,
    layers: Vec<DenoiserBlock>,
}

fn linear(gpu: &Gpu, x: &Words, weight: &Words, rows: usize, k: usize, n: usize) -> Result<Words> {
    project_rows(gpu, x, weight, (rows, k, n), 0)
}

fn activate(gpu: &Gpu, x: &mut Words, gelu: bool) -> Result<()> {
    status(
        unsafe {
            ampweave_qwen_image_activation(
                gpu.raw(),
                gpu.write(x),
                x.len().try_into()?,
                gelu.into(),
            )
        },
        "Qwen Image activation",
    )
}

/// Qwen Image's BF16 product is rounded before adding it to the FP32 sample.
pub fn euler_step(
    gpu: &Gpu,
    sample: &mut Words,
    velocity: &Words,
    sigma: f32,
    next: f32,
) -> Result<()> {
    ensure!(
        !sample.is_empty()
            && sample.len() == velocity.len()
            && (0.0..=1.0).contains(&next)
            && sigma <= 1.0
            && sigma > next,
        "invalid Qwen Image CUDA Euler step"
    );
    let dt = bf16::from_f32(next - sigma).to_f32();
    status(
        unsafe {
            ampweave_qwen_image_euler(
                gpu.raw(),
                gpu.write(sample),
                gpu.read(velocity),
                sample.len().try_into()?,
                dt,
            )
        },
        "Qwen Image Euler update",
    )
}

impl Denoiser {
    pub fn load(gpu: &Gpu, checkpoint: &Checkpoint) -> Result<Self> {
        let c = &checkpoint.geometry;
        ensure!(
            c.patch_size == 1
                && c.attention_head_dim == 128
                && c.causal_condition
                && (1..=64).contains(&c.num_attention_heads)
                && c.context_in_dim <= 8192,
            "unsupported native Qwen Image denoiser geometry"
        );
        let heads = c.num_attention_heads;
        let width = heads * c.attention_head_dim;
        let mut stager = Stager::new(gpu)?;
        let a = &checkpoint.transformer;
        let mut upload = |name, shape: &[usize]| {
            a.require(name, Dtype::Bf16, shape)?;
            stager.upload(
                &mut a.open_tensor(name)?,
                shape.iter().product::<usize>() * 2,
                |_| Ok(()),
            )
        };
        let mut engine = Self {
            width,
            heads,
            image_in: c.in_channels,
            image_out: c.out_channels,
            text_in: c.context_in_dim,
            rotary_axes: c.axes_dims_rope,
            eps: c.eps,
            img_proj: upload("img_in.weight", &[width, c.in_channels])?,
            txt_norm: upload("txt_in.text_norm.weight", &[c.context_in_dim])?,
            txt_in: upload("txt_in.in_layer.weight", &[width, c.context_in_dim])?,
            txt_out: upload("txt_in.out_layer.weight", &[width, width])?,
            time_in: upload(
                "time_text_embed.timestep_embedder.linear_1.weight",
                &[width, 256],
            )?,
            time_out: upload(
                "time_text_embed.timestep_embedder.linear_2.weight",
                &[width, width],
            )?,
            modulate: upload("modulation.1.weight", &[4 * width, width])?,
            final_scale: upload("norm_out.linear.weight", &[width, width])?,
            image_velocity: upload("proj_out.weight", &[c.out_channels, width])?,
            layers: Vec::with_capacity(c.num_layers),
        };
        drop(stager);
        for layer in 0..c.num_layers {
            engine.layers.push(DenoiserBlock::load(gpu, a, c, layer)?);
        }
        Ok(engine)
    }

    /// Prepare the original VLM rows and the interleaved image layout once.
    pub fn prepare(
        &self,
        gpu: &Gpu,
        layout: &JointLayout,
        encoder: &Words,
    ) -> Result<DenoiserInput> {
        self.prepare_after(gpu, layout, encoder, 0)
    }

    pub(super) fn prepare_after(
        &self,
        gpu: &Gpu,
        layout: &JointLayout,
        encoder: &Words,
        skip: usize,
    ) -> Result<DenoiserInput> {
        ensure!(
            encoder.len().is_multiple_of(self.text_in) && skip <= encoder.len() / self.text_in,
            "invalid Qwen Image encoder span"
        );
        let encoder_rows = encoder.len() / self.text_in;
        let plan = DenoiserAttention::new(layout.attention_layout(), self.heads)?;
        let full_rope = layout.rotary(self.rotary_axes)?;
        let mut text_rows = Vec::<i32>::new();
        let mut mapping = Vec::<i32>::with_capacity(plan.layout().rows().len());
        let mut rotary = Vec::with_capacity(mapping.capacity() * 128);
        for &row in plan.layout().rows() {
            rotary.extend(
                full_rope[row * 64..(row + 1) * 64]
                    .iter()
                    .flatten()
                    .copied(),
            );
            mapping.push(match layout.tokens()[row].source {
                JointSource::Text { encoder_row, .. } => {
                    let dest = text_rows.len().try_into()?;
                    ensure!(
                        encoder_row < encoder_rows - skip,
                        "Qwen Image encoder row out of range"
                    );
                    text_rows.push((skip + encoder_row).try_into()?);
                    dest
                }
                JointSource::Latent { packed_row, .. } => -1 - i32::try_from(packed_row)?,
            });
        }
        let rows = text_rows.len();
        let text = if rows == 0 {
            None
        } else {
            let d = self.text_in;
            let mut input = unsafe { gpu.overwritten(rows * d)? };
            let mut norm = unsafe { gpu.overwritten(rows * d)? };
            gpu.gather(&text_rows, encoder, &mut input, d)?;
            status(
                unsafe {
                    ampweave_qwen_image_text_norm(
                        gpu.raw(),
                        gpu.read(&input),
                        gpu.read(&self.txt_norm),
                        gpu.write(&mut norm),
                        rows as i32,
                        d as i32,
                        self.eps,
                    )
                },
                "Qwen Image text norm",
            )?;
            let mut projected = linear(gpu, &norm, &self.txt_in, rows, d, self.width)?;
            activate(gpu, &mut projected, true)?;
            Some(linear(
                gpu,
                &projected,
                &self.txt_out,
                rows,
                self.width,
                self.width,
            )?)
        };
        Ok(DenoiserInput {
            plan,
            rotary: gpu.upload(&rotary)?,
            row_map: gpu.upload(&mapping)?,
            text,
            image_rows: layout.image_tokens(),
        })
    }

    /// Predict target velocity at one scheduler timestep from packed condition
    /// images followed by packed target latents.
    pub fn velocity_joint(
        &self,
        gpu: &Gpu,
        input: &DenoiserInput,
        latents: &Words,
        timestep: f32,
    ) -> Result<Words> {
        self.joint(gpu, input, latents, timestep, None)
    }

    /// Run the first timestep and retain only the timestep-zero conditioning.
    pub fn prefill<'model, 'input>(
        &'model self,
        gpu: &Gpu,
        input: &'input DenoiserInput,
        latents: &Words,
        timestep: f32,
    ) -> Result<(Words, DenoiserPrefix<'model, 'input>)> {
        let mut blocks = Vec::with_capacity(self.layers.len());
        let velocity = self.joint(gpu, input, latents, timestep, Some(&mut blocks))?;
        Ok((
            velocity,
            DenoiserPrefix {
                engine: self,
                input,
                blocks,
            },
        ))
    }

    /// Denoise packed target latents with the checkpoint's Euler schedule.
    /// The original reference latents occupy the leading rows and stay fixed.
    /// Returning an error from the step callback stops before the next forward.
    pub fn diffuse(
        &self,
        gpu: &Gpu,
        schedule: &FlowMatch,
        input: &DenoiserInput,
        joint_latents: &Words,
        steps: usize,
        mut did_step: impl FnMut(usize, &Words) -> Result<()>,
    ) -> Result<Words> {
        let rows = input.plan.layout().target().len();
        ensure!(
            self.image_in == self.image_out
                && joint_latents.len() == input.image_rows * self.image_in
                && rows <= input.image_rows,
            "invalid Qwen Image diffusion geometry"
        );
        let sigmas = schedule.sigmas(rows, steps)?;
        let words = rows * self.image_in;
        let mut sample = unsafe { gpu.overwritten(words)? };
        let offset = joint_latents.len() - words;
        gpu.stream
            .memcpy_dtod(&joint_latents.slice(offset..), &mut sample)?;
        let timestep = |sigma| sigma * schedule.num_train_timesteps as f32;
        let time = timestep(sigmas[0]);
        let (velocity, prefix) = if steps == 1 {
            (self.velocity_joint(gpu, input, joint_latents, time)?, None)
        } else {
            let (velocity, prefix) = self.prefill(gpu, input, joint_latents, time)?;
            (velocity, Some(prefix))
        };
        euler_step(gpu, &mut sample, &velocity, sigmas[0], sigmas[1])?;
        did_step(0, &sample)?;
        if let Some(prefix) = prefix {
            for step in 1..steps {
                let velocity = prefix.velocity(gpu, &sample, timestep(sigmas[step]))?;
                euler_step(gpu, &mut sample, &velocity, sigmas[step], sigmas[step + 1])?;
                did_step(step, &sample)?;
            }
        }
        Ok(sample)
    }

    fn joint(
        &self,
        gpu: &Gpu,
        input: &DenoiserInput,
        latents: &Words,
        timestep: f32,
        mut cache: Option<&mut Vec<Option<PrefixKv>>>,
    ) -> Result<Words> {
        let h = self.width;
        ensure!(
            latents.len() == input.image_rows * self.image_in
                && input.plan.heads == self.heads
                && input
                    .text
                    .as_ref()
                    .is_none_or(|x| x.len().is_multiple_of(h)),
            "invalid Qwen Image denoiser input"
        );
        let rows = input.plan.layout().rows().len();
        let (time, modulation) = self.modulation(gpu, timestep, true)?;
        let images = project_rows(
            gpu,
            latents,
            &self.img_proj,
            (input.image_rows, self.image_in, h),
            input.image_rows - input.plan.layout().target().len(),
        )?;
        let mut hidden = unsafe { gpu.overwritten(rows * h)? };
        status(
            unsafe {
                ampweave_qwen_image_joint(
                    gpu.raw(),
                    input.text.as_ref().map_or(ptr::null(), |x| gpu.read(x)),
                    gpu.read(&images),
                    gpu.read(&input.row_map),
                    gpu.write(&mut hidden),
                    rows as i32,
                    h as i32,
                )
            },
            "Qwen Image joint rows",
        )?;
        for layer in &self.layers {
            if let Some(cache) = &mut cache {
                let mut saved = None;
                layer.run(
                    gpu,
                    &input.plan,
                    &mut hidden,
                    &modulation,
                    &input.rotary,
                    CacheAction::Save(&mut saved),
                    |_, _| Ok(()),
                )?;
                cache.push(saved);
            } else {
                layer.forward_joint(gpu, &input.plan, &mut hidden, &modulation, &input.rotary)?;
            }
        }
        self.finish(gpu, &hidden, input.plan.layout().target(), &time)
    }

    fn modulation(&self, gpu: &Gpu, timestep: f32, include_zero: bool) -> Result<(Words, Words)> {
        let h = self.width;
        let sample = timestep_embedding(timestep)?;
        let mut temporal: Vec<_> = sample
            .into_iter()
            .map(|v| bf16::from_f32(v).to_bits())
            .collect();
        if include_zero {
            temporal.extend(
                timestep_embedding(0.)?
                    .into_iter()
                    .map(|v| bf16::from_f32(v).to_bits()),
            );
        }
        let rows = 1 + usize::from(include_zero);
        let split = usize::from(include_zero);
        let mut time = project_rows(
            gpu,
            &gpu.upload(&temporal)?,
            &self.time_in,
            (rows, 256, h),
            split,
        )?;
        activate(gpu, &mut time, false)?;
        let mut time = project_rows(gpu, &time, &self.time_out, (rows, h, h), split)?;
        activate(gpu, &mut time, false)?;
        let modulation = project_rows(gpu, &time, &self.modulate, (rows, h, 4 * h), split)?;
        Ok((time, modulation))
    }

    fn finish(
        &self,
        gpu: &Gpu,
        hidden: &Words,
        target: Range<usize>,
        time: &Words,
    ) -> Result<Words> {
        let h = self.width;
        let final_scale = linear(gpu, time, &self.final_scale, 1, h, h)?;
        let mut norm = unsafe { gpu.overwritten(target.len() * h)? };
        status(
            unsafe {
                ampweave_qwen_image_layer_scale(
                    gpu.raw(),
                    gpu.read(hidden).wrapping_byte_add(target.start * h * 2),
                    gpu.read(&final_scale),
                    gpu.write(&mut norm),
                    target.len() as i32,
                    h as i32,
                    0,
                    0,
                    self.eps,
                )
            },
            "Qwen Image output norm",
        )?;
        linear(
            gpu,
            &norm,
            &self.image_velocity,
            target.len(),
            h,
            self.image_out,
        )
    }
}

impl DenoiserPrefix<'_, '_> {
    /// Subsequent timesteps project and update target rows only. Prefix K/V
    /// remain bound to the conditioning and geometry of the original pass.
    pub fn velocity(&self, gpu: &Gpu, target: &Words, timestep: f32) -> Result<Words> {
        let engine = self.engine;
        let rows = self.input.plan.layout().target().len();
        ensure!(
            target.len() == rows * engine.image_in,
            "invalid cached Qwen Image target span"
        );
        let (time, modulation) = engine.modulation(gpu, timestep, false)?;
        let mut hidden = linear(
            gpu,
            target,
            &engine.img_proj,
            rows,
            engine.image_in,
            engine.width,
        )?;
        for (layer, saved) in engine.layers.iter().zip(&self.blocks) {
            layer.run(
                gpu,
                &self.input.plan,
                &mut hidden,
                &modulation,
                &self.input.rotary,
                CacheAction::Reuse(saved.as_ref()),
                |_, _| Ok(()),
            )?;
        }
        engine.finish(gpu, &hidden, 0..rows, &time)
    }
}
