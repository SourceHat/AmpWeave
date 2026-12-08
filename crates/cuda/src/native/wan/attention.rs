use super::{Const, Expert, Geometry, Gpu, Projection, Ptr, Words, status, upload_words};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, DevicePtrMut};
use std::ptr;

const HEAD_WIDTH: usize = 128;

unsafe extern "C" {
    fn ampweave_wan_normalize_qk(
        stream: Ptr,
        x: Ptr,
        weights: Const,
        rotation: Const,
        rows: i32,
        width: i32,
    ) -> i32;
    fn ampweave_dense_fp16_attention_128(
        stream: Ptr,
        q: Const,
        k: Const,
        v: Const,
        out: Ptr,
        rows: i32,
        keys: i32,
        heads: i32,
    ) -> i32;
}

pub struct VideoRope {
    phases: CudaSlice<f32>,
    rows: usize,
}

impl VideoRope {
    pub fn new(g: &Gpu, geometry: Geometry) -> Result<Self> {
        let [t, h, w] = geometry.grid;
        ensure!(
            t.checked_mul(h).and_then(|n| n.checked_mul(w)) == Some(geometry.rows)
                && geometry.rows > 0,
            "invalid Wan rotary grid"
        );
        Ok(Self {
            phases: g.upload(&phase_table(geometry.grid)?)?,
            rows: geometry.rows,
        })
    }
}

fn phase_table([t, h, w]: [usize; 3]) -> Result<Vec<f32>> {
    let words = t
        .checked_mul(h)
        .and_then(|n| n.checked_mul(w))
        .and_then(|n| n.checked_mul(HEAD_WIDTH))
        .context("Wan rotary span overflow")?;
    let spatial = 2 * (HEAD_WIDTH / 6);
    let widths = [HEAD_WIDTH - 2 * spatial, spatial, spatial];
    // Store each axis once before composing time, height, width in patch order.
    let axes = [
        axis_phases(t, widths[0]),
        axis_phases(h, widths[1]),
        axis_phases(w, widths[2]),
    ];
    let mut phases = Vec::with_capacity(words);
    let plane = h * w;
    for row in 0..words / HEAD_WIDTH {
        let position = [row / plane, row / w % h, row % w];
        for axis in 0..3 {
            let start = position[axis] * widths[axis];
            phases.extend_from_slice(&axes[axis][start..start + widths[axis]]);
        }
    }
    Ok(phases)
}

fn axis_phases(size: usize, width: usize) -> Vec<f32> {
    let frequencies = (0..width / 2)
        .map(|d| 10000_f64.powf(-(2.0 * d as f64) / width as f64))
        .collect::<Vec<_>>();
    (0..size)
        .flat_map(|position| {
            frequencies.iter().flat_map(move |frequency| {
                let (sine, cosine) = (position as f64 * frequency).sin_cos();
                [cosine as f32, sine as f32]
            })
        })
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum AttentionKind {
    Video,
    Text,
}

/// Projected text keys and values can be shared across all steps of one expert.
pub struct TextKv {
    block: usize,
    key: Words,
    value: Words,
    rows: usize,
}

pub struct Attention {
    block: usize,
    kind: AttentionKind,
    q: Projection,
    k: Projection,
    v: Projection,
    o: Projection,
    q_norm: Words,
    k_norm: Words,
    heads: usize,
    hidden: usize,
}

impl Attention {
    pub fn load(g: &Gpu, expert: &Expert, block: usize, kind: AttentionKind) -> Result<Self> {
        let spec = &expert.layout;
        ensure!(
            block < spec.layers
                && spec.head_width == HEAD_WIDTH
                && spec.hidden == spec.heads * HEAD_WIDTH,
            "invalid Wan attention layout"
        );
        let root = match kind {
            AttentionKind::Video => format!("blocks.{block}.self_attn"),
            AttentionKind::Text => format!("blocks.{block}.cross_attn"),
        };
        let h = spec.hidden;
        let load = |part| Projection::load(g, expert, &format!("{root}.{part}"), h, h);
        let norm = |part| upload_words(g, expert, &format!("{root}.norm_{part}.weight"));
        Ok(Self {
            block,
            kind,
            q: load("q")?,
            k: load("k")?,
            v: load("v")?,
            o: load("o")?,
            q_norm: norm("q")?,
            k_norm: norm("k")?,
            heads: spec.heads,
            hidden: h,
        })
    }

    pub fn prepare_text(&self, g: &Gpu, text: &Words, chunk: usize) -> Result<TextKv> {
        ensure!(
            self.kind == AttentionKind::Text,
            "expected Wan text attention"
        );
        let (key, value, rows) = self.keys_values(g, text, None, chunk)?;
        Ok(TextKv {
            block: self.block,
            key,
            value,
            rows,
        })
    }

    pub fn forward_text(
        &self,
        g: &Gpu,
        input: &Words,
        text: &TextKv,
        chunk: usize,
    ) -> Result<Words> {
        ensure!(
            self.kind == AttentionKind::Text && self.block == text.block,
            "Wan text cache does not match the attention block"
        );
        self.attend(g, input, (&text.key, &text.value, text.rows), None, chunk)
    }

    pub fn forward_video(
        &self,
        g: &Gpu,
        input: &Words,
        rope: &VideoRope,
        chunk: usize,
    ) -> Result<Words> {
        ensure!(
            self.kind == AttentionKind::Video && self.rows(input, chunk)? == rope.rows,
            "Wan video input and rotary grid differ"
        );
        let (key, value, rows) = self.keys_values(g, input, Some(rope), chunk)?;
        self.attend(g, input, (&key, &value, rows), Some(rope), chunk)
    }

    fn rows(&self, input: &Words, chunk: usize) -> Result<usize> {
        ensure!(
            chunk > 0
                && !input.is_empty()
                && input.len().is_multiple_of(self.hidden)
                && input.len() <= i32::MAX as usize,
            "invalid Wan attention rows"
        );
        Ok(input.len() / self.hidden)
    }

    fn normalize(
        &self,
        g: &Gpu,
        values: &mut impl DevicePtrMut<u16>,
        weights: &Words,
        rope: Option<&VideoRope>,
        first: usize,
    ) -> Result<()> {
        let rows = values.len() / self.hidden;
        let phase = rope.map(|r| {
            r.phases
                .slice(first * HEAD_WIDTH..(first + rows) * HEAD_WIDTH)
        });
        status(
            unsafe {
                ampweave_wan_normalize_qk(
                    g.raw(),
                    g.write(values),
                    g.read(weights),
                    phase.as_ref().map_or(ptr::null(), |p| g.read_view(p)),
                    rows.try_into()?,
                    self.hidden.try_into()?,
                )
            },
            "Wan attention RMSNorm and rotary",
        )
    }

    fn keys_values(
        &self,
        g: &Gpu,
        input: &Words,
        rope: Option<&VideoRope>,
        chunk: usize,
    ) -> Result<(Words, Words, usize)> {
        let rows = self.rows(input, chunk)?;
        let width = self.hidden;
        let chunk = chunk.min(rows);
        let mut key = unsafe { g.overwritten(input.len())? };
        let mut value = unsafe { g.overwritten(input.len())? };
        let mut scratch = unsafe { g.overwritten(chunk * width)? };
        let k = self.k.prepare(g)?;
        let v = self.v.prepare(g)?;
        for first in (0..rows).step_by(chunk) {
            let end = (first + chunk).min(rows);
            let span = first * width..end * width;
            let source = input.slice(span.clone());
            let mut keys = key.slice_mut(span.clone());
            k.forward_into(g, &source, &mut scratch, &mut keys)?;
            self.normalize(g, &mut keys, &self.k_norm, rope, first)?;
            v.forward_into(g, &source, &mut scratch, &mut value.slice_mut(span))?;
        }
        Ok((key, value, rows))
    }

    fn attend(
        &self,
        g: &Gpu,
        input: &Words,
        (key, value, keys): (&Words, &Words, usize),
        rope: Option<&VideoRope>,
        chunk: usize,
    ) -> Result<Words> {
        let rows = self.rows(input, chunk)?;
        let width = self.hidden;
        let chunk = chunk.min(rows);
        let mut output = unsafe { g.overwritten(input.len())? };
        let tile = chunk * width;
        let mut query = unsafe { g.overwritten::<u16>(tile)? };
        let mut attended = unsafe { g.overwritten::<u16>(tile)? };
        let mut scratch = unsafe { g.overwritten(tile)? };
        let project_q = self.q.prepare(g)?;
        let project_o = self.o.prepare(g)?;
        for first in (0..rows).step_by(chunk) {
            let end = (first + chunk).min(rows);
            let count = end - first;
            let span = first * width..end * width;
            let mut q = query.slice_mut(..count * width);
            project_q.forward_into(g, &input.slice(span.clone()), &mut scratch, &mut q)?;
            self.normalize(g, &mut q, &self.q_norm, rope, first)?;
            let mut a = attended.slice_mut(..count * width);
            status(
                unsafe {
                    ampweave_dense_fp16_attention_128(
                        g.raw(),
                        g.read_view(&q),
                        g.read(key),
                        g.read(value),
                        g.write(&mut a),
                        count.try_into()?,
                        keys.try_into()?,
                        self.heads.try_into()?,
                    )
                },
                "Wan tiled FP16 attention",
            )?;
            project_o.forward_into(g, &a, &mut scratch, &mut output.slice_mut(span))?;
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_order_rotates_width_then_height_then_time() -> Result<()> {
        let table = phase_table([2, 2, 3])?;
        let pair = |row: usize, offset: usize| {
            let start = row * HEAD_WIDTH + offset;
            &table[start..start + 2]
        };
        let identity = [1., 0.];
        let rotate = [1_f32.cos(), 1_f32.sin()];
        assert!(table[..HEAD_WIDTH].chunks_exact(2).all(|p| p == identity));
        assert_eq!(pair(1, 86), rotate);
        assert_eq!(pair(1, 44), identity);
        assert_eq!(pair(3, 86), identity);
        assert_eq!(pair(3, 44), rotate);
        assert_eq!(pair(6, 0), rotate);
        assert_eq!(pair(6, 44), identity);
        Ok(())
    }
}
