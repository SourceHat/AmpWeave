//! Grouped bidirectional MiMo-ViT attention for one image.
use crate::native::{Const, Gpu, Ptr, status};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;
use std::ptr::null;

const WIDTH: usize = 64;

unsafe extern "C" {
    fn ampweave_mimo_vision_attention_64(
        stream: Ptr,
        q: Const,
        k: Const,
        v: Const,
        sink: Const,
        out: Ptr,
        rows: i32,
        q_heads: i32,
        kv_heads: i32,
        window: i32,
    ) -> i32;
}

pub struct Geometry {
    pub rows: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    /// Zero selects global attention. Otherwise this is the inclusive radius.
    pub window: usize,
}

pub struct Inputs<'a> {
    pub q: &'a CudaSlice<u16>,
    pub k: &'a CudaSlice<u16>,
    pub v: &'a CudaSlice<u16>,
    /// A bias for the first real key, applied only when it is in the window.
    pub sink: Option<&'a CudaSlice<u16>>,
}

pub fn forward(gpu: &Gpu, g: Geometry, inputs: Inputs<'_>, out: &mut CudaSlice<u16>) -> Result<()> {
    ensure!(
        (1..=65_536).contains(&g.rows)
            && (1..=64).contains(&g.q_heads)
            && g.kv_heads != 0
            && g.q_heads.is_multiple_of(g.kv_heads)
            && g.window <= 4096,
        "invalid MiMo vision attention geometry"
    );
    let q = g.rows * g.q_heads * WIDTH;
    let kv = g.rows * g.kv_heads * WIDTH;
    ensure!(
        inputs.q.len() >= q
            && out.len() >= q
            && inputs.k.len() >= kv
            && inputs.v.len() >= kv
            && inputs
                .sink
                .is_none_or(|s| g.window > 0 && s.len() == g.q_heads),
        "invalid MiMo vision attention buffers"
    );
    status(
        unsafe {
            ampweave_mimo_vision_attention_64(
                gpu.raw(),
                gpu.read(inputs.q),
                gpu.read(inputs.k),
                gpu.read(inputs.v),
                inputs.sink.map_or(null(), |s| gpu.read(s)),
                gpu.write(out),
                g.rows.try_into()?,
                g.q_heads.try_into()?,
                g.kv_heads.try_into()?,
                g.window.try_into()?,
            )
        },
        "MiMo vision attention",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Context;
    use half::f16;

    #[test]
    #[ignore = "requires a managed CUDA allocation"]
    fn grouped_vision_attention_matches_a_scalar_reference() -> Result<()> {
        let devices = std::env::var("CUDA_VISIBLE_DEVICES")?;
        let id = devices.split(',').next().context("missing admitted GPU")?;
        ensure!(id.starts_with("GPU-"), "expected a GPU UUID");
        let gpu = Gpu::open_ampweave(id)?;
        let (rows, qh, kvh) = (19, 4, 2);
        let fixture = |n, phase| {
            (0..n)
                .map(|i| f16::from_f32(((i * 17 + phase) as f32 * 0.13).sin()).to_bits())
                .collect::<Vec<_>>()
        };
        let source_q = fixture(rows * qh * WIDTH, 5);
        let source_k = fixture(rows * kvh * WIDTH, 11);
        let source_v = fixture(rows * kvh * WIDTH, 17);
        let source_sink = [1.25, -0.5, 0.25, 2.0].map(|x| f16::from_f32(x).to_bits());
        let q = gpu.upload(&source_q)?;
        let k = gpu.upload(&source_k)?;
        let v = gpu.upload(&source_v)?;
        let sink = gpu.upload(&source_sink)?;
        let mut out = gpu.zeros(source_q.len())?;
        let unpack = |v| f16::from_bits(v).to_f64();
        for window in [0, 3] {
            forward(
                &gpu,
                Geometry {
                    rows,
                    q_heads: qh,
                    kv_heads: kvh,
                    window,
                },
                Inputs {
                    q: &q,
                    k: &k,
                    v: &v,
                    sink: (window > 0).then_some(&sink),
                },
                &mut out,
            )?;
            let output = gpu.download(&out)?;
            let mut error = 0.;
            let mut norm = 0.;
            for i in 0..rows {
                let valid = if window == 0 {
                    0..rows
                } else {
                    i.saturating_sub(window)..(i + window + 1).min(rows)
                };
                for (head, &sink_bits) in source_sink.iter().enumerate() {
                    let query = (i * qh + head) * WIDTH;
                    let key_head = head / (qh / kvh);
                    let weights = valid
                        .clone()
                        .map(|j| {
                            let key = (j * kvh + key_head) * WIDTH;
                            let bias = if window != 0 && j == 0 {
                                unpack(sink_bits)
                            } else {
                                0.
                            };
                            ((0..WIDTH)
                                .map(|d| unpack(source_q[query + d]) * unpack(source_k[key + d]))
                                .sum::<f64>()
                                / 8.
                                + bias)
                                .exp()
                        })
                        .collect::<Vec<_>>();
                    let total = weights.iter().sum::<f64>();
                    for d in 0..WIDTH {
                        let expected = valid
                            .clone()
                            .zip(&weights)
                            .map(|(j, w)| w * unpack(source_v[(j * kvh + key_head) * WIDTH + d]))
                            .sum::<f64>()
                            / total;
                        error += (unpack(output[query + d]) - expected).powi(2);
                        norm += expected.powi(2);
                    }
                }
            }
            let relative_rms = (error / norm).sqrt();
            ensure!(
                relative_rms < 0.003,
                "MiMo vision window {window} relative RMS {relative_rms}"
            );
        }
        Ok(())
    }
}
