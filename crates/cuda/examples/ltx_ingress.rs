//! Check device ingress against the original weights and a scalar dot product.
use ampweave_core::ltx::{Checkpoint, Geometry, Stream};
use ampweave_cuda::native::{
    Gpu,
    ltx::{LatentIngress, pack_latent, unpack_latent},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use half::bf16;
use serde_json::{Value, json};
use std::{env, path::Path};

fn fixture(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 29 + i / 19 * 11) % 197) as f32 - 98.) / 47.)
        .collect()
}

fn bf(word: u16) -> f32 {
    bf16::from_bits(word).to_f32()
}

struct Reference {
    layout: Stream,
    weights: Vec<f32>,
    bias: Vec<f32>,
}

impl Reference {
    fn load(c: &Checkpoint, layer: &str, layout: Stream) -> Result<Self> {
        let read = |suffix| -> Result<Vec<f32>> {
            Ok(c.denoiser
                .read_u16(&format!("model.diffusion_model.{layer}.{suffix}"))?
                .into_iter()
                .map(bf)
                .collect())
        };
        Ok(Self {
            layout,
            weights: read("weight")?,
            bias: read("bias")?,
        })
    }

    fn check(&self, g: &Gpu, packed: &[u16], got: &CudaSlice<u16>) -> Result<Value> {
        let Stream {
            latent_features: k,
            width: n,
            ..
        } = self.layout;
        let rows = packed.len() / k;
        let mut indices = vec![0, rows / 3, rows / 2, rows - 1];
        indices.sort_unstable();
        indices.dedup();
        let (mut error, mut energy, mut max_abs, mut changed) = (0., 0., 0f64, 0usize);
        for &row in &indices {
            let input = &packed[row * k..(row + 1) * k];
            let actual = g.download_view(&got.slice(row * n..(row + 1) * n))?;
            for ((w, &bias), word) in self.weights.chunks_exact(k).zip(&self.bias).zip(actual) {
                let acc: f64 = w
                    .iter()
                    .zip(input)
                    .map(|(&w, &x)| f64::from(w) * f64::from(bf(x)))
                    .sum();
                let expected = bf16::from_f32((acc + f64::from(bias)) as f32);
                let value = f64::from(expected.to_f32());
                let difference = f64::from(bf(word)) - value;
                ensure!(difference.is_finite(), "non-finite LTX projection");
                error += difference * difference;
                energy += value * value;
                max_abs = max_abs.max(difference.abs());
                changed += usize::from(word != expected.to_bits());
            }
        }
        let relative_rms = (error / energy).sqrt();
        Ok(json!({
            "passed": energy > 0. && relative_rms <= 0.001,
            "checked_rows": indices.len(), "checked_values": indices.len() * n,
            "changed_words": changed, "relative_rms": relative_rms, "max_abs": max_abs,
        }))
    }
}

fn check_pack(
    g: &Gpu,
    shape: [usize; 3],
    original: &CudaSlice<f32>,
    expected_layout: &[u16],
    expected_round_trip: &[u16],
) -> Result<()> {
    let mut packed = g.upload(&vec![0u16; expected_layout.len()])?;
    pack_latent(g, shape, original, &mut packed)?;
    ensure!(
        g.download(&packed)? == expected_layout,
        "LTX GPU packing differs from CPU"
    );
    let restored = g.download(&unpack_latent(g, shape, &packed)?)?;
    ensure!(
        restored
            .iter()
            .zip(expected_round_trip)
            .all(|(&x, &y)| x.to_bits() == bf(y).to_bits()),
        "LTX GPU unpack differs from rounded input"
    );
    Ok(())
}

fn main() -> Result<()> {
    let uuid = env::var("CUDA_VISIBLE_DEVICES").context("select the admitted device")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "select one GPU UUID"
    );
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [dit, video_vae, audio_vae] = args.as_slice() else {
        anyhow::bail!("expected denoiser, video VAE and audio VAE paths");
    };
    let checkpoint = Checkpoint::open(Path::new(dit), Path::new(video_vae), Path::new(audio_vae))?;
    let vr = Reference::load(&checkpoint, "patchify_proj", checkpoint.video)?;
    let ar = Reference::load(&checkpoint, "audio_patchify_proj", checkpoint.audio)?;
    let g = Gpu::open_ampweave(&uuid)?;
    let projection = LatentIngress::load(&g, &checkpoint)?;
    let mut cases = Vec::new();
    for [width, height, frames] in [
        [16, 16, 1],
        [80, 48, 9],
        [1920, 1088, 121],
        [1920, 1088, 241],
    ] {
        let video = Geometry::new(width, height, frames)?;
        let audio = checkpoint.audio_layout.geometry(frames, 24)?;
        let channels = checkpoint.video.latent_features;
        let v = fixture(channels * video.video_tokens);
        let a = fixture(audio.shape.iter().product());
        let v_words = v
            .iter()
            .map(|&x| bf16::from_f32(x).to_bits())
            .collect::<Vec<_>>();
        let a_words = a
            .iter()
            .map(|&x| bf16::from_f32(x).to_bits())
            .collect::<Vec<_>>();
        let v_ref = video.patchify(&v_words, channels)?;
        let a_ref = audio.patchify(&a_words)?;
        let v = g.upload(&v)?;
        let a = g.upload(&a)?;
        check_pack(&g, [channels, video.video_tokens, 1], &v, &v_ref, &v_words)?;
        check_pack(&g, audio.shape, &a, &a_ref, &a_words)?;
        let mut work = projection.workspace(&g, video, audio)?;
        let actual = projection.forward(&g, (&v, video), (&a, audio), &mut work)?;
        let video_result = vr.check(&g, &v_ref, &actual.video)?;
        let audio_result = ar.check(&g, &a_ref, &actual.audio)?;
        cases.push(json!({
            "size": [width, height], "frames": frames,
            "video_tokens": video.video_tokens, "audio_tokens": audio.shape[1],
            "round_trip_exact": true, "video": video_result, "audio": audio_result,
        }));
    }
    let passed = cases
        .iter()
        .all(|c| c["video"]["passed"] == true && c["audio"]["passed"] == true);
    println!("{}", json!({"passed":passed, "cases":cases}));
    ensure!(passed, "LTX projection differs from the original weights");
    Ok(())
}
