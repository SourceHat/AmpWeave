use ampweave_core::qwen_image::{
    JointLayout, JointSource, LatentShape, Vae, euler_step, timestep_embedding,
};
use anyhow::Result;
use half::bf16;
use serde::Deserialize;
use serde_json::json;
use std::{fs::File, io};

#[derive(Deserialize)]
struct Case {
    refs: Vec<[usize; 2]>,
    target: [usize; 2],
    slots: Vec<bool>,
    valid: Vec<bool>,
    sigmas: [f32; 2],
}

fn bits(values: &[bf16]) -> Vec<u16> {
    values.iter().map(|x| x.to_bits()).collect()
}

fn main() -> Result<()> {
    let vae: Vae = serde_json::from_reader(File::open(
        std::env::args_os()
            .nth(1)
            .ok_or_else(|| anyhow::anyhow!("VAE config path"))?,
    )?)?;
    let cases: Vec<Case> = serde_json::from_reader(io::stdin().lock())?;
    let mut report = Vec::new();
    for case in cases {
        let target = LatentShape::new(case.target[0], case.target[1])?;
        let refs = case
            .refs
            .into_iter()
            .map(|[h, w]| LatentShape::new(h, w))
            .collect::<Result<Vec<_>>>()?;
        let layout = JointLayout::new(&case.slots, Some(&case.valid), &refs, target)?;
        let words = target.tokens() * vae.z_dim;
        let input = (0..words)
            .map(|i| bf16::from_f32(((i * 127 % 1009) as f32 - 501.0) / 181.0))
            .collect::<Vec<_>>();
        let velocity = (0..words)
            .map(|i| bf16::from_f32(((i * 149 % 499) as f32 - 247.0) / 127.0))
            .collect::<Vec<_>>();
        let mut encoded = input.clone();
        vae.transform_latents(&mut encoded, true)?;
        let packed = target.pack(&encoded, vae.z_dim)?;
        let mut out = packed.clone();
        let [sigma, next] = case.sigmas;
        euler_step(&mut out, &velocity, sigma, next)?;
        let mut unpacked = target.unpack(&out, vae.z_dim)?;
        vae.transform_latents(&mut unpacked, false)?;
        let spans = layout.target();
        report.push(json!({
            "prefix": spans.start, "end": spans.end, "image_tokens": layout.image_tokens(),
            "coordinates": layout.tokens().iter().map(|entry| entry.position).collect::<Vec<_>>(),
            "image_ids": layout.tokens().iter().map(|entry| match entry.source {
                JointSource::Text { .. } => -1, JointSource::Latent { image, .. } => image as i32,
            }).collect::<Vec<_>>(),
            "source_rows": layout.tokens().iter().map(|entry| match entry.source {
                JointSource::Text { encoder_row, .. } => encoder_row,
                JointSource::Latent { packed_row, .. } => packed_row,
            }).collect::<Vec<_>>(),
            "key_valid": layout.tokens().iter().map(|entry| entry.valid_key()).collect::<Vec<_>>(),
            "key_ends": layout.tokens().iter().map(|entry| entry.key_end).collect::<Vec<_>>(),
            "rotary": layout.rotary([16, 56, 56])?,
            "encoded": bits(&encoded), "packed": bits(&packed), "stepped": bits(&out), "decoded": bits(&unpacked),
            "timestep": timestep_embedding(sigma * 1000.0)?.to_vec(),
        }));
    }
    serde_json::to_writer(io::stdout().lock(), &report)?;
    Ok(())
}
