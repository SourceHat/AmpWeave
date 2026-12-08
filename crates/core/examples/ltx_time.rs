use ampweave_core::ltx::{
    Checkpoint, Geometry, TimeMask, TimeRole, TimeRows, TimeStep, sinusoidal_time,
};
use anyhow::Result;
use serde_json::{Value, json};
use std::path::Path;

fn rows(r: &TimeRows) -> Value {
    let (indices, stride) = r.index_table();
    json!({"rows":r.rows(),"indices":indices,"stride":stride})
}

fn main() -> Result<()> {
    let a: Vec<_> = std::env::args_os().skip(1).collect();
    let [dit, video, audio] = a.as_slice() else {
        anyhow::bail!("expected denoiser, video VAE and audio VAE paths");
    };
    let c = Checkpoint::open(Path::new(dit), Path::new(video), Path::new(audio))?;
    let blocks = c.timestep_blocks()?;
    let mut cases = Vec::new();
    for (name, shape, v_sigma, a_sigma) in [
        ("single", [16, 16, 1], 1., 1.),
        ("text", [1920, 1088, 121], 0.623, 0.387),
        ("continuation", [1920, 1088, 241], 0.84217, 0.60637),
        ("spatial", [80, 48, 9], 0.10231, 0.27967),
    ] {
        let [w, h, frames] = shape;
        let video = Geometry::new(w, h, frames)?;
        let audio = c.audio_layout.geometry(frames, 24)?;
        let carry = |n| {
            (0..n)
                .map(|i| if i < 2 { 0. } else { 1. })
                .collect::<Vec<_>>()
        };
        let v_frames = carry(video.latent[0]);
        let a_frames = carry(audio.shape[1]);
        let v_tokens: Vec<_> = (0..video.video_tokens)
            .map(|i| (i % 5) as f32 / 4.)
            .collect();
        let (v, a) = match name {
            "continuation" => (TimeMask::Frames(&v_frames), TimeMask::Frames(&a_frames)),
            "spatial" => (TimeMask::Tokens(&v_tokens), TimeMask::Uniform(1.)),
            _ => (TimeMask::Uniform(1.), TimeMask::Uniform(1.)),
        };
        let step = TimeStep::new(c.time, (video, v_sigma, v), (audio, a_sigma, a))?;
        let projection = TimeRole::ALL.into_iter().map(|role| -> Result<Value> {
            let values = step.values(role);
            Ok(json!({"role":role,"clock":values.iter().map(|v|v.to_bits()).collect::<Vec<_>>(),
                      "embed":sinusoidal_time(values)?}))
        }).collect::<Result<Vec<_>>>()?;
        cases.push(json!({"name":name,"shape":shape,"sigma":[v_sigma,a_sigma],
                          "video":rows(&step.video),"audio":rows(&step.audio),
                          "projection":projection}));
    }
    println!("{}", json!({"cases":cases,"blocks":blocks}));
    Ok(())
}
