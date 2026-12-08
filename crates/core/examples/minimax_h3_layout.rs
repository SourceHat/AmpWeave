use ampweave_core::minimax_h3::{
    DenoiseLayout, DenoiseTime, Keyframe, LatentVideo, PddStep, ReferenceLatents,
};
use anyhow::Result;
use serde::Deserialize;
use serde_json::json;
use std::io;

#[derive(Deserialize)]
struct Case {
    text_rows: usize,
    video: LatentVideo,
    audio_frames: usize,
    keyframes: Vec<Keyframe>,
    references: Vec<ReferenceLatents>,
    text_tags: Option<Vec<u8>>,
    video_mask: Option<Vec<f32>>,
    audio_mask: Option<Vec<f32>>,
    time: DenoiseTime,
    grid: Vec<f64>,
    schedule: Vec<f32>,
}

fn main() -> Result<()> {
    let input: Vec<Case> = serde_json::from_reader(io::BufReader::new(io::stdin().lock()))?;
    let mut cases = Vec::new();
    for req in input {
        let layout = DenoiseLayout::new(
            req.text_rows,
            req.video,
            req.audio_frames,
            &req.keyframes,
            &req.references,
        )?;
        let plan = layout.time_plan(
            req.time,
            req.text_tags.as_deref(),
            req.video_mask.as_deref(),
            req.audio_mask.as_deref(),
        )?;
        let pdd = PddStep::new(&req.grid, &req.schedule, req.time.sigma)?;
        cases.push(json!({
            "positions": layout.positions(),
            "segments": layout.segments(),
            "times": plan.times,
            "rows": plan.rows,
            "coefficients": pdd.coefficients(&req.grid)?,
        }));
    }
    serde_json::to_writer(io::stdout().lock(), &cases)?;
    Ok(())
}
