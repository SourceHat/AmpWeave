use ampweave_core::minimax_h3::LatentVideo;
use ampweave_cuda::native::{Gpu, minimax_h3::LatentPacking};
use anyhow::{Result, ensure};
use serde_json::json;
use std::{env, io};

fn main() -> Result<()> {
    let device = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some()
            && device.starts_with("GPU-")
            && !device.contains(','),
        "expected one managed GPU"
    );
    let gpu = Gpu::open_ampweave(&device)?;
    let mut cases = Vec::new();
    for (frames, height, width) in [(1, 1, 1), (2, 5, 8), (3, 8, 7), (4, 9, 13), (6, 14, 16)] {
        let shape = LatentVideo {
            frames,
            height,
            width,
        };
        let padded = LatentPacking::padded_video(shape)?;
        let pack = LatentPacking::Video(shape);
        let input: Vec<_> = (0..24 * frames * height * width)
            .map(|i| i as f32 / 32. - 7.)
            .collect();
        let encoded = pack.pack(&gpu, &gpu.upload(&input)?)?;
        let decoded = pack.unpack(&gpu, &encoded)?;
        cases.push(json!({
            "kind":"video","shape":[frames,height,width],"padded":[padded.frames,padded.height,padded.width],
            "words":gpu.download(&encoded)?,"restored":gpu.download(&decoded)?==input,
        }));
    }
    for frames in [1usize, 17, 603] {
        let pack = LatentPacking::Stereo { frames };
        let input: Vec<_> = (0..64 * frames).map(|i| i as f32 / 32. - 7.).collect();
        let encoded = pack.pack(&gpu, &gpu.upload(&input)?)?;
        let decoded = pack.unpack(&gpu, &encoded)?;
        cases.push(json!({
            "kind":"audio","shape":[frames],"words":gpu.download(&encoded)?,
            "restored":gpu.download(&decoded)?==input,
        }));
    }
    serde_json::to_writer(io::stdout().lock(), &cases)?;
    Ok(())
}
