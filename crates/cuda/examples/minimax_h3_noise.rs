//! Compare consecutive H3 noise draws without retaining the tensors.
use ampweave_core::minimax_h3::CpuNormal;
use ampweave_cuda::native::{Gpu, minimax_h3::PikaNoise};
use anyhow::{Result, ensure};
use std::{env, io::Write};

const VIDEO: usize = 601_368;
const AUDIO: usize = 1_088;
const SEED: u64 = 42;

fn main() -> Result<()> {
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    let mut emit = |data: &[f32]| -> Result<()> {
        for &x in data {
            out.write_all(&x.to_le_bytes())?;
        }
        Ok(())
    };
    let mode = env::args().nth(1);
    if mode.as_deref() == Some("cpu") {
        let mut rng = CpuNormal::new(SEED);
        let mut data = vec![0.; VIDEO];
        rng.fill(&mut data)?;
        emit(&data)?;
        rng.fill(&mut data[..AUDIO])?;
        emit(&data[..AUDIO])?;
    } else {
        ensure!(mode.as_deref() == Some("cuda"), "expected cpu or cuda");
        let id = env::var("CUDA_VISIBLE_DEVICES")?;
        ensure!(
            env::var_os("MESHIFY_JOB_ID").is_some() && id.starts_with("GPU-") && !id.contains(','),
            "expected one managed GPU"
        );
        let g = Gpu::open_ampweave(&id)?;
        let mut rng = PikaNoise::new(SEED);
        for _ in 0..2 {
            let got = rng.draw(&g, VIDEO, AUDIO)?;
            emit(&g.download(&got.video)?)?;
            emit(&g.download(&got.audio.unwrap())?)?;
        }
    }
    out.flush()?;
    Ok(())
}
