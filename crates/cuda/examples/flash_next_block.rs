//! Single-layer execution from an installed Flash Next checkpoint.
use ampweave_core::{ampweave::PAGE, flash_next::DecoderLayout, model::WeightArchive};
use ampweave_cuda::native::{
    Gpu,
    flash_next::{layer::Layer, qsa::Span},
    inkling_q8::PageTable,
};
use anyhow::{Context, Result, ensure};
use std::{
    env,
    io::{self, Read, Write},
    path::Path,
    sync::Arc,
};

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let [dir, layer] = args.as_slice() else {
        anyhow::bail!("expected model and layer");
    };
    let rows = 51;
    let dir = Path::new(dir);
    let layout = Arc::new(DecoderLayout::read(dir)?);
    let width = layout.streams * layout.text.hidden_size;
    let mut input = vec![0; 4 * rows * width];
    io::stdin().read_exact(&mut input)?;
    ensure!(io::stdin().read(&mut [0])? == 0, "unexpected block payload");
    let input = input
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect::<Vec<_>>();
    let uuid = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one GPU UUID"
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    let archive = WeightArchive::open(dir)?;
    let l = Layer::load(&gpu, &archive, layout, layer.parse()?)?;
    let mut w = l.workspace(&gpu, rows, false)?;
    let mut state = l.state(&gpu, PAGE * 2, 2, 2)?;
    let pages = PageTable::new(&gpu, &[1], PAGE * 2)?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    for (slot, chunks) in [(0, &[51][..]), (1, &[1, 6, 11, 16, 17][..])] {
        let mut base = 0;
        for &rows in chunks {
            let mut x = gpu.upload(&input[base * width..(base + rows) * width])?;
            let positions =
                gpu.upload(&(base..base + rows).map(|p| p as i32).collect::<Vec<_>>())?;
            let span = Span {
                rows: 0..rows,
                position: base,
                reset: base == 0,
                slot,
                pages: &pages,
            };
            l.forward(&gpu, &mut w, &mut state, &mut x, &positions, None, &[span])
                .context("Flash Next decoder layer")?;
            for f in gpu.download(&x)? {
                out.write_all(&f.to_le_bytes())?;
            }
            base += rows;
        }
    }
    Ok(())
}
