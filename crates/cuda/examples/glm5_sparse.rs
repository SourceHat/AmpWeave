//! Compare a resident sparse block using synthetic activation rows on stdin.
use ampweave_core::{ampweave::PAGE, glm5::Checkpoint};
use ampweave_cuda::native::{
    Gpu,
    glm5::sparse::{Batch, Block, Cache, Precision, Sequence, Workspace},
};
use anyhow::{Context, Result, ensure};
use std::{
    env,
    io::{self, Read, Write},
    ops::Range,
    path::Path,
    time::Instant,
};

fn distance(a: &[f32], b: &[f32]) -> Result<f64> {
    ensure!(
        a.len() == b.len() && a.iter().chain(b).all(|v| v.is_finite()),
        "invalid sparse probe output"
    );
    let (error, signal) = a.iter().zip(b).fold((0., 0.), |(err, sig), (&a, &b)| {
        (
            err + (f64::from(a) - f64::from(b)).powi(2),
            sig + f64::from(b).powi(2),
        )
    });
    Ok((error / signal.max(1e-20)).sqrt())
}

const SEED_CHUNK: usize = 511;

fn seq(pages: &[u32], base: usize, rows: usize, slot: usize, reset: bool) -> Sequence<'_> {
    Sequence {
        pages: &pages[..(base + rows).div_ceil(PAGE)],
        base,
        rows,
        slot,
        reset,
    }
}

struct Probe<'a> {
    gpu: &'a Gpu,
    block: Block,
    work: Workspace,
    cache: Cache,
    input: Vec<u16>,
    hidden: usize,
    capacity: usize,
}

impl Probe<'_> {
    fn seed(&mut self, range: Range<usize>, pages: &[u32], slot: usize) -> Result<()> {
        let aligned = range.start;
        for base in range.clone().step_by(SEED_CHUNK) {
            let n = (range.end - base).min(SEED_CHUNK);
            let batch = Batch::new(
                self.gpu,
                self.capacity,
                &[seq(pages, base, n, slot, base == aligned)],
            )?;
            let x = self
                .gpu
                .upload(&self.input[base * self.hidden..(base + n) * self.hidden])?;
            self.block
                .cache_only(self.gpu, &mut self.work, &mut self.cache, &x, &batch)?;
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let [dir, layer, base, rows, precision, trials, rest @ ..] = args.as_slice() else {
        anyhow::bail!("expected MODEL LAYER PREFIX ROWS PRECISION TRIALS");
    };
    let selection = rest == ["--selection"];
    ensure!(
        rest.is_empty() || selection,
        "unknown sparse probe argument"
    );
    let (layer, base, rows, trials): (usize, usize, usize, usize) = (
        layer.parse()?,
        base.parse()?,
        rows.parse()?,
        trials.parse()?,
    );
    ensure!(
        base <= 131072
            && (1..=32).contains(&rows)
            && (1..=32).contains(&trials)
            && (rows <= 4 || base.is_multiple_of(PAGE)),
        "invalid sparse probe arguments"
    );
    let precision = match precision.as_str() {
        "fp16" => Precision::Fp16,
        "q8" => Precision::Q8,
        _ => anyhow::bail!("expected fp16 or q8 cache"),
    };
    let uuid = env::var("CUDA_VISIBLE_DEVICES").context("Meshify-admitted GPU UUID is required")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one GPU UUID"
    );
    let pack = Checkpoint::open(Path::new(dir))?;
    let hidden = pack.text.hidden_size;
    ensure!(
        !selection || (base / pack.text.index_kpool > pack.text.index_topk / pack.text.index_kpool),
        "selection inspection requires a fully sparse slab"
    );
    let total = base + rows;
    let pages = total.div_ceil(PAGE);
    let aligned = base / PAGE * PAGE;
    // Share the immutable prefix. Each sequence gets its own writable pages.
    let active = (0..pages as u32).rev().collect::<Vec<_>>();
    let private_pages = pages - aligned / PAGE;
    let mut copy = active[..aligned / PAGE].to_vec();
    copy.extend(pages as u32..(pages + private_pages) as u32);
    let capacity = (pages + private_pages) * PAGE;
    let mut bytes = vec![0; total * hidden * 2];
    io::stdin().read_exact(&mut bytes)?;
    ensure!(
        io::stdin().read(&mut [0])? == 0,
        "excess sparse probe input"
    );
    let input = bytes
        .chunks_exact(2)
        .map(|d| u16::from_le_bytes([d[0], d[1]]))
        .collect::<Vec<_>>();
    drop(bytes);
    let gpu = Gpu::open_ampweave(&uuid)?;
    let block = Block::load(&gpu, &pack, layer)?;
    drop(pack);
    let mut probe = Probe {
        gpu: &gpu,
        work: block.workspace(&gpu, SEED_CHUNK.max(rows * 2), true)?,
        cache: block.cache(&gpu, capacity, 2, precision)?,
        block,
        input,
        hidden,
        capacity,
    };
    probe.seed(0..base, &active, 0)?;
    let x = gpu.upload(&probe.input[base * hidden..])?;
    let mut y = gpu.zeros(rows * hidden)?;
    let batch = Batch::new(&gpu, capacity, &[seq(&active, base, rows, 0, base == 0)])?;
    let mut run = || -> Result<()> {
        probe
            .block
            .forward(&gpu, &mut probe.work, &mut probe.cache, &x, &mut y, &batch)?;
        gpu.synchronize()
    };
    run()?;
    let mut elapsed = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t = Instant::now();
        run()?;
        elapsed.push(t.elapsed().as_secs_f64() * 1000.);
    }
    elapsed.sort_by(f64::total_cmp);
    let expected = gpu.download(&y)?;
    let winners = if selection {
        probe.work.inspect_pool_selection(&gpu, rows)?
    } else {
        Vec::new()
    };
    // A full-page restore must work even when the cache lives at unrelated physical IDs.
    probe.seed(aligned..base, &copy, 1)?;
    let restored_batch = Batch::new(
        &gpu,
        capacity,
        &[seq(&copy, base, rows, 1, aligned == base)],
    )?;
    probe.block.forward(
        &gpu,
        &mut probe.work,
        &mut probe.cache,
        &x,
        &mut y,
        &restored_batch,
    )?;
    let restored = gpu.download(&y)?;
    let restored_rms = distance(&restored, &expected)?;

    let mut mixed_rms = 0.;
    let mut rewind_rms = 0.;
    if rows == 4 {
        let suffix = &probe.input[base * hidden..];
        let mixed_x = gpu.upload(&[suffix, suffix].concat())?;
        let mut mixed_out = gpu.zeros(2 * rows * hidden)?;
        let mixed = Batch::new(
            &gpu,
            capacity,
            &[
                seq(&active, base, rows, 0, base == 0),
                seq(&copy, base, rows, 1, aligned == base),
            ],
        )?;
        probe.block.forward(
            &gpu,
            &mut probe.work,
            &mut probe.cache,
            &mixed_x,
            &mut mixed_out,
            &mixed,
        )?;
        let both = gpu.download(&mixed_out)?;
        mixed_rms = distance(&both, &[&expected[..], &expected[..]].concat())?;

        // Change the unaccepted rows. Only the second sequence is rebuilt;
        // the first must recompute its partially completed index pool in place.
        let alternative = probe.input[(base + 1) * hidden..]
            .iter()
            .map(|u| u ^ 0x8000)
            .collect::<Vec<_>>();
        let alt = gpu.upload(&alternative)?;
        let rewind = Batch::new(
            &gpu,
            capacity,
            &[seq(&active, base + 1, rows - 1, 0, false)],
        )?;
        probe.seed(aligned..base + 1, &copy, 1)?;
        let mut y = gpu.zeros((rows - 1) * hidden)?;
        probe.block.forward(
            &gpu,
            &mut probe.work,
            &mut probe.cache,
            &alt,
            &mut y,
            &rewind,
        )?;
        let replay = gpu.download(&y)?;
        let cold = Batch::new(&gpu, capacity, &[seq(&copy, base + 1, rows - 1, 1, false)])?;
        probe
            .block
            .forward(&gpu, &mut probe.work, &mut probe.cache, &alt, &mut y, &cold)?;
        rewind_rms = distance(&replay, &gpu.download(&y)?)?;
    }
    ensure!(
        restored_rms <= 0.012 && mixed_rms <= 0.012 && rewind_rms <= 0.012,
        "sparse cache mismatch: {restored_rms}, {mixed_rms}, {rewind_rms}"
    );
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "{} {} {} {} {}",
        elapsed[trials / 2],
        restored_rms,
        mixed_rms,
        rewind_rms,
        probe.cache.bytes()
    )?;
    for v in expected {
        out.write_all(&v.to_le_bytes())?;
    }
    for winner in winners {
        out.write_all(&winner.to_le_bytes())?;
    }
    Ok(())
}
