//! Benchmark exact Q8_0 projections on representative tensors from a GGUF.
use ampweave_core::gguf::Archive;
use ampweave_cuda::native::{
    Gpu,
    gguf::{PackedLinear, Q8Tile},
};
use anyhow::{Context, Result, ensure};
use half::f16;
use serde_json::json;
use std::{env, path::Path};

const TILES: [Q8Tile; 5] = [
    Q8Tile::R16C8,
    Q8Tile::R16C16,
    Q8Tile::R32C16,
    Q8Tile::R16C32,
    Q8Tile::R32C32,
];

fn main() -> Result<()> {
    let model = env::args_os().nth(1).context("expected GGUF checkpoint")?;
    let uuid = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one admitted GPU"
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    let archive = Archive::open(Path::new(&model))?;
    let mut cases = Vec::new();
    for suffix in [".ffn_gate.weight", ".ffn_down.weight", ".attn_qkv.weight"] {
        let (name, meta) = archive
            .tensors()
            .iter()
            .find(|(key, _)| key.starts_with("blk.") && key.ends_with(suffix))
            .context("missing GGUF timing tensor")?;
        let [k, n] = *meta.dimensions.as_slice() else {
            anyhow::bail!("expected a two-dimensional GGUF tensor");
        };
        let (k, n): (usize, usize) = (k.try_into()?, n.try_into()?);
        let w = PackedLinear::load(&gpu, &archive, name)?;
        let aligned = w.repack_q8_tensor(&gpu)?;
        let mut random = 0xc4d06b91_u32;
        let x = (0..2048 * k)
            .map(|_| {
                random = random.wrapping_mul(1664525).wrapping_add(1013904223);
                f16::from_f32(((random >> 23) as f32 - 256.0) / 128.0).to_bits()
            })
            .collect::<Vec<_>>();
        let x = gpu.upload(&x)?;
        let mut scratch = gpu.zeros(PackedLinear::q8_tensor_scratch_bytes(2048, k)?)?;
        for rows in [383, 704, 1024, 2048] {
            let mut out = gpu.zeros::<u16>(rows * n)?;
            let apply = |arm: usize, out: &mut _, scratch: &mut _| match TILES.get(arm) {
                Some(&tile) => w.apply_q8_tensor_tile(&gpu, &x, out, scratch, rows, tile),
                None => aligned.apply(&gpu, &x, out, scratch, rows),
            };
            let mut names = TILES.iter().map(|t| format!("{t:?}")).collect::<Vec<_>>();
            names.push("R32C32Aligned".into());
            apply(0, &mut out, &mut scratch)?;
            let baseline = gpu.download(&out)?;
            for (arm, tile) in names.iter().enumerate().skip(1) {
                apply(arm, &mut out, &mut scratch)?;
                ensure!(
                    baseline == gpu.download(&out)?,
                    "Q8 tensor output differs for {name} at {rows} rows with {tile:?}"
                );
            }
            let mut times = vec![Vec::new(); names.len()];
            // Rotate the order so each candidate shares the same warm clock and cache state.
            for rep in 0..9 {
                for i in 0..names.len() {
                    let j = (i + rep) % names.len();
                    let ms = gpu.elapsed_ms(|| {
                        for _ in 0..3 {
                            apply(j, &mut out, &mut scratch)?;
                        }
                        Ok(())
                    })? / 3.0;
                    times[j].push(ms);
                }
            }
            let samples = names
                .into_iter()
                .zip(times)
                .map(|(tile, ms)| {
                    let median = {
                        let mut sorted = ms.clone();
                        sorted.sort_unstable_by(f64::total_cmp);
                        sorted[sorted.len() / 2]
                    };
                    json!({"tile":tile, "median_ms":median, "samples_ms":ms})
                })
                .collect::<Vec<_>>();
            cases.push(json!({"tensor":name, "k":k, "n":n, "rows":rows,
                              "bitwise_exact":true, "samples":samples}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({"passed":true,"cases":cases}))?
    );
    Ok(())
}
