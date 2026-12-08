use super::*;
use crate::native::inkling_q8::ResidentPageTable;
use anyhow::{Context, ensure};
use half::f16;
use serde_json::{Value, json};
use std::{fs::OpenOptions, io::Write};

unsafe extern "C" {
    fn ampweave_glm5_bmm(
        blas: Ptr,
        a: Const,
        w: Const,
        out: Ptr,
        m: i32,
        k: i32,
        n: i32,
        batches: i32,
        transpose: i32,
        fp32: i32,
    ) -> i32;
}

fn probe() -> Result<Value> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
    let mut gpu = Gpu::open_ampweave(&uuid)?;
    let (group, width, tile) = (4, 128, 4096);
    let tail = 177;
    let tiles = [0..tile, tile..2 * tile, 2 * tile..2 * tile + tail];
    let pages_per_tile = tile * group / PAGE;
    let len = (2 * tile + tail).div_ceil(PAGE / group);
    let capacity = (3 * pages_per_tile + 1) * PAGE;
    let order = (1..1 + pages_per_tile)
        .chain((1 + pages_per_tile..1 + 2 * pages_per_tile).rev())
        .chain(1 + 2 * pages_per_tile..1 + len)
        .map(|x| x as u32)
        .collect::<Vec<_>>();
    let mut resident = ResidentPageTable::new(&gpu, len, capacity)?;
    resident.stage(&gpu, &order[..pages_per_tile].to_vec().into())?;
    let table = resident.stage(&gpu, &order.into())?;
    let pages = gpu.read_view(&table.device_view());
    let make = |count| {
        (0..count)
            .map(|i: usize| {
                f16::from_f32(((i * 91 + i / 8191) % 1021) as f32 / 512. - 1.).to_bits()
            })
            .collect::<Vec<_>>()
    };
    let pool = gpu.upload(&make(capacity / group * width))?;
    let mut control_scratch = gpu.zeros(tile * width)?;
    let mut candidate_scratch = gpu.zeros(tile * width)?;
    let staging_ptr = gpu.read(&candidate_scratch);
    let mut checked_keys = 0;
    let mut score_words = 0;
    let mut direct_tiles = 0;
    let mut gathered_tiles = 0;
    for (i, logical) in tiles.into_iter().enumerate() {
        let control = PageRuns::default().keys(
            &gpu,
            &pool,
            pages,
            &mut control_scratch,
            logical.clone(),
            (group, width),
        )?;
        let candidate = table.runs.keys(
            &gpu,
            &pool,
            pages,
            &mut candidate_scratch,
            logical.clone(),
            (group, width),
        )?;
        if i == 1 {
            ensure!(
                gpu.read_view(&candidate) == staging_ptr,
                "fragmented tile did not gather"
            );
            gathered_tiles += 1;
        } else {
            ensure!(
                gpu.read_view(&candidate) != staging_ptr,
                "contiguous tile did not use the pool"
            );
            direct_tiles += 1;
        }
        ensure!(
            gpu.download_view(&control)? == gpu.download_view(&candidate)?,
            "different pooled keys"
        );
        checked_keys += logical.len() * width;

        // Flash Next uses four heads; GLM5 uses 32 and its batched cuBLAS path.
        for (rows, heads, fixed, glm) in [
            (1, 4, false, false),
            (6, 4, true, false),
            (1, 32, false, true),
            (8, 32, false, true),
        ] {
            let m = rows * heads;
            let dims = (m, width, logical.len());
            let queries = gpu.upload(&make(m * width))?;
            let mut output = gpu.zeros::<f32>(m * logical.len())?;
            gpu.set_stable_fp16_matmul(fixed);
            let mut score = |keys: &CudaView<'_, u16>| -> Result<Vec<f32>> {
                if glm {
                    status(
                        unsafe {
                            ampweave_glm5_bmm(
                                gpu.blas,
                                gpu.read(&queries),
                                gpu.read_view(keys),
                                gpu.write(&mut output),
                                m as i32,
                                width as i32,
                                logical.len() as i32,
                                1,
                                1,
                                1,
                            )
                        },
                        "GLM5 pooled-key score",
                    )?;
                } else {
                    gpu.gemm_view(&queries, keys, &mut output, dims, true, true)?;
                }
                gpu.download(&output)
            };
            let before = score(&control)?;
            let after = score(&candidate)?;
            ensure!(
                before
                    .iter()
                    .zip(&after)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "different score words"
            );
            score_words += after.len();
        }
    }
    Ok(
        json!({"passed":true,"direct_tiles":direct_tiles,"gathered_tiles":gathered_tiles,
               "key_words":checked_keys,"score_words":score_words,"partial_tile":tail}),
    )
}

#[test]
#[ignore = "requires one admitted CUDA GPU"]
fn direct_pool_tiles_match_the_gather_scores() -> Result<()> {
    let result = probe().unwrap_or_else(|error| {
        json!({
            "passed":false,
            "failure_site":error.to_string(),
            "driver_status":error.downcast_ref::<cudarc::driver::DriverError>().map(|e|e.0 as u32),
        })
    });
    let report = std::env::var_os("AMPWEAVE_POOL_RUNS_REPORT").context("report path")?;
    let mut out = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(report)?;
    serde_json::to_writer_pretty(&mut out, &result)?;
    writeln!(out)?;
    ensure!(
        result["passed"] == true,
        "Pooled-key tile comparison failed"
    );
    Ok(())
}
