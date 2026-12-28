//! Real checkpoint preflight. No GPU initialization or full-table allocation.
use ampweave_core::{
    chat::{ChatTokenizer, deepseek41},
    deepseek::{
        AttentionLayout, DraftLayout, EngramHash, EngramProjection, EngramQuery, EngramTable,
        ExpertLayout, ResidualLayout, Rotary,
    },
    fitq::Manifest,
};
use anyhow::{Context, Result, ensure};
use half::{bf16, f16};
use std::{path::PathBuf, sync::Arc};

#[test]
#[ignore = "requires a complete DeepSeek V4.1 Flash 1214 FITQ v2 checkpoint"]
fn deepseek_1214() -> Result<()> {
    let root =
        PathBuf::from(std::env::var_os("AMPWEAVE_FITQ_MODEL").context("set AMPWEAVE_FITQ_MODEL")?);
    let a = Manifest::open(&root)?;
    let m = a.fitq().unwrap();
    let layout = AttentionLayout::open(&root)?;
    layout.validate_weights(&a)?;
    let experts = ExpertLayout::open(&root)?;
    let draft = DraftLayout::inspect_with_attention(&root, &a, &layout)?;
    if let Some(path) = std::env::var_os("AMPWEAVE_DSPARK_DIR") {
        use ampweave_core::{
            ampweave::PAGE,
            deepseek::{CachePool, WindowShape},
            glm5::placement::Budget,
        };
        let donor = DraftLayout::open_external(&root, &PathBuf::from(path))?;
        let d = DraftLayout::inspect_with_attention(&root, &donor, &layout)?;
        ensure!(d.depth == draft.depth && d.weight_bytes < draft.weight_bytes);
        let pool = CachePool::new(524288, PAGE)?;
        let window = WindowShape::new(layout.window, 4, 256, 524288)?;
        let budgets = [Budget {
            available: 64000 << 20,
            fixed: 1536 << 20,
        }; 3];
        let capture = d.capture_after().into_iter().min();
        ensure!(
            layout
                .place_fitq(m, pool, window, PAGE, &budgets, capture)
                .is_err()
        );
        let plan = layout.place_fitq_with_draft(
            m,
            pool,
            window,
            PAGE,
            &budgets,
            capture,
            Some(d.weight_bytes),
        )?;
        ensure!(
            plan.len() == 3
                && plan
                    .last()
                    .unwrap()
                    .stage
                    .layers
                    .contains(&capture.unwrap())
        );
        println!(
            "three-rank external DSpark placement: {:?}",
            plan.iter()
                .map(|r| (&r.stage.layers, r.stage.estimated_bytes))
                .collect::<Vec<_>>()
        );
    }
    let residual = ResidualLayout::open(&root)?;
    Rotary::open(&root)?;
    ensure!(
        draft.depth == 5
            && layout.hidden == residual.hidden()
            && experts.layers == layout.layers.len()
    );
    let tok = ChatTokenizer::load_deepseek41_1214(&root)?;
    ensure!(tok.id(deepseek41::BOS) == Some(0) && tok.id(deepseek41::EOS) == Some(1));
    let tokens = tok
        .encode("One, two, three. Repeat: one, two, three.")?
        .into_iter()
        .map(Some)
        .collect::<Vec<_>>();
    ensure!(tokens.len() > 4);
    let hash = EngramHash::open(&root)?;
    let tables = EngramTable::for_checkpoint(&root, &root, &a)?;
    let mut originals = std::env::var_os("AMPWEAVE_ENGRAM_DIR")
        .map(|path| EngramTable::for_checkpoint(&root, &PathBuf::from(path), &a))
        .transpose()?
        .unwrap_or_default();
    ensure!(tables.len() == 2);
    for table in tables {
        let table = Arc::new(table);
        let g = &table.geometry;
        let proj = EngramProjection::inspect(&root, &a, g.layer)?;
        ensure!(
            hash.columns() * g.width == proj.wkv.input
                && hash.rows_in_layer(g.layer) == Some(g.rows)
        );
        let indices = hash.rows(g.layer, &[], &tokens)?;
        let future = table.prefetch_fp16(std::iter::once(EngramQuery {
            hash: &hash,
            preceding: &[],
            tokens: &tokens,
        }))?;
        let host = table.read_bf16(&indices)?;
        if !originals.is_empty() {
            let original = originals.remove(0);
            ensure!(
                original.geometry.layer == g.layer
                    && original.geometry.rows == g.rows
                    && original.geometry.width == g.width
                    && original.geometry.scale_group != g.scale_group
            );
            let words = original.read_bf16(&indices)?;
            let mut dot = 0.0_f64;
            let mut norms = [0.0_f64; 2];
            for (&l, &r) in host.iter().zip(&words) {
                let x = bf16::from_bits(l).to_f64();
                let y = bf16::from_bits(r).to_f64();
                dot += x * y;
                norms[0] += x * x;
                norms[1] += y * y;
            }
            let cosine = dot / (norms[0] * norms[1]).sqrt();
            println!(
                "layer {}: original FP8 vs packed fq6 lookup cosine {cosine:.7}",
                g.layer
            );
            ensure!(cosine > 0.98, "Engram lookup mismatch");
        }
        let read = future.finish()?;
        ensure!(host.len() == read.len() && read.iter().any(|&w| w & 0x7fff != 0));
        for (&b, &h) in host.iter().zip(&read) {
            ensure!(
                f16::from_bits(h).is_finite()
                    && f16::from_f32(bf16::from_bits(b).to_f32()).to_bits() == h
            );
        }
        let rows = table.read_bf16(&[0, g.rows - 1, 0])?;
        ensure!(rows[..g.width] == rows[2 * g.width..] && table.read_bf16(&[g.rows]).is_err());
        println!(
            "layer {}: {} hashed rows; boundary, duplicate, asynchronous FP16/BF16 checks passed",
            g.layer,
            indices.len()
        );
    }
    println!(
        "{} layers, DSpark{}, {} FITQ records; {}",
        experts.layers,
        draft.depth,
        m.tensors.len(),
        m.meta.weights_sha256
    );
    Ok(())
}
