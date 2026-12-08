use ampweave_core::{
    ampweave::{Checkpoint, check_expert_scales, check_layer_layout, expert_columns},
    model::SnapshotSeal,
};
use anyhow::{Context, Result};
use std::{path::PathBuf, time::Instant};

#[test]
#[ignore = "reads a complete local AmpWeave checkpoint"]
fn validate_full_checkpoint_stream() -> Result<()> {
    let path = PathBuf::from(std::env::var_os("AMPWEAVE_CHECKPOINT").context("checkpoint path")?);
    let start = Instant::now();
    let seal = SnapshotSeal::read(&path.join("snapshot.lock.json"))?;
    let model = Checkpoint::prepare_streaming(&path, &seal)?;
    let shape = model.manifest.experts;
    for &layer in &model.manifest.layers {
        check_layer_layout(&model.archive, layer, shape)?;
    }
    let mut scratch = vec![0; 16 << 20];
    let mut consumed = 0u64;
    let mut tensors = 0;
    model.stream_weights(|name, tensor, input| {
        let bytes = tensor.byte_len();
        let mut remaining = bytes;
        while remaining != 0 {
            let n = remaining.min(scratch.len() as u64) as usize;
            let chunk = &mut scratch[..n];
            input.read_exact(chunk)?;
            if name.ends_with(".mlp.experts.gate_up.columns") {
                expert_columns(chunk, shape.hidden)?;
            } else if name.ends_with(".mlp.experts.gate_up.scale")
                || name.ends_with(".mlp.experts.down.scale")
            {
                check_expert_scales(chunk)?;
            }
            remaining -= n as u64;
        }
        consumed += bytes;
        tensors += 1;
        Ok(())
    })?;
    assert_eq!(consumed, model.manifest.weight_bytes);
    assert_eq!(tensors, model.archive.tensors.len());
    println!(
        "verified {tensors} tensors and {consumed} payload bytes in {:.3} s",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}
