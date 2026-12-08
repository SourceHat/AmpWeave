//! Verify each adjacent peer link in the managed order.
use ampweave_cuda::native::glm5::runner::verify_peers;
use anyhow::{Context, Result, ensure};

fn main() -> Result<()> {
    let visible =
        std::env::var("CUDA_VISIBLE_DEVICES").context("admitted GPU UUIDs are required")?;
    let devices = visible.split(',').map(str::to_owned).collect::<Vec<_>>();
    ensure!(
        devices.iter().all(|u| u.starts_with("GPU-")),
        "expected admitted GPU UUIDs"
    );
    verify_peers(&devices)?;
    println!("{{\"pass\":true,\"verified_edges\":{}}}", devices.len() - 1);
    Ok(())
}
