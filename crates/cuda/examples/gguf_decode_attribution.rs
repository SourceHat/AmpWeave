//! Run a synthetic Inkling decode sequence with an optional timing collector.
use ampweave_core::{
    ampweave::PAGE,
    gguf::Archive,
    scheduler::{Batch, ScoreRow, Work},
};
use ampweave_cuda::native::{Gpu, inkling::InklingRunner};
use anyhow::{Context, Result, ensure};
use std::{
    ffi::{CString, c_char, c_int, c_void},
    os::unix::ffi::OsStrExt,
    path::PathBuf,
    time::Instant,
};

unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}

fn batch(start: usize, count: usize, prefill: bool) -> Batch {
    let end = start + count;
    Batch {
        epoch: start as u64,
        items: vec![Work {
            id: 1,
            start_pos: start,
            tokens: (start..end).map(|i| 17 + (i % 29) as u32).collect(),
            pages: (0..end.div_ceil(PAGE) as u32).collect(),
            logits: !prefill,
            prefill,
            save_state: false,
        }],
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let file = PathBuf::from(args.next().context("GGUF file")?);
    let timing = CString::new(args.next().context("timing collector library")?.as_bytes())?;
    let receipt = CString::new(args.next().context("timing receipt path")?.as_bytes())?;
    ensure!(args.next().is_none(), "unexpected argument");

    let gpu = Gpu::open_ampweave(&std::env::var("CUDA_VISIBLE_DEVICES")?)?;
    let archive = Archive::open(&file)?;
    let config = archive.inkling_config()?;
    let eos = config.eos_token_id;
    let mut runner =
        InklingRunner::load_gguf(gpu, archive, config, 8192, 8192, 1, PAGE, None, true)?;
    runner.enable_gpu_greedy()?;
    runner.warmup(eos)?;
    runner.schedule(&[1], &[], &[])?;
    for i in (0..2048).step_by(PAGE) {
        ensure!(runner.forward(&batch(i, PAGE, true))?.is_empty());
    }
    let mut decode = |i| -> Result<()> {
        let rows = runner.score(&batch(i, 1, false), true)?;
        ensure!(matches!(rows.as_slice(), [(1, ScoreRow::Greedy(_))]));
        Ok(())
    };

    // Keep collection out of startup, graph capture and the untimed host prepare path.
    for i in 2048..2052 {
        decode(i)?;
    }
    let timed = |steps: &mut dyn FnMut(usize) -> Result<()>, from| -> Result<f64> {
        let start = Instant::now();
        for i in from..from + 16 {
            steps(i)?;
        }
        Ok(start.elapsed().as_secs_f64())
    };
    let baseline = timed(&mut decode, 2052)?;
    let handle = unsafe { dlopen(timing.as_ptr(), 2) }; // RTLD_NOW
    ensure!(!handle.is_null(), "cannot load timing collector");
    let begin = unsafe { dlsym(handle, c"ampweave_timing_begin".as_ptr()) };
    let end = unsafe { dlsym(handle, c"ampweave_timing_end".as_ptr()) };
    ensure!(
        !begin.is_null() && !end.is_null(),
        "timing collector ABI mismatch"
    );
    let begin: unsafe extern "C" fn() -> c_int = unsafe { std::mem::transmute(begin) };
    let end: unsafe extern "C" fn(*const c_char, f64, f64, c_int) -> c_int =
        unsafe { std::mem::transmute(end) };
    ensure!(unsafe { begin() } == 0, "cannot start CUDA timing");
    let elapsed = timed(&mut decode, 2068);
    let code = unsafe {
        end(
            receipt.as_ptr(),
            baseline,
            elapsed.as_ref().copied().unwrap_or_default(),
            16,
        )
    };
    elapsed?;
    ensure!(
        code == 0 && runner.has_decode_replay(),
        "incomplete CUDA timing"
    );
    Ok(())
}
