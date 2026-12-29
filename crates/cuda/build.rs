use std::{env, ffi::OsString, path::PathBuf, process::Command};

fn build_setting(suffix: &str) -> Option<OsString> {
    let key = format!("AMPWEAVE_{suffix}");
    let legacy = format!("MESHIFY_{suffix}");
    println!("cargo:rerun-if-env-changed={key}");
    println!("cargo:rerun-if-env-changed={legacy}");
    env::var_os(key).or_else(|| env::var_os(legacy))
}

fn main() {
    if env::var_os("CARGO_FEATURE_NATIVE").is_none() {
        return;
    }
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap())
        .join("../..")
        .canonicalize()
        .unwrap();
    let cuda = build_setting("CUDA_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/usr/local/cuda-13.1"));
    let deps = build_setting("NATIVE_DEPS")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join(".work/native-input"));
    let flash_deps = build_setting("REFERENCE_FLASH_DEPS").map(PathBuf::from);
    let flash = flash_deps.as_ref().unwrap_or(&deps);
    println!("cargo:rustc-check-cfg=cfg(ampweave_reference_flash)");
    println!("cargo:rustc-check-cfg=cfg(ampweave_reference_efficient)");
    if flash
        .join("reference-flash/flash_fwd_launch_template.h")
        .is_file()
    {
        println!("cargo:rustc-cfg=ampweave_reference_flash");
        if flash.join("reference-efficient/ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h").is_file() {
            println!("cargo:rustc-cfg=ampweave_reference_efficient");
        }
    }
    if let Some(flash) = &flash_deps {
        println!("cargo:rerun-if-changed={}", flash.display());
    }
    let comfy_deps = build_setting("COMFY_INT8_DEPS").map(PathBuf::from);
    let comfy = comfy_deps.as_ref().unwrap_or(&deps);
    println!("cargo:rustc-check-cfg=cfg(ampweave_comfy_int8)");
    if comfy.join("comfy-int8/sage_attn_launcher.cu").is_file() {
        println!("cargo:rustc-cfg=ampweave_comfy_int8");
    }
    if let Some(comfy) = &comfy_deps {
        println!("cargo:rerun-if-changed={}", comfy.display());
    }
    let inkling_archs =
        env::var("AMPWEAVE_INKLING_CUDA_ARCHS").unwrap_or_else(|_| "80;86;120".into());
    println!("cargo:rerun-if-env-changed=AMPWEAVE_INKLING_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=AMPWEAVE_Q8_PREFILL");
    let q8_prefill = env::var("AMPWEAVE_Q8_PREFILL").unwrap_or_else(|_| "auto".into());
    assert!(
        matches!(q8_prefill.as_str(), "auto" | "legacy" | "register-padded"),
        "AMPWEAVE_Q8_PREFILL must be auto, legacy, or register-padded",
    );
    let inkling_real = inkling_archs
        .split(';')
        .map(|arch| {
            let arch: u32 = arch.parse().expect("expected a numeric CUDA architecture");
            assert!(arch >= 80, "Inkling requires Ampere or newer CUDA kernels");
            format!("{arch}-real")
        })
        .collect::<Vec<_>>()
        .join(";");
    println!("cargo:rustc-env=AMPWEAVE_INKLING_CUDA_ARCHS={inkling_archs}");
    println!("cargo:rerun-if-changed={}", root.join("native").display());
    // Cargo does not reliably recurse into directory timestamps; list the
    // translation units so CUDA edits always rebuild the native archive.
    for source in [
        "native/mistral5_gpu.cu",
        "native/mistral5_prefill.cuh",
        "native/gguf.cu",
        "native/fitq.cu",
        "native/fitq_mma.cuh",
        "native/fitq_decode.cuh",
        "native/CMakeLists.txt",
        "native/cuda_glibc_compat.h",
        "native/abi.h",
    ] {
        println!("cargo:rerun-if-changed={}", root.join(source).display());
    }
    println!("cargo:rerun-if-changed={}", deps.display());
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("native");
    let jobs = build_setting("BUILD_JOBS").unwrap_or_else(|| "4".into());
    let ok = Command::new("cmake")
        .arg("-S")
        .arg(root.join("native"))
        .arg("-B")
        .arg(&out)
        .arg("-DCMAKE_BUILD_TYPE=Release")
        .arg(format!(
            "-DCMAKE_CUDA_COMPILER={}",
            cuda.join("bin/nvcc").display()
        ))
        .arg(format!("-DAMPWEAVE_NATIVE_DEPS={}", deps.display()))
        .arg(format!(
            "-DAMPWEAVE_REFERENCE_FLASH_DEPS={}",
            flash.display()
        ))
        .arg(format!("-DAMPWEAVE_COMFY_INT8_DEPS={}", comfy.display()))
        .arg(format!("-DAMPWEAVE_INKLING_CUDA_ARCHS={inkling_real}"))
        .arg(format!("-DAMPWEAVE_Q8_PREFILL={q8_prefill}"))
        .status()
        .expect("cmake configure");
    assert!(ok.success(), "native CUDA configuration failed");
    let ok = Command::new("cmake")
        .arg("--build")
        .arg(&out)
        .arg("--parallel")
        .arg(jobs)
        .status()
        .expect("cmake build");
    assert!(ok.success(), "native CUDA build failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!(
        "cargo:rustc-link-search=native={}",
        cuda.join("lib64").display()
    );
    for name in [
        "static=ampweave_native",
        "static=cudart_static",
        "dylib=cublas",
        "dylib=cublasLt",
        "dylib=stdc++",
    ] {
        println!("cargo:rustc-link-lib={name}");
    }
}
