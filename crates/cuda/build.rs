use std::{env, path::PathBuf, process::Command};

fn main() {
    if env::var_os("CARGO_FEATURE_NATIVE").is_none() {
        return;
    }
    for key in [
        "MESHIFY_CUDA_ROOT",
        "MESHIFY_NATIVE_DEPS",
        "MESHIFY_BUILD_JOBS",
    ] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap())
        .join("../..")
        .canonicalize()
        .unwrap();
    let cuda = env::var_os("MESHIFY_CUDA_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/usr/local/cuda-13.1"));
    let deps = env::var_os("MESHIFY_NATIVE_DEPS")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join(".work/native-input"));
    println!("cargo:rerun-if-changed={}", root.join("native").display());
    println!("cargo:rerun-if-changed={}", deps.display());
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("native");
    let jobs = env::var("MESHIFY_BUILD_JOBS").unwrap_or_else(|_| "4".to_owned());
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
        .arg(format!("-DMESHIFY_NATIVE_DEPS={}", deps.display()))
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
        "static=meshify_native",
        "static=cudart_static",
        "dylib=cublas",
        "dylib=stdc++",
    ] {
        println!("cargo:rustc-link-lib={name}");
    }
}
