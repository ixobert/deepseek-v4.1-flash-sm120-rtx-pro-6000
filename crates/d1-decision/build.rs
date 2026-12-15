//! Builds the native SM 12.0 (`sm_120a`) RTX PRO 2000 decision kernels and links them.

use std::env;
use std::io;
use std::io::Write as _;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let cuda_home = env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".to_string());
    let nvcc = PathBuf::from(&cuda_home).join("bin/nvcc");
    let cuda_inc = PathBuf::from(&cuda_home).join("include");
    let cuda_lib = PathBuf::from(&cuda_home).join("lib64");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));

    println!("cargo:rerun-if-changed=csrc/d1_kernels.h");
    println!("cargo:rerun-if-changed=csrc/d1_kernels.cu");

    let obj = out_dir.join("d1_kernels.o");
    let output = Command::new(&nvcc)
        .args([
            "-c",
            "csrc/d1_kernels.cu",
            "-o",
            obj.to_str().expect("OUT_DIR path is not utf8"),
            "-gencode=arch=compute_120a,code=sm_120a",
            "-O3",
            "-Xptxas=-v",
            "-std=c++20",
            "-Xcompiler",
            "-fPIC,-O3,-mcpu=neoverse-v2",
            "-I",
            "csrc",
            "-I",
            cuda_inc.to_str().expect("CUDA_HOME include path is not utf8"),
        ])
        .output()
        .expect("failed to invoke nvcc for sm_120a");

    if !output.status.success() {
        let _ = writeln!(io::stderr(), "{}", String::from_utf8_lossy(&output.stderr));
        panic!("nvcc failed compiling csrc/d1_kernels.cu for sm_120a");
    }

    let ptxas_report = String::from_utf8_lossy(&output.stderr);
    let _ = std::fs::write(out_dir.join("ptxas_sm120.log"), ptxas_report.as_ref());
    let _ = std::fs::write("/tmp/d1_ptxas_sm120.log", ptxas_report.as_ref());

    let lib_path = out_dir.join("libd1_kernels.a");
    let ar_status = Command::new("ar")
        .arg("crs")
        .arg(&lib_path)
        .arg(&obj)
        .status()
        .expect("failed to invoke ar");
    assert!(ar_status.success(), "ar failed building libd1_kernels.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    println!("cargo:rustc-link-lib=static=d1_kernels");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
