//! Build script for the native SM120 (`sm_120a`) CUDA kernels.
//!
//! Compiles dirty `.cu` units in parallel with `nvcc -gencode=arch=compute_120a,code=sm_120a`
//! (skipping unchanged units via content hash of the `.cu` + shared headers so single-kernel edits
//! rebuild in seconds), archives the objs into `libds_kernels.a`, and links CUDA libraries.
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn fnv1a_128(chunks: &[&[u8]]) -> u128 {
    let mut h: u128 = 0x6c62272e07bb0142_62b821756295c58d;
    for chunk in chunks {
        for &b in *chunk {
            h ^= u128::from(b);
            h = h.wrapping_mul(0x0000000001000000_000000000000013b);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x0000000001000000_000000000000013b);
    }
    h
}

fn main() {
    let cuda_home = env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".to_string());
    let nvcc = PathBuf::from(&cuda_home).join("bin/nvcc");
    let cuda_inc = PathBuf::from(&cuda_home).join("include");
    let cuda_lib = PathBuf::from(&cuda_home).join("lib64");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));

    let cu_files = [
        "csrc/ds_norm_rope.cu",
        "csrc/ds_quant_gemm.cu",
        "csrc/ds_attention.cu",
        "csrc/ds_moe.cu",
        "csrc/ds_cublaslt.cu",
        "csrc/ds_megakernel.cu",
        "csrc/ds_vision.cu",
        "csrc/ds_p2p.cu",
        "csrc/ds_engram_gpu.cu",
    ];

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=csrc/ds_kernels.h");
    println!("cargo:rerun-if-changed=csrc/ds_common.cuh");
    for f in &cu_files {
        println!("cargo:rerun-if-changed={f}");
    }

    let hdr_k = fs::read("csrc/ds_kernels.h").expect("read ds_kernels.h");
    let hdr_c = fs::read("csrc/ds_common.cuh").expect("read ds_common.cuh");
    let build_src = fs::read("build.rs").expect("read build.rs");

    let results: Vec<(PathBuf, String)> = std::thread::scope(|s| {
        let handles: Vec<_> = cu_files
            .iter()
            .map(|&f| {
                let nvcc = &nvcc;
                let cuda_inc = &cuda_inc;
                let out_dir = &out_dir;
                let hdr_k = &hdr_k;
                let hdr_c = &hdr_c;
                let build_src = &build_src;
                s.spawn(move || {
                    let stem = PathBuf::from(f)
                        .file_stem()
                        .expect("a `.cu` source always has a file stem")
                        .to_string_lossy()
                        .to_string();
                    let obj = out_dir.join(format!("{stem}.o"));
                    let hash_file = out_dir.join(format!("{stem}.fnv128"));
                    let ptx_file = out_dir.join(format!("{stem}.ptxas"));

                    let cu_bytes = fs::read(f).unwrap_or_else(|e| panic!("read {f}: {e}"));
                    let digest = format!(
                        "{:032x}",
                        fnv1a_128(&[&cu_bytes, hdr_k, hdr_c, build_src])
                    );

                    if obj.exists()
                        && fs::read_to_string(&hash_file)
                            .map(|prev| prev.trim() == digest)
                            .unwrap_or(false)
                    {
                        let cached = fs::read_to_string(&ptx_file).unwrap_or_default();
                        return (obj, format!("=== {f} (cached) ===\n{cached}"));
                    }

                    let output = Command::new(nvcc)
                        .args([
                            "-c",
                            f,
                            "-o",
                            obj.to_str().expect("output objs live in a UTF-8 path"),
                            "-gencode=arch=compute_120a,code=sm_120a",
                            "-O3",
                            "--use_fast_math",
                            "-Xptxas=-v",
                            "-std=c++20",
                            "-Xcompiler",
                            "-fPIC,-O3,-march=native",
                            "-I",
                            "csrc",
                            "-I",
                            cuda_inc.to_str().expect("the CUDA include dir is a UTF-8 path"),
                        ])
                        .output()
                        .expect("failed to invoke nvcc");
                    if !output.status.success() {
                        eprintln!("{}", String::from_utf8_lossy(&output.stderr));
                        panic!("nvcc failed compiling {f}");
                    }
                    let report = String::from_utf8_lossy(&output.stderr).into_owned();
                    let _ = fs::write(&ptx_file, &report);
                    let _ = fs::write(&hash_file, &digest);
                    (obj, format!("=== {f} ===\n{report}"))
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("nvcc worker thread panicked"))
            .collect()
    });

    let mut objs = Vec::with_capacity(results.len());
    let mut ptxas_report = String::new();
    for (obj, rep) in results {
        objs.push(obj);
        let _ = writeln!(&mut ptxas_report, "{rep}");
    }
    let _ = fs::write(out_dir.join("ptxas_sm120.log"), &ptxas_report);
    let _ = fs::write("/tmp/ds_ptxas_sm120.log", &ptxas_report);

    let lib_path = out_dir.join("libds_kernels.a");
    let mut ar = Command::new("ar");
    ar.arg("crs").arg(&lib_path);
    for obj in &objs {
        ar.arg(obj);
    }
    let ar_status = ar.status().expect("failed to invoke ar");
    assert!(ar_status.success(), "ar failed building libds_kernels.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    println!("cargo:rustc-link-lib=static=ds_kernels");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
