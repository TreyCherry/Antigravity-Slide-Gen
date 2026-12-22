use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn collect_object_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_object_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("obj")
            || path.extension().and_then(|e| e.to_str()) == Some("o")
        {
            out.push(path);
        }
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=vendor/stable-diffusion.cpp/src/model_manager.cpp");
    println!("cargo:rerun-if-env-changed=GENSLIDE_VULKAN");
    println!("cargo:rerun-if-env-changed=GENSLIDE_CUDA");
    println!("cargo:rerun-if-env-changed=GENSLIDE_METAL");
    println!("cargo:rerun-if-env-changed=GENSLIDE_NO_AVX2");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let host = env::var("HOST").unwrap_or_default();
    let is_cross_win_gnu = target_os == "windows" && target_env == "gnu" && !host.contains("windows");

    let mut cfg = cmake::Config::new("vendor/stable-diffusion.cpp");
    cfg.generator("Ninja")
        .profile("Release")
        .define("SD_BUILD_EXAMPLES", "OFF")
        .define("SD_WEBP", "OFF")
        .define("SD_WEBM", "OFF")
        .define("SD_BUILD_SHARED_LIBS", "OFF")
        .define("SD_BUILD_SHARED_GGML_LIB", "OFF")
        .define("BUILD_SHARED_LIBS", "OFF")
        .define("GGML_OPENMP", "OFF")
        .define("GGML_NATIVE", "OFF")
        .define("GGML_SSE42", "ON")
        .define("GGML_AVX", "ON");

    if env::var("GENSLIDE_NO_AVX2").is_ok() {
        cfg.define("GGML_AVX2", "OFF")
            .define("GGML_FMA", "OFF")
            .define("GGML_F16C", "OFF");
    } else {
        cfg.define("GGML_AVX2", "ON")
            .define("GGML_FMA", "ON")
            .define("GGML_F16C", "ON");
    }

    let use_vulkan = env::var("GENSLIDE_VULKAN").is_ok();
    let use_cuda = env::var("GENSLIDE_CUDA").is_ok();
    let use_metal = env::var("GENSLIDE_METAL").is_ok();

    if use_vulkan {
        cfg.define("SD_VULKAN", "ON");
    }
    if use_cuda {
        cfg.define("SD_CUDA", "ON");
    }
    if use_metal {
        cfg.define("SD_METAL", "ON");
    }

    if is_cross_win_gnu {
        cfg.define("CMAKE_SYSTEM_NAME", "Windows")
            .define("CMAKE_SYSTEM_PROCESSOR", "x86_64")
            .define("CMAKE_C_COMPILER", "x86_64-w64-mingw32-gcc-posix")
            .define("CMAKE_CXX_COMPILER", "x86_64-w64-mingw32-g++-posix")
            .define("CMAKE_RC_COMPILER", "x86_64-w64-mingw32-windres")
            .define("CMAKE_C_COMPILER_WORKS", "1")
            .define("CMAKE_CXX_COMPILER_WORKS", "1");
    }

    let dst = cfg.build();
    let build_dir = dst.join("build");

    // Archive object libraries (onig + sd-utf8proc) that CMake doesn't pack into libstable-diffusion.a
    let mut obj_files = Vec::new();
    collect_object_files(&build_dir.join("thirdparty/CMakeFiles/onig.dir"), &mut obj_files);
    collect_object_files(
        &build_dir.join("thirdparty/CMakeFiles/sd-utf8proc.dir"),
        &mut obj_files,
    );

    if !obj_files.is_empty() {
        let lib_dir = dst.join("lib");
        let _ = std::fs::create_dir_all(&lib_dir);
        let extra_archive = lib_dir.join("libgenslide_sd_deps.a");
        let _ = std::fs::remove_file(&extra_archive);

        let ar_tool = if is_cross_win_gnu {
            "x86_64-w64-mingw32-ar"
        } else {
            "ar"
        };
        let status = Command::new(ar_tool)
            .arg("crs")
            .arg(&extra_archive)
            .args(&obj_files)
            .status()
            .expect("failed to archive onig/utf8proc object files");
        assert!(status.success(), "ar failed while creating libgenslide_sd_deps.a");
    }

    let lib_dir = dst.join("lib");
    // On Windows/MinGW, ggml clears the `lib` prefix (producing ggml.a instead of libggml.a).
    // Copy to lib<name>.a so rustc's `-lstatic=ggml*` finds them cleanly.
    for name in ["ggml", "ggml-cpu", "ggml-base", "ggml-vulkan", "ggml-cuda", "ggml-metal"] {
        let plain = lib_dir.join(format!("{name}.a"));
        let prefixed = lib_dir.join(format!("lib{name}.a"));
        if plain.exists() && !prefixed.exists() {
            let _ = std::fs::copy(&plain, &prefixed);
        }
    }

    // Search paths for static libraries produced by CMake
    for rel in [
        "lib",
        "lib64",
        "build",
        "build/ggml/src",
        "build/ggml/src/ggml-vulkan",
        "build/ggml/src/ggml-cuda",
        "build/ggml/src/ggml-metal",
    ] {
        let p = dst.join(rel);
        if p.exists() {
            println!("cargo:rustc-link-search=native={}", p.display());
        }
    }

    println!("cargo:rustc-link-lib=static=stable-diffusion");
    if !obj_files.is_empty() {
        println!("cargo:rustc-link-lib=static=genslide_sd_deps");
    }
    println!("cargo:rustc-link-lib=static=ggml");
    println!("cargo:rustc-link-lib=static=ggml-cpu");
    if use_vulkan {
        println!("cargo:rustc-link-lib=static=ggml-vulkan");
    }
    if use_cuda {
        println!("cargo:rustc-link-lib=static=ggml-cuda");
    }
    if use_metal {
        println!("cargo:rustc-link-lib=static=ggml-metal");
    }
    println!("cargo:rustc-link-lib=static=ggml-base");

    // Platform C++ / threading runtime linking
    if target_os == "windows" {
        if target_env == "gnu" {
            // Statically link C++ & winpthread runtimes so genslide.exe needs zero MinGW DLLs,
            // then re-supply MinGW/CRT libs so libstdc++.a resolves locale/CRT symbols cleanly.
            println!("cargo:rustc-link-arg=-Wl,-Bstatic");
            println!("cargo:rustc-link-arg=-lstdc++");
            println!("cargo:rustc-link-arg=-lwinpthread");
            println!("cargo:rustc-link-arg=-Wl,-Bdynamic");
            println!("cargo:rustc-link-arg=-lmingwex");
            println!("cargo:rustc-link-arg=-lmsvcrt");
            println!("cargo:rustc-link-arg=-lkernel32");
        }
        if use_vulkan {
            println!("cargo:rustc-link-lib=vulkan-1");
        }
    } else if target_os == "macos" {
        println!("cargo:rustc-link-lib=c++");
        if use_metal {
            println!("cargo:rustc-link-lib=framework=Metal");
            println!("cargo:rustc-link-lib=framework=Foundation");
            println!("cargo:rustc-link-lib=framework=Accelerate");
        }
    } else {
        println!("cargo:rustc-link-lib=stdc++");
        println!("cargo:rustc-link-lib=pthread");
        println!("cargo:rustc-link-lib=m");
        if use_vulkan {
            println!("cargo:rustc-link-lib=vulkan");
        }
    }
}
