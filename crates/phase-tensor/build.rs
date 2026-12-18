use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let runtime_dir = manifest_dir.join("../../runtime");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));

    let c_files = ["phase_rt.c", "phase_sme2.c", "phase_tensor_rt.c"];
    for f in &c_files {
        println!("cargo:rerun-if-changed={}", runtime_dir.join(f).display());
    }
    println!(
        "cargo:rerun-if-changed={}",
        runtime_dir.join("phase_rt.h").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        runtime_dir.join("phase_tensor_rt.h").display()
    );

    let mut objs = Vec::new();
    for f in &c_files {
        let src = runtime_dir.join(f);
        let obj = out_dir.join(format!("{}.o", f.trim_end_matches(".c")));
        let status = Command::new("clang")
            .arg("-std=c11")
            .arg("-O3")
            .arg(if cfg!(target_arch = "aarch64") { "-mcpu=native" } else { "-march=native" })
            .arg("-Wall")
            .arg("-Wextra")
            .arg("-Werror")
            .arg("-Wno-unknown-warning-option")
            .arg("-Wno-invalid-feature-combination")
            .arg("-I")
            .arg(&runtime_dir)
            .arg("-c")
            .arg(&src)
            .arg("-o")
            .arg(&obj)
            .status()
            .expect("failed to invoke clang");
        assert!(status.success(), "clang failed compiling {}", src.display());
        objs.push(obj);
    }

    let archive = out_dir.join("libphase_tensor_rt.a");
    let _ = std::fs::remove_file(&archive);
    let mut ar_cmd = Command::new("ar");
    ar_cmd.arg("rcs").arg(&archive);
    for obj in &objs {
        ar_cmd.arg(obj);
    }
    let ar_status = ar_cmd.status().expect("failed to invoke ar");
    assert!(ar_status.success(), "ar failed creating static library");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=phase_tensor_rt");
    println!("cargo:rustc-link-lib=m");
    if cfg!(target_os = "linux") {
        println!("cargo:rustc-link-lib=pthread");
    }

    // Link clang runtime for SME2 helper symbols (__arm_tpidr2_save / __arm_sme_state)
    if let Ok(out) = Command::new("clang").arg("--print-resource-dir").output() {
        if out.status.success() {
            let res_dir = String::from_utf8_lossy(&out.stdout).trim().to_string();
            let darwin_dir = PathBuf::from(res_dir).join("lib").join("darwin");
            if darwin_dir.join("libclang_rt.osx.a").exists() {
                println!("cargo:rustc-link-search=native={}", darwin_dir.display());
                println!("cargo:rustc-link-lib=static=clang_rt.osx");
            }
        }
    }
}
