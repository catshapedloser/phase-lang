use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn phasec_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_phasec"))
}

#[test]
fn test_phasec_stage3_opt3_sme2_gcd_and_metal_linking() {
    let phasec = phasec_bin();
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. CPU SME2 + GCD program (no #gpu -> must NOT link Metal.framework)
    let cpu_ph = tmp.path().join("cpu_sme2.ph");
    fs::write(
        &cpu_ph,
        r#"
#tile(32, 32)
pub fn gemm_bias_relu(
  a: &[f32], b: &[f32], bias: &[f32], c: &mut [f32],
  m: usize, n: usize, k: usize
)
  requires a.len == m * k && b.len == k * n && bias.len == n && c.len == m * n
{
  par for i in 0..m {
    for j in 0..n {
      let mut acc = 0.0f32
      for p in 0..k {
        acc += a[i * k + p] * b[p * n + j]
      }
      let z = acc + bias[j]
      c[i * n + j] = if z > 0.0f32 { z } else { 0.0f32 }
    }
  }
}

pub fn sum_c(c: &[f32]) -> f64 {
  par reduce(+, 0.0) for i in 0..c.len { c[i] as f64 }
}

pub fn main() {
  region r {
    let m: usize = 64
    let n: usize = 64
    let k: usize = 64
    let a = alloc<f32>(m * k) in r
    let b = alloc<f32>(k * n) in r
    let bias = alloc<f32>(n) in r
    let c = alloc<f32>(m * n) in r
    for i in 0..(m * k) { a[i] = 0.5f32 }
    for i in 0..(k * n) { b[i] = 1.0f32 }
    for j in 0..n { bias[j] = 2.0f32 }
    gemm_bias_relu(a, b, bias, c, m, n, k)
    let s = sum_c(c)
    // 64 * 0.5 * 1.0 + 2.0 = 34.0 per elem -> 4096 * 34 = 139264
    assert abs(s - 139264.0) < 1e-4
    print_f64(s)
  }
}
"#,
    )
    .unwrap();

    let cpu_bin = tmp.path().join("cpu_sme2_bin");
    let st = Command::new(&phasec)
        .args([
            "build",
            cpu_ph.to_str().unwrap(),
            "-o",
            cpu_bin.to_str().unwrap(),
            "--opt-level",
            "3",
        ])
        .output()
        .unwrap();
    assert!(st.status.success(), "stderr={}", String::from_utf8_lossy(&st.stderr));

    let run_cpu = Command::new(&cpu_bin).output().unwrap();
    assert!(run_cpu.status.success());
    assert_eq!(String::from_utf8_lossy(&run_cpu.stdout).trim(), "139264");

    let otool_cpu = Command::new("otool")
        .args(["-L", cpu_bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!String::from_utf8_lossy(&otool_cpu.stdout).contains("Metal.framework"));

    if std::env::var("PHASE_RUN_MACOS_LEAKS").as_deref() == Ok("1") {
        let leaks_cpu = Command::new("leaks")
            .args(["--atExit", "--", cpu_bin.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            String::from_utf8_lossy(&leaks_cpu.stdout).contains("0 leaks for 0 total leaked bytes")
        );
    }

    // Sanitized CPU build + run
    let san_cpu = Command::new(&phasec)
        .args(["run", cpu_ph.to_str().unwrap(), "--sanitize"])
        .output()
        .unwrap();
    assert!(
        san_cpu.status.success(),
        "sanitized cpu stderr={}",
        String::from_utf8_lossy(&san_cpu.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&san_cpu.stdout).trim(), "139264");

    // 2. #gpu Metal program (must link Metal.framework + pass sanitize + 0 leaks)
    let gpu_ph = tmp.path().join("gpu_metal.ph");
    fs::write(
        &gpu_ph,
        r#"
#gpu
#tile(64, 64)
pub fn matmul_gpu(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize)
  requires a.len == m * k && b.len == k * n && c.len == m * n
{
  par for i in 0..m {
    for j in 0..n {
      let mut acc = 0.0f32
      for p in 0..k {
        acc += a[i * k + p] * b[p * n + j]
      }
      c[i * n + j] = acc
    }
  }
}

pub fn main() {
  region r {
    let m: usize = 32
    let n: usize = 32
    let k: usize = 32
    let a = alloc<f32>(m * k) in r
    let b = alloc<f32>(k * n) in r
    let c = alloc<f32>(m * n) in r
    for i in 0..(m * k) { a[i] = 1.0f32 }
    for i in 0..(k * n) { b[i] = 2.0f32 }
    matmul_gpu(a, b, c, m, n, k)
    assert abs((c[0] - 64.0f32) as f64) < 1e-4
    print_f64(c[0] as f64)
  }
}
"#,
    )
    .unwrap();

    let gpu_bin = tmp.path().join("gpu_metal_bin");
    let st_g = Command::new(&phasec)
        .args([
            "build",
            gpu_ph.to_str().unwrap(),
            "-o",
            gpu_bin.to_str().unwrap(),
            "--opt-level",
            "3",
        ])
        .output()
        .unwrap();
    assert!(st_g.status.success(), "stderr={}", String::from_utf8_lossy(&st_g.stderr));

    let otool_gpu = Command::new("otool")
        .args(["-L", gpu_bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&otool_gpu.stdout).contains("Metal.framework"));

    let run_gpu = Command::new(&gpu_bin).output().unwrap();
    assert!(
        run_gpu.status.success(),
        "gpu run failed: {}",
        String::from_utf8_lossy(&run_gpu.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run_gpu.stdout).trim(), "64");

    if std::env::var("PHASE_RUN_MACOS_LEAKS").as_deref() == Ok("1") {
        let leaks_gpu = Command::new("leaks")
            .args(["--atExit", "--", gpu_bin.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            String::from_utf8_lossy(&leaks_gpu.stdout).contains("0 leaks for 0 total leaked bytes"),
            "gpu leaks={}",
            String::from_utf8_lossy(&leaks_gpu.stdout)
        );
    }

    let san_gpu = Command::new(&phasec)
        .args(["run", gpu_ph.to_str().unwrap(), "--sanitize"])
        .output()
        .unwrap();
    assert!(
        san_gpu.status.success(),
        "sanitized gpu stderr={}",
        String::from_utf8_lossy(&san_gpu.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&san_gpu.stdout).trim(), "64");
}
