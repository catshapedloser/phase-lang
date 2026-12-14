use std::fs;
use std::process::Command;

#[test]
fn v23_phasec_build_dylib_cli_live_swap_e2e() {
    let phasec = env!("CARGO_BIN_EXE_phasec");
    let tmp = tempfile::tempdir().expect("tempdir");

    let v1_ph = tmp.path().join("v1.ph");
    let v2_ph = tmp.path().join("v2.ph");
    let host_ph = tmp.path().join("host.ph");
    let v1_dylib = tmp.path().join("v1.dylib");
    let v2_dylib = tmp.path().join("v2.dylib");
    let host_bin = tmp.path().join("host_bin");

    fs::write(
        &v1_ph,
        r#"
const PHASE_PLUGIN_VERSION: u32 = 1u32
soa table World { x: f32, v: f32, @cold tag: u64 }
fn phase_plugin_step(w: &mut World, dt: f32, frame: u64) {
  let _f: u64 = frame
  for i in 0usize..w.len {
    w.x[i] = w.x[i] + w.v[i] * dt
  }
}
"#,
    )
    .expect("write v1.ph");

    fs::write(
        &v2_ph,
        r#"
const PHASE_PLUGIN_VERSION: u32 = 2u32
soa table World { x: f32, v: f32, @cold tag: u64 }
fn phase_plugin_step(w: &mut World, dt: f32, frame: u64) {
  let _f: u64 = frame
  for i in 0usize..w.len {
    w.x[i] = w.x[i] + w.v[i] * dt * 4.0f32
    w.tag[i] = w.tag[i] + 100u64
  }
}
"#,
    )
    .expect("write v2.ph");

    fs::write(
        &host_ph,
        format!(
            r#"
soa table World {{ x: f32, v: f32, @cold tag: u64 }}
fn main() -> i32 {{
  region r {{
    let mut w = World::new(32usize) in r
    for i in 0usize..w.len {{
      w.x[i] = 1.0f32
      w.v[i] = 2.0f32
      w.tag[i] = 7u64
    }}
    let h: i64 = hot_reload_open("{}", &w)
    if h < 1i64 {{ return 1i32 }}
    if hot_reload_step(h, &mut w, 1.0f32, 1u64) != 0i32 {{ return 2i32 }}
    if hot_reload_swap(h, "{}") != 0i32 {{ return 3i32 }}
    let swap_us: f64 = hot_reload_last_swap_us(h)
    if hot_reload_step(h, &mut w, 1.0f32, 2u64) != 0i32 {{ return 4i32 }}
    if hot_reload_close(h) != 0i32 {{ return 5i32 }}
    // x[0]: 1.0 + 2.0*1.0 (V1) + 2.0*1.0*4.0 (V2) = 11.0; tag[0]: 7 + 100 = 107
    print_f64(w.x[0] as f64)
    print_i64(w.tag[0] as i64)
    print_f64(swap_us)
  }}
  print_i64(hot_reload_live_allocs())
  0i32
}}
"#,
            v1_dylib.display(),
            v2_dylib.display()
        ),
    )
    .expect("write host.ph");

    for (src, out, is_dylib) in [
        (&v1_ph, &v1_dylib, true),
        (&v2_ph, &v2_dylib, true),
        (&host_ph, &host_bin, false),
    ] {
        let mut cmd = Command::new(phasec);
        cmd.arg("build");
        if is_dylib {
            cmd.arg("--dylib");
        }
        cmd.arg(src).arg("-o").arg(out);
        let res = cmd.output().expect("run phasec build");
        assert!(
            res.status.success(),
            "phasec build failed for {}:\nstdout:\n{}\nstderr:\n{}",
            src.display(),
            String::from_utf8_lossy(&res.stdout),
            String::from_utf8_lossy(&res.stderr)
        );
    }

    let run = Command::new(&host_bin).output().expect("run host_bin");
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        run.status.success(),
        "host_bin failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 4, "unexpected stdout:\n{stdout}");
    let x0: f64 = lines[0].trim().parse().expect("parse x0");
    assert!((x0 - 11.0).abs() < 1e-5, "expected x0=11.0, got {x0}");
    assert_eq!(lines[1].trim(), "107");
    let swap_us: f64 = lines[2].trim().parse().expect("parse swap_us");
    assert!(swap_us < 1000.0, "expected < 1ms swap, got {swap_us} us");
    assert_eq!(lines[3].trim(), "0", "expected 0 live allocs");
}
