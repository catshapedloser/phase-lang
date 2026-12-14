use std::fs;
use std::path::PathBuf;
use std::process::Command;

use phase_graph::decode_binary;

fn phasec_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_phasec"))
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

#[test]
fn test_phasec_cli_subcommands_end_to_end() {
    let phasec = phasec_bin();
    let root = repo_root();
    let ex1 = root.join("examples/stage2/01_compute_matmul_dot.ph");
    let ex2 = root.join("examples/stage2/02_c_ffi.ph");
    let ex2_c = root.join("examples/stage2/02_c_ffi_helper.c");
    let ex3 = root.join("examples/stage2/03_regions_early_exit_qreg.ph");
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. phasec check
    let st = Command::new(&phasec)
        .args(["check", ex1.to_str().unwrap()])
        .status()
        .expect("phasec check");
    assert!(st.success());

    // 2. phasec emit-graph json & phir
    let g_json = tmp.path().join("ex1.json");
    let g_phir = tmp.path().join("ex1.phir");
    assert!(Command::new(&phasec)
        .args([
            "emit-graph",
            ex1.to_str().unwrap(),
            "--format",
            "json",
            "-o",
            g_json.to_str().unwrap(),
        ])
        .status()
        .unwrap()
        .success());
    assert!(fs::read_to_string(&g_json).unwrap().contains("\"nodes\""));

    assert!(Command::new(&phasec)
        .args([
            "emit-graph",
            ex1.to_str().unwrap(),
            "--format",
            "phir",
            "-o",
            g_phir.to_str().unwrap(),
        ])
        .status()
        .unwrap()
        .success());
    let phir_bytes = fs::read(&g_phir).unwrap();
    assert_eq!(&phir_bytes[..4], b"PHIR");
    decode_binary(&phir_bytes).expect("decode_binary");

    // 3. phasec emit-ir for native, x86_64, wasm32, nvptx64
    for tgt in ["native", "x86_64", "wasm32", "nvptx64"] {
        let ll = tmp.path().join(format!("ex1_{tgt}.ll"));
        assert!(Command::new(&phasec)
            .args([
                "emit-ir",
                ex1.to_str().unwrap(),
                "--target",
                tgt,
                "-o",
                ll.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success());
        assert!(ll.exists());
    }

    // 4. phasec build + run with --sanitize and --link-c
    let bin2 = tmp.path().join("ex2_san");
    assert!(Command::new(&phasec)
        .args([
            "build",
            ex2.to_str().unwrap(),
            "-o",
            bin2.to_str().unwrap(),
            "--sanitize",
            "--link-c",
            ex2_c.to_str().unwrap(),
        ])
        .status()
        .unwrap()
        .success());
    let run2 = Command::new(&bin2).output().unwrap();
    assert!(run2.status.success());
    assert_eq!(
        String::from_utf8_lossy(&run2.stdout).lines().collect::<Vec<_>>(),
        vec!["42", "30"]
    );

    // 5. phasec run on ex3
    let run3 = Command::new(&phasec)
        .args(["run", ex3.to_str().unwrap(), "--sanitize"])
        .output()
        .unwrap();
    assert!(run3.status.success());
    let lines: Vec<String> = String::from_utf8_lossy(&run3.stdout)
        .lines()
        .map(ToString::to_string)
        .collect();
    assert_eq!(lines[0], "9");
    assert_eq!(lines[1], "13");

    // 6. phasec check rejects QPair clone_via_closure, BoxPair partial-move closure, and >64B Copy closure outside region
    let qpair_ph = tmp.path().join("bad_qpair.ph");
    fs::write(
        &qpair_ph,
        "lin struct QPair { a: qbit, b: qbit }\nfn bad(p: QPair) -> (bool, bool, bool) {\n  let q1 = p.a\n  let f = || (measure(p.a), measure(p.b))\n  let (r1, r2) = f()\n  (measure(q1), r1, r2)\n}\n",
    )
    .unwrap();
    let out_q = Command::new(&phasec)
        .args(["check", qpair_ph.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!out_q.status.success());
    assert!(
        String::from_utf8_lossy(&out_q.stderr).contains("E_USE_AFTER_MOVE"),
        "stderr={}",
        String::from_utf8_lossy(&out_q.stderr)
    );

    let boxpair_ph = tmp.path().join("bad_boxpair.ph");
    fs::write(
        &boxpair_ph,
        "struct BoxPair { a: tensor<f64>[4], b: i64 }\nfn bad(bp: BoxPair) -> i64 {\n  let t = bp.a\n  let f = || bp.b\n  drop(t)\n  f()\n}\n",
    )
    .unwrap();
    let out_b = Command::new(&phasec)
        .args(["check", boxpair_ph.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!out_b.status.success());
    assert!(
        String::from_utf8_lossy(&out_b.stderr).contains("E_USE_AFTER_MOVE"),
        "stderr={}",
        String::from_utf8_lossy(&out_b.stderr)
    );

    let copy9_ph = tmp.path().join("bad_copy9.ph");
    fs::write(
        &copy9_ph,
        "fn bad(x1: i64, x2: i64, x3: i64, x4: i64, x5: i64, x6: i64, x7: i64, x8: i64, x9: i64) -> i64 {\n  let f = || x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9\n  f()\n}\n",
    )
    .unwrap();
    let out_c = Command::new(&phasec)
        .args(["check", copy9_ph.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!out_c.status.success());
    assert!(
        String::from_utf8_lossy(&out_c.stderr).contains("E_HIDDEN_ALLOC"),
        "stderr={}",
        String::from_utf8_lossy(&out_c.stderr)
    );
}
