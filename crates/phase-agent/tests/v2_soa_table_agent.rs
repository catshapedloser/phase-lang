use phase_agent::fmt::format_source;
use phase_agent::verify::verify_program;
use phase_graph::{
    ast_to_graph_with_hir, decode_binary, decode_json, encode_binary, encode_json, graph_to_ast,
    NodeKind, TypeKind,
};
use phase_hir::check_program;
use phase_lexer::tokenize;
use phase_parser::parse_program;

#[test]
fn soa_table_graph_ir_roundtrip_fmt_and_verify() {
    let src = r#"
soa table Particles {
  x: f32,
  y: f32,
  @cold id: u64,
}

fn main() -> i32 {
  let n: usize = 64usize
  region r {
    let mut p = Particles::new(n) in r
    for i in 0usize..p.len {
      p.x[i] = i as f32
      p.y[i] = p.x[i] * 2.0f32
      p.id[i] = i as u64
    }
  }
  0i32
}
"#;

    // 1. Formatter idempotency
    let f1 = format_source(src).expect("fmt 1");
    let f2 = format_source(&f1).expect("fmt 2");
    assert_eq!(
        f1, f2,
        "phasec fmt must be idempotent on soa table + @cold + in region"
    );
    assert!(f1.contains("soa table Particles"));
    assert!(f1.contains("@cold id: u64"));
    assert!(f1.contains("Particles::new(n) in r"));

    // 2. Graph IR 1-to-1 canonical node + cold flag + binary `.phir` & JSON & AST roundtrip
    let toks = tokenize(0, &f1).expect("lex");
    let prog = parse_program(&toks).expect("parse");
    let hir = check_program(&prog).expect("hir");
    let graph = ast_to_graph_with_hir(&prog, Some(&hir), "particles.ph");
    assert!(
        graph.nodes.iter().any(|n| n.kind == NodeKind::SoaTableDecl),
        "Graph IR must contain canonical SoaTableDecl node"
    );
    assert!(
        graph
            .nodes
            .iter()
            .any(|n| n.kind == NodeKind::FieldDecl && (n.flags & 2) != 0),
        "Graph IR must preserve @cold flag bit (bit 1) on FieldDecl"
    );
    assert!(
        graph
            .nodes
            .iter()
            .any(|n| n.kind == NodeKind::Call && n.aux_str.is_some()),
        "Graph IR must preserve `in region` aux_str on Call"
    );

    let bytes = encode_binary(&graph).expect("encode .phir");
    let decoded = decode_binary(&bytes).expect("decode .phir");
    assert_eq!(graph, decoded, ".phir binary roundtrip mismatch for soa table");

    let json = encode_json(&graph).expect("json encode");
    let decoded_json = decode_json(&json).expect("json decode");
    assert_eq!(graph, decoded_json, "JSON roundtrip mismatch for soa table");

    let round_ast = graph_to_ast(&decoded).expect("graph_to_ast");
    let has_cold_field = round_ast.items.iter().any(|it| {
        if let phase_ast::ItemBody::SoaTable(s) = &it.body {
            s.name == "Particles" && s.fields.iter().any(|f| f.name == "id" && f.is_cold)
        } else {
            false
        }
    });
    assert!(has_cold_field, "graph_to_ast must roundtrip @cold field on Particles");
    let round_hir = check_program(&round_ast).expect("hir on roundtripped AST");
    let round_graph = ast_to_graph_with_hir(&round_ast, Some(&round_hir), "particles.ph");
    assert_eq!(
        graph.nodes.len(),
        round_graph.nodes.len(),
        "AST -> GraphIR -> AST -> GraphIR must preserve exact node count"
    );

    // 3. Static verifier elides inner-loop bounds checks on `p.x[i]`, `p.y[i]`, `p.id[i]`
    let vrep = verify_program(&f1).expect("verify_program");
    assert!(vrep.ok, "verify_program must succeed");
    assert!(
        vrep.elided_bounds_checks.len() >= 4,
        "expected >= 4 elided bounds checks on soa columns, got {:?}",
        vrep.elided_bounds_checks
    );
}

#[test]
fn quantized_t2_b1_graph_ir_types_roundtrip() {
    let src = r#"
fn touch_quant(a: t2, b: b1) -> i32 {
  let _x = a
  let _y = b
  0i32
}

fn main() -> i32 {
  let w_t2 = tensor<t2>[16usize, 32usize](7u64)
  let w_b1 = tensor<b1>[16usize, 32usize](9u64)
  let _r = w_t2.rows() + w_b1.cols()
  0i32
}
"#;
    let f1 = format_source(src).expect("fmt 1");
    let f2 = format_source(&f1).expect("fmt 2");
    assert_eq!(f1, f2);

    let toks = tokenize(0, &f1).expect("lex");
    let prog = parse_program(&toks).expect("parse");
    let hir = check_program(&prog).expect("hir");
    let graph = ast_to_graph_with_hir(&prog, Some(&hir), "quant.ph");
    assert!(
        graph.types.iter().any(|t| t.kind == TypeKind::Trit2),
        "Graph IR must encode TypeKind::Trit2"
    );
    assert!(
        graph.types.iter().any(|t| t.kind == TypeKind::Bit1),
        "Graph IR must encode TypeKind::Bit1"
    );
    let bytes = encode_binary(&graph).expect("encode .phir");
    let decoded = decode_binary(&bytes).expect("decode .phir");
    assert_eq!(graph, decoded);
}

#[test]
fn soa_table_patch_phpt_and_diagnostics_roundtrip() {
    use phase_agent::diagnostics::check_source_json;
    use phase_agent::patch::{
        apply_patch, apply_phpt_source, encode_phpt_op, PatchOp, PatchRequest,
    };

    let src = r#"
soa table Particles {
  px: f32,
  @cold tag: u64,
}

fn step(p: &mut Particles) {
  par for i in 0..p.len {
    p.px[i] = p.px[i] + 1.0f32
  }
}

fn main() -> i32 {
  region r {
    let mut p = Particles::new(8usize) in r
    step(&mut p)
  }
  0i32
}
"#;
    let formatted = format_source(src).expect("format");
    let toks = tokenize(0, &formatted).expect("lex");
    let mut prog = parse_program(&toks).expect("parse");
    phase_ast::renumber_preorder(&mut prog);
    let step_id = prog
        .items
        .iter()
        .find_map(|it| match &it.body {
            phase_ast::ItemBody::Fn(f) if f.sig.name == "step" => Some(it.id),
            _ => None,
        })
        .expect("step fn item id");

    let op = PatchOp::InsertAttr {
        target_id: Some(step_id.0),
        target_fn: Some("step".to_string()),
        attr_src: "#fast_math".to_string(),
    };
    let req = PatchRequest {
        module_name: Some("particles".to_string()),
        ops: vec![op.clone()],
    };
    let patched = apply_patch(&formatted, &req).expect("apply_patch on soa table file");
    assert!(patched.formatted_source.contains("#fast_math"));
    assert!(patched.formatted_source.contains("@cold tag: u64"));
    assert!(patched.formatted_source.contains("Particles::new(8usize) in r"));

    // Binary PHPT round-trip preserves SoaTableDecl + @cold + in region
    let wire = encode_phpt_op(&op).expect("encode phpt");
    let phpt_res = apply_phpt_source(&formatted, Some("particles"), &wire).expect("apply phpt");
    assert_eq!(phpt_res.formatted_source, patched.formatted_source);

    // JSON diagnostics for E_SOA_COLUMN_TYPE include suggested_fix
    let bad = "soa table Bad { r: &f32 }\nfn main() -> i32 { 0i32 }\n";
    let diag = check_source_json(0, "bad.ph", bad);
    assert!(!diag.ok);
    let d = diag
        .diagnostics
        .iter()
        .find(|d| d.code == "E_SOA_COLUMN_TYPE")
        .expect("expected E_SOA_COLUMN_TYPE diagnostic");
    assert!(d.suggested_fix.is_some(), "E_SOA_COLUMN_TYPE must include suggested_fix");
}
