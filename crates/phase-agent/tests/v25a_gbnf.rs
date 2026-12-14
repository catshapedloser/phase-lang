use std::fs;
use std::path::{Path, PathBuf};

use phase_agent::gbnf::{
    PureGbnfEarley, TokenGbnfEarley, extract_keywords_from_lexer_src, generate_gbnf,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn collect_ph_files(dir: &Path, out: &mut Vec<PathBuf>) {
    if !dir.exists() {
        return;
    }
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|x| x.path()))
        .collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            collect_ph_files(&p, out);
        } else if p.extension().and_then(|s| s.to_str()) == Some("ph") {
            out.push(p);
        }
    }
}

#[test]
fn test_v25a_pure_gbnf_integrity_keywords_comments_and_corpus() {
    let root = repo_root();
    let yacc_src = fs::read_to_string(root.join("grammar/phase.y")).expect("read phase.y");
    let lexer_src =
        fs::read_to_string(root.join("crates/phase-lexer/src/lib.rs")).expect("read phase-lexer");

    let gbnf_out = generate_gbnf(&yacc_src, Some(&lexer_src)).expect("generate_gbnf");
    assert_eq!(gbnf_out.undefined_refs, 0, "GBNF must have 0 undefined refs");
    assert_eq!(gbnf_out.lr_cycles, 0, "GBNF must have 0 left-recursion cycles");
    assert!(gbnf_out.keyword_count >= 43, "expected >= 43 reserved words");

    // 1. PURE-GBNF character-level Earley (ZERO external lexer, ZERO Rust lookahead hacks!)
    let pure = PureGbnfEarley::from_gbnf(&gbnf_out.parsed).expect("PureGbnfEarley");

    // 1a. Every single reserved keyword + "_" MUST be rejected by `ident-raw` in pure GBNF
    let keywords = extract_keywords_from_lexer_src(&lexer_src);
    assert!(keywords.len() >= 44, "expected >= 44 keywords incl '_'");
    for kw in &keywords {
        assert!(
            !pure.accepts_rule("ident-raw", kw).unwrap(),
            "PURE GBNF ident-raw must reject reserved keyword `{kw}`"
        );
    }
    // Valid identifiers (including prefixes & extensions of keywords) MUST be accepted
    for ok_id in [
        "i",
        "in_",
        "inv",
        "invariants",
        "_x",
        "__tmp",
        "let1",
        "let_x",
        "fn_name",
        "if_else",
        "returning",
        "while_loop",
        "main",
        "ParticleSwarm",
        "pub_key",
    ] {
        assert!(
            pure.accepts_rule("ident-raw", ok_id).unwrap(),
            "PURE GBNF ident-raw must accept valid identifier `{ok_id}`"
        );
    }

    // 1b. Fixed block-comment rules (/***/, /** doc **/, nested, inline vs multiline)
    for ok_inl in [
        "/**/",
        "/***/",
        "/** doc **/",
        "/** doc ***/",
        "/* a * b */",
        "/* a / b */",
        "/* a // b */",
        "/* outer /* inner */ tail */",
        "/* //* nested */ */",
    ] {
        assert!(
            pure.accepts_rule("block-comment-inline", ok_inl).unwrap(),
            "block-comment-inline must accept `{ok_inl}`"
        );
        assert!(
            !pure.accepts_rule("block-comment-multiline", ok_inl).unwrap(),
            "block-comment-multiline must reject single-line `{ok_inl}`"
        );
    }
    for ok_ml in [
        "/* a\nb */",
        "/**\n * doc\n **/",
        "/* a *\n b */",
        "/* a /\n b */",
        "/* outer /* inner\n */ tail */",
        "/* //* nested\n */ */",
    ] {
        assert!(
            pure.accepts_rule("block-comment-multiline", ok_ml).unwrap(),
            "block-comment-multiline must accept `{ok_ml}`"
        );
        assert!(
            !pure.accepts_rule("block-comment-inline", ok_ml).unwrap(),
            "block-comment-inline must reject multiline `{ok_ml}`"
        );
    }

    // 1b2. Hex/bin int literal validity (1:1 with `phase_lexer::tokenize`, Wave 9B 8A-D3 / L02 / L03):
    // reject `0x_`/`0b_`/`0x__`/`0b__` with no digits; accept leading `_` followed by digits (`0x_ff`, `0x__1`, `0b_10`, `0b__101`)
    for bad_int in ["0x_", "0b_", "0x__", "0b__"] {
        assert!(
            phase_lexer::tokenize(0, bad_int).is_err(),
            "phase-lexer must reject `{bad_int}`"
        );
        assert!(
            !pure.accepts_rule("int-lit-raw", bad_int).unwrap(),
            "PURE GBNF int-lit-raw MUST reject `{bad_int}`"
        );
    }
    for ok_int in [
        "0", "42", "0x1_0", "0x_ff", "0x__1", "0xFFu32", "0b1_0", "0b_10", "0b__101", "0b1010u8",
    ] {
        assert!(
            phase_lexer::tokenize(0, ok_int).is_ok(),
            "phase-lexer must accept `{ok_int}`"
        );
        assert!(
            pure.accepts_rule("int-lit-raw", ok_int).unwrap(),
            "PURE GBNF int-lit-raw MUST accept `{ok_int}`"
        );
    }

    // 1c. PURE-GBNF full `root` rejection of unspaced keywords, keyword idents, and inline-comment auto-SEMI
    for bad_prog in [
        "pubfnmain(){letmutx=1}",
        "pub fn main() { letmut x = 1 }",
        "#simd pubfn main() {}",
        "#simdfnmain(){}",
        "fn if(let: while) -> return { return let }",
        "pub fn main() { let x = 1 /* inline */ let y = 2 }",
    ] {
        assert!(
            !pure.accepts_rule("root", bad_prog).unwrap(),
            "PURE GBNF root MUST reject `{bad_prog}`"
        );
    }

    // 1d. PURE-GBNF full `root` acceptance of valid programs (incl. punct boundaries & multiline comment auto-SEMI)
    for ok_prog in [
        "pub fn main() { let mut x: i32 = 1\n print_i64(x as i64) }",
        "pub fn main() { let x = 1 /* multi\nline */ let y = 2\n print_i64(y as i64) }",
        "/** doc **/\n#mps(16)\npub fn f(x: i32) -> i32 { if(x > 0){ return x; } else{ return 0; } }",
        "pub fn main() { let x = 1 // cmt\n let y = 2; }",
        "/***/\npub fn main() { let (a, b) = (1, 2); }",
    ] {
        assert!(
            pure.accepts_rule("root", ok_prog).unwrap(),
            "PURE GBNF root MUST accept `{ok_prog}`"
        );
    }

    // 1e. PURE-GBNF character-level validation of newly integrated Demo 11 MSL string literal,
    //     em-dash comments, V2.6B builtins, and full `verified_cat_0.ph` (no external lexer).
    let bench_src = fs::read_to_string(
        root.join("demos/11_phasefable_next/v26b_speculative_gemm_bench.ph"),
    )
    .expect("read v26b_speculative_gemm_bench.ph");
    let msl_line = bench_src
        .lines()
        .find(|l| l.contains("let msl: str = \""))
        .expect("msl string literal in v26b_speculative_gemm_bench.ph");
    let msl_lit_start = msl_line.find('"').expect("quote start");
    let msl_lit = msl_line[msl_lit_start..].trim();
    assert!(
        pure.accepts_rule("str-lit-raw", msl_lit).unwrap(),
        "PURE GBNF str-lit-raw MUST accept v26b_speculative_gemm_bench.ph escaped MSL literal"
    );
    let cat0_src =
        fs::read_to_string(root.join("demos/11_phasefable_next/verified_cat_0.ph")).unwrap();
    assert!(
        pure.accepts_rule("root", &cat0_src).unwrap(),
        "PURE GBNF root MUST accept full demos/11_phasefable_next/verified_cat_0.ph"
    );

    // 2. Full corpus validation across 100% of demos/ + examples/!
    let tok_earley = TokenGbnfEarley::from_parsed_gbnf(&gbnf_out.parsed).expect("TokenGbnfEarley");
    let mut ph_files = Vec::new();
    collect_ph_files(&root.join("demos"), &mut ph_files);
    collect_ph_files(&root.join("examples"), &mut ph_files);
    assert!(
        ph_files.len() >= 10,
        "expected >= 10 .ph files in demos/ + examples/, found {}",
        ph_files.len()
    );
    for path in &ph_files {
        let src = fs::read_to_string(path).unwrap();
        if let Err(e) = tok_earley.validate_phase_source(&src) {
            panic!(
                "GBNF Earley failed on {}:\n{e}",
                path.strip_prefix(&root).unwrap_or(path).display()
            );
        }
    }
}

#[test]
fn test_v26d_gbnf_asi_suppression_and_u64_literal_bounds() {
    let root = repo_root();
    let yacc_src = fs::read_to_string(root.join("grammar/phase.y")).expect("read phase.y");
    let lexer_src =
        fs::read_to_string(root.join("crates/phase-lexer/src/lib.rs")).expect("read phase-lexer");
    let gbnf_out = generate_gbnf(&yacc_src, Some(&lexer_src)).expect("generate_gbnf");
    assert_eq!(gbnf_out.undefined_refs, 0);
    assert_eq!(gbnf_out.lr_cycles, 0);

    // Checked-in `grammar/phase.gbnf` must match freshly generated GBNF 1:1
    let checked_in = fs::read_to_string(root.join("grammar/phase.gbnf")).expect("read phase.gbnf");
    assert_eq!(
        checked_in, gbnf_out.gbnf_text,
        "grammar/phase.gbnf is stale relative to generate_gbnf()"
    );

    let pure = PureGbnfEarley::from_gbnf(&gbnf_out.parsed).expect("PureGbnfEarley");

    // 1. All 17 ASI suppression reject probes (LBrace `{` and RBrace `}` suppress ASI)
    let asi_reject_probes = [
        ("blk_let_lbrace", "fn f() { let x = 1\n{ let y = 2 } }"),
        ("blk_assign_lbrace", "fn f() { x = 2\n{ let y = 3 } }"),
        ("blk_pluseq_lbrace", "fn f() { x += 2\n{ let y = 3 } }"),
        ("blk_expr_lbrace", "fn f() { 1\n{ 2 } }"),
        ("blk_call_lbrace", "fn f() { foo()\n{ 2 } }"),
        ("blk_block_lbrace", "fn f() { { 1 }\n{ 2 } }"),
        ("blk_if_lbrace", "fn f() { if true { 1 }\n{ 2 } }"),
        ("blk_match_lbrace", "fn f() { match 1 { _ => 1 }\n{ 2 } }"),
        ("blk_return_val_lbrace", "fn f() -> i32 { return 1\n{ 2 } }"),
        ("blk_break_val_lbrace", "fn f() { while true { break 1\n{ 2 } } }"),
        ("blk_continue_lbrace", "fn f() { while true { continue\n{ 2 } } }"),
        ("blk_assert_lbrace", "fn f() { assert true\n{ 2 } }"),
        ("blk_linecmt_lbrace", "fn f() { let x = 1 // c\n{ 2 } }"),
        ("blk_mlcmt_lbrace", "fn f() { let x = 1 /* a\nb */ { 2 } }"),
        ("blk_crlf_lbrace", "fn f() { let x = 1\r\n{ 2 } }"),
        ("blk_nested_mlcmt_lbrace", "fn f() { let x = 1 /* a /* \n */ b */ { 2 } }"),
        ("blk_delim_paren_nl", "fn f() { foo({ let a = 1\n let b = 2 }) }"),
        ("ext_single_nl_rbrace", "extern \"C\" {\n fn a()\n}"),
        ("ext_two_nl_rbrace", "extern \"C\" {\n fn a()\n fn b()\n}"),
        ("ext_mlcmt_rbrace", "extern \"C\" {\n fn a() /* a\nb */ }"),
        ("ext_crlf_rbrace", "extern \"C\" {\r\n fn a()\r\n}"),
        ("ext_nested_mlcmt_rbrace", "extern \"C\" {\n fn a() /* a /* \n */ b */ }"),
    ];
    for (name, src) in asi_reject_probes {
        let phase_ok = phase_lexer::tokenize(0, src)
            .ok()
            .and_then(|toks| phase_parser::parse_program(&toks).ok())
            .is_some();
        assert!(!phase_ok, "phase-parser must reject ASI probe `{name}`");
        assert!(
            !pure.accepts_rule("root", src).unwrap(),
            "PURE GBNF root MUST reject ASI suppression probe `{name}`:\n{src}"
        );
    }

    // Valid ASI & literal-semicolon counterparts MUST be accepted by both parser and PURE GBNF
    let asi_accept_probes = [
        ("blk_let_semi_lbrace", "fn f() { let x = 1; { let y = 2 } }"),
        ("blk_let_nl_semi_lbrace", "fn f() { let x = 1\n; { let y = 2 } }"),
        ("blk_let_nl_semi_end", "fn f() { let x = 1\n; }"),
        ("blk_let_nl_end", "fn f() { let x = 1\n }"),
        ("blk_return_bare_lbrace", "fn f() -> i32 { return\n{ 1 } }"),
        ("blk_while_lbrace", "fn f() { while false {}\n{ 2 } }"),
        ("ext_two_semi_ok", "extern \"C\" {\n fn a()\n fn b();\n}"),
        ("ext_nl_semi_ok", "extern \"C\" {\n fn a()\n;\n}"),
        ("struct_nl_semi_mid", "struct S { x: i32\n; y: i32 }"),
        ("struct_nl_semi_end", "struct S { x: i32\n; }"),
        ("match_nl_semi_mid", "fn f(x: i32) -> i32 { match x { 1 => 2\n; _ => 3 } }"),
        ("match_nl_semi_end", "fn f(x: i32) -> i32 { match x { _ => 3\n; } }"),
        ("blk_crlf_semi_lbrace", "fn f() { let x = 1\r\n;\r\n{ 2 } }"),
        ("blk_nested_mlcmt_semi_lbrace", "fn f() { let x = 1 /* a /* \n */ b */ ; { 2 } }"),
        ("blk_delim_paren_semi", "fn f() { foo({ let a = 1; let b = 2 }) }"),
        ("ext_crlf_semi_rbrace", "extern \"C\" {\r\n fn a()\r\n;\r\n}"),
        ("struct_nl_comma", "struct S { a: i32\n, b: i32 }"),
        ("match_nl_comma", "fn f(x: i32) -> i32 { match x { 1 => 2\n, _ => 3 } }"),
        ("u64_ovf_as_float_f64", "fn f() -> f64 { 18446744073709551616f64 }"),
        ("u64_ovf_as_float_dot0", "fn f() -> f64 { 18446744073709551616.0 }"),
    ];
    for (name, src) in asi_accept_probes {
        let toks = phase_lexer::tokenize(0, src).expect(name);
        phase_parser::parse_program(&toks).expect(name);
        assert!(
            pure.accepts_rule("root", src).unwrap(),
            "PURE GBNF root MUST accept valid counterpart `{name}`:\n{src}"
        );
    }

    // 2. All 4+ u64 integer literal overflow probes (decimal, underscored decimal, hex, 65-bit bin)
    let bin_65 = format!("0b1{}", "0".repeat(64));
    let bin_65_lead0 = format!("0b0000_1{}", "0".repeat(64));
    let bin_64 = format!("0b{}", "1".repeat(64));
    let bin_64_lead0 = format!("0b0000_{}", "1".repeat(64));
    let bin_zeros = format!("0b{}", "0".repeat(80));

    let bad_u64_lits = [
        "18446744073709551616",
        "18_446_744_073_709_551_616",
        "000018446744073709551616",
        "100000000000000000000",
        "19000000000000000000",
        "20000000000000000000",
        "0x10000000000000000",
        "0x1_0000_0000_0000_0000",
        "0x000_1_0000_0000_0000_0000",
        "0X10000000000000000",
        bin_65.as_str(),
        bin_65_lead0.as_str(),
    ];
    for lit in bad_u64_lits {
        assert!(
            phase_lexer::tokenize(0, lit).is_err(),
            "phase-lexer must reject u64 overflow literal `{lit}`"
        );
        assert!(
            !pure.accepts_rule("int-lit-raw", lit).unwrap(),
            "PURE GBNF int-lit-raw MUST reject u64 overflow literal `{lit}`"
        );
    }

    let ok_u64_lits = [
        "18446744073709551615",
        "18_446_744_073_709_551_615",
        "000018446744073709551615",
        "0_18446744073709551615",
        "9999999999999999999",
        "1999999999999999999",
        "18446744073709551609",
        "1844674407370955162",
        "0xffffffffffffffff",
        "0xffff_ffff_ffff_ffff",
        "0x0000_ffff_ffff_ffff_ffff",
        "0x000000000000000000000",
        "0XFFFFFFFFFFFFFFFF",
        bin_64.as_str(),
        bin_64_lead0.as_str(),
        bin_zeros.as_str(),
    ];
    for lit in ok_u64_lits {
        assert!(
            phase_lexer::tokenize(0, lit).is_ok(),
            "phase-lexer must accept valid u64 literal `{lit}`"
        );
        assert!(
            pure.accepts_rule("int-lit-raw", lit).unwrap(),
            "PURE GBNF int-lit-raw MUST accept valid u64 literal `{lit}`"
        );
    }
}
