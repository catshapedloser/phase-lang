use phase_lexer::{tokenize, Token, TokenKind};
use std::hint::black_box;
use std::time::Instant;

fn build_corpus() -> String {
    let examples = [
        include_str!("../../../examples/side_by_side/01_parallel_reduce/phase.ph"),
        include_str!("../../../examples/side_by_side/02_matmul_tile/phase.ph"),
        include_str!("../../../examples/side_by_side/03_graph_pagerank/phase.ph"),
        include_str!("../../../examples/side_by_side/04_mps_autodiff/phase.ph"),
        include_str!("../../../examples/side_by_side/05_vqe_hybrid/phase.ph"),
    ];

    let synthetic_block = r#"
// Phase compiler lexer benchmark block with UTF-8: αβγδ λ -> π
/* Outer block comment
   /* nested block comment with symbols += -= == != << >> */
   back in outer comment
*/
#gpu
#tile(64, 64)
pub fn compute_kernel_stage(
    a: tensor<f32>,
    b: tensor<f32>,
    n: usize,
    scale: f64
) -> f64
requires n > 0
ensures true
{
    let mut acc: f64 = 0.0f64
    let mask: u64 = 0xDEAD_BEEF_u64
    let flags: i32 = 0b1010_0101_i32
    let eps = 1.5e-6
    let msg = "hello\tworld\n\x41\u{03BB} phase"
    let ch = '\n'
    let nested: Vec<qreg<4>> = alloc<qreg<4>>()
    for i in 0..n {
        let idx = (i << 2) >> 1
        if idx <= n && (mask != 0 || flags >= 0) {
            acc += scale * eps - 0.25
        } else {
            acc /= 2.0
        }
    }
    return acc
}
"#;

    // Build a deterministic ~6,500+ line (~250 KB) realistic Phase source corpus.
    let mut corpus = String::with_capacity(300_000);
    for rep in 0..40 {
        for ex in &examples {
            corpus.push_str(ex);
            corpus.push('\n');
        }
        corpus.push_str(synthetic_block);
        if rep % 5 == 0 {
            corpus.push_str("let check_val = 123_456_789_u64 + 42\n");
        }
    }
    corpus
}

fn hash_u64(h: &mut u64, v: u64) {
    for b in v.to_le_bytes() {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x1000_0000_01b3);
    }
}

fn hash_str(h: &mut u64, s: &str) {
    hash_u64(h, s.len() as u64);
    for &b in s.as_bytes() {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x1000_0000_01b3);
    }
}

fn checksum_tokens(tokens: &[Token]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    hash_u64(&mut h, tokens.len() as u64);
    for tok in tokens {
        hash_u64(&mut h, tok.span.file_id as u64);
        hash_u64(&mut h, tok.span.start as u64);
        hash_u64(&mut h, tok.span.end as u64);
        hash_u64(&mut h, tok.span.line as u64);
        hash_u64(&mut h, tok.span.col as u64);
        hash_u64(&mut h, tok.is_auto_semi as u64);
        hash_str(&mut h, &tok.lexeme);
        let disc = std::mem::discriminant(&tok.kind);
        // Hash kind payload details too
        match &tok.kind {
            TokenKind::Ident(s) => {
                hash_u64(&mut h, 1);
                hash_str(&mut h, s);
            }
            TokenKind::IntLit { value, suffix, raw } => {
                hash_u64(&mut h, 2);
                hash_u64(&mut h, *value);
                if let Some(suf) = suffix {
                    hash_str(&mut h, suf);
                }
                hash_str(&mut h, raw);
            }
            TokenKind::FloatLit { value, suffix, raw } => {
                hash_u64(&mut h, 3);
                hash_u64(&mut h, value.to_bits());
                if let Some(suf) = suffix {
                    hash_str(&mut h, suf);
                }
                hash_str(&mut h, raw);
            }
            TokenKind::StrLit(s) => {
                hash_u64(&mut h, 4);
                hash_str(&mut h, s);
            }
            TokenKind::CharLit(c) => {
                hash_u64(&mut h, 5);
                hash_u64(&mut h, *c as u64);
            }
            _ => {
                let mut dh = std::collections::hash_map::DefaultHasher::new();
                std::hash::Hash::hash(&disc, &mut dh);
                hash_u64(&mut h, std::hash::Hasher::finish(&dh));
            }
        }
    }
    h
}

#[test]
fn lexer_perf_bench() {
    let corpus = build_corpus();
    let bytes = corpus.len();
    let lines = corpus.lines().count();

    // Warmup
    let warmup_tokens = tokenize(0, black_box(&corpus)).expect("corpus lexes cleanly");
    let token_count = warmup_tokens.len();
    let checksum = checksum_tokens(&warmup_tokens);
    assert!(lines >= 4000, "corpus should be multi-thousand-line, got {lines}");
    assert!(token_count > 10_000);
    // Golden FNV-1a checksum captured from the unoptimized baseline lexer
    assert_eq!(checksum, 0xca1b9a1e17e9623f, "token stream or spans diverged from baseline");

    // Measure 50 iterations in batches, record per-iteration timings
    let iters = 50usize;
    let mut times_ns = Vec::with_capacity(iters);
    let total_start = Instant::now();
    for _ in 0..iters {
        let t0 = Instant::now();
        let toks = tokenize(0, black_box(&corpus)).expect("lex ok");
        black_box(toks.len());
        times_ns.push(t0.elapsed().as_nanos() as u64);
    }
    let total_elapsed = total_start.elapsed();

    times_ns.sort_unstable();
    let median_ns = times_ns[iters / 2];
    let min_ns = times_ns[0];
    let mean_ns = (total_elapsed.as_nanos() as f64) / (iters as f64);

    let median_ms = median_ns as f64 / 1_000_000.0;
    let mean_ms = mean_ns / 1_000_000.0;
    let min_ms = min_ns as f64 / 1_000_000.0;

    let median_s = median_ns as f64 / 1_000_000_000.0;
    let mean_s = mean_ns / 1_000_000_000.0;

    let mb = bytes as f64 / (1024.0 * 1024.0);
    let median_mb_s = mb / median_s;
    let mean_mb_s = mb / mean_s;
    let median_tok_s = token_count as f64 / median_s;
    let mean_tok_s = token_count as f64 / mean_s;

    println!("=== PHASE LEXER PERF BENCH ===");
    println!("Corpus: {} bytes ({:.3} MiB), {} lines, {} tokens", bytes, mb, lines, token_count);
    println!("Checksum: 0x{:016x}", checksum);
    println!("Iterations: {}", iters);
    println!("Min:    {:.3} ms", min_ms);
    println!("Median: {:.3} ms | {:.2} MiB/s | {:.0} tokens/s", median_ms, median_mb_s, median_tok_s);
    println!("Mean:   {:.3} ms | {:.2} MiB/s | {:.0} tokens/s", mean_ms, mean_mb_s, mean_tok_s);
}

#[test]
fn test_utf8_columns_escapes_and_number_edges() {
    // Verify Unicode scalar column tracking in strings and block comments
    let input = "/* αβγ */ let s = \"λπ\\x41\\u{03B1}\" // Ω\nlet n = 1_000_000_u64\n";
    let toks = tokenize(1, input).expect("utf8 lex ok");
    // "/* αβγ */ " is 10 Unicode scalar values -> `let` starts at col 11
    assert_eq!(toks[0].kind, TokenKind::KwLet);
    assert_eq!(toks[0].span.line, 1);
    assert_eq!(toks[0].span.col, 11);
    assert_eq!(toks[0].span.file_id, 1);

    // String literal value and raw lexeme
    assert_eq!(toks[3].kind, TokenKind::StrLit("λπAα".to_string()));
    // Next line `let` starts at line 2, col 1
    let line2_let = toks.iter().find(|t| t.span.line == 2).expect("line 2 token");
    assert_eq!(line2_let.kind, TokenKind::KwLet);
    assert_eq!(line2_let.span.col, 1);

    // Underscore decimal int
    let num_tok = toks
        .iter()
        .find(|t| matches!(t.kind, TokenKind::IntLit { value: 1_000_000, .. }))
        .expect("underscore int");
    assert_eq!(num_tok.lexeme, "1_000_000_u64");
}
