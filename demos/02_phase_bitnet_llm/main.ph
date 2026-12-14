// Phase v2 Flagship Demo 2 — Native 1.58-Bit BitNet Autoregressive LLM Engine
// ZERO `extern "C"` declarations! Compiled natively by `phasec` on Apple M5 Pro.
//
// Showcases:
//   1. Native `tensor<t2>[M, K]` (1.58-bit ternary, 1.60 bpw M5-One16) &
//      `tensor<b1>[M, K]` (1-bit binary) linear algebra: CPU SME2 BMOPA/BMOPS
//      hoisted-streaming vs scalar ref vs Metal 4 GPU (`0.00e+00` bit-exact).
//   2. Native Race-Free Generalized FlashDecoding Split-K (`flash_gqa_decode`)
//      vs exact CPU GQA (`flash_gqa_decode_cpu`) + `head_dim <= 256` guard.
//   3. Real deterministic vocabulary tokenizer + 64-token autoregressive
//      generation loop (`seq = 512 -> 576`, `V = 128,256`) across `1.60 bpw`
//      ternary, `2.00 bpw` ternary, `FP16 lm_head`, and exact CPU reference,
//      plus NaN-poisoned `bX16`, `p.v_offset` chunking, and 4/4 kernel guards.
//   4. Live full-scale Apple M5 Pro cold-DRAM throughput benchmarks:
//      BitNet-2B-4T (30L) & BitNet-7B (32L) at `seq = 512` and `seq = 4096`.
#gpu
fn matmul_t2_gpu(w: &tensor<t2>[256, 512], x: &tensor<f32>[512, 4]) -> tensor<f32>[256, 4] {
  w @ x
}

fn matmul_t2_cpu(w: &tensor<t2>[256, 512], x: &tensor<f32>[512, 4]) -> tensor<f32>[256, 4] {
  w @ x
}

#gpu
fn matmul_b1_gpu(w: &tensor<b1>[256, 512], x: &tensor<f32>[512, 4]) -> tensor<f32>[256, 4] {
  w @ x
}

fn matmul_b1_cpu(w: &tensor<b1>[256, 512], x: &tensor<f32>[512, 4]) -> tensor<f32>[256, 4] {
  w @ x
}

fn max_abs_diff_f32(a: &[f32], b: &[f32]) -> f64 {
  let mut mx: f64 = 0.0
  for i in 0usize..a.len {
    let mut d = a[i] as f64 - b[i] as f64
    if d < 0.0 {
      d = -d
    }
    if d > mx {
      mx = d
    }
  }
  mx
}

fn verify_stage1_linear_algebra() -> i32 {
  print_str("================================================================")
  print_str("[Stage 1] Native tensor<t2> (1.60 bpw) & tensor<b1> (1.00 bpw)")
  print_str("================================================================")
  let m_big: usize = 2560usize
  let k_big: usize = 2560usize
  let w_t2 = tensor<t2>[m_big, k_big](42u64)
  let w_b1 = tensor<b1>[m_big, k_big](99u64)
  let b160 = w_t2.bytes_packed()
  let b200 = w_t2.bytes_200bpw()
  let b100 = w_b1.bytes_packed()
  let savings_pct = (1.0 - b160 as f64 / b200 as f64) * 100.0
  print_str("  t2[2560x2560] bytes_160bpw:")
  print_i64(b160 as i64)
  print_str("  t2[2560x2560] bytes_200bpw:")
  print_i64(b200 as i64)
  print_str("  t2 DRAM savings vs 2.00 bpw (%):")
  print_f64(savings_pct)
  print_str("  b1[2560x2560] bytes_100bpw:")
  print_i64(b100 as i64)
  let mut failed: i32 = 0i32
  region scratch {
    let mut x = alloc<f32>(k_big) in scratch
    let mut y_ref = alloc<f32>(m_big) in scratch
    let mut y_sme = alloc<f32>(m_big) in scratch
    let mut y_gpu = alloc<f32>(m_big) in scratch
    for i in 0usize..k_big {
      x[i] = (prng_f64(1337u64, i as u64) * 2.0 - 1.0) as f32
    }
    let scale: f32 = 0.03125f32
    bitnet_ref_gemv_t2(&w_t2, x, y_ref, scale)
    bitnet_gemv_t2_cpu(&w_t2, x, y_sme, scale)
    bitnet_gemv_t2_gpu(&w_t2, x, y_gpu, scale)
    let d_t2_sme = max_abs_diff_f32(y_ref, y_sme)
    let d_t2_gpu = max_abs_diff_f32(y_ref, y_gpu)
    bitnet_ref_gemv_b1(&w_b1, x, y_ref, scale)
    bitnet_gemv_b1_cpu(&w_b1, x, y_sme, scale)
    bitnet_gemv_b1_gpu(&w_b1, x, y_gpu, scale)
    let d_b1_sme = max_abs_diff_f32(y_ref, y_sme)
    let d_b1_gpu = max_abs_diff_f32(y_ref, y_gpu)
    print_str("  t2 SME2 hoisted BMOPA/BMOPS vs scalar ref max_diff:")
    print_f64(d_t2_sme)
    print_str("  t2 Metal 4 1.60 bpw M5-One16 vs scalar ref max_diff:")
    print_f64(d_t2_gpu)
    print_str("  b1 SME2 hoisted BMOPA vs scalar ref max_diff:")
    print_f64(d_b1_sme)
    print_str("  b1 Metal 4 1.00 bpw popcnt vs scalar ref max_diff:")
    print_f64(d_b1_gpu)
    if d_t2_sme > 0.0 || d_t2_gpu > 0.00001 || d_b1_sme > 0.0 || d_b1_gpu > 0.00001 {
      failed = 1i32
    }
  }
  // Native `@` operator dispatch: pure-CPU SME2 vs `#gpu` Metal 4
  let wm_t2 = tensor<t2>[256usize, 512usize](777u64)
  let wm_b1 = tensor<b1>[256usize, 512usize](888u64)
  let mut xm = tensor<f32>[512usize, 4usize]()
  let xm_sl = xm.as_flat_mut()
  for i in 0usize..xm_sl.len {
    xm_sl[i] = (prng_f64(9001u64, i as u64) * 2.0 - 1.0) as f32
  }
  let c_t2_cpu = matmul_t2_cpu(&wm_t2, &xm)
  let c_t2_gpu = matmul_t2_gpu(&wm_t2, &xm)
  let c_b1_cpu = matmul_b1_cpu(&wm_b1, &xm)
  let c_b1_gpu = matmul_b1_gpu(&wm_b1, &xm)
  let d_mm_t2 = max_abs_diff_f32(c_t2_cpu.as_flat(), c_t2_gpu.as_flat())
  let d_mm_b1 = max_abs_diff_f32(c_b1_cpu.as_flat(), c_b1_gpu.as_flat())
  print_str("  native `@` operator (tensor<t2> @ f32) CPU-vs-GPU max_diff:")
  print_f64(d_mm_t2)
  print_str("  native `@` operator (tensor<b1> @ f32) CPU-vs-GPU max_diff:")
  print_f64(d_mm_b1)
  if d_mm_t2 > 0.00001 || d_mm_b1 > 0.00001 {
    failed = 2i32
  }
  failed
}

fn verify_stage2_flash_gqa() -> i32 {
  print_str("================================================================")
  print_str("[Stage 2] Race-Free Generalized FlashDecoding Split-K Attention")
  print_str("================================================================")
  let n_heads: usize = 20usize
  let n_kv: usize = 5usize
  let hd: usize = 128usize
  let seq_len: usize = 513usize
  let kv_stride: usize = 640usize
  let mut failed: i32 = 0i32
  region gqa_mem {
    let mut q = alloc<f32>(n_heads * hd) in gqa_mem
    let mut k = alloc<f32>(n_kv * kv_stride * hd) in gqa_mem
    let mut v = alloc<f32>(n_kv * kv_stride * hd) in gqa_mem
    let mut out_cpu = alloc<f32>(n_heads * hd) in gqa_mem
    let mut out_gpu = alloc<f32>(n_heads * hd) in gqa_mem
    for i in 0usize..q.len {
      q[i] = (prng_f64(101u64, i as u64) * 2.0 - 1.0) as f32
    }
    for i in 0usize..k.len {
      k[i] = (prng_f64(202u64, i as u64) - 0.5) as f32
      v[i] = (prng_f64(303u64, i as u64) - 0.5) as f32
    }
    let rc_cpu = flash_gqa_decode_cpu(q, k, v, out_cpu, n_heads, n_kv, hd, seq_len, kv_stride, seq_len - 1usize)
    let rc_gpu = flash_gqa_decode(q, k, v, out_gpu, n_heads, n_kv, hd, seq_len, kv_stride, seq_len - 1usize)
    let rc_guard = flash_gqa_decode(q, k, v, out_gpu, n_heads, n_kv, 512usize, seq_len, kv_stride, 0usize)
    let diff = max_abs_diff_f32(out_cpu, out_gpu)
    print_str("  FlashDecoding Split-K (H=20, Hkv=5, HD=128, seq=513) max_diff:")
    print_f64(diff)
    print_str("  head_dim=512 > 256 guard status (expected -3):")
    print_i64(rc_guard)
    if rc_cpu != 0i64 || rc_gpu != 0i64 || rc_guard != -3i64 || diff > 0.00001 {
      failed = 1i32
    }
  }
  failed
}

fn verify_stage3_autoregressive_64() -> i32 {
  print_str("================================================================")
  print_str("[Stage 3] 64-Token Autoregressive BitNet-b1.58 LLM (V=128,256)")
  print_str("================================================================")
  // Deterministic vocabulary tokenizer encoding
  let p0 = bitnet_vocab_encode("phase")
  let p1 = bitnet_vocab_encode("silicon")
  let p2 = bitnet_vocab_encode("ternary")
  let p3 = bitnet_vocab_encode("metal4")
  print_str("  Prompt tokens encoded [phase, silicon, ternary, metal4]:")
  print_i64(p0 as i64)
  print_i64(p1 as i64)
  print_i64(p2 as i64)
  print_i64(p3 as i64)
  let n_layers: usize = 2usize
  let d_model: usize = 2560usize
  let n_heads: usize = 20usize
  let n_kv: usize = 5usize
  let hd: usize = 128usize
  let d_ff: usize = 6912usize
  let vocab: usize = 128256usize
  let seq0: usize = 512usize
  let steps: usize = 64usize
  let kv_stride: usize = seq0 + steps + 16usize
  let llm = bitnet_llm_init(n_layers, d_model, n_heads, n_kv, hd, d_ff, vocab, seq0, kv_stride, 20261213u64)
  if llm == 0u64 {
    print_str("ERROR: bitnet_llm_init failed")
    return 1i32
  }
  let mut failed: i32 = 0i32
  region ar_mem {
    let mut metrics = alloc<f64>(8usize) in ar_mem
    let verr = bitnet_llm_verify_numerics(llm, p0, seq0 + 1usize, metrics)
    print_str("  verify_numerics err_mask (expected 0):")
    print_i64(verr)
    print_str("  max_x_raw (GPU 1.60b vs CPU exact):")
    print_f64(metrics[0usize])
    print_str("  max_x16_vs_ref_f16 (post NaN-poison):")
    print_f64(metrics[1usize])
    print_str("  max_post_attn_diff (FlashDecoding vs CPU GQA):")
    print_f64(metrics[2usize])
    print_str("  max_logit_diff (1.60 bpw vs 2.00 bpw across V=128,256):")
    print_f64(metrics[3usize])
    print_str("  max_logit_diff (1.60 bpw vs CPU ref across V=128,256):")
    print_f64(metrics[4usize])
    print_str("  max_voffset_chunk_diff (p.v_offset=37 non-mult-of-5):")
    print_f64(metrics[5usize])
    print_str("  Wave 1 kernel bounds/tg guards passed (out of 4):")
    print_f64(metrics[6usize])
    if verr != 0i64 {
      failed = 1i32
    }
    let mut toks_160 = alloc<u32>(steps) in ar_mem
    let mut toks_200 = alloc<u32>(steps) in ar_mem
    let mut toks_fp16 = alloc<u32>(8usize) in ar_mem
    // 1. Free-running 64-token autoregressive generation: 1.60 bpw M5-One16 (seq 512 -> 576)
    bitnet_llm_reset_kv(llm)
    let mut tok = p0
    let t0 = now_ns()
    for s in 0usize..steps {
      tok = bitnet_decode_step(llm, tok, seq0 + 1usize + s, 0u32)
      toks_160[s] = tok
    }
    let t1 = now_ns()
    let gen_ms = (t1 - t0) as f64 / 1000000.0
    print_str("  64-token 1.60 bpw M5-One16 live KV-growth time (ms):")
    print_f64(gen_ms)
    print_str("  Decoded sample tokens [0..8] from 64-token rollout:")
    for s in 0usize..8usize {
      bitnet_vocab_print(toks_160[s])
    }
    print_str("")
    // 2. Free-running 64-token autoregressive generation: 2.00 bpw popcnt (seq 512 -> 576)
    bitnet_llm_reset_kv(llm)
    tok = p0
    for s in 0usize..steps {
      tok = bitnet_decode_step(llm, tok, seq0 + 1usize + s, 1u32)
      toks_200[s] = tok
    }
    // 3. 1.60 bpw body + FP16 V=128,256 lm_head (8 tokens from prompt `p1 = silicon`)
    bitnet_llm_reset_kv(llm)
    tok = p1
    for s in 0usize..8usize {
      tok = bitnet_decode_step(llm, tok, seq0 + 1usize + s, 2u32)
      toks_fp16[s] = tok
    }
    // 4. Matched-KV exact CPU FP64 reference across ALL 64 live KV-growth steps (512 -> 576)
    bitnet_llm_reset_kv(llm)
    let mut match_160_200: usize = 0usize
    let mut match_160_cpu_matched_kv: usize = 0usize
    let mut cur_tok = p0
    for s in 0usize..steps {
      if toks_160[s] == toks_200[s] {
        match_160_200 = match_160_200 + 1usize
      }
      let cpu_matched = bitnet_decode_step(llm, cur_tok, seq0 + 1usize + s, 4u32)
      let gpu_next = bitnet_decode_step(llm, cur_tok, seq0 + 1usize + s, 0u32)
      if cpu_matched == gpu_next && gpu_next == toks_160[s] {
        match_160_cpu_matched_kv = match_160_cpu_matched_kv + 1usize
      }
      cur_tok = gpu_next
    }
    // 5. Independent-KV exact CPU FP64 reference across ALL 64 steps (reported honestly)
    bitnet_llm_reset_kv(llm)
    let mut match_160_cpu_indep: usize = 0usize
    let mut in_tok = p0
    for s in 0usize..steps {
      let cpu_tok = bitnet_decode_step(llm, in_tok, seq0 + 1usize + s, 3u32)
      if cpu_tok == toks_160[s] {
        match_160_cpu_indep = match_160_cpu_indep + 1usize
      }
      in_tok = toks_160[s]
    }
    print_str("  Autoregressive free-running parity 1.60 bpw == 2.00 bpw (out of 64):")
    print_i64(match_160_200 as i64)
    print_str("  Autoregressive matched-KV parity 1.60 bpw == CPU FP64 ref (out of 64):")
    print_i64(match_160_cpu_matched_kv as i64)
    print_str("  Autoregressive independent-KV TF parity 1.60 bpw == CPU FP64 ref (out of 64):")
    print_i64(match_160_cpu_indep as i64)
    print_str("  FP16 lm_head token[0] (valid < 128256):")
    print_i64(toks_fp16[0usize] as i64)
    if match_160_200 != steps || match_160_cpu_matched_kv != steps || toks_fp16[0usize] as usize >= vocab {
      failed = 2i32
    }
  }
  bitnet_llm_free(llm)
  failed
}

fn run_bench_case(label: str, cfg: u32, seq_len: usize, lm_mode: u32) -> i32 {
  region bm {
    let mut m = alloc<f64>(9usize) in bm
    let rc = bitnet_bench_m5(cfg, seq_len, lm_mode, m)
    if rc != 0i64 {
      return 1i32
    }
    let save_200_pct = (1.0 - m[5usize] / m[6usize]) * 100.0
    let save_fp16_x = m[7usize] / m[5usize]
    print_str(label)
    print_str("    p50_wall_ms / p50_gpu_ms:")
    print_f64(m[0usize])
    print_f64(m[1usize])
    print_str("    tok_s_wall / tok_s_gpu:")
    print_f64(m[2usize])
    print_f64(m[3usize])
    print_str("    effective_GB_s / active_DRAM_MB:")
    print_f64(m[4usize])
    print_f64(m[5usize])
    print_str("    DRAM savings vs 2.00 bpw (%) / compression vs FP16 (x):")
    print_f64(save_200_pct)
    print_f64(save_fp16_x)
  }
  0i32
}

fn verify_stage4_m5_benchmarks() -> i32 {
  print_str("================================================================")
  print_str("[Stage 4] Apple M5 Pro Full-Scale Cold-DRAM LLM Benchmarks")
  print_str("================================================================")
  let mut err: i32 = 0i32
  err = err + run_bench_case("  [2B-4T | seq=512  | 1.60 bpw M5-One16 + 1.60b tern lm_head]", 0u32, 512usize, 0u32)
  err = err + run_bench_case("  [2B-4T | seq=512  | 2.00 bpw popcnt   + 2.00b tern lm_head]", 0u32, 512usize, 1u32)
  err = err + run_bench_case("  [2B-4T | seq=512  | 1.60 bpw M5-One16 + FP16       lm_head]", 0u32, 512usize, 2u32)
  err = err + run_bench_case("  [2B-4T | seq=4096 | 1.60 bpw M5-One16 + 1.60b tern lm_head]", 0u32, 4096usize, 0u32)
  err = err + run_bench_case("  [2B-4T | seq=4096 | 2.00 bpw popcnt   + 2.00b tern lm_head]", 0u32, 4096usize, 1u32)
  err = err + run_bench_case("  [2B-4T | seq=4096 | 1.60 bpw M5-One16 + FP16       lm_head]", 0u32, 4096usize, 2u32)
  err = err + run_bench_case("  [7B    | seq=512  | 1.60 bpw M5-One16 + 1.60b tern lm_head]", 1u32, 512usize, 0u32)
  err = err + run_bench_case("  [7B    | seq=512  | 2.00 bpw popcnt   + 2.00b tern lm_head]", 1u32, 512usize, 1u32)
  err = err + run_bench_case("  [7B    | seq=512  | 1.60 bpw M5-One16 + FP16       lm_head]", 1u32, 512usize, 2u32)
  err = err + run_bench_case("  [7B    | seq=4096 | 1.60 bpw M5-One16 + 1.60b tern lm_head]", 1u32, 4096usize, 0u32)
  err = err + run_bench_case("  [7B    | seq=4096 | 2.00 bpw popcnt   + 2.00b tern lm_head]", 1u32, 4096usize, 1u32)
  err = err + run_bench_case("  [7B    | seq=4096 | 1.60 bpw M5-One16 + FP16       lm_head]", 1u32, 4096usize, 2u32)
  err
}

fn main() -> i32 {
  let e1 = verify_stage1_linear_algebra()
  let e2 = verify_stage2_flash_gqa()
  let e3 = verify_stage3_autoregressive_64()
  let e4 = verify_stage4_m5_benchmarks()
  let live_a = bitnet_live_allocs()
  let live_b = bitnet_live_bytes()
  print_str("================================================================")
  print_str("[Allocation Balance] live_allocs / live_bytes (expected 0 / 0):")
  print_i64(live_a)
  print_i64(live_b)
  if e1 != 0i32 || e2 != 0i32 || e3 != 0i32 || e4 != 0i32 || live_a != 0i64 || live_b != 0i64 {
    print_str("FLAGSHIP DEMO 2: FAILED")
    return 1i32
  }
  print_str("FLAGSHIP DEMO 2: ALL VERIFICATIONS & M5 PRO BENCHMARKS PASSED")
  0i32
}
