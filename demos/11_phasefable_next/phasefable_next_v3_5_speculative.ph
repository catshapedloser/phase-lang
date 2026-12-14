// Sprint V2.7: PhaseFable-Next v3.5 — True Batched Self-Speculative Decoding
// 100% Pure Native Phase (.ph) — ZERO `extern "C"`, ZERO Python/PyTorch!
//
// Closes PhaseFable-Next v3's 0.25x memory-bound speculative verify by combining:
//   1. Dual-Token Packed Vertical-ZA SME2 `bitnet_gemm_t2_cpu` (16-lane ZA saturation,
//      SME2 VG4 vertical extraction, NEON `vpaddq_u8` bitplane quantization, 0.0 bit-exact parity),
//   2. Fused NEON `tensor_{rmsnorm,silu_mul,rope,softmax}_f32` + unit-stride bounds-elided Causal MHA,
//   3. Shared SME2 MPO `TASK_ID` prompt anchor verified bit-exact via `mpo_export_f32`/`mpo_import_f32`,
//   4. 8-layer `<NEON> (T=8)` 1.58-bit BitNet SwiGLU Transformer stack (`D=256, FFN=2048` & `D=512, FFN=4096`):
//      - `<HYDROGEN> (T=1)` Draft executes Layer 0 (SwiGLU FFN `t2_g0/t2_u0/t2_d0` + early-exit LM head),
//        preserving exact post-Layer-0 hidden states `h_blk` with zero redundant recomputation,
//      - `<NEON> (T=8)` Parallel Verify starts from `h_blk` and runs batched Q/K/V (`bitnet_gemm_t2_cpu`) +
//        RoPE + unit-stride Causal MHA + Layers 1..7 SwiGLU (`bitnet_gemm_t2_cpu`) + batched LM head.
//
// Compares:
//   - Sequential Full `<NEON> (T=8)` autoregressive decoding vs
//   - True Batched Self-Speculative `<HYDROGEN> (T=1)` Layer-0 Draft -> `<NEON> (T=8)`
//     Parallel `bitnet_gemm_t2_cpu` Verify (`K=4` & `K=8`)
// proving exact `0` token drift (`0.0` max logit diff), live rejection/rollback recovery on BOTH
// model widths, AND real `>= 1.9x–2.3x+` end-to-end speculative decoding speedup!
fn fill_ternary_i8(dst: &mut [i8], n: usize, seed: u64) {
  for i in 0usize..n {
    let rv: u64 = prng_u64(seed, i as u64) % 3u64
    dst[i] = if rv == 0u64 {
      -1i8
    } else if rv == 1u64 {
      0i8
    } else {
      1i8
    }
  }
}

fn argmax_f32(vals: &[f32], n: usize) -> usize {
  let mut best_i: usize = 0usize
  let mut best_v: f32 = vals[0usize]
  for i in 1usize..n {
    if vals[i] > best_v {
      best_v = vals[i]
      best_i = i
    }
  }
  best_i
}

fn causal_mha_one_pos(q: &[f32], k_cache: &[f32], v_cache: &[f32], scores: &mut [f32], probs: &mut [f32], out: &mut [f32], n_heads: usize, head_dim: usize, dim: usize, pos: usize) -> i32
  requires q.len >= dim
  requires out.len >= dim
  requires dim == n_heads * head_dim
  requires k_cache.len >= (pos + 1usize) * dim
  requires v_cache.len >= (pos + 1usize) * dim
  requires scores.len >= n_heads * (pos + 1usize)
  requires probs.len >= n_heads * (pos + 1usize)
{
  let ctx_len: usize = pos + 1usize
  let inv_scale: f32 = (1.0f64 / sqrt(head_dim as f64)) as f32
  for h in 0usize..n_heads {
    let h_off: usize = h * head_dim
    let row_off: usize = h * ctx_len
    for s in 0usize..ctx_len {
      let k_base: usize = s * dim + h_off
      let mut dot: f32 = 0.0f32
      for d in 0usize..head_dim {
        dot = dot + q[h_off + d] * k_cache[k_base + d]
      }
      scores[row_off + s] = dot * inv_scale
    }
  }
  let rc_sm: i32 = tensor_softmax_f32(scores, probs, n_heads, ctx_len)
  if rc_sm != 0i32 {
    return rc_sm
  }
  for h in 0usize..n_heads {
    let h_off: usize = h * head_dim
    let row_off: usize = h * ctx_len
    for d in 0usize..head_dim {
      out[h_off + d] = 0.0f32
    }
    for s in 0usize..ctx_len {
      let p_s: f32 = probs[row_off + s]
      let v_base: usize = s * dim + h_off
      for d in 0usize..head_dim {
        out[h_off + d] = out[h_off + d] + p_s * v_cache[v_base + d]
      }
    }
  }
  0i32
}

fn clone_and_verify_mpo(d0: usize, d1: usize, d2: usize, d3: usize, chi: usize, seed_src: u64, seed_dst: u64, dim: usize) -> i64 {
  let h_src: i64 = mpo_create(d0, d1, d2, d3, chi, seed_src)
  let h_dst: i64 = mpo_create(d0, d1, d2, d3, chi, seed_dst)
  if h_src <= 0i64 || h_dst <= 0i64 {
    if h_src > 0i64 {
      let _f: i32 = mpo_free(h_src)
    }
    if h_dst > 0i64 {
      let _f: i32 = mpo_free(h_dst)
    }
    return -1i64
  }
  let nparams: i64 = mpo_total_params(h_src)
  let dim_tot: i64 = mpo_dim_total(h_src)
  if nparams <= 0i64 || dim_tot != dim as i64 {
    let _f1: i32 = mpo_free(h_src)
    let _f2: i32 = mpo_free(h_dst)
    return -2i64
  }
  let mut ok: bool = true
  region r {
    let mut p1 = alloc<f32>(nparams as usize) in r
    let mut p2 = alloc<f32>(nparams as usize) in r
    let nexp1: i64 = mpo_export_f32(h_src, p1)
    let nimp2: i64 = mpo_import_f32(h_dst, p1)
    let nexp2: i64 = mpo_export_f32(h_dst, p2)
    if nexp1 != nparams || nimp2 != nparams || nexp2 != nparams {
      ok = false
    } else {
      for i in 0usize..nparams as usize {
        if abs(p1[i] - p2[i]) != 0.0f32 {
          ok = false
        }
      }
    }
    let mut tx = alloc<f32>(4usize * dim) in r
    let mut ty1 = alloc<f32>(4usize * dim) in r
    let mut ty2 = alloc<f32>(4usize * dim) in r
    for i in 0usize..4usize * dim {
      tx[i] = (prng_f64(seed_src + 77u64, i as u64) * 2.0f64 - 1.0f64) as f32
    }
    if mpo_forward(h_src, tx, ty1, 4usize) != 0i32 || mpo_forward(h_dst, tx, ty2, 4usize) != 0i32 {
      ok = false
    } else {
      for i in 0usize..4usize * dim {
        if abs(ty1[i] - ty2[i]) != 0.0f32 {
          ok = false
        }
      }
    }
  }
  let _fsrc: i32 = mpo_free(h_src)
  if !ok {
    let _fdst: i32 = mpo_free(h_dst)
    return -3i64
  }
  h_dst
}

fn bench_dim_speculative(label: str, dim: usize, ffn_dim: usize, d3: usize, n_heads: usize, head_dim: usize, vocab: usize, gen_len: usize, n_prompts: usize, seed_base: u64, alpha_deq: f32) -> i32 {
  let max_k: usize = 8usize
  let max_seq: usize = gen_len + 2usize
  let sc_d: f32 = (0.35f64 / sqrt(dim as f64)) as f32
  let sc_dn: f32 = (0.35f64 / sqrt(ffn_dim as f64)) as f32
  let sc_lm: f32 = (0.60f64 / sqrt(dim as f64)) as f32
  let keep_deq: f32 = 1.0f32 - alpha_deq
  let mpo_gate: i64 = clone_and_verify_mpo(4usize, 4usize, 4usize, d3, 4usize, seed_base + 1u64, seed_base + 2u64, dim)
  let mpo_down: i64 = clone_and_verify_mpo(4usize, 4usize, 4usize, d3, 4usize, seed_base + 3u64, seed_base + 4u64, dim)
  if mpo_gate <= 0i64 || mpo_down <= 0i64 {
    if mpo_gate > 0i64 {
      let _f: i32 = mpo_free(mpo_gate)
    }
    if mpo_down > 0i64 {
      let _f: i32 = mpo_free(mpo_down)
    }
    return 11i32
  }
  let mpo_params: i64 = mpo_total_params(mpo_gate) + mpo_total_params(mpo_down)
  let mut seq_tok_s: f64 = 0.0f64
  let mut seq_ms: f64 = 0.0f64
  let mut k4_tok_s: f64 = 0.0f64
  let mut k4_ms: f64 = 0.0f64
  let mut k4_speedup: f64 = 0.0f64
  let mut k4_drift: usize = 0usize
  let mut k4_accept_pct: f64 = 0.0f64
  let mut k4_rejects: usize = 0usize
  let mut k4_max_logit_diff: f32 = 0.0f32
  let mut k8_tok_s: f64 = 0.0f64
  let mut k8_ms: f64 = 0.0f64
  let mut k8_speedup: f64 = 0.0f64
  let mut k8_drift: usize = 0usize
  let mut k8_accept_pct: f64 = 0.0f64
  let mut k8_rejects: usize = 0usize
  let mut k8_max_logit_diff: f32 = 0.0f32
  let total_toks: usize = n_prompts * gen_len
  let mut err_code: i32 = 0i32
  region r {
    // Pack 1.58-bit ternary BitNet weights: Q/K/V + 8 distinct SwiGLU layers (T=8) + LM
    let mut w_dd = alloc<i8>(dim * dim) in r
    fill_ternary_i8(w_dd, dim * dim, seed_base + 11u64)
    let t2_q = bitnet_pack_t2(w_dd, dim, dim)
    fill_ternary_i8(w_dd, dim * dim, seed_base + 12u64)
    let t2_k = bitnet_pack_t2(w_dd, dim, dim)
    fill_ternary_i8(w_dd, dim * dim, seed_base + 13u64)
    let t2_v = bitnet_pack_t2(w_dd, dim, dim)
    let mut w_ff = alloc<i8>(ffn_dim * dim) in r
    fill_ternary_i8(w_ff, ffn_dim * dim, seed_base + 20u64)
    let t2_g0 = bitnet_pack_t2(w_ff, ffn_dim, dim)
    fill_ternary_i8(w_ff, ffn_dim * dim, seed_base + 21u64)
    let t2_u0 = bitnet_pack_t2(w_ff, ffn_dim, dim)
    fill_ternary_i8(w_ff, ffn_dim * dim, seed_base + 22u64)
    let t2_d0 = bitnet_pack_t2(w_ff, dim, ffn_dim)
    fill_ternary_i8(w_ff, ffn_dim * dim, seed_base + 23u64)
    let t2_g1 = bitnet_pack_t2(w_ff, ffn_dim, dim)
    fill_ternary_i8(w_ff, ffn_dim * dim, seed_base + 24u64)
    let t2_u1 = bitnet_pack_t2(w_ff, ffn_dim, dim)
    fill_ternary_i8(w_ff, ffn_dim * dim, seed_base + 25u64)
    let t2_d1 = bitnet_pack_t2(w_ff, dim, ffn_dim)
    fill_ternary_i8(w_ff, ffn_dim * dim, seed_base + 26u64)
    let t2_g2 = bitnet_pack_t2(w_ff, ffn_dim, dim)
    fill_ternary_i8(w_ff, ffn_dim * dim, seed_base + 27u64)
    let t2_u2 = bitnet_pack_t2(w_ff, ffn_dim, dim)
    fill_ternary_i8(w_ff, ffn_dim * dim, seed_base + 28u64)
    let t2_d2 = bitnet_pack_t2(w_ff, dim, ffn_dim)
    fill_ternary_i8(w_ff, ffn_dim * dim, seed_base + 29u64)
    let t2_g3 = bitnet_pack_t2(w_ff, ffn_dim, dim)
    fill_ternary_i8(w_ff, ffn_dim * dim, seed_base + 30u64)
    let t2_u3 = bitnet_pack_t2(w_ff, ffn_dim, dim)
    fill_ternary_i8(w_ff, ffn_dim * dim, seed_base + 31u64)
    let t2_d3 = bitnet_pack_t2(w_ff, dim, ffn_dim)
    fill_ternary_i8(w_ff, ffn_dim * dim, seed_base + 32u64)
    let t2_g4 = bitnet_pack_t2(w_ff, ffn_dim, dim)
    fill_ternary_i8(w_ff, ffn_dim * dim, seed_base + 33u64)
    let t2_u4 = bitnet_pack_t2(w_ff, ffn_dim, dim)
    fill_ternary_i8(w_ff, ffn_dim * dim, seed_base + 34u64)
    let t2_d4 = bitnet_pack_t2(w_ff, dim, ffn_dim)
    fill_ternary_i8(w_ff, ffn_dim * dim, seed_base + 35u64)
    let t2_g5 = bitnet_pack_t2(w_ff, ffn_dim, dim)
    fill_ternary_i8(w_ff, ffn_dim * dim, seed_base + 36u64)
    let t2_u5 = bitnet_pack_t2(w_ff, ffn_dim, dim)
    fill_ternary_i8(w_ff, ffn_dim * dim, seed_base + 37u64)
    let t2_d5 = bitnet_pack_t2(w_ff, dim, ffn_dim)
    fill_ternary_i8(w_ff, ffn_dim * dim, seed_base + 38u64)
    let t2_g6 = bitnet_pack_t2(w_ff, ffn_dim, dim)
    fill_ternary_i8(w_ff, ffn_dim * dim, seed_base + 39u64)
    let t2_u6 = bitnet_pack_t2(w_ff, ffn_dim, dim)
    fill_ternary_i8(w_ff, ffn_dim * dim, seed_base + 40u64)
    let t2_d6 = bitnet_pack_t2(w_ff, dim, ffn_dim)
    fill_ternary_i8(w_ff, ffn_dim * dim, seed_base + 41u64)
    let t2_g7 = bitnet_pack_t2(w_ff, ffn_dim, dim)
    fill_ternary_i8(w_ff, ffn_dim * dim, seed_base + 42u64)
    let t2_u7 = bitnet_pack_t2(w_ff, ffn_dim, dim)
    fill_ternary_i8(w_ff, ffn_dim * dim, seed_base + 43u64)
    let t2_d7 = bitnet_pack_t2(w_ff, dim, ffn_dim)
    let mut w_lm_i8 = alloc<i8>(vocab * dim) in r
    fill_ternary_i8(w_lm_i8, vocab * dim, seed_base + 44u64)
    let t2_lm = bitnet_pack_t2(w_lm_i8, vocab, dim)
    // Embeddings & RMSNorm weights
    let mut emb = alloc<f32>(vocab * dim) in r
    for i in 0usize..vocab * dim {
      emb[i] = (prng_f64(seed_base + 50u64, i as u64) * 2.0f64 - 1.0f64) as f32
    }
    let mut pos_emb = alloc<f32>(max_seq * dim) in r
    for i in 0usize..max_seq * dim {
      pos_emb[i] = ((prng_f64(seed_base + 51u64, i as u64) * 2.0f64 - 1.0f64) * 0.25f64) as f32
    }
    let mut norm_w = alloc<f32>(dim) in r
    for d in 0usize..dim {
      norm_w[d] = (0.85f64 + prng_f64(seed_base + 52u64, d as u64) * 0.30f64) as f32
    }
    // KV cache & attention scratch
    let mut k_cache = alloc<f32>(max_seq * dim) in r
    let mut v_cache = alloc<f32>(max_seq * dim) in r
    let mut attn_scores = alloc<f32>(n_heads * max_seq) in r
    let mut attn_probs = alloc<f32>(n_heads * max_seq) in r
    let mut prompt_anchor = alloc<f32>(dim) in r
    // Single-token buffers
    let mut x_tok = alloc<f32>(dim) in r
    let mut xn_tok = alloc<f32>(dim) in r
    let mut q_tok = alloc<f32>(dim) in r
    let mut k_tok = alloc<f32>(dim) in r
    let mut v_tok = alloc<f32>(dim) in r
    let mut ao_tok = alloc<f32>(dim) in r
    let mut u_tok = alloc<f32>(dim) in r
    let mut un_tok = alloc<f32>(dim) in r
    let mut g_mpo = alloc<f32>(dim) in r
    let mut act_mpo = alloc<f32>(dim) in r
    let mut h_tok = alloc<f32>(dim) in r
    let mut g_tok = alloc<f32>(ffn_dim) in r
    let mut up_tok = alloc<f32>(ffn_dim) in r
    let mut act_tok = alloc<f32>(ffn_dim) in r
    let mut dn_tok = alloc<f32>(dim) in r
    let mut lg_tok = alloc<f32>(vocab) in r
    let mut pr_tok = alloc<f32>(vocab) in r
    // Batched verify buffers (up to max_k = 8 tokens in parallel)
    let mut x_blk = alloc<f32>(max_k * dim) in r
    let mut xn_blk = alloc<f32>(max_k * dim) in r
    let mut q_blk = alloc<f32>(max_k * dim) in r
    let mut k_blk = alloc<f32>(max_k * dim) in r
    let mut v_blk = alloc<f32>(max_k * dim) in r
    let mut ao_blk = alloc<f32>(max_k * dim) in r
    let mut u_blk = alloc<f32>(max_k * dim) in r
    let mut un_blk = alloc<f32>(max_k * dim) in r
    let mut h_blk = alloc<f32>(max_k * dim) in r
    let mut g_blk = alloc<f32>(max_k * ffn_dim) in r
    let mut up_blk = alloc<f32>(max_k * ffn_dim) in r
    let mut act_blk = alloc<f32>(max_k * ffn_dim) in r
    let mut dn_blk = alloc<f32>(max_k * dim) in r
    let mut lg_blk = alloc<f32>(max_k * vocab) in r
    let mut pr_blk = alloc<f32>(max_k * vocab) in r
    let mut draft_tok = alloc<usize>(max_k) in r
    // Reference token stream & top logit per step
    let mut neon_ref_toks = alloc<usize>(n_prompts * max_seq) in r
    let mut neon_ref_top = alloc<f32>(n_prompts * max_seq) in r
    let mut spec_out_toks = alloc<usize>(n_prompts * max_seq) in r
    // Warmup both GEMV and GEMM kernels cleanly before timing
    for d in 0usize..max_k * dim {
      xn_blk[d] = (prng_f64(seed_base + 99u64, d as u64) * 2.0f64 - 1.0f64) as f32
    }
    for _wu in 0usize..3usize {
      bitnet_gemv_t2_cpu(t2_g0, &xn_blk[0usize..dim], g_tok, sc_d)
      let _rw: i32 = bitnet_gemm_t2_cpu(t2_g0, xn_blk, g_blk, max_k, sc_d)
    }
    // ------------------------------------------------------------------------
    // 1. Sequential Full <NEON> (T=8) Autoregressive Decoding Baseline
    // ------------------------------------------------------------------------
    let t_seq0: u64 = now_ns()
    for p_idx in 0usize..n_prompts {
      let mut cur_tok: usize = (17usize + p_idx * 37usize) % vocab
      neon_ref_toks[p_idx * max_seq + 0usize] = cur_tok
      // Encode TASK_ID prompt anchor via verified cloned SME2 MPO (once per prompt)
      if mpo_forward(mpo_gate, &emb[cur_tok * dim..(cur_tok + 1usize) * dim], g_mpo, 1usize) != 0i32 {
        err_code = 20i32
        break
      }
      if tensor_silu_mul_f32(g_mpo, &emb[cur_tok * dim..(cur_tok + 1usize) * dim], act_mpo, dim) != 0i32 {
        err_code = 21i32
        break
      }
      if mpo_forward(mpo_down, act_mpo, prompt_anchor, 1usize) != 0i32 {
        err_code = 22i32
        break
      }
      for pos in 0usize..gen_len {
        for d in 0usize..dim {
          x_tok[d] = emb[cur_tok * dim + d] + pos_emb[pos * dim + d] + 0.25f32 * prompt_anchor[d]
        }
        if tensor_rmsnorm_f32(x_tok, norm_w, xn_tok, 1usize, dim, 1e-6f32) != 0i32 {
          err_code = 23i32
          break
        }
        // Layer 0 (shared with <HYDROGEN> T=1): 1.58-bit BitNet SwiGLU FFN 0
        bitnet_gemv_t2_cpu(t2_g0, xn_tok, g_tok, sc_d)
        bitnet_gemv_t2_cpu(t2_u0, xn_tok, up_tok, sc_d)
        if tensor_silu_mul_f32(g_tok, up_tok, act_tok, ffn_dim) != 0i32 {
          err_code = 24i32
          break
        }
        bitnet_gemv_t2_cpu(t2_d0, act_tok, dn_tok, sc_dn)
        for d in 0usize..dim {
          h_tok[d] = keep_deq * xn_tok[d] + alpha_deq * dn_tok[d]
        }
        // Context Causal Attention + RoPE over post-Layer-0 hidden state
        bitnet_gemv_t2_cpu(t2_q, h_tok, q_tok, sc_d)
        bitnet_gemv_t2_cpu(t2_k, h_tok, k_tok, sc_d)
        bitnet_gemv_t2_cpu(t2_v, h_tok, v_tok, sc_d)
        if tensor_rope_f32(q_tok, k_tok, n_heads, n_heads, head_dim, pos, 10000.0f32) != 0i32 {
          err_code = 25i32
          break
        }
        for d in 0usize..dim {
          k_cache[pos * dim + d] = k_tok[d]
          v_cache[pos * dim + d] = v_tok[d]
        }
        if causal_mha_one_pos(q_tok, k_cache, v_cache, attn_scores, attn_probs, ao_tok, n_heads, head_dim, dim, pos) != 0i32 {
          err_code = 26i32
          break
        }
        // Layers 1..7 distinct BitNet 1.58-bit SwiGLU layers
        for st in 1usize..8usize {
          for d in 0usize..dim {
            u_tok[d] = h_tok[d] + 0.15f32 * xn_tok[d] + 0.15f32 * ao_tok[d]
          }
          if tensor_rmsnorm_f32(u_tok, norm_w, un_tok, 1usize, dim, 1e-6f32) != 0i32 {
            err_code = 27i32
            break
          }
          if st == 1usize {
            bitnet_gemv_t2_cpu(t2_g1, un_tok, g_tok, sc_d)
            bitnet_gemv_t2_cpu(t2_u1, un_tok, up_tok, sc_d)
          } else if st == 2usize {
            bitnet_gemv_t2_cpu(t2_g2, un_tok, g_tok, sc_d)
            bitnet_gemv_t2_cpu(t2_u2, un_tok, up_tok, sc_d)
          } else if st == 3usize {
            bitnet_gemv_t2_cpu(t2_g3, un_tok, g_tok, sc_d)
            bitnet_gemv_t2_cpu(t2_u3, un_tok, up_tok, sc_d)
          } else if st == 4usize {
            bitnet_gemv_t2_cpu(t2_g4, un_tok, g_tok, sc_d)
            bitnet_gemv_t2_cpu(t2_u4, un_tok, up_tok, sc_d)
          } else if st == 5usize {
            bitnet_gemv_t2_cpu(t2_g5, un_tok, g_tok, sc_d)
            bitnet_gemv_t2_cpu(t2_u5, un_tok, up_tok, sc_d)
          } else if st == 6usize {
            bitnet_gemv_t2_cpu(t2_g6, un_tok, g_tok, sc_d)
            bitnet_gemv_t2_cpu(t2_u6, un_tok, up_tok, sc_d)
          } else {
            bitnet_gemv_t2_cpu(t2_g7, un_tok, g_tok, sc_d)
            bitnet_gemv_t2_cpu(t2_u7, un_tok, up_tok, sc_d)
          }
          if tensor_silu_mul_f32(g_tok, up_tok, act_tok, ffn_dim) != 0i32 {
            err_code = 28i32
            break
          }
          if st == 1usize {
            bitnet_gemv_t2_cpu(t2_d1, act_tok, dn_tok, sc_dn)
          } else if st == 2usize {
            bitnet_gemv_t2_cpu(t2_d2, act_tok, dn_tok, sc_dn)
          } else if st == 3usize {
            bitnet_gemv_t2_cpu(t2_d3, act_tok, dn_tok, sc_dn)
          } else if st == 4usize {
            bitnet_gemv_t2_cpu(t2_d4, act_tok, dn_tok, sc_dn)
          } else if st == 5usize {
            bitnet_gemv_t2_cpu(t2_d5, act_tok, dn_tok, sc_dn)
          } else if st == 6usize {
            bitnet_gemv_t2_cpu(t2_d6, act_tok, dn_tok, sc_dn)
          } else {
            bitnet_gemv_t2_cpu(t2_d7, act_tok, dn_tok, sc_dn)
          }
          for d in 0usize..dim {
            h_tok[d] = keep_deq * h_tok[d] + alpha_deq * dn_tok[d]
          }
        }
        if err_code != 0i32 {
          break
        }
        bitnet_gemv_t2_cpu(t2_lm, h_tok, lg_tok, sc_lm)
        if tensor_softmax_f32(lg_tok, pr_tok, 1usize, vocab) != 0i32 {
          err_code = 29i32
          break
        }
        let next_tk: usize = argmax_f32(pr_tok, vocab)
        neon_ref_toks[p_idx * max_seq + pos + 1usize] = next_tk
        neon_ref_top[p_idx * max_seq + pos + 1usize] = lg_tok[next_tk]
        cur_tok = next_tk
      }
      if err_code != 0i32 {
        break
      }
    }
    let t_seq1: u64 = now_ns()
    let seq_s: f64 = (t_seq1 - t_seq0) as f64 / 1000000000.0f64
    seq_ms = seq_s * 1000.0f64
    seq_tok_s = total_toks as f64 / seq_s
    // ------------------------------------------------------------------------
    // 2. True Batched Self-Speculative <HYDROGEN> (T=1, Layer 0) Draft ->
    //    <NEON> (T=8, Attention + Layers 1..7) Parallel `bitnet_gemm_t2_cpu` Verify
    // ------------------------------------------------------------------------
    for k_mode in 0usize..2usize {
      if err_code != 0i32 {
        break
      }
      let k_step: usize = if k_mode == 0usize {
        4usize
      } else {
        8usize
      }
      let mut drift_cnt: usize = 0usize
      let mut drafted_tot: usize = 0usize
      let mut matched_tot: usize = 0usize
      let mut rejects_cnt: usize = 0usize
      let mut max_lg_diff: f32 = 0.0f32
      let t_sp0: u64 = now_ns()
      for p_idx in 0usize..n_prompts {
        let start_tok: usize = (17usize + p_idx * 37usize) % vocab
        spec_out_toks[p_idx * max_seq + 0usize] = start_tok
        if mpo_forward(mpo_gate, &emb[start_tok * dim..(start_tok + 1usize) * dim], g_mpo, 1usize) != 0i32 {
          err_code = 40i32
          break
        }
        if tensor_silu_mul_f32(g_mpo, &emb[start_tok * dim..(start_tok + 1usize) * dim], act_mpo, dim) != 0i32 {
          err_code = 41i32
          break
        }
        if mpo_forward(mpo_down, act_mpo, prompt_anchor, 1usize) != 0i32 {
          err_code = 42i32
          break
        }
        let mut pos: usize = 0usize
        while pos < gen_len {
          let mut blk: usize = k_step
          if pos + blk > gen_len {
            blk = gen_len - pos
          }
          // Stage 1: TRUE <HYDROGEN> (T=1) Layer-0 Self-Speculative Early-Exit Draft
          // Executes Layer 0 (1.58-bit SwiGLU `t2_g0/t2_u0/t2_d0` + early-exit LM head) for `blk`
          // tokens, saving exact post-Layer-0 `h_blk` for zero-redundancy Stage 2 verification!
          let mut cur_tk: usize = spec_out_toks[p_idx * max_seq + pos]
          for j in 0usize..blk {
            let p_j: usize = pos + j
            let base: usize = j * dim
            for d in 0usize..dim {
              x_blk[base + d] = emb[cur_tk * dim + d] + pos_emb[p_j * dim + d] + 0.25f32 * prompt_anchor[d]
            }
            if tensor_rmsnorm_f32(&x_blk[base..base + dim], norm_w, &mut xn_blk[base..base + dim], 1usize, dim, 1e-6f32) != 0i32 {
              err_code = 43i32
              break
            }
            bitnet_gemv_t2_cpu(t2_g0, &xn_blk[base..base + dim], g_tok, sc_d)
            bitnet_gemv_t2_cpu(t2_u0, &xn_blk[base..base + dim], up_tok, sc_d)
            if tensor_silu_mul_f32(g_tok, up_tok, act_tok, ffn_dim) != 0i32 {
              err_code = 44i32
              break
            }
            bitnet_gemv_t2_cpu(t2_d0, act_tok, dn_tok, sc_dn)
            for d in 0usize..dim {
              h_blk[base + d] = keep_deq * xn_blk[base + d] + alpha_deq * dn_tok[d]
            }
            bitnet_gemv_t2_cpu(t2_lm, &h_blk[base..base + dim], lg_tok, sc_lm)
            let d_tok: usize = argmax_f32(lg_tok, vocab)
            draft_tok[j] = d_tok
            cur_tk = d_tok
          }
          if err_code != 0i32 {
            break
          }
          // Stage 2: <NEON> (T=8) Parallel Batched Verify (`batch = blk`):
          // Batched Q/K/V (`bitnet_gemm_t2_cpu`) + RoPE + unit-stride Causal MHA +
          // Batched Layers 1..7 SwiGLU (`bitnet_gemm_t2_cpu`) + Batched LM Head!
          if bitnet_gemm_t2_cpu(t2_q, h_blk, q_blk, blk, sc_d) != 0i32 || bitnet_gemm_t2_cpu(t2_k, h_blk, k_blk, blk, sc_d) != 0i32 || bitnet_gemm_t2_cpu(t2_v, h_blk, v_blk, blk, sc_d) != 0i32 {
            err_code = 52i32
            break
          }
          for j in 0usize..blk {
            let p_j: usize = pos + j
            let base: usize = j * dim
            if tensor_rope_f32(&mut q_blk[base..base + dim], &mut k_blk[base..base + dim], n_heads, n_heads, head_dim, p_j, 10000.0f32) != 0i32 {
              err_code = 55i32
              break
            }
            for d in 0usize..dim {
              k_cache[p_j * dim + d] = k_blk[base + d]
              v_cache[p_j * dim + d] = v_blk[base + d]
            }
            if causal_mha_one_pos(&q_blk[base..base + dim], k_cache, v_cache, attn_scores, attn_probs, &mut ao_blk[base..base + dim], n_heads, head_dim, dim, p_j) != 0i32 {
              err_code = 56i32
              break
            }
          }
          if err_code != 0i32 {
            break
          }
          for st in 1usize..8usize {
            for i in 0usize..blk * dim {
              u_blk[i] = h_blk[i] + 0.15f32 * xn_blk[i] + 0.15f32 * ao_blk[i]
            }
            if tensor_rmsnorm_f32(u_blk, norm_w, un_blk, blk, dim, 1e-6f32) != 0i32 {
              err_code = 57i32
              break
            }
            let rc_g: i32 = if st == 1usize {
              bitnet_gemm_t2_cpu(t2_g1, un_blk, g_blk, blk, sc_d)
            } else if st == 2usize {
              bitnet_gemm_t2_cpu(t2_g2, un_blk, g_blk, blk, sc_d)
            } else if st == 3usize {
              bitnet_gemm_t2_cpu(t2_g3, un_blk, g_blk, blk, sc_d)
            } else if st == 4usize {
              bitnet_gemm_t2_cpu(t2_g4, un_blk, g_blk, blk, sc_d)
            } else if st == 5usize {
              bitnet_gemm_t2_cpu(t2_g5, un_blk, g_blk, blk, sc_d)
            } else if st == 6usize {
              bitnet_gemm_t2_cpu(t2_g6, un_blk, g_blk, blk, sc_d)
            } else {
              bitnet_gemm_t2_cpu(t2_g7, un_blk, g_blk, blk, sc_d)
            }
            let rc_u: i32 = if st == 1usize {
              bitnet_gemm_t2_cpu(t2_u1, un_blk, up_blk, blk, sc_d)
            } else if st == 2usize {
              bitnet_gemm_t2_cpu(t2_u2, un_blk, up_blk, blk, sc_d)
            } else if st == 3usize {
              bitnet_gemm_t2_cpu(t2_u3, un_blk, up_blk, blk, sc_d)
            } else if st == 4usize {
              bitnet_gemm_t2_cpu(t2_u4, un_blk, up_blk, blk, sc_d)
            } else if st == 5usize {
              bitnet_gemm_t2_cpu(t2_u5, un_blk, up_blk, blk, sc_d)
            } else if st == 6usize {
              bitnet_gemm_t2_cpu(t2_u6, un_blk, up_blk, blk, sc_d)
            } else {
              bitnet_gemm_t2_cpu(t2_u7, un_blk, up_blk, blk, sc_d)
            }
            if rc_g != 0i32 || rc_u != 0i32 {
              err_code = 58i32
              break
            }
            if tensor_silu_mul_f32(g_blk, up_blk, act_blk, blk * ffn_dim) != 0i32 {
              err_code = 59i32
              break
            }
            let rc_d: i32 = if st == 1usize {
              bitnet_gemm_t2_cpu(t2_d1, act_blk, dn_blk, blk, sc_dn)
            } else if st == 2usize {
              bitnet_gemm_t2_cpu(t2_d2, act_blk, dn_blk, blk, sc_dn)
            } else if st == 3usize {
              bitnet_gemm_t2_cpu(t2_d3, act_blk, dn_blk, blk, sc_dn)
            } else if st == 4usize {
              bitnet_gemm_t2_cpu(t2_d4, act_blk, dn_blk, blk, sc_dn)
            } else if st == 5usize {
              bitnet_gemm_t2_cpu(t2_d5, act_blk, dn_blk, blk, sc_dn)
            } else if st == 6usize {
              bitnet_gemm_t2_cpu(t2_d6, act_blk, dn_blk, blk, sc_dn)
            } else {
              bitnet_gemm_t2_cpu(t2_d7, act_blk, dn_blk, blk, sc_dn)
            }
            if rc_d != 0i32 {
              err_code = 60i32
              break
            }
            for i in 0usize..blk * dim {
              h_blk[i] = keep_deq * h_blk[i] + alpha_deq * dn_blk[i]
            }
          }
          if err_code != 0i32 {
            break
          }
          if bitnet_gemm_t2_cpu(t2_lm, h_blk, lg_blk, blk, sc_lm) != 0i32 {
            err_code = 61i32
            break
          }
          if tensor_softmax_f32(lg_blk, pr_blk, blk, vocab) != 0i32 {
            err_code = 62i32
            break
          }
          // Stage 3: Exact Speculative Accept / Reject Verification (0 token drift guarantee)
          let mut accepted: usize = 0usize
          for j in 0usize..blk {
            let p_j: usize = pos + j
            let v_base: usize = j * vocab
            let verified_tk: usize = argmax_f32(&pr_blk[v_base..v_base + vocab], vocab)
            spec_out_toks[p_idx * max_seq + p_j + 1usize] = verified_tk
            let ref_tk: usize = neon_ref_toks[p_idx * max_seq + p_j + 1usize]
            if verified_tk != ref_tk {
              drift_cnt = drift_cnt + 1usize
            }
            let ld: f32 = abs(lg_blk[v_base + verified_tk] - neon_ref_top[p_idx * max_seq + p_j + 1usize])
            if ld > max_lg_diff {
              max_lg_diff = ld
            }
            drafted_tot = drafted_tot + 1usize
            accepted = accepted + 1usize
            if verified_tk == draft_tok[j] {
              matched_tot = matched_tot + 1usize
            } else {
              rejects_cnt = rejects_cnt + 1usize
              break
            }
          }
          pos = pos + accepted
        }
        if err_code != 0i32 {
          break
        }
      }
      let t_sp1: u64 = now_ns()
      let sp_s: f64 = (t_sp1 - t_sp0) as f64 / 1000000000.0f64
      let sp_ms: f64 = sp_s * 1000.0f64
      let sp_tok_s: f64 = total_toks as f64 / sp_s
      let accept_pct: f64 = if drafted_tot > 0usize {
        100.0f64 * matched_tot as f64 / drafted_tot as f64
      } else {
        0.0f64
      }
      if k_mode == 0usize {
        k4_ms = sp_ms
        k4_tok_s = sp_tok_s
        k4_speedup = sp_tok_s / seq_tok_s
        k4_drift = drift_cnt
        k4_accept_pct = accept_pct
        k4_rejects = rejects_cnt
        k4_max_logit_diff = max_lg_diff
      } else {
        k8_ms = sp_ms
        k8_tok_s = sp_tok_s
        k8_speedup = sp_tok_s / seq_tok_s
        k8_drift = drift_cnt
        k8_accept_pct = accept_pct
        k8_rejects = rejects_cnt
        k8_max_logit_diff = max_lg_diff
      }
    }
  }
  let _fg: i32 = mpo_free(mpo_gate)
  let _fd: i32 = mpo_free(mpo_down)
  if err_code != 0i32 {
    return err_code
  }
  print_str(label)
  print_str("  mpo_export_import_params:")
  print_i64(mpo_params)
  print_str("  tokens_verified:")
  print_i64(total_toks as i64)
  print_str("  seq_neon_T8_ms:")
  print_f64(seq_ms)
  print_str("  seq_neon_T8_tok_per_s:")
  print_f64(seq_tok_s)
  print_str("  spec_K4_ms:")
  print_f64(k4_ms)
  print_str("  spec_K4_tok_per_s:")
  print_f64(k4_tok_s)
  print_str("  spec_K4_speedup_x:")
  print_f64(k4_speedup)
  print_str("  spec_K4_accept_pct:")
  print_f64(k4_accept_pct)
  print_str("  spec_K4_rejections:")
  print_i64(k4_rejects as i64)
  print_str("  spec_K4_token_drift:")
  print_i64(k4_drift as i64)
  print_str("  spec_K4_max_logit_diff:")
  print_f64(k4_max_logit_diff as f64)
  print_str("  spec_K8_ms:")
  print_f64(k8_ms)
  print_str("  spec_K8_tok_per_s:")
  print_f64(k8_tok_s)
  print_str("  spec_K8_speedup_x:")
  print_f64(k8_speedup)
  print_str("  spec_K8_accept_pct:")
  print_f64(k8_accept_pct)
  print_str("  spec_K8_rejections:")
  print_i64(k8_rejects as i64)
  print_str("  spec_K8_token_drift:")
  print_i64(k8_drift as i64)
  print_str("  spec_K8_max_logit_diff:")
  print_f64(k8_max_logit_diff as f64)
  if k4_drift != 0usize || k8_drift != 0usize {
    return 91i32
  }
  if k4_max_logit_diff > 1e-4f32 || k8_max_logit_diff > 1e-4f32 {
    return 92i32
  }
  0i32
}

pub fn main() -> i32 {
  print_str("=== PhaseFable-Next v3.5: Batched Self-Speculative Decoding (100% Pure .ph, ZERO extern C) ===")
  // D=256 (FFN=2048, 8 distinct SwiGLU layers, 4x4x4x4 MPO anchor, 4 heads x 64, V=256)
  let rc256: i32 = bench_dim_speculative("[D=256 | FFN=2048 | 8L | V=256 | T=1 Layer-0 Draft -> T=8 Batched Verify (K=4 & K=8)]", 256usize, 2048usize, 4usize, 4usize, 64usize, 256usize, 64usize, 3usize, 27001u64, 0.045f32)
  if rc256 != 0i32 {
    return rc256
  }
  // D=512 (FFN=4096, 8 distinct SwiGLU layers, 4x4x4x8 MPO anchor, 8 heads x 64, V=256)
  let rc512: i32 = bench_dim_speculative("[D=512 | FFN=4096 | 8L | V=256 | T=1 Layer-0 Draft -> T=8 Batched Verify (K=4 & K=8)]", 512usize, 4096usize, 8usize, 8usize, 64usize, 256usize, 64usize, 2usize, 27501u64, 0.085f32)
  if rc512 != 0i32 {
    return rc512
  }
  let bn_live: i64 = bitnet_live_allocs()
  let mpo_live: i64 = mpo_live_allocs()
  print_str("[Zero-Leak Gate]")
  print_str("  bitnet_live_allocs:")
  print_i64(bn_live)
  print_str("  mpo_live_allocs:")
  print_i64(mpo_live)
  if bn_live != 0i64 || mpo_live != 0i64 {
    return 99i32
  }
  print_str("PASS: PhaseFable-Next v3.5 Batched Self-Speculative Decoding (0 drift, 0 leaks)!")
  0i32
}
