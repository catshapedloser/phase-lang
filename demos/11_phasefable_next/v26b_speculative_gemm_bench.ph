// Sprint V2.6B Co-Evolution Proof:
// 100% Pure Native Phase (.ph) — ZERO `extern "C"`, ZERO Python/PyTorch!
//
// Proves all Sprint V2.6B native silicon ML & Metal PBR builtins together:
//   1. Batched `K=4` / `B=16` `bitnet_gemm_t2_cpu` vs sequential `bitnet_gemv_t2_cpu`
//      (bit-exact 0.0 diff; closes PhaseFable-Next v3's speculative-verify memory bottleneck)
//   2. `mpo_export_f32` / `mpo_import_f32` bit-exact round-trip (0.0 diff) + all 6 fused NEON ops
//      (`tensor_rmsnorm_f32`, `tensor_silu_mul_f32`, `tensor_softmax_f32`,
//       `tensor_rope_f32`, `tensor_kl_div_f32` with central FD < 1e-5, `tensor_adamw_f32`)
//   3. Native zero-`extern "C"` Metal PBR compute shader dispatch
//      (`gpu_shader_load` + `gpu_dispatch_rgb` + `gpu_shader_free`, `gpu_gfx_live_allocs() == 0`)
fn bench_bitnet_case(label: str, rows: usize, cols: usize, batch: usize, warmup: usize, iters: usize) -> i32 {
  let mut max_diff: f32 = 0.0f32
  let mut seq_us: f64 = 0.0f64
  let mut gemm_us: f64 = 0.0f64
  let mut checksum_acc: f64 = 0.0f64
  region r {
    let n_w: usize = rows * cols
    let mut w_i8 = alloc<i8>(n_w) in r
    for i in 0usize..n_w {
      let rv: u64 = prng_u64(26011u64, i as u64) % 3u64
      w_i8[i] = if rv == 0u64 {
        -1i8
      } else if rv == 1u64 {
        0i8
      } else {
        1i8
      }
    }
    let w_t2 = bitnet_pack_t2(w_i8, rows, cols)
    let mut x_batch = alloc<f32>(batch * cols) in r
    let mut y_seq = alloc<f32>(batch * rows) in r
    let mut y_gemm = alloc<f32>(batch * rows) in r
    for b in 0usize..batch {
      for c in 0usize..cols {
        let idx: usize = b * cols + c
        let u: f64 = prng_f64(26022u64, idx as u64)
        x_batch[idx] = (u * 2.0f64 - 1.0f64) as f32
      }
    }
    let scale: f32 = 0.625f32
    // Warmup both paths and check bit-exact parity across all batch * rows outputs
    for _w in 0usize..warmup {
      for b in 0usize..batch {
        bitnet_gemv_t2_cpu(w_t2, &x_batch[b * cols..(b + 1usize) * cols], &mut y_seq[b * rows..(b + 1usize) * rows], scale)
      }
      let rc_w: i32 = bitnet_gemm_t2_cpu(w_t2, x_batch, y_gemm, batch, scale)
      if rc_w != 0i32 {
        return 11i32
      }
    }
    for i in 0usize..batch * rows {
      let d: f32 = abs(y_gemm[i] - y_seq[i])
      if d > max_diff {
        max_diff = d
      }
      checksum_acc = checksum_acc + y_gemm[i] as f64
    }
    if max_diff != 0.0f32 {
      return 12i32
    }
    // Timed sequential GEMV baseline
    let t_seq0: u64 = now_ns()
    for _it in 0usize..iters {
      for b in 0usize..batch {
        bitnet_gemv_t2_cpu(w_t2, &x_batch[b * cols..(b + 1usize) * cols], &mut y_seq[b * rows..(b + 1usize) * rows], scale)
      }
    }
    let t_seq1: u64 = now_ns()
    // Timed batched GEMM (Sprint V2.6B)
    let t_gemm0: u64 = now_ns()
    for _it in 0usize..iters {
      let rc_b: i32 = bitnet_gemm_t2_cpu(w_t2, x_batch, y_gemm, batch, scale)
      if rc_b != 0i32 {
        return 13i32
      }
    }
    let t_gemm1: u64 = now_ns()
    seq_us = (t_seq1 - t_seq0) as f64 / (iters as f64 * 1000.0f64)
    gemm_us = (t_gemm1 - t_gemm0) as f64 / (iters as f64 * 1000.0f64)
    checksum_acc = checksum_acc + y_seq[0usize] as f64 + y_gemm[0usize] as f64
  }
  let speedup: f64 = seq_us / gemm_us
  let seq_tok_s: f64 = batch as f64 * 1000000.0f64 / seq_us
  let gemm_tok_s: f64 = batch as f64 * 1000000.0f64 / gemm_us
  print_str(label)
  print_str("  max_diff_vs_gemv:")
  print_f64(max_diff as f64)
  print_str("  seq_gemv_us:")
  print_f64(seq_us)
  print_str("  batched_gemm_us:")
  print_f64(gemm_us)
  print_str("  speedup_x:")
  print_f64(speedup)
  print_str("  seq_tok_per_s:")
  print_f64(seq_tok_s)
  print_str("  gemm_tok_per_s:")
  print_f64(gemm_tok_s)
  if !(checksum_acc == checksum_acc) {
    return 14i32
  }
  0i32
}

fn verify_mpo_and_neon_ops() -> i32 {
  let mut param_diff: f32 = 0.0f32
  let mut fwd_diff: f32 = 0.0f32
  let mut kl_fd_max_err: f64 = 0.0f64
  let mut adamw_loss0: f64 = 0.0f64
  let mut adamw_loss1: f64 = 0.0f64
  let mut nparams_out: i64 = 0i64
  region r {
    // 1. MPO D=256 (4x4x4x4, chi=4) export_f32 / import_f32 bit-exact round-trip
    let h1: i64 = mpo_create(4usize, 4usize, 4usize, 4usize, 4usize, 26001u64)
    let h2: i64 = mpo_create(4usize, 4usize, 4usize, 4usize, 4usize, 99002u64)
    if h1 <= 0i64 || h2 <= 0i64 {
      return 21i32
    }
    let nparams: i64 = mpo_total_params(h1)
    let dim_tot: i64 = mpo_dim_total(h1)
    if nparams <= 0i64 || dim_tot != 256i64 {
      let _f1: i32 = mpo_free(h1)
      let _f2: i32 = mpo_free(h2)
      return 22i32
    }
    nparams_out = nparams
    let mut pbuf1 = alloc<f32>(nparams as usize) in r
    let mut pbuf2 = alloc<f32>(nparams as usize) in r
    let nexp1: i64 = mpo_export_f32(h1, pbuf1)
    let nimp2: i64 = mpo_import_f32(h2, pbuf1)
    let nexp2: i64 = mpo_export_f32(h2, pbuf2)
    if nexp1 != nparams || nimp2 != nparams || nexp2 != nparams {
      let _f1: i32 = mpo_free(h1)
      let _f2: i32 = mpo_free(h2)
      return 23i32
    }
    for i in 0usize..nparams as usize {
      let d: f32 = abs(pbuf1[i] - pbuf2[i])
      if d > param_diff {
        param_diff = d
      }
    }
    let b_mpo: usize = 16usize
    let d_mpo: usize = 256usize
    let mut mx = alloc<f32>(b_mpo * d_mpo) in r
    let mut my1 = alloc<f32>(b_mpo * d_mpo) in r
    let mut my2 = alloc<f32>(b_mpo * d_mpo) in r
    for i in 0usize..b_mpo * d_mpo {
      mx[i] = (prng_f64(26033u64, i as u64) * 2.0f64 - 1.0f64) as f32
    }
    let rc_f1: i32 = mpo_forward(h1, mx, my1, b_mpo)
    let rc_f2: i32 = mpo_forward(h2, mx, my2, b_mpo)
    let _f1: i32 = mpo_free(h1)
    let _f2: i32 = mpo_free(h2)
    if rc_f1 != 0i32 || rc_f2 != 0i32 {
      return 24i32
    }
    for i in 0usize..b_mpo * d_mpo {
      let d: f32 = abs(my1[i] - my2[i])
      if d > fwd_diff {
        fwd_diff = d
      }
    }
    if param_diff != 0.0f32 || fwd_diff != 0.0f32 {
      return 25i32
    }
    // 2. Fused NEON RMSNorm (4 x 256, non-unit varied weights + elementwise ref < 1e-5)
    let n_rows: usize = 4usize
    let dim: usize = 256usize
    let mut rx = alloc<f32>(n_rows * dim) in r
    let mut rw = alloc<f32>(dim) in r
    let mut ro = alloc<f32>(n_rows * dim) in r
    for i in 0usize..n_rows * dim {
      rx[i] = (prng_f64(26044u64, i as u64) * 4.0f64 - 2.0f64) as f32
    }
    for j in 0usize..dim {
      rw[j] = (0.5f64 + prng_f64(26045u64, j as u64) * 1.5f64) as f32
    }
    if tensor_rmsnorm_f32(rx, rw, ro, n_rows, dim, 1e-6f32) != 0i32 {
      return 26i32
    }
    for row in 0usize..n_rows {
      let mut ss: f64 = 0.0f64
      for j in 0usize..dim {
        let v: f64 = rx[row * dim + j] as f64
        ss = ss + v * v
      }
      let inv_rms: f64 = 1.0f64 / sqrt(ss / dim as f64 + 1e-6f64)
      for j in 0usize..dim {
        let ref_v: f64 = rx[row * dim + j] as f64 * inv_rms * rw[j] as f64
        if abs(ro[row * dim + j] as f64 - ref_v) > 1e-5f64 {
          return 27i32
        }
      }
    }
    // 3. Fused NEON SiLU * up (256, elementwise ref < 1e-5)
    let mut gate = alloc<f32>(dim) in r
    let mut up = alloc<f32>(dim) in r
    let mut sout = alloc<f32>(dim) in r
    for j in 0usize..dim {
      gate[j] = (prng_f64(26055u64, j as u64) * 6.0f64 - 3.0f64) as f32
      up[j] = (prng_f64(26056u64, j as u64) * 2.0f64 - 1.0f64) as f32
    }
    if tensor_silu_mul_f32(gate, up, sout, dim) != 0i32 {
      return 28i32
    }
    for j in 0usize..dim {
      let g: f64 = gate[j] as f64
      let ref_v: f64 = g / (1.0f64 + exp(-g)) * up[j] as f64
      if abs(sout[j] as f64 - ref_v) > 1e-5f64 {
        return 29i32
      }
    }
    // 4. Fused NEON Softmax (4 x 256, elementwise ref < 1e-5 + sum==1 + argmax)
    let mut sp = alloc<f32>(n_rows * dim) in r
    if tensor_softmax_f32(rx, sp, n_rows, dim) != 0i32 {
      return 30i32
    }
    for row in 0usize..n_rows {
      let mut psum: f64 = 0.0f64
      let mut max_in_idx: usize = 0usize
      let mut max_out_idx: usize = 0usize
      let mut row_max: f64 = rx[row * dim] as f64
      for j in 0usize..dim {
        let xv: f64 = rx[row * dim + j] as f64
        if xv > row_max {
          row_max = xv
        }
      }
      let mut ref_denom: f64 = 0.0f64
      for j in 0usize..dim {
        ref_denom = ref_denom + exp(rx[row * dim + j] as f64 - row_max)
      }
      for j in 0usize..dim {
        let p: f64 = sp[row * dim + j] as f64
        let ref_p: f64 = exp(rx[row * dim + j] as f64 - row_max) / ref_denom
        if !(p > 0.0f64) || abs(p - ref_p) > 1e-5f64 {
          return 31i32
        }
        psum = psum + p
        if rx[row * dim + j] > rx[row * dim + max_in_idx] {
          max_in_idx = j
        }
        if sp[row * dim + j] > sp[row * dim + max_out_idx] {
          max_out_idx = j
        }
      }
      if abs(psum - 1.0f64) > 1e-5f64 || max_in_idx != max_out_idx {
        return 32i32
      }
    }
    // 5. Fused NEON RoPE (4 heads x 64 dim, pos=17, exact half-split rotation ref < 1e-5)
    let mut rq = alloc<f32>(dim) in r
    let mut rk = alloc<f32>(dim) in r
    let mut rq_orig = alloc<f32>(dim) in r
    let mut rk_orig = alloc<f32>(dim) in r
    let mut qn0: f64 = 0.0f64
    let mut kn0: f64 = 0.0f64
    for j in 0usize..dim {
      let qv: f32 = (prng_f64(26066u64, j as u64) * 2.0f64 - 1.0f64) as f32
      let kv: f32 = (prng_f64(26067u64, j as u64) * 2.0f64 - 1.0f64) as f32
      rq[j] = qv
      rq_orig[j] = qv
      rk[j] = kv
      rk_orig[j] = kv
      qn0 = qn0 + qv as f64 * qv as f64
      kn0 = kn0 + kv as f64 * kv as f64
    }
    if tensor_rope_f32(rq, rk, 4usize, 4usize, 64usize, 17usize, 10000.0f32) != 0i32 {
      return 33i32
    }
    let mut qn1: f64 = 0.0f64
    let mut kn1: f64 = 0.0f64
    let mut rot_delta: f64 = 0.0f64
    for j in 0usize..dim {
      qn1 = qn1 + rq[j] as f64 * rq[j] as f64
      kn1 = kn1 + rk[j] as f64 * rk[j] as f64
      rot_delta = rot_delta + abs(rq[j] as f64 - rq_orig[j] as f64)
    }
    if abs(qn1 - qn0) > 1e-4f64 || abs(kn1 - kn0) > 1e-4f64 || !(rot_delta > 1.0f64) {
      return 34i32
    }
    let log_theta: f64 = log(10000.0f64)
    for hd in 0usize..4usize {
      let base: usize = hd * 64usize
      for i in 0usize..32usize {
        let freq: f64 = exp(-(2usize * i) as f64 / 64.0f64 * log_theta)
        let ang: f64 = 17.0f64 * freq
        let cf: f64 = cos(ang)
        let sf: f64 = sin(ang)
        let q0: f64 = rq_orig[base + i] as f64
        let q1: f64 = rq_orig[base + 32usize + i] as f64
        let k0: f64 = rk_orig[base + i] as f64
        let k1: f64 = rk_orig[base + 32usize + i] as f64
        if abs(rq[base + i] as f64 - (q0 * cf - q1 * sf)) > 1e-5f64 || abs(rq[base + 32usize + i] as f64 - (q0 * sf + q1 * cf)) > 1e-5f64 || abs(rk[base + i] as f64 - (k0 * cf - k1 * sf)) > 1e-5f64 || abs(rk[base + 32usize + i] as f64 - (k0 * sf + k1 * cf)) > 1e-5f64 {
          return 34i32
        }
      }
    }
    // 6. Fused NEON KL-Divergence (2 x 8, tau=2.0) + Central FD Check (< 1e-5)
    let kl_n: usize = 16usize
    let mut stu = alloc<f32>(kl_n) in r
    let mut tea = alloc<f32>(kl_n) in r
    let mut grad_s = alloc<f32>(kl_n) in r
    let mut grad_tmp = alloc<f32>(kl_n) in r
    for j in 0usize..kl_n {
      stu[j] = (prng_f64(26077u64, j as u64) * 2.0f64 - 1.0f64) as f32
      tea[j] = (prng_f64(26078u64, j as u64) * 2.0f64 - 1.0f64) as f32
    }
    let kl_loss: f64 = tensor_kl_div_f32(stu, tea, grad_s, 2usize, 8usize, 2.0f32)
    if !(kl_loss > 0.0f64) {
      return 35i32
    }
    let eps_fd: f32 = 1e-3f32
    for j in 0usize..kl_n {
      let orig: f32 = stu[j]
      stu[j] = orig + eps_fd
      let lp: f64 = tensor_kl_div_f32(stu, tea, grad_tmp, 2usize, 8usize, 2.0f32)
      stu[j] = orig - eps_fd
      let lm: f64 = tensor_kl_div_f32(stu, tea, grad_tmp, 2usize, 8usize, 2.0f32)
      stu[j] = orig
      let fd: f64 = (lp - lm) / (2.0f64 * eps_fd as f64)
      let err: f64 = abs(fd - grad_s[j] as f64)
      if err > kl_fd_max_err {
        kl_fd_max_err = err
      }
    }
    if !(kl_fd_max_err < 1e-5f64) {
      return 36i32
    }
    // 7. Fused NEON AdamW (256 params, exact step-1 formula ref < 1e-5 + 10-step quadratic drop)
    let mut params = alloc<f32>(dim) in r
    let mut params_init = alloc<f32>(dim) in r
    let mut grads = alloc<f32>(dim) in r
    let mut am = alloc<f32>(dim) in r
    let mut av = alloc<f32>(dim) in r
    for j in 0usize..dim {
      let pv: f32 = (prng_f64(26088u64, j as u64) * 4.0f64 - 2.0f64) as f32
      params[j] = pv
      params_init[j] = pv
      am[j] = 0.0f32
      av[j] = 0.0f32
      adamw_loss0 = adamw_loss0 + 0.5f64 * pv as f64 * pv as f64
    }
    for st in 1u64..11u64 {
      for j in 0usize..dim {
        grads[j] = params[j]
      }
      if tensor_adamw_f32(params, grads, am, av, dim, 0.05f32, 0.9f32, 0.999f32, 1e-8f32, 0.01f32, st) != 0i32 {
        return 37i32
      }
      if st == 1u64 {
        for j in 0usize..dim {
          let p0: f64 = params_init[j] as f64
          let g0: f64 = p0
          let m1: f64 = 0.1f64 * g0
          let v1: f64 = 0.001f64 * g0 * g0
          let mhat: f64 = m1 / 0.1f64
          let vhat: f64 = v1 / 0.001f64
          let ref_p1: f64 = p0 * (1.0f64 - 0.05f64 * 0.01f64) - 0.05f64 * (mhat / (sqrt(vhat) + 1e-8f64))
          if abs(params[j] as f64 - ref_p1) > 1e-5f64 {
            return 37i32
          }
        }
      }
    }
    for j in 0usize..dim {
      let pv: f64 = params[j] as f64
      adamw_loss1 = adamw_loss1 + 0.5f64 * pv * pv
    }
    if !(adamw_loss1 < adamw_loss0 * 0.65f64) {
      return 38i32
    }
  }
  if mpo_live_allocs() != 0i64 {
    return 39i32
  }
  print_str("[Part 2: MPO Export/Import + 6 Fused NEON Ops]")
  print_str("  mpo_d256_params:")
  print_i64(nparams_out)
  print_str("  mpo_export_import_param_diff:")
  print_f64(param_diff as f64)
  print_str("  mpo_export_import_fwd_diff:")
  print_f64(fwd_diff as f64)
  print_str("  neon_kl_div_fd_max_err:")
  print_f64(kl_fd_max_err)
  print_str("  neon_adamw_loss_before:")
  print_f64(adamw_loss0)
  print_str("  neon_adamw_loss_after_10steps:")
  print_f64(adamw_loss1)
  0i32
}

fn verify_metal_pbr_dispatch() -> i32 {
  let msl: str = "#include <metal_stdlib>\nusing namespace metal;\nstatic inline float3 aces_tonemap(float3 x) {\n  return clamp((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f), 0.0f, 1.0f);\n}\nstatic inline float map_scene(float3 p, float t, thread int &mat) {\n  float d_plane = p.y + 0.65f;\n  float3 sc = float3(0.35f * sin(t), 0.15f + 0.12f * cos(t * 1.5f), 0.0f);\n  float d_sph = length(p - sc) - 0.78f;\n  if (d_sph < d_plane) { mat = 1; return d_sph; }\n  mat = 2;\n  return d_plane;\n}\nstatic inline float3 calc_normal(float3 p, float t) {\n  const float e = 0.0015f;\n  int m = 0;\n  return normalize(float3(\n    map_scene(p + float3(e, 0, 0), t, m) - map_scene(p - float3(e, 0, 0), t, m),\n    map_scene(p + float3(0, e, 0), t, m) - map_scene(p - float3(0, e, 0), t, m),\n    map_scene(p + float3(0, 0, e), t, m) - map_scene(p - float3(0, 0, e), t, m)\n  ));\n}\nkernel void phase_v26b_pbr_kernel(\n  device uchar *out_rgb [[buffer(0)]],\n  constant float *u [[buffer(1)]],\n  constant uint2 *dims [[buffer(2)]],\n  uint2 gid [[thread_position_in_grid]]\n) {\n  uint w = dims->x;\n  uint h = dims->y;\n  if (gid.x >= w || gid.y >= h) return;\n  float t = u[0];\n  float2 uv = (float2(gid) - 0.5f * float2(w, h)) / float(h);\n  uv.y = -uv.y;\n  float3 ro = float3(0.0f, 0.35f, 3.1f);\n  float3 rd = normalize(float3(uv, -1.55f));\n  float dist = 0.0f;\n  int mat = 0;\n  for (int i = 0; i < 48; ++i) {\n    float3 p = ro + rd * dist;\n    float d = map_scene(p, t, mat);\n    if (d < 0.001f || dist > 20.0f) break;\n    dist += d;\n  }\n  float3 sky = mix(float3(0.05f, 0.07f, 0.16f), float3(0.42f, 0.18f, 0.32f), clamp(1.0f - max(rd.y, 0.0f) * 1.6f, 0.0f, 1.0f));\n  float3 col = sky;\n  if (dist < 20.0f) {\n    float3 p = ro + rd * dist;\n    float3 n = calc_normal(p, t);\n    float3 l = normalize(float3(0.65f, 0.78f, 0.45f));\n    float3 v = -rd;\n    float3 hvec = normalize(l + v);\n    float ndotl = max(dot(n, l), 0.0f);\n    float fres = pow(1.0f - max(dot(n, v), 0.0f), 5.0f);\n    float spec = pow(max(dot(n, hvec), 0.0f), mat == 1 ? 96.0f : 24.0f);\n    float chk = (int(floor(p.x * 2.0f) + floor(p.z * 2.0f)) & 1) ? 0.22f : 0.07f;\n    float3 albedo = (mat == 1) ? float3(0.08f, 0.62f, 0.92f) : float3(chk, chk * 1.05f, chk * 1.18f);\n    float3 rim = float3(0.25f, 0.75f, 1.0f) * fres * (mat == 1 ? 0.95f : 0.35f);\n    col = albedo * (0.14f + 1.15f * ndotl) + float3(1.0f, 0.94f, 0.88f) * spec * (mat == 1 ? 1.35f : 0.40f) + rim;\n    col = mix(col, sky, clamp(dist * dist * 0.0045f, 0.0f, 1.0f));\n  }\n  col = pow(aces_tonemap(col), float3(1.0f / 2.2f));\n  uint idx = (gid.y * w + gid.x) * 3u;\n  out_rgb[idx + 0u] = (uchar)clamp(col.x * 255.0f, 0.0f, 255.0f);\n  out_rgb[idx + 1u] = (uchar)clamp(col.y * 255.0f, 0.0f, 255.0f);\n  out_rgb[idx + 2u] = (uchar)clamp(col.z * 255.0f, 0.0f, 255.0f);\n}\n"
  let sh: i64 = gpu_shader_load(&msl, "phase_v26b_pbr_kernel")
  if sh <= 0i64 || gpu_gfx_live_allocs() != 1i64 {
    return 41i32
  }
  let w: usize = 640usize
  let h: usize = 360usize
  let n_bytes: usize = w * h * 3usize
  let mut pbr_ms: f64 = 0.0f64
  let mut mean_luma: f64 = 0.0f64
  let mut fnv: u64 = 14695981039346656037u64
  region g {
    let mut uniforms = alloc<f32>(4usize) in g
    let mut out_rgb = alloc<u8>(n_bytes) in g
    uniforms[0usize] = 0.75f32
    uniforms[1usize] = 1.0f32
    uniforms[2usize] = 0.0f32
    uniforms[3usize] = 0.0f32
    // Warmup 16 dispatches
    for _wu in 0usize..16usize {
      if gpu_dispatch_rgb(sh, uniforms, out_rgb, w, h) != 0i32 {
        gpu_shader_free(sh)
        return 42i32
      }
    }
    // Time 16 live Metal PBR frames
    let frames: usize = 16usize
    let t0: u64 = now_ns()
    for f in 0usize..frames {
      uniforms[0usize] = 0.75f32 + f as f32 * 0.04f32
      if gpu_dispatch_rgb(sh, uniforms, out_rgb, w, h) != 0i32 {
        gpu_shader_free(sh)
        return 43i32
      }
    }
    let t1: u64 = now_ns()
    pbr_ms = (t1 - t0) as f64 / (frames as f64 * 1000000.0f64)
    let mut luma_sum: u64 = 0u64
    let mut min_v: u8 = 255u8
    let mut max_v: u8 = 0u8
    for i in 0usize..n_bytes {
      let b: u8 = out_rgb[i]
      luma_sum = luma_sum + b as u64
      if b < min_v {
        min_v = b
      }
      if b > max_v {
        max_v = b
      }
      fnv = wrapping_mul(fnv ^ b as u64, 1099511628211u64)
    }
    mean_luma = luma_sum as f64 / n_bytes as f64
    if !(max_v > min_v + 64u8) || !(mean_luma > 10.0f64) {
      gpu_shader_free(sh)
      return 44i32
    }
  }
  gpu_shader_free(sh)
  if gpu_gfx_live_allocs() != 0i64 {
    return 45i32
  }
  print_str("[Part 3: Native Zero-extern-C Metal PBR Frame (640x360)]")
  print_str("  metal_pbr_ms_per_frame:")
  print_f64(pbr_ms)
  print_str("  metal_pbr_fps:")
  print_f64(1000.0f64 / pbr_ms)
  print_str("  metal_pbr_mean_rgb:")
  print_f64(mean_luma)
  print_str("  metal_pbr_fnv64_lo:")
  print_i64((fnv & 2147483647u64) as i64)
  0i32
}

pub fn main() -> i32 {
  print_str("=== Sprint V2.6B Co-Evolution Proof (100% Pure Native Phase, ZERO extern C) ===")
  // Part 1: Batched bitnet_gemm_t2_cpu vs sequential bitnet_gemv_t2_cpu
  if bench_bitnet_case("[Part 1A: BitNet t2 256x256 K=4 Speculative Verify]", 256usize, 256usize, 4usize, 8usize, 200usize) != 0i32 {
    return 101i32
  }
  if bench_bitnet_case("[Part 1B: BitNet t2 256x256 B=16 Mini-Batch]", 256usize, 256usize, 16usize, 8usize, 200usize) != 0i32 {
    return 102i32
  }
  if bench_bitnet_case("[Part 1C: BitNet t2 1024x1024 K=4 Speculative Verify]", 1024usize, 1024usize, 4usize, 4usize, 60usize) != 0i32 {
    return 103i32
  }
  if bench_bitnet_case("[Part 1D: BitNet t2 1024x1024 B=16 Mini-Batch]", 1024usize, 1024usize, 16usize, 4usize, 60usize) != 0i32 {
    return 104i32
  }
  if bitnet_live_allocs() != 0i64 {
    return 105i32
  }
  // Part 2: MPO export/import + 6 fused NEON CPU ops
  let rc2: i32 = verify_mpo_and_neon_ops()
  if rc2 != 0i32 {
    return rc2
  }
  // Part 3: Native Metal PBR compute shader dispatch
  let rc3: i32 = verify_metal_pbr_dispatch()
  if rc3 != 0i32 {
    return rc3
  }
  // Final deterministic leak gate across ALL 3 runtimes
  let bn_live: i64 = bitnet_live_allocs()
  let mpo_live: i64 = mpo_live_allocs()
  let gfx_live: i64 = gpu_gfx_live_allocs()
  print_str("[Final Zero-Leak Gate]")
  print_str("  bitnet_live_allocs:")
  print_i64(bn_live)
  print_str("  mpo_live_allocs:")
  print_i64(mpo_live)
  print_str("  gpu_gfx_live_allocs:")
  print_i64(gfx_live)
  if bn_live != 0i64 || mpo_live != 0i64 || gfx_live != 0i64 {
    return 109i32
  }
  print_str("PASS: Sprint V2.6B Co-Evolution Proof Complete (0 diff, 0 leaks)!")
  0i32
}
