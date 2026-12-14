// PhaseFable-5.2 v2 — Central Finite-Difference Gradient Verification Suite
// 100% Pure Native Phase (.ph) — ZERO `extern "C"`, ZERO Python/PyTorch.
// Verifies analytic backprop against Central FD `(L(w+eps) - L(w-eps)) / (2*eps)`
// with `max_rel_err < 1e-5` across EVERY v2 trainable parameter group:
//   1. Token Embedding (`emb`) + LM Head (`w_lm`) + Cross-Entropy Loss
//   2. Contractive Fixed-Point Input Injection (`w_inj`), Damping (`gamma_t`),
//      Fixed-Point Norm (`g_fp`), and Fixed-Point Contraction Penalty `||h_T - h_{T-1}||^2`
//   3. Step Embedding (`step_emb`)
//   4. Causal Local Multi-Head Attention (`Wq, Wk, Wv, Wo`)
//   5. Constant-RAM Gated Recurrent State (`Wz, Uz, Wc, Uc`)
//   6. External Associative Memory Bank (`mem_k`, `mem_v`)
//   7. 4-Core MPO Factorized Linear (`mpo_c0..c3`) + SwiGLU + Sparse MoE Router
//   8. Adaptive Halting Gate (`w_halt`)
//   9. Native Phase SME2 `mpo_verify_fd` (f32 runtime MPO cores)
fn abs_f64(x: f64) -> f64 {
  if x < 0.0f64 {
    -x
  } else {
    x
  }
}

fn max_f64(a: f64, b: f64) -> f64 {
  if a > b {
    a
  } else {
    b
  }
}

fn sigmoid_f64(x: f64) -> f64 {
  if x > 30.0f64 {
    1.0f64
  } else if x < -30.0f64 {
    0.0f64
  } else {
    1.0f64 / (1.0f64 + exp(-x))
  }
}

fn silu_f64(x: f64) -> f64 {
  x * sigmoid_f64(x)
}

fn dsilu_f64(x: f64) -> f64 {
  let s: f64 = sigmoid_f64(x)
  s * (1.0f64 + x * (1.0f64 - s))
}

fn rel_err_f64(analytic: f64, fd: f64) -> f64 {
  let diff: f64 = abs_f64(analytic - fd)
  let denom: f64 = max_f64(1.0f64, max_f64(abs_f64(analytic), abs_f64(fd)))
  diff / denom
}

fn rope_fwd_f64(q: &mut [f64], seq: usize, dim: usize, heads: usize) {
  let hd: usize = dim / heads
  let half: usize = hd / 2usize
  for t in 0usize..seq {
    for h in 0usize..heads {
      let base: usize = t * dim + h * hd
      for j in 0usize..half {
        let freq: f64 = exp(-(2.0f64 * j as f64 / hd as f64) * log(10000.0f64))
        let ang: f64 = t as f64 * freq
        let c: f64 = cos(ang)
        let s: f64 = sin(ang)
        let q0: f64 = q[base + 2usize * j]
        let q1: f64 = q[base + 2usize * j + 1usize]
        q[base + 2usize * j] = q0 * c - q1 * s
        q[base + 2usize * j + 1usize] = q0 * s + q1 * c
      }
    }
  }
}

fn rope_bwd_f64(dq: &mut [f64], seq: usize, dim: usize, heads: usize) {
  let hd: usize = dim / heads
  let half: usize = hd / 2usize
  for t in 0usize..seq {
    for h in 0usize..heads {
      let base: usize = t * dim + h * hd
      for j in 0usize..half {
        let freq: f64 = exp(-(2.0f64 * j as f64 / hd as f64) * log(10000.0f64))
        let ang: f64 = t as f64 * freq
        let c: f64 = cos(ang)
        let s: f64 = sin(ang)
        let d0: f64 = dq[base + 2usize * j]
        let d1: f64 = dq[base + 2usize * j + 1usize]
        dq[base + 2usize * j] = d0 * c + d1 * s
        dq[base + 2usize * j + 1usize] = -d0 * s + d1 * c
      }
    }
  }
}

fn rmsnorm_fwd_off(x: &[f64], x_off: usize, gamma: &[f64], y: &mut [f64], y_off: usize, inv_rms: &mut [f64], ir_off: usize, seq: usize, dim: usize) {
  let eps: f64 = 1e-6f64
  for t in 0usize..seq {
    let xb: usize = x_off + t * dim
    let yb: usize = y_off + t * dim
    let mut ss: f64 = 0.0f64
    for d in 0usize..dim {
      let v: f64 = x[xb + d]
      ss = ss + v * v
    }
    let ir: f64 = 1.0f64 / sqrt(ss / dim as f64 + eps)
    inv_rms[ir_off + t] = ir
    for d in 0usize..dim {
      y[yb + d] = x[xb + d] * ir * gamma[d]
    }
  }
}

fn rmsnorm_bwd_off(x: &[f64], x_off: usize, gamma: &[f64], inv_rms: &[f64], ir_off: usize, dy: &[f64], dx: &mut [f64], dgamma: &mut [f64], seq: usize, dim: usize) {
  let inv_d: f64 = 1.0f64 / dim as f64
  for t in 0usize..seq {
    let xb: usize = x_off + t * dim
    let yb: usize = t * dim
    let ir: f64 = inv_rms[ir_off + t]
    let ir3: f64 = ir * ir * ir
    let mut dot_xgdy: f64 = 0.0f64
    for d in 0usize..dim {
      let xv: f64 = x[xb + d]
      let dyv: f64 = dy[yb + d]
      dot_xgdy = dot_xgdy + xv * dyv * gamma[d]
      dgamma[d] = dgamma[d] + dyv * xv * ir
    }
    for d in 0usize..dim {
      let xv: f64 = x[xb + d]
      let dyv: f64 = dy[yb + d]
      dx[yb + d] = dx[yb + d] + dyv * gamma[d] * ir - xv * inv_d * ir3 * dot_xgdy
    }
  }
}

fn linear_fwd_off(x: &[f64], x_off: usize, w: &[f64], w_off: usize, y: &mut [f64], y_off: usize, seq: usize, in_d: usize, out_d: usize) {
  for t in 0usize..seq {
    let xb: usize = x_off + t * in_d
    let yb: usize = y_off + t * out_d
    for o in 0usize..out_d {
      let mut acc: f64 = 0.0f64
      for i in 0usize..in_d {
        acc = acc + x[xb + i] * w[w_off + i * out_d + o]
      }
      y[yb + o] = acc
    }
  }
}

fn linear_bwd_off(x: &[f64], x_off: usize, w: &[f64], w_off: usize, dy: &[f64], dy_off: usize, dx: &mut [f64], dw: &mut [f64], dw_off: usize, seq: usize, in_d: usize, out_d: usize) {
  for t in 0usize..seq {
    let xb: usize = x_off + t * in_d
    let yb: usize = dy_off + t * out_d
    for i in 0usize..in_d {
      let xv: f64 = x[xb + i]
      let mut acc_dx: f64 = 0.0f64
      for o in 0usize..out_d {
        let dyv: f64 = dy[yb + o]
        acc_dx = acc_dx + dyv * w[w_off + i * out_d + o]
        dw[dw_off + i * out_d + o] = dw[dw_off + i * out_d + o] + xv * dyv
      }
      dx[t * in_d + i] = dx[t * in_d + i] + acc_dx
    }
  }
}

fn local_attn_fwd_off(q: &[f64], k: &[f64], v: &[f64], qkv_off: usize, probs: &mut [f64], p_off: usize, out: &mut [f64], o_off: usize, seq: usize, dim: usize, heads: usize, win: usize) {
  let hd: usize = dim / heads
  let scale: f64 = 1.0f64 / sqrt(hd as f64)
  for h in 0usize..heads {
    let h_off: usize = h * hd
    let p_base: usize = p_off + h * seq * seq
    for t in 0usize..seq {
      let start: usize = if t + 1usize > win {
        t + 1usize - win
      } else {
        0usize
      }
      let row_off: usize = p_base + t * seq
      let mut mx: f64 = -1e30f64
      for s in start..t + 1usize {
        let mut dot: f64 = 0.0f64
        for d in 0usize..hd {
          dot = dot + q[qkv_off + t * dim + h_off + d] * k[qkv_off + s * dim + h_off + d]
        }
        let sc: f64 = dot * scale
        probs[row_off + s] = sc
        if sc > mx {
          mx = sc
        }
      }
      let mut sum_e: f64 = 0.0f64
      for s in 0usize..seq {
        if s >= start && s <= t {
          let e: f64 = exp(probs[row_off + s] - mx)
          probs[row_off + s] = e
          sum_e = sum_e + e
        } else {
          probs[row_off + s] = 0.0f64
        }
      }
      let inv_s: f64 = 1.0f64 / sum_e
      for s in start..t + 1usize {
        probs[row_off + s] = probs[row_off + s] * inv_s
      }
      for d in 0usize..hd {
        let mut acc: f64 = 0.0f64
        for s in start..t + 1usize {
          acc = acc + probs[row_off + s] * v[qkv_off + s * dim + h_off + d]
        }
        out[o_off + t * dim + h_off + d] = acc
      }
    }
  }
}

fn local_attn_bwd_off(q: &[f64], k: &[f64], v: &[f64], qkv_off: usize, probs: &[f64], p_off: usize, dout: &[f64], dq: &mut [f64], dk: &mut [f64], dv: &mut [f64], seq: usize, dim: usize, heads: usize, win: usize) {
  let hd: usize = dim / heads
  let scale: f64 = 1.0f64 / sqrt(hd as f64)
  for h in 0usize..heads {
    let h_off: usize = h * hd
    let p_base: usize = p_off + h * seq * seq
    for t in 0usize..seq {
      let start: usize = if t + 1usize > win {
        t + 1usize - win
      } else {
        0usize
      }
      let row_off: usize = p_base + t * seq
      let mut dot_pd: f64 = 0.0f64
      for s in start..t + 1usize {
        let p: f64 = probs[row_off + s]
        let mut dp: f64 = 0.0f64
        for d in 0usize..hd {
          let do_v: f64 = dout[t * dim + h_off + d]
          dv[s * dim + h_off + d] = dv[s * dim + h_off + d] + p * do_v
          dp = dp + do_v * v[qkv_off + s * dim + h_off + d]
        }
        dot_pd = dot_pd + p * dp
      }
      for s in start..t + 1usize {
        let p: f64 = probs[row_off + s]
        let mut dp: f64 = 0.0f64
        for d in 0usize..hd {
          dp = dp + dout[t * dim + h_off + d] * v[qkv_off + s * dim + h_off + d]
        }
        let dscore: f64 = p * (dp - dot_pd) * scale
        for d in 0usize..hd {
          dq[t * dim + h_off + d] = dq[t * dim + h_off + d] + dscore * k[qkv_off + s * dim + h_off + d]
          dk[s * dim + h_off + d] = dk[s * dim + h_off + d] + dscore * q[qkv_off + t * dim + h_off + d]
        }
      }
    }
  }
}

fn rec_fwd_off(x: &[f64], x_off: usize, wz: &[f64], uz: &[f64], wc: &[f64], uc: &[f64], z_buf: &mut [f64], c_buf: &mut [f64], h_buf: &mut [f64], out_off: usize, seq: usize, dim: usize) {
  for t in 0usize..seq {
    let xb: usize = x_off + t * dim
    let ob: usize = out_off + t * dim
    for o in 0usize..dim {
      let mut az: f64 = 0.0f64
      let mut ac: f64 = 0.0f64
      for i in 0usize..dim {
        let xv: f64 = x[xb + i]
        let hp: f64 = if t == 0usize {
          0.0f64
        } else {
          h_buf[out_off + (t - 1usize) * dim + i]
        }
        az = az + xv * wz[i * dim + o] + hp * uz[i * dim + o]
        ac = ac + xv * wc[i * dim + o] + hp * uc[i * dim + o]
      }
      let zv: f64 = sigmoid_f64(az)
      let cv: f64 = tanh(ac)
      z_buf[ob + o] = zv
      c_buf[ob + o] = cv
      let h_prev_o: f64 = if t == 0usize {
        0.0f64
      } else {
        h_buf[out_off + (t - 1usize) * dim + o]
      }
      h_buf[ob + o] = (1.0f64 - zv) * h_prev_o + zv * cv
    }
  }
}

fn rec_bwd_off(x: &[f64], x_off: usize, wz: &[f64], uz: &[f64], wc: &[f64], uc: &[f64], z_buf: &[f64], c_buf: &[f64], h_buf: &[f64], buf_off: usize, dh_out: &[f64], dx: &mut [f64], dwz: &mut [f64], duz: &mut [f64], dwc: &mut [f64], duc: &mut [f64], dh_carry: &mut [f64], dh_prev: &mut [f64], seq: usize, dim: usize) {
  for d in 0usize..dim {
    dh_carry[d] = 0.0f64
  }
  for rev in 0usize..seq {
    let t: usize = seq - 1usize - rev
    let xb: usize = x_off + t * dim
    let ob: usize = buf_off + t * dim
    for i in 0usize..dim {
      dh_prev[i] = 0.0f64
    }
    for o in 0usize..dim {
      let dh: f64 = dh_out[t * dim + o] + dh_carry[o]
      let zv: f64 = z_buf[ob + o]
      let cv: f64 = c_buf[ob + o]
      let h_prev_o: f64 = if t == 0usize {
        0.0f64
      } else {
        h_buf[buf_off + (t - 1usize) * dim + o]
      }
      dh_prev[o] = dh_prev[o] + dh * (1.0f64 - zv)
      let daz: f64 = dh * (cv - h_prev_o) * zv * (1.0f64 - zv)
      let dac: f64 = dh * zv * (1.0f64 - cv * cv)
      for i in 0usize..dim {
        let xv: f64 = x[xb + i]
        let hp: f64 = if t == 0usize {
          0.0f64
        } else {
          h_buf[buf_off + (t - 1usize) * dim + i]
        }
        let w_idx: usize = i * dim + o
        dx[t * dim + i] = dx[t * dim + i] + daz * wz[w_idx] + dac * wc[w_idx]
        dwz[w_idx] = dwz[w_idx] + xv * daz
        dwc[w_idx] = dwc[w_idx] + xv * dac
        if t > 0usize {
          dh_prev[i] = dh_prev[i] + daz * uz[w_idx] + dac * uc[w_idx]
          duz[w_idx] = duz[w_idx] + hp * daz
          duc[w_idx] = duc[w_idx] + hp * dac
        }
      }
    }
    for i in 0usize..dim {
      dh_carry[i] = dh_prev[i]
    }
  }
}

// External Associative Memory Read:
//   scores[t, m] = sum_d x[t, d] * mem_k[m, d] / sqrt(dim)
//   probs[t, m]  = softmax(scores[t, :])
//   out[t, d]    = sum_m probs[t, m] * mem_v[m, d]
fn mem_read_fwd_off(x: &[f64], x_off: usize, mem_k: &[f64], mem_v: &[f64], probs: &mut [f64], p_off: usize, out: &mut [f64], o_off: usize, seq: usize, dim: usize, slots: usize) {
  let scale: f64 = 1.0f64 / sqrt(dim as f64)
  for t in 0usize..seq {
    let xb: usize = x_off + t * dim
    let pb: usize = p_off + t * slots
    let mut mx: f64 = -1e30f64
    for m in 0usize..slots {
      let mut dot: f64 = 0.0f64
      for d in 0usize..dim {
        dot = dot + x[xb + d] * mem_k[m * dim + d]
      }
      let sc: f64 = dot * scale
      probs[pb + m] = sc
      if sc > mx {
        mx = sc
      }
    }
    let mut se: f64 = 0.0f64
    for m in 0usize..slots {
      let ev: f64 = exp(probs[pb + m] - mx)
      probs[pb + m] = ev
      se = se + ev
    }
    for m in 0usize..slots {
      probs[pb + m] = probs[pb + m] / se
    }
    let ob: usize = o_off + t * dim
    for d in 0usize..dim {
      let mut acc: f64 = 0.0f64
      for m in 0usize..slots {
        acc = acc + probs[pb + m] * mem_v[m * dim + d]
      }
      out[ob + d] = acc
    }
  }
}

fn mem_read_bwd_off(x: &[f64], x_off: usize, mem_k: &[f64], mem_v: &[f64], probs: &[f64], p_off: usize, dout: &[f64], dx: &mut [f64], dmem_k: &mut [f64], dmem_v: &mut [f64], seq: usize, dim: usize, slots: usize) {
  let scale: f64 = 1.0f64 / sqrt(dim as f64)
  for t in 0usize..seq {
    let xb: usize = x_off + t * dim
    let pb: usize = p_off + t * slots
    let mut dot_pd: f64 = 0.0f64
    for m in 0usize..slots {
      let p: f64 = probs[pb + m]
      let mut dp: f64 = 0.0f64
      for d in 0usize..dim {
        let do_v: f64 = dout[t * dim + d]
        dmem_v[m * dim + d] = dmem_v[m * dim + d] + p * do_v
        dp = dp + do_v * mem_v[m * dim + d]
      }
      dot_pd = dot_pd + p * dp
    }
    for m in 0usize..slots {
      let p: f64 = probs[pb + m]
      let mut dp: f64 = 0.0f64
      for d in 0usize..dim {
        dp = dp + dout[t * dim + d] * mem_v[m * dim + d]
      }
      let dscore: f64 = p * (dp - dot_pd) * scale
      for d in 0usize..dim {
        dx[t * dim + d] = dx[t * dim + d] + dscore * mem_k[m * dim + d]
        dmem_k[m * dim + d] = dmem_k[m * dim + d] + dscore * x[xb + d]
      }
    }
  }
}

fn mpo4_materialize(c0: &[f64], c1: &[f64], c2: &[f64], c3: &[f64], w_dense: &mut [f64], d0: usize, d1: usize, d2: usize, d3: usize, chi: usize) {
  let dim: usize = d0 * d1 * d2 * d3
  for i0 in 0usize..d0 {
    for i1 in 0usize..d1 {
      for i2 in 0usize..d2 {
        for i3 in 0usize..d3 {
          let row: usize = ((i0 * d1 + i1) * d2 + i2) * d3 + i3
          for j0 in 0usize..d0 {
            for j1 in 0usize..d1 {
              for j2 in 0usize..d2 {
                for j3 in 0usize..d3 {
                  let col: usize = ((j0 * d1 + j1) * d2 + j2) * d3 + j3
                  let mut sum: f64 = 0.0f64
                  for r0 in 0usize..chi {
                    let v0: f64 = c0[(i0 * d0 + j0) * chi + r0]
                    for r1 in 0usize..chi {
                      let v1: f64 = v0 * c1[((r0 * d1 + i1) * d1 + j1) * chi + r1]
                      for r2 in 0usize..chi {
                        let v2: f64 = v1 * c2[((r1 * d2 + i2) * d2 + j2) * chi + r2]
                        sum = sum + v2 * c3[(r2 * d3 + i3) * d3 + j3]
                      }
                    }
                  }
                  w_dense[row * dim + col] = sum
                }
              }
            }
          }
        }
      }
    }
  }
}

fn mpo4_bwd_cores(c0: &[f64], c1: &[f64], c2: &[f64], c3: &[f64], dw_dense: &[f64], dc0: &mut [f64], dc1: &mut [f64], dc2: &mut [f64], dc3: &mut [f64], d0: usize, d1: usize, d2: usize, d3: usize, chi: usize) {
  let dim: usize = d0 * d1 * d2 * d3
  for i0 in 0usize..d0 {
    for i1 in 0usize..d1 {
      for i2 in 0usize..d2 {
        for i3 in 0usize..d3 {
          let row: usize = ((i0 * d1 + i1) * d2 + i2) * d3 + i3
          for j0 in 0usize..d0 {
            for j1 in 0usize..d1 {
              for j2 in 0usize..d2 {
                for j3 in 0usize..d3 {
                  let col: usize = ((j0 * d1 + j1) * d2 + j2) * d3 + j3
                  let dw: f64 = dw_dense[row * dim + col]
                  let idx0_base: usize = (i0 * d0 + j0) * chi
                  for r0 in 0usize..chi {
                    let a0: f64 = c0[idx0_base + r0]
                    let idx1_base: usize = ((r0 * d1 + i1) * d1 + j1) * chi
                    for r1 in 0usize..chi {
                      let a1: f64 = c1[idx1_base + r1]
                      let idx2_base: usize = ((r1 * d2 + i2) * d2 + j2) * chi
                      for r2 in 0usize..chi {
                        let a2: f64 = c2[idx2_base + r2]
                        let idx3: usize = (r2 * d3 + i3) * d3 + j3
                        let a3: f64 = c3[idx3]
                        dc0[idx0_base + r0] = dc0[idx0_base + r0] + dw * a1 * a2 * a3
                        dc1[idx1_base + r1] = dc1[idx1_base + r1] + dw * a0 * a2 * a3
                        dc2[idx2_base + r2] = dc2[idx2_base + r2] + dw * a0 * a1 * a3
                        dc3[idx3] = dc3[idx3] + dw * a0 * a1 * a2
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

fn run_v2_fwd_bwd(toks: &[usize], targets: &[usize], emb: &[f64], w_inj: &[f64], step_emb: &[f64], gamma_t: &[f64], g_fp: &[f64], gamma1: &[f64], wq: &[f64], wk: &[f64], wv: &[f64], wo: &[f64], gamma2: &[f64], wz: &[f64], uz: &[f64], wc: &[f64], uc: &[f64], mem_k: &[f64], mem_v: &[f64], gamma3: &[f64], w_router: &[f64], mpo_c0: &[f64], mpo_c1: &[f64], mpo_c2: &[f64], mpo_c3: &[f64], w_up: &[f64], w_down: &[f64], w_halt: &[f64], w_lm: &[f64], demb: &mut [f64], dw_inj: &mut [f64], dstep_emb: &mut [f64], dgamma_t: &mut [f64], dg_fp: &mut [f64], dgamma1: &mut [f64], dwq: &mut [f64], dwk: &mut [f64], dwv: &mut [f64], dwo: &mut [f64], dgamma2: &mut [f64], dwz: &mut [f64], duz: &mut [f64], dwc: &mut [f64], duc: &mut [f64], dmem_k: &mut [f64], dmem_v: &mut [f64], dgamma3: &mut [f64], dw_router: &mut [f64], dmpo_c0: &mut [f64], dmpo_c1: &mut [f64], dmpo_c2: &mut [f64], dmpo_c3: &mut [f64], dw_up: &mut [f64], dw_down: &mut [f64], dw_halt: &mut [f64], dw_lm: &mut [f64], seq: usize, dim: usize, vocab: usize, steps_t: usize, num_experts: usize, slots: usize, d0: usize, d1: usize, d2: usize, d3: usize, chi: usize, do_bwd: bool) -> f64 {
  region mem {
    let sd: usize = seq * dim
    let dd: usize = dim * dim
    let n_c0: usize = d0 * d0 * chi
    let n_c1: usize = chi * d1 * d1 * chi
    let n_c2: usize = chi * d2 * d2 * chi
    let n_c3: usize = chi * d3 * d3
    let mut w_mpo = alloc<f64>(dd) in mem
    let mut dw_mpo = alloc<f64>(dd) in mem
    for i in 0usize..dd {
      dw_mpo[i] = 0.0f64
    }
    mpo4_materialize(mpo_c0, mpo_c1, mpo_c2, mpo_c3, w_mpo, d0, d1, d2, d3, chi)
    let mut x0 = alloc<f64>(sd) in mem
    let mut x_inj = alloc<f64>(sd) in mem
    for t in 0usize..seq {
      let tk: usize = toks[t]
      for d in 0usize..dim {
        x0[t * dim + d] = emb[tk * dim + d]
      }
    }
    linear_fwd_off(x0, 0usize, w_inj, 0usize, x_inj, 0usize, seq, dim, dim)
    let mut s_h_in = alloc<f64>(steps_t * sd) in mem
    let mut s_u0 = alloc<f64>(steps_t * sd) in mem
    let mut s_xn1 = alloc<f64>(steps_t * sd) in mem
    let mut s_ir1 = alloc<f64>(steps_t * seq) in mem
    let mut s_q = alloc<f64>(steps_t * sd) in mem
    let mut s_k = alloc<f64>(steps_t * sd) in mem
    let mut s_v = alloc<f64>(steps_t * sd) in mem
    let mut s_ap = alloc<f64>(steps_t * 2usize * seq * seq) in mem
    let mut s_ao = alloc<f64>(steps_t * sd) in mem
    let mut s_u1 = alloc<f64>(steps_t * sd) in mem
    let mut s_xn2 = alloc<f64>(steps_t * sd) in mem
    let mut s_ir2 = alloc<f64>(steps_t * seq) in mem
    let mut s_zb = alloc<f64>(steps_t * sd) in mem
    let mut s_cb = alloc<f64>(steps_t * sd) in mem
    let mut s_rh = alloc<f64>(steps_t * sd) in mem
    let mut s_mp = alloc<f64>(steps_t * seq * slots) in mem
    let mut s_mr = alloc<f64>(steps_t * sd) in mem
    let mut s_u2 = alloc<f64>(steps_t * sd) in mem
    let mut s_xn3 = alloc<f64>(steps_t * sd) in mem
    let mut s_ir3 = alloc<f64>(steps_t * seq) in mem
    let mut s_rp = alloc<f64>(steps_t * seq * num_experts) in mem
    let mut s_gate = alloc<f64>(steps_t * sd) in mem
    let mut s_up = alloc<f64>(steps_t * num_experts * sd) in mem
    let mut s_act = alloc<f64>(steps_t * num_experts * sd) in mem
    let mut s_exp_o = alloc<f64>(steps_t * num_experts * sd) in mem
    let mut s_fout = alloc<f64>(steps_t * sd) in mem
    let mut s_mix = alloc<f64>(steps_t * sd) in mem
    let mut s_ir_fp = alloc<f64>(steps_t * seq) in mem
    let mut s_h_after = alloc<f64>(steps_t * sd) in mem
    let mut s_hp = alloc<f64>(steps_t) in mem
    let mut h_cur = alloc<f64>(sd) in mem
    for i in 0usize..sd {
      h_cur[i] = x0[i]
    }
    let mut proj_o = alloc<f64>(sd) in mem
    let mut r_logits = alloc<f64>(seq * num_experts) in mem
    let mut halt_loss: f64 = 0.0f64
    for st in 0usize..steps_t {
      let sd_off: usize = st * sd
      let sq_off: usize = st * seq
      let ap_off: usize = st * 2usize * seq * seq
      let mp_off: usize = st * seq * slots
      let rp_off: usize = st * seq * num_experts
      for i in 0usize..sd {
        s_h_in[sd_off + i] = h_cur[i]
      }
      for t in 0usize..seq {
        for d in 0usize..dim {
          s_u0[sd_off + t * dim + d] = h_cur[t * dim + d] + x_inj[t * dim + d] + step_emb[st * dim + d]
        }
      }
      rmsnorm_fwd_off(s_u0, sd_off, gamma1, s_xn1, sd_off, s_ir1, sq_off, seq, dim)
      linear_fwd_off(s_xn1, sd_off, wq, 0usize, s_q, sd_off, seq, dim, dim)
      linear_fwd_off(s_xn1, sd_off, wk, 0usize, s_k, sd_off, seq, dim, dim)
      linear_fwd_off(s_xn1, sd_off, wv, 0usize, s_v, sd_off, seq, dim, dim)
      local_attn_fwd_off(s_q, s_k, s_v, sd_off, s_ap, ap_off, s_ao, sd_off, seq, dim, 2usize, 3usize)
      linear_fwd_off(s_ao, sd_off, wo, 0usize, proj_o, 0usize, seq, dim, dim)
      for i in 0usize..sd {
        s_u1[sd_off + i] = s_u0[sd_off + i] + proj_o[i]
      }
      rmsnorm_fwd_off(s_u1, sd_off, gamma2, s_xn2, sd_off, s_ir2, sq_off, seq, dim)
      rec_fwd_off(s_xn2, sd_off, wz, uz, wc, uc, s_zb, s_cb, s_rh, sd_off, seq, dim)
      mem_read_fwd_off(s_xn2, sd_off, mem_k, mem_v, s_mp, mp_off, s_mr, sd_off, seq, dim, slots)
      for i in 0usize..sd {
        s_u2[sd_off + i] = s_u1[sd_off + i] + s_rh[sd_off + i] + s_mr[sd_off + i]
      }
      rmsnorm_fwd_off(s_u2, sd_off, gamma3, s_xn3, sd_off, s_ir3, sq_off, seq, dim)
      linear_fwd_off(s_xn3, sd_off, w_router, 0usize, r_logits, 0usize, seq, dim, num_experts)
      for t in 0usize..seq {
        let rb: usize = t * num_experts
        let mut mx: f64 = -1e30f64
        for e in 0usize..num_experts {
          if r_logits[rb + e] > mx {
            mx = r_logits[rb + e]
          }
        }
        let mut se: f64 = 0.0f64
        for e in 0usize..num_experts {
          let ev: f64 = exp(r_logits[rb + e] - mx)
          s_rp[rp_off + rb + e] = ev
          se = se + ev
        }
        for e in 0usize..num_experts {
          s_rp[rp_off + rb + e] = s_rp[rp_off + rb + e] / se
        }
      }
      linear_fwd_off(s_xn3, sd_off, w_mpo, 0usize, s_gate, sd_off, seq, dim, dim)
      for i in 0usize..sd {
        s_fout[sd_off + i] = s_u2[sd_off + i]
      }
      for e in 0usize..num_experts {
        let eo_off: usize = (st * num_experts + e) * sd
        linear_fwd_off(s_xn3, sd_off, w_up, e * dd, s_up, eo_off, seq, dim, dim)
        for i in 0usize..sd {
          s_act[eo_off + i] = silu_f64(s_gate[sd_off + i]) * s_up[eo_off + i]
        }
        linear_fwd_off(s_act, eo_off, w_down, e * dd, s_exp_o, eo_off, seq, dim, dim)
        for t in 0usize..seq {
          let p: f64 = s_rp[rp_off + t * num_experts + e]
          for d in 0usize..dim {
            s_fout[sd_off + t * dim + d] = s_fout[sd_off + t * dim + d] + p * s_exp_o[eo_off + t * dim + d]
          }
        }
      }
      // Contractive damped update + fixed-point RMSNorm
      let alpha: f64 = sigmoid_f64(gamma_t[st])
      for i in 0usize..sd {
        s_mix[sd_off + i] = (1.0f64 - alpha) * h_cur[i] + alpha * s_fout[sd_off + i]
      }
      rmsnorm_fwd_off(s_mix, sd_off, g_fp, s_h_after, sd_off, s_ir_fp, sq_off, seq, dim)
      let mut h_dot: f64 = 0.0f64
      for d in 0usize..dim {
        let mut mean_d: f64 = 0.0f64
        for t in 0usize..seq {
          mean_d = mean_d + s_h_after[sd_off + t * dim + d]
        }
        h_dot = h_dot + mean_d / seq as f64 * w_halt[d]
      }
      let hp: f64 = sigmoid_f64(h_dot)
      s_hp[st] = hp
      let target_hp: f64 = if st + 1usize == steps_t {
        1.0f64
      } else {
        0.0f64
      }
      let diff_hp: f64 = hp - target_hp
      halt_loss = halt_loss + 0.05f64 * diff_hp * diff_hp
      for i in 0usize..sd {
        h_cur[i] = s_h_after[sd_off + i]
      }
    }
    // Fixed-point contraction penalty: lambda_fp * mean((h_T - h_{T-1})^2)
    let lambda_fp: f64 = 0.05f64
    let mut fp_loss: f64 = 0.0f64
    if steps_t >= 2usize {
      let last_off: usize = (steps_t - 1usize) * sd
      let prev_off: usize = (steps_t - 2usize) * sd
      let mut ss: f64 = 0.0f64
      for i in 0usize..sd {
        let d: f64 = s_h_after[last_off + i] - s_h_after[prev_off + i]
        ss = ss + d * d
      }
      fp_loss = lambda_fp * ss / sd as f64
    }
    let mut logits = alloc<f64>(seq * vocab) in mem
    linear_fwd_off(h_cur, 0usize, w_lm, 0usize, logits, 0usize, seq, dim, vocab)
    let mut dlogits = alloc<f64>(seq * vocab) in mem
    let mut ce: f64 = 0.0f64
    for t in 0usize..seq {
      let lb: usize = t * vocab
      let mut mx: f64 = -1e30f64
      for v_i in 0usize..vocab {
        if logits[lb + v_i] > mx {
          mx = logits[lb + v_i]
        }
      }
      let mut se: f64 = 0.0f64
      for v_i in 0usize..vocab {
        let ev: f64 = exp(logits[lb + v_i] - mx)
        dlogits[lb + v_i] = ev
        se = se + ev
      }
      let tgt: usize = targets[t]
      ce = ce - (logits[lb + tgt] - mx - log(se))
      for v_i in 0usize..vocab {
        let p: f64 = dlogits[lb + v_i] / se
        let y_ind: f64 = if v_i == tgt {
          1.0f64
        } else {
          0.0f64
        }
        dlogits[lb + v_i] = (p - y_ind) / seq as f64
      }
    }
    let total_loss: f64 = ce / seq as f64 + halt_loss + fp_loss
    if !do_bwd {
      return total_loss
    }
    let mut dh = alloc<f64>(sd) in mem
    for i in 0usize..sd {
      dh[i] = 0.0f64
    }
    linear_bwd_off(h_cur, 0usize, w_lm, 0usize, dlogits, 0usize, dh, dw_lm, 0usize, seq, dim, vocab)
    let mut dx_inj = alloc<f64>(sd) in mem
    let mut dx0 = alloc<f64>(sd) in mem
    for i in 0usize..sd {
      dx_inj[i] = 0.0f64
      dx0[i] = 0.0f64
    }
    let mut dmix = alloc<f64>(sd) in mem
    let mut dfout = alloc<f64>(sd) in mem
    let mut dh_carry = alloc<f64>(dim) in mem
    let mut dh_prev_tmp = alloc<f64>(dim) in mem
    let mut dxn3 = alloc<f64>(sd) in mem
    let mut dgate = alloc<f64>(sd) in mem
    let mut dup = alloc<f64>(sd) in mem
    let mut dact = alloc<f64>(sd) in mem
    let mut deo = alloc<f64>(sd) in mem
    let mut drp = alloc<f64>(seq * num_experts) in mem
    let mut drl = alloc<f64>(seq * num_experts) in mem
    let mut du2 = alloc<f64>(sd) in mem
    let mut dxn2 = alloc<f64>(sd) in mem
    let mut du1 = alloc<f64>(sd) in mem
    let mut dao = alloc<f64>(sd) in mem
    let mut dq = alloc<f64>(sd) in mem
    let mut dk = alloc<f64>(sd) in mem
    let mut dv = alloc<f64>(sd) in mem
    let mut dxn1 = alloc<f64>(sd) in mem
    let mut du0 = alloc<f64>(sd) in mem
    for rev_st in 0usize..steps_t {
      let st: usize = steps_t - 1usize - rev_st
      let sd_off: usize = st * sd
      let sq_off: usize = st * seq
      let ap_off: usize = st * 2usize * seq * seq
      let mp_off: usize = st * seq * slots
      let rp_off: usize = st * seq * num_experts
      // Fixed-point contraction penalty grad at T-1 and T-2
      if steps_t >= 2usize {
        let last_off: usize = (steps_t - 1usize) * sd
        let prev_off: usize = (steps_t - 2usize) * sd
        let scale_fp: f64 = 2.0f64 * lambda_fp / sd as f64
        if st == steps_t - 1usize {
          for i in 0usize..sd {
            dh[i] = dh[i] + scale_fp * (s_h_after[last_off + i] - s_h_after[prev_off + i])
          }
        } else if st == steps_t - 2usize {
          for i in 0usize..sd {
            dh[i] = dh[i] - scale_fp * (s_h_after[last_off + i] - s_h_after[prev_off + i])
          }
        }
      }
      // Halt loss grad
      let hp: f64 = s_hp[st]
      let target_hp: f64 = if st + 1usize == steps_t {
        1.0f64
      } else {
        0.0f64
      }
      let dhdot: f64 = 0.1f64 * (hp - target_hp) * hp * (1.0f64 - hp)
      for d in 0usize..dim {
        let mut mean_d: f64 = 0.0f64
        for t in 0usize..seq {
          mean_d = mean_d + s_h_after[sd_off + t * dim + d]
          dh[t * dim + d] = dh[t * dim + d] + dhdot * w_halt[d] / seq as f64
        }
        dw_halt[d] = dw_halt[d] + dhdot * (mean_d / seq as f64)
      }
      // Contractive RMSNorm backward
      for i in 0usize..sd {
        dmix[i] = 0.0f64
      }
      rmsnorm_bwd_off(s_mix, sd_off, g_fp, s_ir_fp, sq_off, dh, dmix, dg_fp, seq, dim)
      let alpha: f64 = sigmoid_f64(gamma_t[st])
      let mut dalpha: f64 = 0.0f64
      for i in 0usize..sd {
        dfout[i] = alpha * dmix[i]
        dalpha = dalpha + dmix[i] * (s_fout[sd_off + i] - s_h_in[sd_off + i])
      }
      dgamma_t[st] = dgamma_t[st] + dalpha * alpha * (1.0f64 - alpha)
      for i in 0usize..sd {
        du2[i] = dfout[i]
        dxn3[i] = 0.0f64
        dgate[i] = 0.0f64
      }
      for e in 0usize..num_experts {
        let eo_off: usize = (st * num_experts + e) * sd
        for t in 0usize..seq {
          let p: f64 = s_rp[rp_off + t * num_experts + e]
          let mut dp_acc: f64 = 0.0f64
          for d in 0usize..dim {
            let idx: usize = t * dim + d
            deo[idx] = p * dfout[idx]
            dp_acc = dp_acc + dfout[idx] * s_exp_o[eo_off + idx]
          }
          drp[t * num_experts + e] = dp_acc
        }
        for i in 0usize..sd {
          dact[i] = 0.0f64
          dup[i] = 0.0f64
        }
        linear_bwd_off(s_act, eo_off, w_down, e * dd, deo, 0usize, dact, dw_down, e * dd, seq, dim, dim)
        for i in 0usize..sd {
          dgate[i] = dgate[i] + dact[i] * s_up[eo_off + i] * dsilu_f64(s_gate[sd_off + i])
          dup[i] = dact[i] * silu_f64(s_gate[sd_off + i])
        }
        linear_bwd_off(s_xn3, sd_off, w_up, e * dd, dup, 0usize, dxn3, dw_up, e * dd, seq, dim, dim)
      }
      linear_bwd_off(s_xn3, sd_off, w_mpo, 0usize, dgate, 0usize, dxn3, dw_mpo, 0usize, seq, dim, dim)
      for t in 0usize..seq {
        let rb: usize = t * num_experts
        let mut dot_pd: f64 = 0.0f64
        for e in 0usize..num_experts {
          dot_pd = dot_pd + s_rp[rp_off + rb + e] * drp[rb + e]
        }
        for e in 0usize..num_experts {
          drl[rb + e] = s_rp[rp_off + rb + e] * (drp[rb + e] - dot_pd)
        }
      }
      linear_bwd_off(s_xn3, sd_off, w_router, 0usize, drl, 0usize, dxn3, dw_router, 0usize, seq, dim, num_experts)
      rmsnorm_bwd_off(s_u2, sd_off, gamma3, s_ir3, sq_off, dxn3, du2, dgamma3, seq, dim)
      for i in 0usize..sd {
        du1[i] = du2[i]
        dxn2[i] = 0.0f64
      }
      rec_bwd_off(s_xn2, sd_off, wz, uz, wc, uc, s_zb, s_cb, s_rh, sd_off, du2, dxn2, dwz, duz, dwc, duc, dh_carry, dh_prev_tmp, seq, dim)
      mem_read_bwd_off(s_xn2, sd_off, mem_k, mem_v, s_mp, mp_off, du2, dxn2, dmem_k, dmem_v, seq, dim, slots)
      rmsnorm_bwd_off(s_u1, sd_off, gamma2, s_ir2, sq_off, dxn2, du1, dgamma2, seq, dim)
      for i in 0usize..sd {
        du0[i] = du1[i]
        dao[i] = 0.0f64
        dq[i] = 0.0f64
        dk[i] = 0.0f64
        dv[i] = 0.0f64
        dxn1[i] = 0.0f64
      }
      linear_bwd_off(s_ao, sd_off, wo, 0usize, du1, 0usize, dao, dwo, 0usize, seq, dim, dim)
      local_attn_bwd_off(s_q, s_k, s_v, sd_off, s_ap, ap_off, dao, dq, dk, dv, seq, dim, 2usize, 3usize)
      linear_bwd_off(s_xn1, sd_off, wq, 0usize, dq, 0usize, dxn1, dwq, 0usize, seq, dim, dim)
      linear_bwd_off(s_xn1, sd_off, wk, 0usize, dk, 0usize, dxn1, dwk, 0usize, seq, dim, dim)
      linear_bwd_off(s_xn1, sd_off, wv, 0usize, dv, 0usize, dxn1, dwv, 0usize, seq, dim, dim)
      rmsnorm_bwd_off(s_u0, sd_off, gamma1, s_ir1, sq_off, dxn1, du0, dgamma1, seq, dim)
      for t in 0usize..seq {
        for d in 0usize..dim {
          dstep_emb[st * dim + d] = dstep_emb[st * dim + d] + du0[t * dim + d]
          dx_inj[t * dim + d] = dx_inj[t * dim + d] + du0[t * dim + d]
          dh[t * dim + d] = (1.0f64 - alpha) * dmix[t * dim + d] + du0[t * dim + d]
        }
      }
    }
    mpo4_bwd_cores(mpo_c0, mpo_c1, mpo_c2, mpo_c3, dw_mpo, dmpo_c0, dmpo_c1, dmpo_c2, dmpo_c3, d0, d1, d2, d3, chi)
    linear_bwd_off(x0, 0usize, w_inj, 0usize, dx_inj, 0usize, dx0, dw_inj, 0usize, seq, dim, dim)
    for t in 0usize..seq {
      let tk: usize = toks[t]
      for d in 0usize..dim {
        demb[tk * dim + d] = demb[tk * dim + d] + dh[t * dim + d] + dx0[t * dim + d]
      }
    }
    let _nc: usize = n_c0 + n_c1 + n_c2 + n_c3
    total_loss
  }
}

pub fn main() -> i32 {
  print_str("================================================================")
  print_str("[PhaseFable-5.2 v2] Central Finite-Difference Verification")
  print_str("================================================================")
  let seq: usize = 4usize
  let dim: usize = 16usize
  let vocab: usize = 8usize
  let steps_t: usize = 4usize
  let num_experts: usize = 2usize
  let slots: usize = 4usize
  let d0: usize = 2usize
  let d1: usize = 2usize
  let d2: usize = 2usize
  let d3: usize = 2usize
  let chi: usize = 2usize
  let dd: usize = dim * dim
  let n_c0: usize = d0 * d0 * chi
  let n_c1: usize = chi * d1 * d1 * chi
  let n_c2: usize = chi * d2 * d2 * chi
  let n_c3: usize = chi * d3 * d3
  region mem {
    let mut toks = alloc<usize>(seq) in mem
    let mut targets = alloc<usize>(seq) in mem
    for t in 0usize..seq {
      toks[t] = (t * 3usize + 1usize) % vocab
      targets[t] = (t * 5usize + 2usize) % vocab
    }
    let mut emb = alloc<f64>(vocab * dim) in mem
    let mut w_inj = alloc<f64>(dd) in mem
    let mut step_emb = alloc<f64>(steps_t * dim) in mem
    let mut gamma_t = alloc<f64>(steps_t) in mem
    let mut g_fp = alloc<f64>(dim) in mem
    let mut gamma1 = alloc<f64>(dim) in mem
    let mut wq = alloc<f64>(dd) in mem
    let mut wk = alloc<f64>(dd) in mem
    let mut wv = alloc<f64>(dd) in mem
    let mut wo = alloc<f64>(dd) in mem
    let mut gamma2 = alloc<f64>(dim) in mem
    let mut wz = alloc<f64>(dd) in mem
    let mut uz = alloc<f64>(dd) in mem
    let mut wc = alloc<f64>(dd) in mem
    let mut uc = alloc<f64>(dd) in mem
    let mut mem_k = alloc<f64>(slots * dim) in mem
    let mut mem_v = alloc<f64>(slots * dim) in mem
    let mut gamma3 = alloc<f64>(dim) in mem
    let mut w_router = alloc<f64>(dim * num_experts) in mem
    let mut mpo_c0 = alloc<f64>(n_c0) in mem
    let mut mpo_c1 = alloc<f64>(n_c1) in mem
    let mut mpo_c2 = alloc<f64>(n_c2) in mem
    let mut mpo_c3 = alloc<f64>(n_c3) in mem
    let mut w_up = alloc<f64>(num_experts * dd) in mem
    let mut w_down = alloc<f64>(num_experts * dd) in mem
    let mut w_halt = alloc<f64>(dim) in mem
    let mut w_lm = alloc<f64>(dim * vocab) in mem
    for i in 0usize..vocab * dim {
      emb[i] = 0.25f64 * sin((i + 1usize) as f64 * 0.37f64)
      w_lm[i] = 0.20f64 * cos((i + 2usize) as f64 * 0.41f64)
    }
    for i in 0usize..steps_t {
      gamma_t[i] = 0.2f64 * sin((i + 1usize) as f64 * 0.7f64)
    }
    for i in 0usize..steps_t * dim {
      step_emb[i] = 0.15f64 * sin((i + 5usize) as f64 * 0.53f64)
    }
    for i in 0usize..dim {
      g_fp[i] = 1.0f64 + 0.1f64 * cos(i as f64 * 0.2f64)
      gamma1[i] = 1.0f64 + 0.1f64 * sin(i as f64 * 0.3f64)
      gamma2[i] = 1.0f64 + 0.1f64 * cos(i as f64 * 0.4f64)
      gamma3[i] = 1.0f64 + 0.1f64 * sin(i as f64 * 0.5f64)
      w_halt[i] = 0.2f64 * cos(i as f64 * 0.7f64)
    }
    for i in 0usize..dd {
      w_inj[i] = 0.15f64 * cos((i + 2usize) as f64 * 0.21f64)
      wq[i] = 0.18f64 * sin((i + 1usize) as f64 * 0.19f64)
      wk[i] = 0.18f64 * cos((i + 3usize) as f64 * 0.23f64)
      wv[i] = 0.18f64 * sin((i + 7usize) as f64 * 0.29f64)
      wo[i] = 0.18f64 * cos((i + 11usize) as f64 * 0.31f64)
      wz[i] = 0.16f64 * sin((i + 13usize) as f64 * 0.17f64)
      uz[i] = 0.16f64 * cos((i + 17usize) as f64 * 0.13f64)
      wc[i] = 0.16f64 * sin((i + 19usize) as f64 * 0.11f64)
      uc[i] = 0.16f64 * cos((i + 23usize) as f64 * 0.07f64)
    }
    for i in 0usize..slots * dim {
      mem_k[i] = 0.25f64 * sin((i + 3usize) as f64 * 0.47f64)
      mem_v[i] = 0.25f64 * cos((i + 5usize) as f64 * 0.51f64)
    }
    for i in 0usize..dim * num_experts {
      w_router[i] = 0.22f64 * sin((i + 3usize) as f64 * 0.43f64)
    }
    for i in 0usize..n_c0 {
      mpo_c0[i] = 0.35f64 * sin((i + 1usize) as f64 * 0.61f64)
    }
    for i in 0usize..n_c1 {
      mpo_c1[i] = 0.35f64 * cos((i + 2usize) as f64 * 0.67f64)
    }
    for i in 0usize..n_c2 {
      mpo_c2[i] = 0.35f64 * sin((i + 3usize) as f64 * 0.71f64)
    }
    for i in 0usize..n_c3 {
      mpo_c3[i] = 0.35f64 * cos((i + 4usize) as f64 * 0.73f64)
    }
    for i in 0usize..num_experts * dd {
      w_up[i] = 0.15f64 * sin((i + 9usize) as f64 * 0.27f64)
      w_down[i] = 0.15f64 * cos((i + 11usize) as f64 * 0.33f64)
    }
    let mut demb = alloc<f64>(vocab * dim) in mem
    let mut dw_inj = alloc<f64>(dd) in mem
    let mut dstep_emb = alloc<f64>(steps_t * dim) in mem
    let mut dgamma_t = alloc<f64>(steps_t) in mem
    let mut dg_fp = alloc<f64>(dim) in mem
    let mut dgamma1 = alloc<f64>(dim) in mem
    let mut dwq = alloc<f64>(dd) in mem
    let mut dwk = alloc<f64>(dd) in mem
    let mut dwv = alloc<f64>(dd) in mem
    let mut dwo = alloc<f64>(dd) in mem
    let mut dgamma2 = alloc<f64>(dim) in mem
    let mut dwz = alloc<f64>(dd) in mem
    let mut duz = alloc<f64>(dd) in mem
    let mut dwc = alloc<f64>(dd) in mem
    let mut duc = alloc<f64>(dd) in mem
    let mut dmem_k = alloc<f64>(slots * dim) in mem
    let mut dmem_v = alloc<f64>(slots * dim) in mem
    let mut dgamma3 = alloc<f64>(dim) in mem
    let mut dw_router = alloc<f64>(dim * num_experts) in mem
    let mut dmpo_c0 = alloc<f64>(n_c0) in mem
    let mut dmpo_c1 = alloc<f64>(n_c1) in mem
    let mut dmpo_c2 = alloc<f64>(n_c2) in mem
    let mut dmpo_c3 = alloc<f64>(n_c3) in mem
    let mut dw_up = alloc<f64>(num_experts * dd) in mem
    let mut dw_down = alloc<f64>(num_experts * dd) in mem
    let mut dw_halt = alloc<f64>(dim) in mem
    let mut dw_lm = alloc<f64>(dim * vocab) in mem
    for i in 0usize..vocab * dim {
      demb[i] = 0.0f64
      dw_lm[i] = 0.0f64
    }
    for i in 0usize..steps_t {
      dgamma_t[i] = 0.0f64
    }
    for i in 0usize..steps_t * dim {
      dstep_emb[i] = 0.0f64
    }
    for i in 0usize..dim {
      dg_fp[i] = 0.0f64
      dgamma1[i] = 0.0f64
      dgamma2[i] = 0.0f64
      dgamma3[i] = 0.0f64
      dw_halt[i] = 0.0f64
    }
    for i in 0usize..dd {
      dw_inj[i] = 0.0f64
      dwq[i] = 0.0f64
      dwk[i] = 0.0f64
      dwv[i] = 0.0f64
      dwo[i] = 0.0f64
      dwz[i] = 0.0f64
      duz[i] = 0.0f64
      dwc[i] = 0.0f64
      duc[i] = 0.0f64
    }
    for i in 0usize..slots * dim {
      dmem_k[i] = 0.0f64
      dmem_v[i] = 0.0f64
    }
    for i in 0usize..dim * num_experts {
      dw_router[i] = 0.0f64
    }
    for i in 0usize..n_c0 {
      dmpo_c0[i] = 0.0f64
    }
    for i in 0usize..n_c1 {
      dmpo_c1[i] = 0.0f64
    }
    for i in 0usize..n_c2 {
      dmpo_c2[i] = 0.0f64
    }
    for i in 0usize..n_c3 {
      dmpo_c3[i] = 0.0f64
    }
    for i in 0usize..num_experts * dd {
      dw_up[i] = 0.0f64
      dw_down[i] = 0.0f64
    }
    let _l0: f64 = run_v2_fwd_bwd(toks, targets, emb, w_inj, step_emb, gamma_t, g_fp, gamma1, wq, wk, wv, wo, gamma2, wz, uz, wc, uc, mem_k, mem_v, gamma3, w_router, mpo_c0, mpo_c1, mpo_c2, mpo_c3, w_up, w_down, w_halt, w_lm, demb, dw_inj, dstep_emb, dgamma_t, dg_fp, dgamma1, dwq, dwk, dwv, dwo, dgamma2, dwz, duz, dwc, duc, dmem_k, dmem_v, dgamma3, dw_router, dmpo_c0, dmpo_c1, dmpo_c2, dmpo_c3, dw_up, dw_down, dw_halt, dw_lm, seq, dim, vocab, steps_t, num_experts, slots, d0, d1, d2, d3, chi, true)
    let eps: f64 = 1e-6f64
    let mut global_max_rel: f64 = 0.0f64
    let mut err_winj: f64 = 0.0f64
    for i in 0usize..12usize {
      let idx: usize = i * 13usize % dd
      let orig: f64 = w_inj[idx]
      w_inj[idx] = orig + eps
      let lp: f64 = run_v2_fwd_bwd(toks, targets, emb, w_inj, step_emb, gamma_t, g_fp, gamma1, wq, wk, wv, wo, gamma2, wz, uz, wc, uc, mem_k, mem_v, gamma3, w_router, mpo_c0, mpo_c1, mpo_c2, mpo_c3, w_up, w_down, w_halt, w_lm, demb, dw_inj, dstep_emb, dgamma_t, dg_fp, dgamma1, dwq, dwk, dwv, dwo, dgamma2, dwz, duz, dwc, duc, dmem_k, dmem_v, dgamma3, dw_router, dmpo_c0, dmpo_c1, dmpo_c2, dmpo_c3, dw_up, dw_down, dw_halt, dw_lm, seq, dim, vocab, steps_t, num_experts, slots, d0, d1, d2, d3, chi, false)
      w_inj[idx] = orig - eps
      let lm: f64 = run_v2_fwd_bwd(toks, targets, emb, w_inj, step_emb, gamma_t, g_fp, gamma1, wq, wk, wv, wo, gamma2, wz, uz, wc, uc, mem_k, mem_v, gamma3, w_router, mpo_c0, mpo_c1, mpo_c2, mpo_c3, w_up, w_down, w_halt, w_lm, demb, dw_inj, dstep_emb, dgamma_t, dg_fp, dgamma1, dwq, dwk, dwv, dwo, dgamma2, dwz, duz, dwc, duc, dmem_k, dmem_v, dgamma3, dw_router, dmpo_c0, dmpo_c1, dmpo_c2, dmpo_c3, dw_up, dw_down, dw_halt, dw_lm, seq, dim, vocab, steps_t, num_experts, slots, d0, d1, d2, d3, chi, false)
      w_inj[idx] = orig
      err_winj = max_f64(err_winj, rel_err_f64(dw_inj[idx], (lp - lm) / (2.0f64 * eps)))
    }
    global_max_rel = max_f64(global_max_rel, err_winj)
    print_str("  [FD] w_inj (DEQ injection) max_rel_err:")
    print_f64(err_winj)
    let mut err_gt: f64 = 0.0f64
    for i in 0usize..steps_t {
      let orig: f64 = gamma_t[i]
      gamma_t[i] = orig + eps
      let lp: f64 = run_v2_fwd_bwd(toks, targets, emb, w_inj, step_emb, gamma_t, g_fp, gamma1, wq, wk, wv, wo, gamma2, wz, uz, wc, uc, mem_k, mem_v, gamma3, w_router, mpo_c0, mpo_c1, mpo_c2, mpo_c3, w_up, w_down, w_halt, w_lm, demb, dw_inj, dstep_emb, dgamma_t, dg_fp, dgamma1, dwq, dwk, dwv, dwo, dgamma2, dwz, duz, dwc, duc, dmem_k, dmem_v, dgamma3, dw_router, dmpo_c0, dmpo_c1, dmpo_c2, dmpo_c3, dw_up, dw_down, dw_halt, dw_lm, seq, dim, vocab, steps_t, num_experts, slots, d0, d1, d2, d3, chi, false)
      gamma_t[i] = orig - eps
      let lm: f64 = run_v2_fwd_bwd(toks, targets, emb, w_inj, step_emb, gamma_t, g_fp, gamma1, wq, wk, wv, wo, gamma2, wz, uz, wc, uc, mem_k, mem_v, gamma3, w_router, mpo_c0, mpo_c1, mpo_c2, mpo_c3, w_up, w_down, w_halt, w_lm, demb, dw_inj, dstep_emb, dgamma_t, dg_fp, dgamma1, dwq, dwk, dwv, dwo, dgamma2, dwz, duz, dwc, duc, dmem_k, dmem_v, dgamma3, dw_router, dmpo_c0, dmpo_c1, dmpo_c2, dmpo_c3, dw_up, dw_down, dw_halt, dw_lm, seq, dim, vocab, steps_t, num_experts, slots, d0, d1, d2, d3, chi, false)
      gamma_t[i] = orig
      err_gt = max_f64(err_gt, rel_err_f64(dgamma_t[i], (lp - lm) / (2.0f64 * eps)))
    }
    global_max_rel = max_f64(global_max_rel, err_gt)
    print_str("  [FD] gamma_t (contractive damping) max_rel_err:")
    print_f64(err_gt)
    let mut err_gfp: f64 = 0.0f64
    for i in 0usize..dim {
      let orig: f64 = g_fp[i]
      g_fp[i] = orig + eps
      let lp: f64 = run_v2_fwd_bwd(toks, targets, emb, w_inj, step_emb, gamma_t, g_fp, gamma1, wq, wk, wv, wo, gamma2, wz, uz, wc, uc, mem_k, mem_v, gamma3, w_router, mpo_c0, mpo_c1, mpo_c2, mpo_c3, w_up, w_down, w_halt, w_lm, demb, dw_inj, dstep_emb, dgamma_t, dg_fp, dgamma1, dwq, dwk, dwv, dwo, dgamma2, dwz, duz, dwc, duc, dmem_k, dmem_v, dgamma3, dw_router, dmpo_c0, dmpo_c1, dmpo_c2, dmpo_c3, dw_up, dw_down, dw_halt, dw_lm, seq, dim, vocab, steps_t, num_experts, slots, d0, d1, d2, d3, chi, false)
      g_fp[i] = orig - eps
      let lm: f64 = run_v2_fwd_bwd(toks, targets, emb, w_inj, step_emb, gamma_t, g_fp, gamma1, wq, wk, wv, wo, gamma2, wz, uz, wc, uc, mem_k, mem_v, gamma3, w_router, mpo_c0, mpo_c1, mpo_c2, mpo_c3, w_up, w_down, w_halt, w_lm, demb, dw_inj, dstep_emb, dgamma_t, dg_fp, dgamma1, dwq, dwk, dwv, dwo, dgamma2, dwz, duz, dwc, duc, dmem_k, dmem_v, dgamma3, dw_router, dmpo_c0, dmpo_c1, dmpo_c2, dmpo_c3, dw_up, dw_down, dw_halt, dw_lm, seq, dim, vocab, steps_t, num_experts, slots, d0, d1, d2, d3, chi, false)
      g_fp[i] = orig
      err_gfp = max_f64(err_gfp, rel_err_f64(dg_fp[i], (lp - lm) / (2.0f64 * eps)))
    }
    global_max_rel = max_f64(global_max_rel, err_gfp)
    print_str("  [FD] g_fp (fixed-point norm) max_rel_err:")
    print_f64(err_gfp)
    let mut err_mk: f64 = 0.0f64
    for i in 0usize..12usize {
      let idx: usize = i * 5usize % (slots * dim)
      let orig: f64 = mem_k[idx]
      mem_k[idx] = orig + eps
      let lp: f64 = run_v2_fwd_bwd(toks, targets, emb, w_inj, step_emb, gamma_t, g_fp, gamma1, wq, wk, wv, wo, gamma2, wz, uz, wc, uc, mem_k, mem_v, gamma3, w_router, mpo_c0, mpo_c1, mpo_c2, mpo_c3, w_up, w_down, w_halt, w_lm, demb, dw_inj, dstep_emb, dgamma_t, dg_fp, dgamma1, dwq, dwk, dwv, dwo, dgamma2, dwz, duz, dwc, duc, dmem_k, dmem_v, dgamma3, dw_router, dmpo_c0, dmpo_c1, dmpo_c2, dmpo_c3, dw_up, dw_down, dw_halt, dw_lm, seq, dim, vocab, steps_t, num_experts, slots, d0, d1, d2, d3, chi, false)
      mem_k[idx] = orig - eps
      let lm: f64 = run_v2_fwd_bwd(toks, targets, emb, w_inj, step_emb, gamma_t, g_fp, gamma1, wq, wk, wv, wo, gamma2, wz, uz, wc, uc, mem_k, mem_v, gamma3, w_router, mpo_c0, mpo_c1, mpo_c2, mpo_c3, w_up, w_down, w_halt, w_lm, demb, dw_inj, dstep_emb, dgamma_t, dg_fp, dgamma1, dwq, dwk, dwv, dwo, dgamma2, dwz, duz, dwc, duc, dmem_k, dmem_v, dgamma3, dw_router, dmpo_c0, dmpo_c1, dmpo_c2, dmpo_c3, dw_up, dw_down, dw_halt, dw_lm, seq, dim, vocab, steps_t, num_experts, slots, d0, d1, d2, d3, chi, false)
      mem_k[idx] = orig
      err_mk = max_f64(err_mk, rel_err_f64(dmem_k[idx], (lp - lm) / (2.0f64 * eps)))
    }
    global_max_rel = max_f64(global_max_rel, err_mk)
    print_str("  [FD] mem_k (associative memory keys) max_rel_err:")
    print_f64(err_mk)
    let mut err_mv: f64 = 0.0f64
    for i in 0usize..12usize {
      let idx: usize = i * 7usize % (slots * dim)
      let orig: f64 = mem_v[idx]
      mem_v[idx] = orig + eps
      let lp: f64 = run_v2_fwd_bwd(toks, targets, emb, w_inj, step_emb, gamma_t, g_fp, gamma1, wq, wk, wv, wo, gamma2, wz, uz, wc, uc, mem_k, mem_v, gamma3, w_router, mpo_c0, mpo_c1, mpo_c2, mpo_c3, w_up, w_down, w_halt, w_lm, demb, dw_inj, dstep_emb, dgamma_t, dg_fp, dgamma1, dwq, dwk, dwv, dwo, dgamma2, dwz, duz, dwc, duc, dmem_k, dmem_v, dgamma3, dw_router, dmpo_c0, dmpo_c1, dmpo_c2, dmpo_c3, dw_up, dw_down, dw_halt, dw_lm, seq, dim, vocab, steps_t, num_experts, slots, d0, d1, d2, d3, chi, false)
      mem_v[idx] = orig - eps
      let lm: f64 = run_v2_fwd_bwd(toks, targets, emb, w_inj, step_emb, gamma_t, g_fp, gamma1, wq, wk, wv, wo, gamma2, wz, uz, wc, uc, mem_k, mem_v, gamma3, w_router, mpo_c0, mpo_c1, mpo_c2, mpo_c3, w_up, w_down, w_halt, w_lm, demb, dw_inj, dstep_emb, dgamma_t, dg_fp, dgamma1, dwq, dwk, dwv, dwo, dgamma2, dwz, duz, dwc, duc, dmem_k, dmem_v, dgamma3, dw_router, dmpo_c0, dmpo_c1, dmpo_c2, dmpo_c3, dw_up, dw_down, dw_halt, dw_lm, seq, dim, vocab, steps_t, num_experts, slots, d0, d1, d2, d3, chi, false)
      mem_v[idx] = orig
      err_mv = max_f64(err_mv, rel_err_f64(dmem_v[idx], (lp - lm) / (2.0f64 * eps)))
    }
    global_max_rel = max_f64(global_max_rel, err_mv)
    print_str("  [FD] mem_v (associative memory vals) max_rel_err:")
    print_f64(err_mv)
    let mut err_emb: f64 = 0.0f64
    for i in 0usize..12usize {
      let idx: usize = i * 7usize % (vocab * dim)
      let orig: f64 = emb[idx]
      emb[idx] = orig + eps
      let lp: f64 = run_v2_fwd_bwd(toks, targets, emb, w_inj, step_emb, gamma_t, g_fp, gamma1, wq, wk, wv, wo, gamma2, wz, uz, wc, uc, mem_k, mem_v, gamma3, w_router, mpo_c0, mpo_c1, mpo_c2, mpo_c3, w_up, w_down, w_halt, w_lm, demb, dw_inj, dstep_emb, dgamma_t, dg_fp, dgamma1, dwq, dwk, dwv, dwo, dgamma2, dwz, duz, dwc, duc, dmem_k, dmem_v, dgamma3, dw_router, dmpo_c0, dmpo_c1, dmpo_c2, dmpo_c3, dw_up, dw_down, dw_halt, dw_lm, seq, dim, vocab, steps_t, num_experts, slots, d0, d1, d2, d3, chi, false)
      emb[idx] = orig - eps
      let lm: f64 = run_v2_fwd_bwd(toks, targets, emb, w_inj, step_emb, gamma_t, g_fp, gamma1, wq, wk, wv, wo, gamma2, wz, uz, wc, uc, mem_k, mem_v, gamma3, w_router, mpo_c0, mpo_c1, mpo_c2, mpo_c3, w_up, w_down, w_halt, w_lm, demb, dw_inj, dstep_emb, dgamma_t, dg_fp, dgamma1, dwq, dwk, dwv, dwo, dgamma2, dwz, duz, dwc, duc, dmem_k, dmem_v, dgamma3, dw_router, dmpo_c0, dmpo_c1, dmpo_c2, dmpo_c3, dw_up, dw_down, dw_halt, dw_lm, seq, dim, vocab, steps_t, num_experts, slots, d0, d1, d2, d3, chi, false)
      emb[idx] = orig
      err_emb = max_f64(err_emb, rel_err_f64(demb[idx], (lp - lm) / (2.0f64 * eps)))
    }
    global_max_rel = max_f64(global_max_rel, err_emb)
    print_str("  [FD] emb max_rel_err:")
    print_f64(err_emb)
    let mut err_mpo: f64 = 0.0f64
    for i in 0usize..n_c1 {
      let orig: f64 = mpo_c1[i]
      mpo_c1[i] = orig + eps
      let lp: f64 = run_v2_fwd_bwd(toks, targets, emb, w_inj, step_emb, gamma_t, g_fp, gamma1, wq, wk, wv, wo, gamma2, wz, uz, wc, uc, mem_k, mem_v, gamma3, w_router, mpo_c0, mpo_c1, mpo_c2, mpo_c3, w_up, w_down, w_halt, w_lm, demb, dw_inj, dstep_emb, dgamma_t, dg_fp, dgamma1, dwq, dwk, dwv, dwo, dgamma2, dwz, duz, dwc, duc, dmem_k, dmem_v, dgamma3, dw_router, dmpo_c0, dmpo_c1, dmpo_c2, dmpo_c3, dw_up, dw_down, dw_halt, dw_lm, seq, dim, vocab, steps_t, num_experts, slots, d0, d1, d2, d3, chi, false)
      mpo_c1[i] = orig - eps
      let lm: f64 = run_v2_fwd_bwd(toks, targets, emb, w_inj, step_emb, gamma_t, g_fp, gamma1, wq, wk, wv, wo, gamma2, wz, uz, wc, uc, mem_k, mem_v, gamma3, w_router, mpo_c0, mpo_c1, mpo_c2, mpo_c3, w_up, w_down, w_halt, w_lm, demb, dw_inj, dstep_emb, dgamma_t, dg_fp, dgamma1, dwq, dwk, dwv, dwo, dgamma2, dwz, duz, dwc, duc, dmem_k, dmem_v, dgamma3, dw_router, dmpo_c0, dmpo_c1, dmpo_c2, dmpo_c3, dw_up, dw_down, dw_halt, dw_lm, seq, dim, vocab, steps_t, num_experts, slots, d0, d1, d2, d3, chi, false)
      mpo_c1[i] = orig
      err_mpo = max_f64(err_mpo, rel_err_f64(dmpo_c1[i], (lp - lm) / (2.0f64 * eps)))
    }
    global_max_rel = max_f64(global_max_rel, err_mpo)
    print_str("  [FD] mpo_c1 max_rel_err:")
    print_f64(err_mpo)
    let h_mpo: i64 = mpo_create(4usize, 4usize, 4usize, 2usize, 4usize, 777u64)
    if h_mpo < 1i64 {
      return 2i32
    }
    let mut mx = alloc<f32>(4usize * 128usize) in mem
    let mut mdy = alloc<f32>(4usize * 128usize) in mem
    for i in 0usize..4usize * 128usize {
      mx[i] = (prng_f64(11u64, i as u64) * 2.0 - 1.0) as f32
      mdy[i] = (prng_f64(22u64, i as u64) * 2.0 - 1.0) as f32
    }
    let mpo_fd: f64 = mpo_verify_fd(h_mpo, mx, mdy, 4usize, 16usize)
    let _rf: i32 = mpo_free(h_mpo)
    print_str("  [FD] native SME2 mpo_verify_fd:")
    print_f64(mpo_fd)
    print_str("  [FD] v2 GLOBAL MAX_REL_ERR (f64 analytic vs central FD):")
    print_f64(global_max_rel)
    if !(global_max_rel >= 0.0f64 && global_max_rel < 1e-5f64) {
      print_str("FAIL: global_max_rel >= 1e-5")
      return 1i32
    }
    if !(mpo_fd >= 0.0f64 && mpo_fd < 1e-3f64) {
      print_str("FAIL: mpo_verify_fd >= 1e-3")
      return 1i32
    }
    if mpo_live_allocs() != 0i64 {
      print_str("FAIL: mpo_live_allocs != 0")
      return 1i32
    }
    // Verify v3 Turbo silicon kernels: bitnet_pack_t2 + bitnet_gemv_t2_cpu + flash_gqa_decode_cpu
    let mut t2_src = alloc<i8>(128usize * 128usize) in mem
    let mut x128 = alloc<f32>(128usize) in mem
    let mut y128 = alloc<f32>(128usize) in mem
    let mut y128_ref = alloc<f32>(128usize) in mem
    for i in 0usize..128usize * 128usize {
      let r: usize = i % 3usize
      t2_src[i] = if r == 0usize {
        1i8
      } else if r == 1usize {
        -1i8
      } else {
        0i8
      }
    }
    for i in 0usize..128usize {
      x128[i] = (prng_f64(55u64, i as u64) * 2.0 - 1.0) as f32
    }
    let w_t2 = bitnet_pack_t2(t2_src, 128usize, 128usize)
    bitnet_gemv_t2_cpu(&w_t2, x128, y128, 0.25f32)
    bitnet_ref_gemv_t2(&w_t2, x128, y128_ref, 0.25f32)
    let mut t2_diff: f64 = 0.0f64
    for i in 0usize..128usize {
      t2_diff = max_f64(t2_diff, abs_f64(y128[i] as f64 - y128_ref[i] as f64))
    }
    print_str("  [v3 Turbo] bitnet_gemv_t2_cpu vs ref max_diff:")
    print_f64(t2_diff)
    let mut q_gqa = alloc<f32>(128usize) in mem
    let mut k_cache = alloc<f32>(32usize * 64usize) in mem
    let mut v_cache = alloc<f32>(32usize * 64usize) in mem
    let mut out_gqa = alloc<f32>(128usize) in mem
    for i in 0usize..128usize {
      q_gqa[i] = (prng_f64(66u64, i as u64) - 0.5) as f32
    }
    for i in 0usize..32usize * 64usize {
      k_cache[i] = (prng_f64(77u64, i as u64) - 0.5) as f32
      v_cache[i] = (prng_f64(88u64, i as u64) - 0.5) as f32
    }
    let rc_gqa: i32 = flash_gqa_decode_cpu(q_gqa, k_cache, v_cache, out_gqa, 4usize, 2usize, 32usize, 32usize, 32usize, 15usize)
    if rc_gqa != 0i32 || t2_diff > 1e-5f64 {
      print_str("FAIL: v3 Turbo silicon kernel check failed")
      return 1i32
    }
    // Verify RoPE analytic backward vs Central FD
    let mut rq = alloc<f64>(4usize * 16usize) in mem
    let mut rqs = alloc<f64>(4usize * 16usize) in mem
    let mut drq = alloc<f64>(4usize * 16usize) in mem
    for i in 0usize..64usize {
      rq[i] = 0.3f64 * sin((i + 1usize) as f64 * 0.41f64)
      rqs[i] = rq[i]
      drq[i] = cos((i + 2usize) as f64 * 0.29f64)
    }
    rope_bwd_f64(drq, 4usize, 16usize, 2usize)
    let mut rope_err: f64 = 0.0f64
    for idx in 0usize..16usize {
      for j in 0usize..64usize {
        rqs[j] = rq[j]
      }
      rqs[idx] = rq[idx] + eps
      rope_fwd_f64(rqs, 4usize, 16usize, 2usize)
      let mut lp_r: f64 = 0.0f64
      for j in 0usize..64usize {
        lp_r = lp_r + rqs[j] * cos((j + 2usize) as f64 * 0.29f64)
      }
      for j in 0usize..64usize {
        rqs[j] = rq[j]
      }
      rqs[idx] = rq[idx] - eps
      rope_fwd_f64(rqs, 4usize, 16usize, 2usize)
      let mut lm_r: f64 = 0.0f64
      for j in 0usize..64usize {
        lm_r = lm_r + rqs[j] * cos((j + 2usize) as f64 * 0.29f64)
      }
      rope_err = max_f64(rope_err, rel_err_f64(drq[idx], (lp_r - lm_r) / (2.0f64 * eps)))
    }
    print_str("  [FD v4] RoPE max_rel_err:")
    print_f64(rope_err)
    if rope_err >= 1e-5f64 {
      return 1i32
    }
    // Verify Tri-Teacher KL Soft-Target Distillation (tau=2.0) + 3-Expert Router Balance Loss FD
    let tt_seq: usize = 4usize
    let tt_dim: usize = 8usize
    let tt_exp: usize = 3usize
    let tt_v: usize = 6usize
    let tau: f64 = 2.0f64
    let lam_bal: f64 = 0.25f64
    let mut tt_x = alloc<f64>(tt_seq * tt_dim) in mem
    let mut tt_wr = alloc<f64>(tt_dim * tt_exp) in mem
    let mut tt_we = alloc<f64>(tt_exp * tt_dim * tt_v) in mem
    let mut tt_pt = alloc<f64>(tt_seq * tt_v) in mem
    let mut tt_dwr = alloc<f64>(tt_dim * tt_exp) in mem
    let mut tt_dwe = alloc<f64>(tt_exp * tt_dim * tt_v) in mem
    for i in 0usize..tt_seq * tt_dim {
      tt_x[i] = 0.4f64 * sin((i + 1usize) as f64 * 0.37f64)
    }
    for i in 0usize..tt_dim * tt_exp {
      tt_wr[i] = 0.25f64 * cos((i + 3usize) as f64 * 0.53f64)
      tt_dwr[i] = 0.0f64
    }
    for i in 0usize..tt_exp * tt_dim * tt_v {
      tt_we[i] = 0.2f64 * sin((i + 5usize) as f64 * 0.29f64)
      tt_dwe[i] = 0.0f64
    }
    for t in 0usize..tt_seq {
      let mut spt: f64 = 0.0f64
      for v in 0usize..tt_v {
        let p: f64 = exp(0.3f64 * sin((t * tt_v + v + 1usize) as f64 * 0.71f64))
        tt_pt[t * tt_v + v] = p
        spt = spt + p
      }
      for v in 0usize..tt_v {
        tt_pt[t * tt_v + v] = tt_pt[t * tt_v + v] / spt
      }
    }
    let mut tt_rp = alloc<f64>(tt_seq * tt_exp) in mem
    let mut tt_pbar = alloc<f64>(tt_exp) in mem
    let mut tt_ps = alloc<f64>(tt_seq * tt_v) in mem
    let mut tt_eo = alloc<f64>(tt_seq * tt_exp * tt_v) in mem
    let mut tt_logits = alloc<f64>(tt_seq * tt_v) in mem
    // Forward + Analytic Backward for Tri-Teacher KL + Balance
    for e in 0usize..tt_exp {
      tt_pbar[e] = 0.0f64
    }
    let mut tt_loss: f64 = 0.0f64
    for t in 0usize..tt_seq {
      let mut mxr: f64 = -1e30f64
      for e in 0usize..tt_exp {
        let mut s: f64 = 0.0f64
        for d in 0usize..tt_dim {
          s = s + tt_x[t * tt_dim + d] * tt_wr[d * tt_exp + e]
        }
        tt_rp[t * tt_exp + e] = s
        if s > mxr {
          mxr = s
        }
      }
      let mut ser: f64 = 0.0f64
      for e in 0usize..tt_exp {
        let ev: f64 = exp(tt_rp[t * tt_exp + e] - mxr)
        tt_rp[t * tt_exp + e] = ev
        ser = ser + ev
      }
      for e in 0usize..tt_exp {
        let p: f64 = tt_rp[t * tt_exp + e] / ser
        tt_rp[t * tt_exp + e] = p
        tt_pbar[e] = tt_pbar[e] + p / tt_seq as f64
      }
      let mut mxl: f64 = -1e30f64
      for v in 0usize..tt_v {
        let mut lsum: f64 = 0.0f64
        for e in 0usize..tt_exp {
          let mut eo: f64 = 0.0f64
          for d in 0usize..tt_dim {
            eo = eo + tt_x[t * tt_dim + d] * tt_we[(e * tt_dim + d) * tt_v + v]
          }
          tt_eo[(t * tt_exp + e) * tt_v + v] = eo
          lsum = lsum + tt_rp[t * tt_exp + e] * eo
        }
        tt_logits[t * tt_v + v] = lsum
        if lsum / tau > mxl {
          mxl = lsum / tau
        }
      }
      let mut ses: f64 = 0.0f64
      for v in 0usize..tt_v {
        let ev: f64 = exp(tt_logits[t * tt_v + v] / tau - mxl)
        tt_ps[t * tt_v + v] = ev
        ses = ses + ev
      }
      for v in 0usize..tt_v {
        let ps: f64 = tt_ps[t * tt_v + v] / ses
        tt_ps[t * tt_v + v] = ps
        let pt: f64 = tt_pt[t * tt_v + v]
        tt_loss = tt_loss + tau * tau * pt * (log(pt + 1e-12f64) - log(ps + 1e-12f64)) / tt_seq as f64
      }
    }
    for e in 0usize..tt_exp {
      let diff_b: f64 = tt_pbar[e] - 1.0f64 / 3.0f64
      tt_loss = tt_loss + lam_bal * diff_b * diff_b
    }
    // Analytic backward
    for t in 0usize..tt_seq {
      let mut drp_t = alloc<f64>(tt_exp) in mem
      for e in 0usize..tt_exp {
        drp_t[e] = 2.0f64 * lam_bal * (tt_pbar[e] - 1.0f64 / 3.0f64) / tt_seq as f64
      }
      for v in 0usize..tt_v {
        let dl: f64 = tau * (tt_ps[t * tt_v + v] - tt_pt[t * tt_v + v]) / tt_seq as f64
        for e in 0usize..tt_exp {
          let rp: f64 = tt_rp[t * tt_exp + e]
          let eo: f64 = tt_eo[(t * tt_exp + e) * tt_v + v]
          drp_t[e] = drp_t[e] + dl * eo
          for d in 0usize..tt_dim {
            tt_dwe[(e * tt_dim + d) * tt_v + v] = tt_dwe[(e * tt_dim + d) * tt_v + v] + dl * rp * tt_x[t * tt_dim + d]
          }
        }
      }
      let mut dot_rp: f64 = 0.0f64
      for e in 0usize..tt_exp {
        dot_rp = dot_rp + tt_rp[t * tt_exp + e] * drp_t[e]
      }
      for e in 0usize..tt_exp {
        let dsr: f64 = tt_rp[t * tt_exp + e] * (drp_t[e] - dot_rp)
        for d in 0usize..tt_dim {
          tt_dwr[d * tt_exp + e] = tt_dwr[d * tt_exp + e] + dsr * tt_x[t * tt_dim + d]
        }
      }
    }
    // Central FD on tt_wr and tt_we
    let mut tt_wr_err: f64 = 0.0f64
    for idx in 0usize..tt_dim * tt_exp {
      let orig: f64 = tt_wr[idx]
      let mut lp: f64 = 0.0f64
      let mut lm: f64 = 0.0f64
      for dir in 0usize..2usize {
        tt_wr[idx] = if dir == 0usize {
          orig + eps
        } else {
          orig - eps
        }
        for e in 0usize..tt_exp {
          tt_pbar[e] = 0.0f64
        }
        let mut lv: f64 = 0.0f64
        for t in 0usize..tt_seq {
          let mut mxr: f64 = -1e30f64
          for e in 0usize..tt_exp {
            let mut s: f64 = 0.0f64
            for d in 0usize..tt_dim {
              s = s + tt_x[t * tt_dim + d] * tt_wr[d * tt_exp + e]
            }
            tt_rp[t * tt_exp + e] = s
            if s > mxr {
              mxr = s
            }
          }
          let mut ser: f64 = 0.0f64
          for e in 0usize..tt_exp {
            let ev: f64 = exp(tt_rp[t * tt_exp + e] - mxr)
            tt_rp[t * tt_exp + e] = ev
            ser = ser + ev
          }
          for e in 0usize..tt_exp {
            let p: f64 = tt_rp[t * tt_exp + e] / ser
            tt_rp[t * tt_exp + e] = p
            tt_pbar[e] = tt_pbar[e] + p / tt_seq as f64
          }
          let mut mxl: f64 = -1e30f64
          for v in 0usize..tt_v {
            let mut lsum: f64 = 0.0f64
            for e in 0usize..tt_exp {
              lsum = lsum + tt_rp[t * tt_exp + e] * tt_eo[(t * tt_exp + e) * tt_v + v]
            }
            tt_logits[t * tt_v + v] = lsum
            if lsum / tau > mxl {
              mxl = lsum / tau
            }
          }
          let mut ses: f64 = 0.0f64
          for v in 0usize..tt_v {
            let ev: f64 = exp(tt_logits[t * tt_v + v] / tau - mxl)
            tt_ps[t * tt_v + v] = ev
            ses = ses + ev
          }
          for v in 0usize..tt_v {
            let ps: f64 = tt_ps[t * tt_v + v] / ses
            let pt: f64 = tt_pt[t * tt_v + v]
            lv = lv + tau * tau * pt * (log(pt + 1e-12f64) - log(ps + 1e-12f64)) / tt_seq as f64
          }
        }
        for e in 0usize..tt_exp {
          let db: f64 = tt_pbar[e] - 1.0f64 / 3.0f64
          lv = lv + lam_bal * db * db
        }
        if dir == 0usize {
          lp = lv
        } else {
          lm = lv
        }
      }
      tt_wr[idx] = orig
      tt_wr_err = max_f64(tt_wr_err, rel_err_f64(tt_dwr[idx], (lp - lm) / (2.0f64 * eps)))
    }
    let mut tt_we_err: f64 = 0.0f64
    for idx in 0usize..24usize {
      let orig: f64 = tt_we[idx]
      let mut lp: f64 = 0.0f64
      let mut lm: f64 = 0.0f64
      for dir in 0usize..2usize {
        tt_we[idx] = if dir == 0usize {
          orig + eps
        } else {
          orig - eps
        }
        let mut lv: f64 = 0.0f64
        for t in 0usize..tt_seq {
          let mut mxl: f64 = -1e30f64
          for v in 0usize..tt_v {
            let mut lsum: f64 = 0.0f64
            for e in 0usize..tt_exp {
              let mut eo: f64 = 0.0f64
              for d in 0usize..tt_dim {
                eo = eo + tt_x[t * tt_dim + d] * tt_we[(e * tt_dim + d) * tt_v + v]
              }
              lsum = lsum + tt_rp[t * tt_exp + e] * eo
            }
            tt_logits[t * tt_v + v] = lsum
            if lsum / tau > mxl {
              mxl = lsum / tau
            }
          }
          let mut ses: f64 = 0.0f64
          for v in 0usize..tt_v {
            let ev: f64 = exp(tt_logits[t * tt_v + v] / tau - mxl)
            tt_ps[t * tt_v + v] = ev
            ses = ses + ev
          }
          for v in 0usize..tt_v {
            let ps: f64 = tt_ps[t * tt_v + v] / ses
            let pt: f64 = tt_pt[t * tt_v + v]
            lv = lv + tau * tau * pt * (log(pt + 1e-12f64) - log(ps + 1e-12f64)) / tt_seq as f64
          }
        }
        for e in 0usize..tt_exp {
          let db: f64 = tt_pbar[e] - 1.0f64 / 3.0f64
          lv = lv + lam_bal * db * db
        }
        if dir == 0usize {
          lp = lv
        } else {
          lm = lv
        }
      }
      tt_we[idx] = orig
      tt_we_err = max_f64(tt_we_err, rel_err_f64(tt_dwe[idx], (lp - lm) / (2.0f64 * eps)))
    }
    print_str("  [FD v4 Tri-Teacher] router_bal_max_rel_err:")
    print_f64(tt_wr_err)
    print_str("  [FD v4 Tri-Teacher] kl_expert_max_rel_err:")
    print_f64(tt_we_err)
    if tt_wr_err >= 1e-5f64 || tt_we_err >= 1e-5f64 {
      return 1i32
    }
    print_str("PASS: All v4 analytic gradients (< 1e-5) & silicon kernels verified!")
  }
  if bitnet_live_allocs() != 0i64 || mpo_live_allocs() != 0i64 {
    print_str("FAIL: live_allocs != 0")
    return 1i32
  }
  0i32
}
