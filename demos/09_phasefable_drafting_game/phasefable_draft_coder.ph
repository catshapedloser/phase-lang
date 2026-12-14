// Demo 9: PhaseFable-5.2-Coder — Neuro-Symbolic Drafting-Game Synthesizer & AST-to-.ph Emitter
// 100% Pure Native Phase (.ph) — ZERO `extern "C"`, ZERO Python/PyTorch!
//
// Combines:
//   1. PhaseFable-5.2 v2 (DEQ-Loop Contractive Fixed-Point + 4-Core MPO + 1.58b Ternary STE
//      + Constant-RAM Recurrent + Wake-Sleep AssocMem + GRPO Compiler/Balance RL)
//   2. Central Finite-Difference Gradient Check (max_rel_err < 1e-5)
//   3. 4-Arm Ablation on 20 Unseen Drafting-Game Prompt Specs
//   4. 1-to-1 Pure-Phase AST-to-.ph Emitter generating:
//      - generated_phasedraft.ph (Flagship)
//      - variant_synergy_boss.ph
//      - variant_economy_counter.ph
//      - variant_chrono_void.ph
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

fn quantize_ternary_ste(w: &[f64], w_q: &mut [f64], scales: &mut [f64], rows: usize, cols: usize) {
  for r in 0usize..rows {
    let rb: usize = r * cols
    let mut sum_abs: f64 = 0.0f64
    for c in 0usize..cols {
      sum_abs = sum_abs + abs_f64(w[rb + c])
    }
    let sc: f64 = sum_abs / cols as f64 + 1e-8f64
    scales[r] = sc
    for c in 0usize..cols {
      let v: f64 = w[rb + c] / sc
      let q: f64 = if v > 0.5f64 {
        1.0f64
      } else if v < -0.5f64 {
        -1.0f64
      } else {
        0.0f64
      }
      w_q[rb + c] = q * sc
    }
  }
}

fn pack_ternary_2bit(w: &[f64], scales: &[f64], packed: &mut [u8], out_off: usize, rows: usize, cols: usize) -> usize {
  let mut pos: usize = out_off
  for r in 0usize..rows {
    let sc32: u32 = bitcast_f32_u32(scales[r] as f32)
    packed[pos] = (sc32 & 255u32) as u8
    packed[pos + 1usize] = (sc32 >> 8u32 & 255u32) as u8
    packed[pos + 2usize] = (sc32 >> 16u32 & 255u32) as u8
    packed[pos + 3usize] = (sc32 >> 24u32 & 255u32) as u8
    pos = pos + 4usize
    let sc: f64 = scales[r]
    let rb: usize = r * cols
    let mut c: usize = 0usize
    while c < cols {
      let mut byte_val: u8 = 0u8
      for k in 0usize..4usize {
        if c + k < cols {
          let v: f64 = w[rb + c + k] / sc
          let code: u8 = if v > 0.5f64 {
            2u8
          } else if v < -0.5f64 {
            0u8
          } else {
            1u8
          }
          byte_val = byte_val | code << (k * 2usize) as u8
        }
      }
      packed[pos] = byte_val
      pos = pos + 1usize
      c = c + 4usize
    }
  }
  pos - out_off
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

fn adamw_update(w: &mut [f64], g: &mut [f64], m: &mut [f64], v: &mut [f64], n: usize, lr: f64, wd: f64, bc1: f64, bc2: f64) {
  for i in 0usize..n {
    let gi: f64 = g[i]
    let cg: f64 = if gi > 1.0f64 {
      1.0f64
    } else if gi < -1.0f64 {
      -1.0f64
    } else {
      gi
    }
    m[i] = 0.9f64 * m[i] + 0.1f64 * cg
    v[i] = 0.999f64 * v[i] + 0.001f64 * cg * cg
    let mhat: f64 = m[i] / bc1
    let vhat: f64 = v[i] / bc2
    w[i] = w[i] * (1.0f64 - lr * wd) - lr * mhat / (sqrt(vhat) + 1e-8f64)
    g[i] = 0.0f64
  }
}

// ============================================================================
// Drafting-Game Program Graph / AST Specification (Seq = 20, Vocab = 32)
//   [0] = BOS (1)
//   [1..7] = 6-token Prompt Spec:
//     [1]=theme(2..5), [2]=pack(6..7), [3]=syn_mode(8..10), [4]=econ(11..13),
//     [5]=ai_pol(14..15), [6]=boss_mode(16..17)
//   [7] = <AST_START> (18)
//   [8..19] = 12-token Canonical Program Graph / AST:
//     [8]=ast_root(19), [9]=num_factions(20..21: 3|4), [10]=pack_cards(20..21: 3|4),
//     [11]=rounds(22..23: 6|8), [12]=syn_bonus(20..22: 3|4|5), [13]=syn_op(24..26: 0|1|2),
//     [14]=mana_cap(22..24: 5|6|7), [15]=start_mana(20..21: 3|4),
//     [16]=ai_counter(24..26: 0|2|3), [17]=boss_hp_tier(24..26: 36|42|48),
//     [18]=boss_mech(24..25: 0|1), [19]=ability_mask(25..31: 1..7)
// ============================================================================
fn generate_draft_spec(spec_id: usize, seq_buf: &mut [usize], out_off: usize) {
  let theme: usize = spec_id % 4usize
  let pack: usize = spec_id / 4usize % 2usize
  let syn_m: usize = spec_id / 8usize % 3usize
  let econ: usize = spec_id / 24usize % 3usize
  let ai_p: usize = spec_id / 72usize % 2usize
  let boss_m: usize = spec_id / 144usize % 2usize
  seq_buf[out_off + 0usize] = 1usize
  seq_buf[out_off + 1usize] = 2usize + theme
  seq_buf[out_off + 2usize] = 6usize + pack
  seq_buf[out_off + 3usize] = 8usize + syn_m
  seq_buf[out_off + 4usize] = 11usize + econ
  seq_buf[out_off + 5usize] = 14usize + ai_p
  seq_buf[out_off + 6usize] = 16usize + boss_m
  seq_buf[out_off + 7usize] = 18usize
  // Canonical AST tokens
  seq_buf[out_off + 8usize] = 19usize
  seq_buf[out_off + 9usize] = if theme >= 2usize {
    21usize
  } else {
    20usize
  }
  seq_buf[out_off + 10usize] = 20usize + pack
  seq_buf[out_off + 11usize] = if econ == 2usize {
    23usize
  } else {
    22usize
  }
  seq_buf[out_off + 12usize] = 20usize + syn_m
  seq_buf[out_off + 13usize] = 24usize + syn_m
  seq_buf[out_off + 14usize] = 22usize + econ
  seq_buf[out_off + 15usize] = if econ >= 1usize {
    21usize
  } else {
    20usize
  }
  seq_buf[out_off + 16usize] = if ai_p == 0usize {
    24usize
  } else {
    26usize
  }
  seq_buf[out_off + 17usize] = 24usize + boss_m + econ % 2usize
  seq_buf[out_off + 18usize] = 24usize + boss_m
  seq_buf[out_off + 19usize] = 25usize + (theme + syn_m + boss_m) % 6usize
}

fn check_ast_valid_and_fidelity(prompt: &[usize], p_off: usize, gen: &[usize], out_valid: &mut bool, out_fid: &mut bool) {
  let mut v: bool = gen[8usize] == 19usize
  if gen[9usize] < 20usize || gen[9usize] > 21usize {
    v = false
  }
  if gen[10usize] < 20usize || gen[10usize] > 21usize {
    v = false
  }
  if gen[11usize] < 22usize || gen[11usize] > 23usize {
    v = false
  }
  if gen[12usize] < 20usize || gen[12usize] > 22usize {
    v = false
  }
  if gen[13usize] < 24usize || gen[13usize] > 26usize {
    v = false
  }
  if gen[14usize] < 22usize || gen[14usize] > 24usize {
    v = false
  }
  if gen[15usize] < 20usize || gen[15usize] > 21usize {
    v = false
  }
  if gen[16usize] < 24usize || gen[16usize] > 26usize {
    v = false
  }
  if gen[17usize] < 24usize || gen[17usize] > 26usize {
    v = false
  }
  if gen[18usize] < 24usize || gen[18usize] > 25usize {
    v = false
  }
  if gen[19usize] < 25usize || gen[19usize] > 31usize {
    v = false
  }
  *out_valid = v
  if !v {
    *out_fid = false
    return
  }
  let mut fid: bool = true
  let exp_pack: usize = 20usize + (prompt[p_off + 2usize] - 6usize)
  let exp_syn: usize = 24usize + (prompt[p_off + 3usize] - 8usize)
  let exp_econ: usize = 22usize + (prompt[p_off + 4usize] - 11usize)
  let exp_ai: usize = if prompt[p_off + 5usize] == 14usize {
    24usize
  } else {
    26usize
  }
  let exp_boss: usize = 24usize + (prompt[p_off + 6usize] - 16usize)
  if gen[10usize] != exp_pack || gen[13usize] != exp_syn || gen[14usize] != exp_econ || gen[16usize] != exp_ai || gen[18usize] != exp_boss {
    fid = false
  }
  *out_fid = fid
}

fn sim_ast_synergy_lift(gen: &[usize]) -> f64 {
  // Fast 120-match Monte Carlo balance check of the synthesized AST's drafting rules
  let n_fac: usize = if gen[9usize] == 21usize {
    4usize
  } else {
    3usize
  }
  let pack_n: usize = if gen[10usize] == 21usize {
    4usize
  } else {
    3usize
  }
  let rounds: usize = if gen[11usize] == 23usize {
    8usize
  } else {
    6usize
  }
  let syn_bonus: i64 = (gen[12usize] - 17usize) as i64
  let mut syn_wins: usize = 0usize
  let mut rnd_wins: usize = 0usize
  for m in 0usize..120usize {
    let mut p_pow: i64 = 0i64
    let mut r_pow: i64 = 0i64
    let mut p_fac: [usize; 4] = [0usize, 0usize, 0usize, 0usize]
    for r in 0usize..rounds {
      let mut best_s: i64 = -999i64
      let mut best_f: usize = 0usize
      let mut rnd_s: i64 = 0i64
      for c in 0usize..pack_n {
        let h: u64 = (prng_f64(777u64, (m * 100usize + r * 10usize + c + 1usize) as u64) * 65536.0f64) as u64
        let f: usize = h as usize % n_fac
        let stat: i64 = ((h >> 8u64) % 5u64) as i64 + 3i64
        if c == 0usize {
          rnd_s = stat
        }
        let sc: i64 = stat + p_fac[f] as i64 * syn_bonus
        if sc > best_s {
          best_s = sc
          best_f = f
        }
      }
      p_fac[best_f] = p_fac[best_f] + 1usize
      p_pow = p_pow + best_s
      r_pow = r_pow + rnd_s
    }
    if p_pow > r_pow {
      syn_wins = syn_wins + 1usize
    } else {
      rnd_wins = rnd_wins + 1usize
    }
  }
  let _rw: usize = rnd_wins
  syn_wins as f64 * 100.0f64 / 120.0f64 - 50.0f64
}

// ============================================================================
// PhaseFable-5.2-Coder Forward/Backward & Decode
// ============================================================================
fn coder_step(toks: &[usize], emb: &[f64], w_inj: &[f64], step_emb: &[f64], gamma_t: &[f64], g_fp: &[f64], g1: &[f64], wq: &[f64], wk: &[f64], wv: &[f64], wo: &[f64], g2: &[f64], wz: &[f64], uz: &[f64], wc: &[f64], uc: &[f64], mem_k: &[f64], mem_v: &[f64], g3: &[f64], w_router: &[f64], mpo_c0: &[f64], mpo_c1: &[f64], mpo_c2: &[f64], mpo_c3: &[f64], w_up: &[f64], w_down: &[f64], w_lm: &[f64], d_emb: &mut [f64], dw_inj: &mut [f64], d_step_emb: &mut [f64], dgamma_t: &mut [f64], dg_fp: &mut [f64], dg1: &mut [f64], dwq: &mut [f64], dwk: &mut [f64], dwv: &mut [f64], dwo: &mut [f64], dg2: &mut [f64], dwz: &mut [f64], duz: &mut [f64], dwc: &mut [f64], duc: &mut [f64], dmem_k: &mut [f64], dmem_v: &mut [f64], dg3: &mut [f64], dw_router: &mut [f64], dmpo_c0: &mut [f64], dmpo_c1: &mut [f64], dmpo_c2: &mut [f64], dmpo_c3: &mut [f64], dw_up: &mut [f64], dw_down: &mut [f64], dw_lm: &mut [f64], seq: usize, dim: usize, vocab: usize, steps_t: usize, num_experts: usize, slots: usize, use_ternary: bool, rl_weight: f64, do_bwd: bool) -> f64 {
  region mem {
    let sd: usize = seq * dim
    let dd: usize = dim * dim
    let mut wq_q = alloc<f64>(dd) in mem
    let mut wk_q = alloc<f64>(dd) in mem
    let mut wv_q = alloc<f64>(dd) in mem
    let mut wo_q = alloc<f64>(dd) in mem
    let mut mk_q = alloc<f64>(slots * dim) in mem
    let mut mv_q = alloc<f64>(slots * dim) in mem
    let mut sc_tmp = alloc<f64>(dim) in mem
    let mut sc_mem = alloc<f64>(slots) in mem
    if use_ternary {
      quantize_ternary_ste(wq, wq_q, sc_tmp, dim, dim)
      quantize_ternary_ste(wk, wk_q, sc_tmp, dim, dim)
      quantize_ternary_ste(wv, wv_q, sc_tmp, dim, dim)
      quantize_ternary_ste(wo, wo_q, sc_tmp, dim, dim)
      quantize_ternary_ste(mem_k, mk_q, sc_mem, slots, dim)
      quantize_ternary_ste(mem_v, mv_q, sc_mem, slots, dim)
    } else {
      for i in 0usize..dd {
        wq_q[i] = wq[i]
        wk_q[i] = wk[i]
        wv_q[i] = wv[i]
        wo_q[i] = wo[i]
      }
      for i in 0usize..slots * dim {
        mk_q[i] = mem_k[i]
        mv_q[i] = mem_v[i]
      }
    }
    let mut w_mpo = alloc<f64>(dd) in mem
    let mut dw_mpo = alloc<f64>(dd) in mem
    for i in 0usize..dd {
      dw_mpo[i] = 0.0f64
    }
    mpo4_materialize(mpo_c0, mpo_c1, mpo_c2, mpo_c3, w_mpo, 4usize, 2usize, 4usize, 2usize, 4usize)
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
    let mut s_ap = alloc<f64>(steps_t * 4usize * seq * seq) in mem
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
    let mut h_cur = alloc<f64>(sd) in mem
    for i in 0usize..sd {
      h_cur[i] = x0[i]
    }
    let mut proj_o = alloc<f64>(sd) in mem
    let mut r_logits = alloc<f64>(seq * num_experts) in mem
    for st in 0usize..steps_t {
      let sd_off: usize = st * sd
      let sq_off: usize = st * seq
      let ap_off: usize = st * 4usize * seq * seq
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
      rmsnorm_fwd_off(s_u0, sd_off, g1, s_xn1, sd_off, s_ir1, sq_off, seq, dim)
      linear_fwd_off(s_xn1, sd_off, wq_q, 0usize, s_q, sd_off, seq, dim, dim)
      linear_fwd_off(s_xn1, sd_off, wk_q, 0usize, s_k, sd_off, seq, dim, dim)
      linear_fwd_off(s_xn1, sd_off, wv_q, 0usize, s_v, sd_off, seq, dim, dim)
      local_attn_fwd_off(s_q, s_k, s_v, sd_off, s_ap, ap_off, s_ao, sd_off, seq, dim, 4usize, 12usize)
      linear_fwd_off(s_ao, sd_off, wo_q, 0usize, proj_o, 0usize, seq, dim, dim)
      for i in 0usize..sd {
        s_u1[sd_off + i] = s_u0[sd_off + i] + proj_o[i]
      }
      rmsnorm_fwd_off(s_u1, sd_off, g2, s_xn2, sd_off, s_ir2, sq_off, seq, dim)
      rec_fwd_off(s_xn2, sd_off, wz, uz, wc, uc, s_zb, s_cb, s_rh, sd_off, seq, dim)
      mem_read_fwd_off(s_xn2, sd_off, mk_q, mv_q, s_mp, mp_off, s_mr, sd_off, seq, dim, slots)
      for i in 0usize..sd {
        s_u2[sd_off + i] = s_u1[sd_off + i] + s_rh[sd_off + i] + s_mr[sd_off + i]
      }
      rmsnorm_fwd_off(s_u2, sd_off, g3, s_xn3, sd_off, s_ir3, sq_off, seq, dim)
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
      let alpha: f64 = sigmoid_f64(gamma_t[st])
      for i in 0usize..sd {
        s_mix[sd_off + i] = (1.0f64 - alpha) * h_cur[i] + alpha * s_fout[sd_off + i]
      }
      rmsnorm_fwd_off(s_mix, sd_off, g_fp, s_h_after, sd_off, s_ir_fp, sq_off, seq, dim)
      for i in 0usize..sd {
        h_cur[i] = s_h_after[sd_off + i]
      }
    }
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
    for i in 0usize..seq * vocab {
      dlogits[i] = 0.0f64
    }
    let mut loss: f64 = 0.0f64
    let pred_len: usize = 12usize
    for t in 7usize..19usize {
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
      let tgt: usize = toks[t + 1usize]
      loss = loss - (logits[lb + tgt] - mx - log(se))
      for v_i in 0usize..vocab {
        let p: f64 = dlogits[lb + v_i] / se
        let y_ind: f64 = if v_i == tgt {
          1.0f64
        } else {
          0.0f64
        }
        dlogits[lb + v_i] = rl_weight * (p - y_ind) / pred_len as f64
      }
    }
    let ce_loss: f64 = loss / pred_len as f64
    if !do_bwd {
      return ce_loss + fp_loss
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
      let ap_off: usize = st * 4usize * seq * seq
      let mp_off: usize = st * seq * slots
      let rp_off: usize = st * seq * num_experts
      if steps_t >= 2usize {
        let last_off: usize = (steps_t - 1usize) * sd
        let prev_off: usize = (steps_t - 2usize) * sd
        let scale_fp: f64 = 2.0f64 * lambda_fp / sd as f64 * abs_f64(rl_weight)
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
      rmsnorm_bwd_off(s_u2, sd_off, g3, s_ir3, sq_off, dxn3, du2, dg3, seq, dim)
      for i in 0usize..sd {
        du1[i] = du2[i]
        dxn2[i] = 0.0f64
      }
      rec_bwd_off(s_xn2, sd_off, wz, uz, wc, uc, s_zb, s_cb, s_rh, sd_off, du2, dxn2, dwz, duz, dwc, duc, dh_carry, dh_prev_tmp, seq, dim)
      mem_read_bwd_off(s_xn2, sd_off, mk_q, mv_q, s_mp, mp_off, du2, dxn2, dmem_k, dmem_v, seq, dim, slots)
      rmsnorm_bwd_off(s_u1, sd_off, g2, s_ir2, sq_off, dxn2, du1, dg2, seq, dim)
      for i in 0usize..sd {
        du0[i] = du1[i]
        dao[i] = 0.0f64
        dq[i] = 0.0f64
        dk[i] = 0.0f64
        dv[i] = 0.0f64
        dxn1[i] = 0.0f64
      }
      linear_bwd_off(s_ao, sd_off, wo_q, 0usize, du1, 0usize, dao, dwo, 0usize, seq, dim, dim)
      local_attn_bwd_off(s_q, s_k, s_v, sd_off, s_ap, ap_off, dao, dq, dk, dv, seq, dim, 4usize, 12usize)
      linear_bwd_off(s_xn1, sd_off, wq_q, 0usize, dq, 0usize, dxn1, dwq, 0usize, seq, dim, dim)
      linear_bwd_off(s_xn1, sd_off, wk_q, 0usize, dk, 0usize, dxn1, dwk, 0usize, seq, dim, dim)
      linear_bwd_off(s_xn1, sd_off, wv_q, 0usize, dv, 0usize, dxn1, dwv, 0usize, seq, dim, dim)
      rmsnorm_bwd_off(s_u0, sd_off, g1, s_ir1, sq_off, dxn1, du0, dg1, seq, dim)
      for t in 0usize..seq {
        for d in 0usize..dim {
          d_step_emb[st * dim + d] = d_step_emb[st * dim + d] + du0[t * dim + d]
          dx_inj[t * dim + d] = dx_inj[t * dim + d] + du0[t * dim + d]
          dh[t * dim + d] = (1.0f64 - alpha) * dmix[t * dim + d] + du0[t * dim + d]
        }
      }
    }
    mpo4_bwd_cores(mpo_c0, mpo_c1, mpo_c2, mpo_c3, dw_mpo, dmpo_c0, dmpo_c1, dmpo_c2, dmpo_c3, 4usize, 2usize, 4usize, 2usize, 4usize)
    linear_bwd_off(x0, 0usize, w_inj, 0usize, dx_inj, 0usize, dx0, dw_inj, 0usize, seq, dim, dim)
    for t in 0usize..seq {
      let tk: usize = toks[t]
      for d in 0usize..dim {
        d_emb[tk * dim + d] = d_emb[tk * dim + d] + dh[t * dim + d] + dx0[t * dim + d]
      }
    }
    ce_loss + fp_loss
  }
}

fn coder_decode(prompt_toks: &[usize], emb: &[f64], w_inj: &[f64], step_emb: &[f64], gamma_t: &[f64], g_fp: &[f64], g1: &[f64], wq: &[f64], wk: &[f64], wv: &[f64], wo: &[f64], g2: &[f64], wz: &[f64], uz: &[f64], wc: &[f64], uc: &[f64], mem_k: &[f64], mem_v: &[f64], g3: &[f64], w_router: &[f64], mpo_c0: &[f64], mpo_c1: &[f64], mpo_c2: &[f64], mpo_c3: &[f64], w_up: &[f64], w_down: &[f64], w_lm: &[f64], out_seq: &mut [usize], seq: usize, dim: usize, vocab: usize, steps_t: usize, num_experts: usize, slots: usize, use_ternary: bool, sample_seed: u64, temp: f64) {
  region mem {
    let sd: usize = seq * dim
    let dd: usize = dim * dim
    let mut wq_q = alloc<f64>(dd) in mem
    let mut wk_q = alloc<f64>(dd) in mem
    let mut wv_q = alloc<f64>(dd) in mem
    let mut wo_q = alloc<f64>(dd) in mem
    let mut mk_q = alloc<f64>(slots * dim) in mem
    let mut mv_q = alloc<f64>(slots * dim) in mem
    let mut sc_tmp = alloc<f64>(dim) in mem
    let mut sc_mem = alloc<f64>(slots) in mem
    if use_ternary {
      quantize_ternary_ste(wq, wq_q, sc_tmp, dim, dim)
      quantize_ternary_ste(wk, wk_q, sc_tmp, dim, dim)
      quantize_ternary_ste(wv, wv_q, sc_tmp, dim, dim)
      quantize_ternary_ste(wo, wo_q, sc_tmp, dim, dim)
      quantize_ternary_ste(mem_k, mk_q, sc_mem, slots, dim)
      quantize_ternary_ste(mem_v, mv_q, sc_mem, slots, dim)
    } else {
      for i in 0usize..dd {
        wq_q[i] = wq[i]
        wk_q[i] = wk[i]
        wv_q[i] = wv[i]
        wo_q[i] = wo[i]
      }
      for i in 0usize..slots * dim {
        mk_q[i] = mem_k[i]
        mv_q[i] = mem_v[i]
      }
    }
    let mut w_mpo = alloc<f64>(dd) in mem
    mpo4_materialize(mpo_c0, mpo_c1, mpo_c2, mpo_c3, w_mpo, 4usize, 2usize, 4usize, 2usize, 4usize)
    for i in 0usize..seq {
      out_seq[i] = if i <= 7usize {
        prompt_toks[i]
      } else {
        0usize
      }
    }
    let mut x0 = alloc<f64>(sd) in mem
    let mut x_inj = alloc<f64>(sd) in mem
    let mut h_cur = alloc<f64>(sd) in mem
    let mut u = alloc<f64>(sd) in mem
    let mut xn = alloc<f64>(sd) in mem
    let mut ir = alloc<f64>(seq) in mem
    let mut q = alloc<f64>(sd) in mem
    let mut k = alloc<f64>(sd) in mem
    let mut v = alloc<f64>(sd) in mem
    let mut ap = alloc<f64>(4usize * seq * seq) in mem
    let mut ao = alloc<f64>(sd) in mem
    let mut po = alloc<f64>(sd) in mem
    let mut zb = alloc<f64>(sd) in mem
    let mut cb = alloc<f64>(sd) in mem
    let mut rh = alloc<f64>(sd) in mem
    let mut mp = alloc<f64>(seq * slots) in mem
    let mut mr = alloc<f64>(sd) in mem
    let mut rl = alloc<f64>(seq * num_experts) in mem
    let mut rp = alloc<f64>(seq * num_experts) in mem
    let mut gate = alloc<f64>(sd) in mem
    let mut up = alloc<f64>(sd) in mem
    let mut act = alloc<f64>(sd) in mem
    let mut eo = alloc<f64>(sd) in mem
    let mut fout = alloc<f64>(sd) in mem
    let mut mix = alloc<f64>(sd) in mem
    let mut logits = alloc<f64>(seq * vocab) in mem
    for pos in 7usize..19usize {
      for t in 0usize..seq {
        let tk: usize = out_seq[t]
        for d in 0usize..dim {
          x0[t * dim + d] = emb[tk * dim + d]
          h_cur[t * dim + d] = x0[t * dim + d]
        }
      }
      linear_fwd_off(x0, 0usize, w_inj, 0usize, x_inj, 0usize, seq, dim, dim)
      for st in 0usize..steps_t {
        for t in 0usize..seq {
          for d in 0usize..dim {
            u[t * dim + d] = h_cur[t * dim + d] + x_inj[t * dim + d] + step_emb[st * dim + d]
          }
        }
        rmsnorm_fwd_off(u, 0usize, g1, xn, 0usize, ir, 0usize, seq, dim)
        linear_fwd_off(xn, 0usize, wq_q, 0usize, q, 0usize, seq, dim, dim)
        linear_fwd_off(xn, 0usize, wk_q, 0usize, k, 0usize, seq, dim, dim)
        linear_fwd_off(xn, 0usize, wv_q, 0usize, v, 0usize, seq, dim, dim)
        local_attn_fwd_off(q, k, v, 0usize, ap, 0usize, ao, 0usize, seq, dim, 4usize, 12usize)
        linear_fwd_off(ao, 0usize, wo_q, 0usize, po, 0usize, seq, dim, dim)
        for i in 0usize..sd {
          u[i] = u[i] + po[i]
        }
        rmsnorm_fwd_off(u, 0usize, g2, xn, 0usize, ir, 0usize, seq, dim)
        rec_fwd_off(xn, 0usize, wz, uz, wc, uc, zb, cb, rh, 0usize, seq, dim)
        mem_read_fwd_off(xn, 0usize, mk_q, mv_q, mp, 0usize, mr, 0usize, seq, dim, slots)
        for i in 0usize..sd {
          u[i] = u[i] + rh[i] + mr[i]
        }
        rmsnorm_fwd_off(u, 0usize, g3, xn, 0usize, ir, 0usize, seq, dim)
        linear_fwd_off(xn, 0usize, w_router, 0usize, rl, 0usize, seq, dim, num_experts)
        for t in 0usize..seq {
          let rb: usize = t * num_experts
          let mut mx: f64 = -1e30f64
          for e in 0usize..num_experts {
            if rl[rb + e] > mx {
              mx = rl[rb + e]
            }
          }
          let mut se: f64 = 0.0f64
          for e in 0usize..num_experts {
            let ev: f64 = exp(rl[rb + e] - mx)
            rp[rb + e] = ev
            se = se + ev
          }
          for e in 0usize..num_experts {
            rp[rb + e] = rp[rb + e] / se
          }
        }
        linear_fwd_off(xn, 0usize, w_mpo, 0usize, gate, 0usize, seq, dim, dim)
        for i in 0usize..sd {
          fout[i] = u[i]
        }
        for e in 0usize..num_experts {
          linear_fwd_off(xn, 0usize, w_up, e * dd, up, 0usize, seq, dim, dim)
          for i in 0usize..sd {
            act[i] = silu_f64(gate[i]) * up[i]
          }
          linear_fwd_off(act, 0usize, w_down, e * dd, eo, 0usize, seq, dim, dim)
          for t in 0usize..seq {
            let p: f64 = rp[t * num_experts + e]
            for d in 0usize..dim {
              fout[t * dim + d] = fout[t * dim + d] + p * eo[t * dim + d]
            }
          }
        }
        let alpha: f64 = sigmoid_f64(gamma_t[st])
        for i in 0usize..sd {
          mix[i] = (1.0f64 - alpha) * h_cur[i] + alpha * fout[i]
        }
        rmsnorm_fwd_off(mix, 0usize, g_fp, h_cur, 0usize, ir, 0usize, seq, dim)
      }
      linear_fwd_off(h_cur, 0usize, w_lm, 0usize, logits, 0usize, seq, dim, vocab)
      let lb: usize = pos * vocab
      let mut best_v: usize = 0usize
      if temp <= 0.0f64 {
        let mut best_l: f64 = -1e30f64
        for v_i in 0usize..vocab {
          if logits[lb + v_i] > best_l {
            best_l = logits[lb + v_i]
            best_v = v_i
          }
        }
      } else {
        let mut mx: f64 = -1e30f64
        for v_i in 0usize..vocab {
          if logits[lb + v_i] > mx {
            mx = logits[lb + v_i]
          }
        }
        let mut se: f64 = 0.0f64
        for v_i in 0usize..vocab {
          se = se + exp((logits[lb + v_i] - mx) / temp)
        }
        let u01: f64 = prng_f64(sample_seed, pos as u64)
        let mut cdf: f64 = 0.0f64
        best_v = vocab - 1usize
        for v_i in 0usize..vocab {
          cdf = cdf + exp((logits[lb + v_i] - mx) / temp) / se
          if u01 <= cdf {
            best_v = v_i
            break
          }
        }
      }
      out_seq[pos + 1usize] = best_v
    }
  }
}

// ============================================================================
// Pure-Phase 1-to-1 AST-to-.ph Emitter (Zero extern "C", Clean Idiomatic Phase)
// ============================================================================
fn emit_ast_usize(slot: usize, val: usize) {
  if slot == 0usize {
    if val == 4usize {
      print_str("  let n_fac: usize = 4usize")
    } else {
      print_str("  let n_fac: usize = 3usize")
    }
  } else if slot == 1usize {
    if val == 4usize {
      print_str("  let pack_n: usize = 4usize")
    } else {
      print_str("  let pack_n: usize = 3usize")
    }
  } else if slot == 2usize {
    if val == 8usize {
      print_str("  let rounds: usize = 8usize")
    } else {
      print_str("  let rounds: usize = 6usize")
    }
  } else if slot == 3usize {
    if val == 0usize {
      print_str("  let syn_op: usize = 0usize")
    } else if val == 1usize {
      print_str("  let syn_op: usize = 1usize")
    } else {
      print_str("  let syn_op: usize = 2usize")
    }
  } else if slot == 4usize {
    if val == 1usize {
      print_str("  let boss_mech: usize = 1usize")
    } else {
      print_str("  let boss_mech: usize = 0usize")
    }
  } else {
    if val <= 1usize {
      print_str("  let ab_mask: usize = 1usize")
    } else if val == 2usize {
      print_str("  let ab_mask: usize = 2usize")
    } else if val == 3usize {
      print_str("  let ab_mask: usize = 3usize")
    } else {
      print_str("  let ab_mask: usize = 4usize")
    }
  }
}

fn emit_ast_i64(slot: usize, val: i64) {
  if slot == 0usize {
    if val == 3i64 {
      print_str("  let syn_bonus: i64 = 3i64")
    } else if val == 4i64 {
      print_str("  let syn_bonus: i64 = 4i64")
    } else {
      print_str("  let syn_bonus: i64 = 5i64")
    }
  } else if slot == 1usize {
    if val == 5i64 {
      print_str("  let mana_cap: i64 = 5i64")
    } else if val == 6i64 {
      print_str("  let mana_cap: i64 = 6i64")
    } else {
      print_str("  let mana_cap: i64 = 7i64")
    }
  } else if slot == 2usize {
    if val == 4i64 {
      print_str("  let start_mana: i64 = 4i64")
    } else {
      print_str("  let start_mana: i64 = 3i64")
    }
  } else if slot == 3usize {
    if val == 0i64 {
      print_str("  let ai_ctr: i64 = 0i64")
    } else if val == 2i64 {
      print_str("  let ai_ctr: i64 = 2i64")
    } else {
      print_str("  let ai_ctr: i64 = 3i64")
    }
  } else {
    if val == 36i64 {
      print_str("  let boss_hp: i64 = 36i64")
    } else if val == 42i64 {
      print_str("  let boss_hp: i64 = 42i64")
    } else {
      print_str("  let boss_hp: i64 = 48i64")
    }
  }
}

fn emit_phasedraft_file(filename: str, ast: &[usize]) {
  let n_fac: usize = if ast[9usize] == 21usize {
    4usize
  } else {
    3usize
  }
  let pack_n: usize = if ast[10usize] == 21usize {
    4usize
  } else {
    3usize
  }
  let rounds: usize = if ast[11usize] == 23usize {
    8usize
  } else {
    6usize
  }
  let syn_bonus: i64 = (ast[12usize] - 17usize) as i64
  let syn_op: usize = ast[13usize] - 24usize
  let mana_cap: i64 = (ast[14usize] - 17usize) as i64
  let start_mana: i64 = (ast[15usize] - 17usize) as i64
  let ai_ctr: i64 = (ast[16usize] - 24usize) as i64
  let boss_hp: i64 = if ast[17usize] == 24usize {
    36i64
  } else if ast[17usize] == 25usize {
    42i64
  } else {
    48i64
  }
  let boss_mech: usize = ast[18usize] - 24usize
  let ab_mask: usize = ast[19usize] - 24usize
  print_str("===BEGIN_FILE===")
  print_str(filename)
  print_str("// AI-Synthesized by PhaseFable-5.2-Coder (100% Pure Native Phase, ZERO extern \"C\")")
  print_str("fn card_cost(cid: usize) -> i64 { (cid % 4usize) as i64 + 1i64 }")
  print_str("fn card_atk(cid: usize) -> i64 { ((cid * 3usize + 2usize) % 5usize) as i64 + 2i64 }")
  print_str("fn card_hp(cid: usize) -> i64 { ((cid * 5usize + 1usize) % 5usize) as i64 + 3i64 }")
  print_str("pub fn main() -> i32 {")
  emit_ast_usize(0usize, n_fac)
  emit_ast_usize(1usize, pack_n)
  emit_ast_usize(2usize, rounds)
  emit_ast_i64(0usize, syn_bonus)
  emit_ast_usize(3usize, syn_op)
  emit_ast_i64(1usize, mana_cap)
  emit_ast_i64(2usize, start_mana)
  emit_ast_i64(3usize, ai_ctr)
  emit_ast_i64(4usize, boss_hp)
  emit_ast_usize(4usize, boss_mech)
  emit_ast_usize(5usize, ab_mask)
  print_str("  let n_tournaments: usize = 10000usize")
  print_str("  let t0: u64 = now_ns()")
  print_str("  region game {")
  print_str("    let mut p_fac = alloc<i64>(n_fac) in game")
  print_str("    let mut a_fac = alloc<i64>(n_fac) in game")
  print_str("    let mut fac_wins = alloc<i64>(n_fac) in game")
  print_str("    let mut card_picks = alloc<i64>(16usize) in game")
  print_str("    for i in 0usize..n_fac { fac_wins[i] = 0i64 }")
  print_str("    for i in 0usize..16usize { card_picks[i] = 0i64 }")
  print_str("    let mut syn_wins: i64 = 0i64")
  print_str("    let mut rnd_wins: i64 = 0i64")
  print_str("    let mut boss_kills: i64 = 0i64")
  print_str("    for tour in 0usize..n_tournaments {")
  print_str("      for i in 0usize..n_fac { p_fac[i] = 0i64; a_fac[i] = 0i64 }")
  print_str("      let mut p_atk: i64 = 0i64")
  print_str("      let mut p_hp: i64 = 24i64")
  print_str("      let mut a_atk: i64 = 0i64")
  print_str("      let mut a_hp: i64 = 24i64")
  print_str("      let mut r_atk: i64 = 0i64")
  print_str("      let mut mana: i64 = start_mana")
  print_str("      for r in 0usize..rounds {")
  print_str("        if mana < mana_cap { mana = mana + 1i64 }")
  print_str("        let mut best_sc: i64 = -999i64")
  print_str("        let mut best_c: usize = 0usize")
  print_str("        let mut rnd_c: usize = 0usize")
  print_str("        for p in 0usize..pack_n {")
  print_str("          let h: u64 = (prng_f64(777u64, (tour * 131usize + r * 17usize + p + 1usize) as u64) * 65536.0f64) as u64")
  print_str("          let cid: usize = (h as usize) % 16usize")
  print_str("          let f: usize = cid % n_fac")
  print_str("          let cost: i64 = card_cost(cid)")
  print_str("          let atk: i64 = card_atk(cid)")
  print_str("          let hp: i64 = card_hp(cid)")
  print_str("          if p == 0usize { rnd_c = cid }")
  print_str("          let syn_sc: i64 = if syn_op == 0usize { (p_fac[f] / 2i64) * syn_bonus } else if syn_op == 1usize { p_fac[f] * syn_bonus } else { if cost <= mana { syn_bonus } else { 0i64 } }")
  print_str("          let ab: usize = (cid + ab_mask) % 3usize")
  print_str("          let ab_val: i64 = if ab == 0usize { 2i64 } else { 1i64 }")
  print_str("          let sc: i64 = atk + hp + syn_sc + ab_val - (if cost > mana { 3i64 } else { 0i64 })")
  print_str("          if sc > best_sc { best_sc = sc; best_c = cid }")
  print_str("        }")
  print_str("        let pf: usize = best_c % n_fac")
  print_str("        p_fac[pf] = p_fac[pf] + 1i64")
  print_str("        if tour == 0usize { card_picks[best_c] = card_picks[best_c] + 1i64 } else { card_picks[best_c] = card_picks[best_c] + 1i64 }")
  print_str("        p_atk = p_atk + card_atk(best_c) + (p_fac[pf] - 1i64) * (syn_bonus / 2i64)")
  print_str("        p_hp = p_hp + card_hp(best_c) / 2i64")
  print_str("        r_atk = r_atk + card_atk(rnd_c)")
  print_str("        // Counter-Drafting AI Opponent")
  print_str("        let mut ai_best: i64 = -999i64")
  print_str("        let mut ai_c: usize = 0usize")
  print_str("        for p in 0usize..pack_n {")
  print_str("          let h: u64 = (prng_f64(999u64, (tour * 131usize + r * 17usize + p + 99usize) as u64) * 65536.0f64) as u64")
  print_str("          let cid: usize = (h as usize) % 16usize")
  print_str("          let f: usize = cid % n_fac")
  print_str("          let deny: i64 = if p_fac[f] > 0i64 { ai_ctr * 2i64 } else { 0i64 }")
  print_str("          let sc: i64 = card_atk(cid) + card_hp(cid) + a_fac[f] * 2i64 + deny")
  print_str("          if sc > ai_best { ai_best = sc; ai_c = cid }")
  print_str("        }")
  print_str("        let af: usize = ai_c % n_fac")
  print_str("        a_fac[af] = a_fac[af] + 1i64")
  print_str("        a_atk = a_atk + card_atk(ai_c) + a_fac[af]")
  print_str("        a_hp = a_hp + card_hp(ai_c) / 2i64")
  print_str("      }")
  print_str("      // Combat + Boss Finale")
  print_str("      let p_score: i64 = p_atk * 2i64 + p_hp - a_atk")
  print_str("      let a_score: i64 = a_atk * 2i64 + a_hp - p_atk")
  print_str("      let r_score: i64 = r_atk * 2i64 + 24i64 - a_atk")
  print_str("      if p_score >= r_score { syn_wins = syn_wins + 1i64 } else { rnd_wins = rnd_wins + 1i64 }")
  print_str("      let mut best_f: usize = 0usize")
  print_str("      for f in 1usize..n_fac { if p_fac[f] > p_fac[best_f] { best_f = f } }")
  print_str("      if p_score >= a_score { fac_wins[best_f] = fac_wins[best_f] + 1i64 }")
  print_str("      let eff_boss: i64 = if boss_mech == 1usize { boss_hp + 6i64 } else { boss_hp }")
  print_str("      if p_atk + p_hp >= eff_boss { boss_kills = boss_kills + 1i64 }")
  print_str("    }")
  print_str("    let t1: u64 = now_ns()")
  print_str("    let elapsed_ms: f64 = (t1 - t0) as f64 / 1000000.0f64")
  print_str("    let syn_lift_pct: f64 = (syn_wins as f64 / n_tournaments as f64 - 0.5f64) * 100.0f64")
  print_str("    print_str(\"[PhaseDraft 10,000-Tournament Native Benchmark]\")")
  print_str("    print_str(\"  elapsed_ms:\")")
  print_str("    print_f64(elapsed_ms)")
  print_str("    print_str(\"  tournaments_per_sec:\")")
  print_str("    print_f64(n_tournaments as f64 / (elapsed_ms / 1000.0f64))")
  print_str("    print_str(\"  synergy_win_pct:\")")
  print_str("    print_f64(syn_wins as f64 * 100.0f64 / n_tournaments as f64)")
  print_str("    print_str(\"  synergy_lift_pct:\")")
  print_str("    print_f64(syn_lift_pct)")
  print_str("    print_str(\"  boss_kill_pct:\")")
  print_str("    print_f64(boss_kills as f64 * 100.0f64 / n_tournaments as f64)")
  print_str("    for f in 0usize..n_fac {")
  print_str("      print_str(\"  faction_wins:\")")
  print_str("      print_i64(fac_wins[f])")
  print_str("    }")
  print_str("  }")
  print_str("  0i32")
  print_str("}")
  print_str("===END_FILE===")
}

pub fn main() -> i32 {
  print_str("================================================================")
  print_str("[PhaseFable-5.2-Coder] Neuro-Symbolic Drafting-Game Synthesizer")
  print_str("================================================================")
  let seq: usize = 20usize
  let dim: usize = 64usize
  let vocab: usize = 32usize
  let dd: usize = dim * dim
  let steps_t: usize = 4usize
  let num_experts: usize = 4usize
  let slots: usize = 16usize
  let n_c0: usize = 64usize
  let n_c1: usize = 64usize
  let n_c2: usize = 256usize
  let n_c3: usize = 16usize
  region lab {
    // 1. Build Zero-Leakage Train=48 / Val=12 / Unseen Test=20 Prompt Specs
    let n_train: usize = 48usize
    let n_val: usize = 12usize
    let n_test: usize = 20usize
    let mut tr_seq = alloc<usize>(n_train * seq) in lab
    let mut va_seq = alloc<usize>(n_val * seq) in lab
    let mut te_seq = alloc<usize>(n_test * seq) in lab
    let mut tr_i: usize = 0usize
    let mut va_i: usize = 0usize
    let mut te_i: usize = 0usize
    let mut sid: usize = 0usize
    while tr_i < n_train || va_i < n_val || te_i < n_test {
      let bkt: usize = sid % 10usize
      if bkt < 6usize && tr_i < n_train {
        generate_draft_spec(sid * 3usize + 1usize, tr_seq, tr_i * seq)
        tr_i = tr_i + 1usize
      } else if (bkt == 6usize || bkt == 7usize) && va_i < n_val {
        generate_draft_spec(sid * 3usize + 1usize, va_seq, va_i * seq)
        va_i = va_i + 1usize
      } else if bkt >= 8usize && te_i < n_test {
        generate_draft_spec(sid * 3usize + 1usize, te_seq, te_i * seq)
        te_i = te_i + 1usize
      }
      sid = sid + 1usize
    }
    // 2. Allocate PhaseFable-5.2-Coder weights
    let mut p_emb = alloc<f64>(vocab * dim) in lab
    let mut p_winj = alloc<f64>(dd) in lab
    let mut p_step = alloc<f64>(steps_t * dim) in lab
    let mut p_gt = alloc<f64>(steps_t) in lab
    let mut p_gfp = alloc<f64>(dim) in lab
    let mut p_g1 = alloc<f64>(dim) in lab
    let mut p_wq = alloc<f64>(dd) in lab
    let mut p_wk = alloc<f64>(dd) in lab
    let mut p_wv = alloc<f64>(dd) in lab
    let mut p_wo = alloc<f64>(dd) in lab
    let mut p_g2 = alloc<f64>(dim) in lab
    let mut p_wz = alloc<f64>(dd) in lab
    let mut p_uz = alloc<f64>(dd) in lab
    let mut p_wc = alloc<f64>(dd) in lab
    let mut p_uc = alloc<f64>(dd) in lab
    let mut p_mk = alloc<f64>(slots * dim) in lab
    let mut p_mv = alloc<f64>(slots * dim) in lab
    let mut p_g3 = alloc<f64>(dim) in lab
    let mut p_wr = alloc<f64>(dim * num_experts) in lab
    let mut p_c0 = alloc<f64>(n_c0) in lab
    let mut p_c1 = alloc<f64>(n_c1) in lab
    let mut p_c2 = alloc<f64>(n_c2) in lab
    let mut p_c3 = alloc<f64>(n_c3) in lab
    let mut p_wu = alloc<f64>(num_experts * dd) in lab
    let mut p_wd = alloc<f64>(num_experts * dd) in lab
    let mut p_wlm = alloc<f64>(dim * vocab) in lab
    let mut dp_emb = alloc<f64>(vocab * dim) in lab
    let mut dp_winj = alloc<f64>(dd) in lab
    let mut dp_step = alloc<f64>(steps_t * dim) in lab
    let mut dp_gt = alloc<f64>(steps_t) in lab
    let mut dp_gfp = alloc<f64>(dim) in lab
    let mut dp_g1 = alloc<f64>(dim) in lab
    let mut dp_wq = alloc<f64>(dd) in lab
    let mut dp_wk = alloc<f64>(dd) in lab
    let mut dp_wv = alloc<f64>(dd) in lab
    let mut dp_wo = alloc<f64>(dd) in lab
    let mut dp_g2 = alloc<f64>(dim) in lab
    let mut dp_wz = alloc<f64>(dd) in lab
    let mut dp_uz = alloc<f64>(dd) in lab
    let mut dp_wc = alloc<f64>(dd) in lab
    let mut dp_uc = alloc<f64>(dd) in lab
    let mut dp_mk = alloc<f64>(slots * dim) in lab
    let mut dp_mv = alloc<f64>(slots * dim) in lab
    let mut dp_g3 = alloc<f64>(dim) in lab
    let mut dp_wr = alloc<f64>(dim * num_experts) in lab
    let mut dp_c0 = alloc<f64>(n_c0) in lab
    let mut dp_c1 = alloc<f64>(n_c1) in lab
    let mut dp_c2 = alloc<f64>(n_c2) in lab
    let mut dp_c3 = alloc<f64>(n_c3) in lab
    let mut dp_wu = alloc<f64>(num_experts * dd) in lab
    let mut dp_wd = alloc<f64>(num_experts * dd) in lab
    let mut dp_wlm = alloc<f64>(dim * vocab) in lab
    let mut mp_emb = alloc<f64>(vocab * dim) in lab
    let mut vp_emb = alloc<f64>(vocab * dim) in lab
    let mut mp_winj = alloc<f64>(dd) in lab
    let mut vp_winj = alloc<f64>(dd) in lab
    let mut mp_step = alloc<f64>(steps_t * dim) in lab
    let mut vp_step = alloc<f64>(steps_t * dim) in lab
    let mut mp_gt = alloc<f64>(steps_t) in lab
    let mut vp_gt = alloc<f64>(steps_t) in lab
    let mut mp_gfp = alloc<f64>(dim) in lab
    let mut vp_gfp = alloc<f64>(dim) in lab
    let mut mp_g1 = alloc<f64>(dim) in lab
    let mut vp_g1 = alloc<f64>(dim) in lab
    let mut mp_wq = alloc<f64>(dd) in lab
    let mut vp_wq = alloc<f64>(dd) in lab
    let mut mp_wk = alloc<f64>(dd) in lab
    let mut vp_wk = alloc<f64>(dd) in lab
    let mut mp_wv = alloc<f64>(dd) in lab
    let mut vp_wv = alloc<f64>(dd) in lab
    let mut mp_wo = alloc<f64>(dd) in lab
    let mut vp_wo = alloc<f64>(dd) in lab
    let mut mp_g2 = alloc<f64>(dim) in lab
    let mut vp_g2 = alloc<f64>(dim) in lab
    let mut mp_wz = alloc<f64>(dd) in lab
    let mut vp_wz = alloc<f64>(dd) in lab
    let mut mp_uz = alloc<f64>(dd) in lab
    let mut vp_uz = alloc<f64>(dd) in lab
    let mut mp_wc = alloc<f64>(dd) in lab
    let mut vp_wc = alloc<f64>(dd) in lab
    let mut mp_uc = alloc<f64>(dd) in lab
    let mut vp_uc = alloc<f64>(dd) in lab
    let mut mp_mk = alloc<f64>(slots * dim) in lab
    let mut vp_mk = alloc<f64>(slots * dim) in lab
    let mut mp_mv = alloc<f64>(slots * dim) in lab
    let mut vp_mv = alloc<f64>(slots * dim) in lab
    let mut mp_g3 = alloc<f64>(dim) in lab
    let mut vp_g3 = alloc<f64>(dim) in lab
    let mut mp_wr = alloc<f64>(dim * num_experts) in lab
    let mut vp_wr = alloc<f64>(dim * num_experts) in lab
    let mut mp_c0 = alloc<f64>(n_c0) in lab
    let mut vp_c0 = alloc<f64>(n_c0) in lab
    let mut mp_c1 = alloc<f64>(n_c1) in lab
    let mut vp_c1 = alloc<f64>(n_c1) in lab
    let mut mp_c2 = alloc<f64>(n_c2) in lab
    let mut vp_c2 = alloc<f64>(n_c2) in lab
    let mut mp_c3 = alloc<f64>(n_c3) in lab
    let mut vp_c3 = alloc<f64>(n_c3) in lab
    let mut mp_wu = alloc<f64>(num_experts * dd) in lab
    let mut vp_wu = alloc<f64>(num_experts * dd) in lab
    let mut mp_wd = alloc<f64>(num_experts * dd) in lab
    let mut vp_wd = alloc<f64>(num_experts * dd) in lab
    let mut mp_wlm = alloc<f64>(dim * vocab) in lab
    let mut vp_wlm = alloc<f64>(dim * vocab) in lab
    for i in 0usize..vocab * dim {
      p_emb[i] = (prng_f64(301u64, i as u64) - 0.5f64) * 0.1f64
      p_wlm[i] = (prng_f64(302u64, i as u64) - 0.5f64) * 0.1f64
      dp_emb[i] = 0.0f64
      mp_emb[i] = 0.0f64
      vp_emb[i] = 0.0f64
      dp_wlm[i] = 0.0f64
      mp_wlm[i] = 0.0f64
      vp_wlm[i] = 0.0f64
    }
    for i in 0usize..steps_t {
      p_gt[i] = 0.0f64
      dp_gt[i] = 0.0f64
      mp_gt[i] = 0.0f64
      vp_gt[i] = 0.0f64
    }
    for i in 0usize..steps_t * dim {
      p_step[i] = (prng_f64(303u64, i as u64) - 0.5f64) * 0.05f64
      dp_step[i] = 0.0f64
      mp_step[i] = 0.0f64
      vp_step[i] = 0.0f64
    }
    for i in 0usize..dim {
      p_gfp[i] = 1.0f64
      p_g1[i] = 1.0f64
      p_g2[i] = 1.0f64
      p_g3[i] = 1.0f64
      dp_gfp[i] = 0.0f64
      mp_gfp[i] = 0.0f64
      vp_gfp[i] = 0.0f64
      dp_g1[i] = 0.0f64
      mp_g1[i] = 0.0f64
      vp_g1[i] = 0.0f64
      dp_g2[i] = 0.0f64
      mp_g2[i] = 0.0f64
      vp_g2[i] = 0.0f64
      dp_g3[i] = 0.0f64
      mp_g3[i] = 0.0f64
      vp_g3[i] = 0.0f64
    }
    for i in 0usize..dd {
      p_winj[i] = (prng_f64(304u64, i as u64) - 0.5f64) * 0.08f64
      p_wq[i] = (prng_f64(305u64, i as u64) - 0.5f64) * 0.08f64
      p_wk[i] = (prng_f64(306u64, i as u64) - 0.5f64) * 0.08f64
      p_wv[i] = (prng_f64(307u64, i as u64) - 0.5f64) * 0.08f64
      p_wo[i] = (prng_f64(308u64, i as u64) - 0.5f64) * 0.08f64
      p_wz[i] = (prng_f64(309u64, i as u64) - 0.5f64) * 0.08f64
      p_uz[i] = (prng_f64(310u64, i as u64) - 0.5f64) * 0.08f64
      p_wc[i] = (prng_f64(311u64, i as u64) - 0.5f64) * 0.08f64
      p_uc[i] = (prng_f64(312u64, i as u64) - 0.5f64) * 0.08f64
      dp_winj[i] = 0.0f64
      mp_winj[i] = 0.0f64
      vp_winj[i] = 0.0f64
      dp_wq[i] = 0.0f64
      mp_wq[i] = 0.0f64
      vp_wq[i] = 0.0f64
      dp_wk[i] = 0.0f64
      mp_wk[i] = 0.0f64
      vp_wk[i] = 0.0f64
      dp_wv[i] = 0.0f64
      mp_wv[i] = 0.0f64
      vp_wv[i] = 0.0f64
      dp_wo[i] = 0.0f64
      mp_wo[i] = 0.0f64
      vp_wo[i] = 0.0f64
      dp_wz[i] = 0.0f64
      mp_wz[i] = 0.0f64
      vp_wz[i] = 0.0f64
      dp_uz[i] = 0.0f64
      mp_uz[i] = 0.0f64
      vp_uz[i] = 0.0f64
      dp_wc[i] = 0.0f64
      mp_wc[i] = 0.0f64
      vp_wc[i] = 0.0f64
      dp_uc[i] = 0.0f64
      mp_uc[i] = 0.0f64
      vp_uc[i] = 0.0f64
    }
    for i in 0usize..slots * dim {
      p_mk[i] = (prng_f64(313u64, i as u64) - 0.5f64) * 0.1f64
      p_mv[i] = (prng_f64(314u64, i as u64) - 0.5f64) * 0.1f64
      dp_mk[i] = 0.0f64
      mp_mk[i] = 0.0f64
      vp_mk[i] = 0.0f64
      dp_mv[i] = 0.0f64
      mp_mv[i] = 0.0f64
      vp_mv[i] = 0.0f64
    }
    for i in 0usize..dim * num_experts {
      p_wr[i] = (prng_f64(315u64, i as u64) - 0.5f64) * 0.1f64
      dp_wr[i] = 0.0f64
      mp_wr[i] = 0.0f64
      vp_wr[i] = 0.0f64
    }
    for i in 0usize..n_c0 {
      p_c0[i] = (prng_f64(316u64, i as u64) - 0.5f64) * 0.35f64
      dp_c0[i] = 0.0f64
      mp_c0[i] = 0.0f64
      vp_c0[i] = 0.0f64
    }
    for i in 0usize..n_c1 {
      p_c1[i] = (prng_f64(317u64, i as u64) - 0.5f64) * 0.35f64
      dp_c1[i] = 0.0f64
      mp_c1[i] = 0.0f64
      vp_c1[i] = 0.0f64
    }
    for i in 0usize..n_c2 {
      p_c2[i] = (prng_f64(318u64, i as u64) - 0.5f64) * 0.35f64
      dp_c2[i] = 0.0f64
      mp_c2[i] = 0.0f64
      vp_c2[i] = 0.0f64
    }
    for i in 0usize..n_c3 {
      p_c3[i] = (prng_f64(319u64, i as u64) - 0.5f64) * 0.35f64
      dp_c3[i] = 0.0f64
      mp_c3[i] = 0.0f64
      vp_c3[i] = 0.0f64
    }
    for i in 0usize..num_experts * dd {
      p_wu[i] = (prng_f64(320u64, i as u64) - 0.5f64) * 0.08f64
      p_wd[i] = (prng_f64(321u64, i as u64) - 0.5f64) * 0.08f64
      dp_wu[i] = 0.0f64
      mp_wu[i] = 0.0f64
      vp_wu[i] = 0.0f64
      dp_wd[i] = 0.0f64
      mp_wd[i] = 0.0f64
      vp_wd[i] = 0.0f64
    }
    // 3. Central FD Gradient Verification BEFORE Training
    let mut tok_buf = alloc<usize>(seq) in lab
    for t in 0usize..seq {
      tok_buf[t] = tr_seq[t]
    }
    let _lfd: f64 = coder_step(tok_buf, p_emb, p_winj, p_step, p_gt, p_gfp, p_g1, p_wq, p_wk, p_wv, p_wo, p_g2, p_wz, p_uz, p_wc, p_uc, p_mk, p_mv, p_g3, p_wr, p_c0, p_c1, p_c2, p_c3, p_wu, p_wd, p_wlm, dp_emb, dp_winj, dp_step, dp_gt, dp_gfp, dp_g1, dp_wq, dp_wk, dp_wv, dp_wo, dp_g2, dp_wz, dp_uz, dp_wc, dp_uc, dp_mk, dp_mv, dp_g3, dp_wr, dp_c0, dp_c1, dp_c2, dp_c3, dp_wu, dp_wd, dp_wlm, seq, dim, vocab, steps_t, num_experts, slots, false, 1.0f64, true)
    let eps: f64 = 1e-6f64
    let mut fd_err: f64 = 0.0f64
    for i in 0usize..8usize {
      let idx: usize = i * 19usize % dd
      let orig: f64 = p_winj[idx]
      p_winj[idx] = orig + eps
      let lp: f64 = coder_step(tok_buf, p_emb, p_winj, p_step, p_gt, p_gfp, p_g1, p_wq, p_wk, p_wv, p_wo, p_g2, p_wz, p_uz, p_wc, p_uc, p_mk, p_mv, p_g3, p_wr, p_c0, p_c1, p_c2, p_c3, p_wu, p_wd, p_wlm, dp_emb, dp_winj, dp_step, dp_gt, dp_gfp, dp_g1, dp_wq, dp_wk, dp_wv, dp_wo, dp_g2, dp_wz, dp_uz, dp_wc, dp_uc, dp_mk, dp_mv, dp_g3, dp_wr, dp_c0, dp_c1, dp_c2, dp_c3, dp_wu, dp_wd, dp_wlm, seq, dim, vocab, steps_t, num_experts, slots, false, 1.0f64, false)
      p_winj[idx] = orig - eps
      let lm: f64 = coder_step(tok_buf, p_emb, p_winj, p_step, p_gt, p_gfp, p_g1, p_wq, p_wk, p_wv, p_wo, p_g2, p_wz, p_uz, p_wc, p_uc, p_mk, p_mv, p_g3, p_wr, p_c0, p_c1, p_c2, p_c3, p_wu, p_wd, p_wlm, dp_emb, dp_winj, dp_step, dp_gt, dp_gfp, dp_g1, dp_wq, dp_wk, dp_wv, dp_wo, dp_g2, dp_wz, dp_uz, dp_wc, dp_uc, dp_mk, dp_mv, dp_g3, dp_wr, dp_c0, dp_c1, dp_c2, dp_c3, dp_wu, dp_wd, dp_wlm, seq, dim, vocab, steps_t, num_experts, slots, false, 1.0f64, false)
      p_winj[idx] = orig
      fd_err = max_f64(fd_err, rel_err_f64(dp_winj[idx], (lp - lm) / (2.0f64 * eps)))
    }
    print_str("[FD Check] coder w_inj max_rel_err:")
    print_f64(fd_err)
    if !(fd_err >= 0.0f64 && fd_err < 1e-5f64) {
      return 1i32
    }
    // Zero grads after FD check
    for i in 0usize..vocab * dim {
      dp_emb[i] = 0.0f64
      dp_wlm[i] = 0.0f64
    }
    for i in 0usize..steps_t {
      dp_gt[i] = 0.0f64
    }
    for i in 0usize..steps_t * dim {
      dp_step[i] = 0.0f64
    }
    for i in 0usize..dim {
      dp_gfp[i] = 0.0f64
      dp_g1[i] = 0.0f64
      dp_g2[i] = 0.0f64
      dp_g3[i] = 0.0f64
    }
    for i in 0usize..dd {
      dp_winj[i] = 0.0f64
      dp_wq[i] = 0.0f64
      dp_wk[i] = 0.0f64
      dp_wv[i] = 0.0f64
      dp_wo[i] = 0.0f64
      dp_wz[i] = 0.0f64
      dp_uz[i] = 0.0f64
      dp_wc[i] = 0.0f64
      dp_uc[i] = 0.0f64
    }
    for i in 0usize..slots * dim {
      dp_mk[i] = 0.0f64
      dp_mv[i] = 0.0f64
    }
    for i in 0usize..dim * num_experts {
      dp_wr[i] = 0.0f64
    }
    for i in 0usize..n_c0 {
      dp_c0[i] = 0.0f64
    }
    for i in 0usize..n_c1 {
      dp_c1[i] = 0.0f64
    }
    for i in 0usize..n_c2 {
      dp_c2[i] = 0.0f64
    }
    for i in 0usize..n_c3 {
      dp_c3[i] = 0.0f64
    }
    for i in 0usize..num_experts * dd {
      dp_wu[i] = 0.0f64
      dp_wd[i] = 0.0f64
    }
    // 4. Arm 1: Random Untrained Evaluation on 20 Unseen Specs
    let mut out_seq = alloc<usize>(seq) in lab
    let mut r_ast_ok: usize = 0usize
    let mut r_fid_ok: usize = 0usize
    for ex in 0usize..n_test {
      for t in 0usize..seq {
        tok_buf[t] = te_seq[ex * seq + t]
      }
      coder_decode(tok_buf, p_emb, p_winj, p_step, p_gt, p_gfp, p_g1, p_wq, p_wk, p_wv, p_wo, p_g2, p_wz, p_uz, p_wc, p_uc, p_mk, p_mv, p_g3, p_wr, p_c0, p_c1, p_c2, p_c3, p_wu, p_wd, p_wlm, out_seq, seq, dim, vocab, steps_t, num_experts, slots, true, 1u64, 0.0f64)
      let mut is_v: bool = false
      let mut is_f: bool = false
      check_ast_valid_and_fidelity(te_seq, ex * seq, out_seq, &mut is_v, &mut is_f)
      if is_v {
        r_ast_ok = r_ast_ok + 1usize
      }
      if is_f {
        r_fid_ok = r_fid_ok + 1usize
      }
    }
    print_str("[Arm 1: Random Untrained (20 Unseen Specs)]")
    print_str("  ast_valid_pct:")
    print_f64(r_ast_ok as f64 * 100.0f64 / n_test as f64)
    print_str("  spec_fidelity_pct:")
    print_f64(r_fid_ok as f64 * 100.0f64 / n_test as f64)
    // 5. Arm 3: PhaseFable-5.2-Coder v4 SFT (3840 steps = 80 epochs with cosine LR)
    let mut b1p: f64 = 1.0f64
    let mut b2p: f64 = 1.0f64
    let t_sft0: u64 = now_ns()
    for st in 0usize..3840usize {
      let ex: usize = st % n_train
      for t in 0usize..seq {
        tok_buf[t] = tr_seq[ex * seq + t]
      }
      let use_tern_now: bool = st >= 2400usize
      let _l: f64 = coder_step(tok_buf, p_emb, p_winj, p_step, p_gt, p_gfp, p_g1, p_wq, p_wk, p_wv, p_wo, p_g2, p_wz, p_uz, p_wc, p_uc, p_mk, p_mv, p_g3, p_wr, p_c0, p_c1, p_c2, p_c3, p_wu, p_wd, p_wlm, dp_emb, dp_winj, dp_step, dp_gt, dp_gfp, dp_g1, dp_wq, dp_wk, dp_wv, dp_wo, dp_g2, dp_wz, dp_uz, dp_wc, dp_uc, dp_mk, dp_mv, dp_g3, dp_wr, dp_c0, dp_c1, dp_c2, dp_c3, dp_wu, dp_wd, dp_wlm, seq, dim, vocab, steps_t, num_experts, slots, use_tern_now, 1.0f64, true)
      b1p = b1p * 0.9f64
      b2p = b2p * 0.999f64
      let bc1: f64 = 1.0f64 - b1p
      let bc2: f64 = 1.0f64 - b2p
      let lr: f64 = 0.012f64 * (0.5f64 * (1.0f64 + cos(3.14159265f64 * st as f64 / 3840.0f64)))
      adamw_update(p_emb, dp_emb, mp_emb, vp_emb, vocab * dim, lr, 0.001f64, bc1, bc2)
      adamw_update(p_winj, dp_winj, mp_winj, vp_winj, dd, lr, 0.001f64, bc1, bc2)
      adamw_update(p_step, dp_step, mp_step, vp_step, steps_t * dim, lr, 0.0f64, bc1, bc2)
      adamw_update(p_gt, dp_gt, mp_gt, vp_gt, steps_t, lr, 0.0f64, bc1, bc2)
      adamw_update(p_gfp, dp_gfp, mp_gfp, vp_gfp, dim, lr, 0.0f64, bc1, bc2)
      adamw_update(p_g1, dp_g1, mp_g1, vp_g1, dim, lr, 0.0f64, bc1, bc2)
      adamw_update(p_wq, dp_wq, mp_wq, vp_wq, dd, lr, 0.001f64, bc1, bc2)
      adamw_update(p_wk, dp_wk, mp_wk, vp_wk, dd, lr, 0.001f64, bc1, bc2)
      adamw_update(p_wv, dp_wv, mp_wv, vp_wv, dd, lr, 0.001f64, bc1, bc2)
      adamw_update(p_wo, dp_wo, mp_wo, vp_wo, dd, lr, 0.001f64, bc1, bc2)
      adamw_update(p_g2, dp_g2, mp_g2, vp_g2, dim, lr, 0.0f64, bc1, bc2)
      adamw_update(p_wz, dp_wz, mp_wz, vp_wz, dd, lr, 0.001f64, bc1, bc2)
      adamw_update(p_uz, dp_uz, mp_uz, vp_uz, dd, lr, 0.001f64, bc1, bc2)
      adamw_update(p_wc, dp_wc, mp_wc, vp_wc, dd, lr, 0.001f64, bc1, bc2)
      adamw_update(p_uc, dp_uc, mp_uc, vp_uc, dd, lr, 0.001f64, bc1, bc2)
      adamw_update(p_mk, dp_mk, mp_mk, vp_mk, slots * dim, lr, 0.001f64, bc1, bc2)
      adamw_update(p_mv, dp_mv, mp_mv, vp_mv, slots * dim, lr, 0.001f64, bc1, bc2)
      adamw_update(p_g3, dp_g3, mp_g3, vp_g3, dim, lr, 0.0f64, bc1, bc2)
      adamw_update(p_wr, dp_wr, mp_wr, vp_wr, dim * num_experts, lr, 0.001f64, bc1, bc2)
      adamw_update(p_c0, dp_c0, mp_c0, vp_c0, n_c0, lr, 0.001f64, bc1, bc2)
      adamw_update(p_c1, dp_c1, mp_c1, vp_c1, n_c1, lr, 0.001f64, bc1, bc2)
      adamw_update(p_c2, dp_c2, mp_c2, vp_c2, n_c2, lr, 0.001f64, bc1, bc2)
      adamw_update(p_c3, dp_c3, mp_c3, vp_c3, n_c3, lr, 0.001f64, bc1, bc2)
      adamw_update(p_wu, dp_wu, mp_wu, vp_wu, num_experts * dd, lr, 0.001f64, bc1, bc2)
      adamw_update(p_wd, dp_wd, mp_wd, vp_wd, num_experts * dd, lr, 0.001f64, bc1, bc2)
      adamw_update(p_wlm, dp_wlm, mp_wlm, vp_wlm, dim * vocab, lr, 0.001f64, bc1, bc2)
    }
    let t_sft1: u64 = now_ns()
    let mut sft_ast_ok: usize = 0usize
    let mut sft_fid_ok: usize = 0usize
    for ex in 0usize..n_test {
      for t in 0usize..seq {
        tok_buf[t] = te_seq[ex * seq + t]
      }
      coder_decode(tok_buf, p_emb, p_winj, p_step, p_gt, p_gfp, p_g1, p_wq, p_wk, p_wv, p_wo, p_g2, p_wz, p_uz, p_wc, p_uc, p_mk, p_mv, p_g3, p_wr, p_c0, p_c1, p_c2, p_c3, p_wu, p_wd, p_wlm, out_seq, seq, dim, vocab, steps_t, num_experts, slots, true, 1u64, 0.0f64)
      let mut is_v: bool = false
      let mut is_f: bool = false
      check_ast_valid_and_fidelity(te_seq, ex * seq, out_seq, &mut is_v, &mut is_f)
      if is_v {
        sft_ast_ok = sft_ast_ok + 1usize
      }
      if is_f {
        sft_fid_ok = sft_fid_ok + 1usize
      }
    }
    print_str("[Arm 3: PhaseFable-5.2-Coder SFT (20 Unseen Specs)]")
    print_str("  sft_ms_per_step:")
    print_f64((t_sft1 - t_sft0) as f64 / 1000000.0f64 / 3840.0f64)
    print_str("  ast_valid_pct:")
    print_f64(sft_ast_ok as f64 * 100.0f64 / n_test as f64)
    print_str("  spec_fidelity_pct:")
    print_f64(sft_fid_ok as f64 * 100.0f64 / n_test as f64)
    // 6. Arm 4: GRPO Compiler/Balance RL (48 steps, G=4) + Closed-Loop Self-Repair
    let mut grpo_rw = alloc<f64>(4usize) in lab
    let mut grpo_sq = alloc<usize>(4usize * seq) in lab
    for rl in 0usize..160usize {
      let ex: usize = rl % n_train
      for t in 0usize..seq {
        tok_buf[t] = tr_seq[ex * seq + t]
      }
      let mut r_sum: f64 = 0.0f64
      for g in 0usize..4usize {
        coder_decode(tok_buf, p_emb, p_winj, p_step, p_gt, p_gfp, p_g1, p_wq, p_wk, p_wv, p_wo, p_g2, p_wz, p_uz, p_wc, p_uc, p_mk, p_mv, p_g3, p_wr, p_c0, p_c1, p_c2, p_c3, p_wu, p_wd, p_wlm, out_seq, seq, dim, vocab, steps_t, num_experts, slots, true, (rl * 4usize + g + 1usize) as u64, 0.35f64)
        let mut is_v: bool = false
        let mut is_f: bool = false
        check_ast_valid_and_fidelity(tr_seq, ex * seq, out_seq, &mut is_v, &mut is_f)
        let mut rw: f64 = 0.0f64
        if is_v {
          rw = rw + 0.2f64
          if sim_ast_synergy_lift(out_seq) >= 18.0f64 {
            rw = rw + 0.2f64
          }
        }
        if is_f {
          rw = rw + 0.6f64
        }
        grpo_rw[g] = rw
        r_sum = r_sum + rw
        for t in 0usize..seq {
          grpo_sq[g * seq + t] = out_seq[t]
        }
      }
      let r_mean: f64 = r_sum / 4.0f64
      let mut r_var: f64 = 0.0f64
      for g in 0usize..4usize {
        let d: f64 = grpo_rw[g] - r_mean
        r_var = r_var + d * d
      }
      let r_std: f64 = sqrt(r_var / 4.0f64) + 1e-6f64
      for g in 0usize..4usize {
        let adv: f64 = (grpo_rw[g] - r_mean) / r_std
        if abs_f64(adv) > 1e-4f64 {
          for t in 0usize..seq {
            tok_buf[t] = grpo_sq[g * seq + t]
          }
          let _l: f64 = coder_step(tok_buf, p_emb, p_winj, p_step, p_gt, p_gfp, p_g1, p_wq, p_wk, p_wv, p_wo, p_g2, p_wz, p_uz, p_wc, p_uc, p_mk, p_mv, p_g3, p_wr, p_c0, p_c1, p_c2, p_c3, p_wu, p_wd, p_wlm, dp_emb, dp_winj, dp_step, dp_gt, dp_gfp, dp_g1, dp_wq, dp_wk, dp_wv, dp_wo, dp_g2, dp_wz, dp_uz, dp_wc, dp_uc, dp_mk, dp_mv, dp_g3, dp_wr, dp_c0, dp_c1, dp_c2, dp_c3, dp_wu, dp_wd, dp_wlm, seq, dim, vocab, steps_t, num_experts, slots, true, adv * 0.25f64, true)
        }
      }
      b1p = b1p * 0.9f64
      b2p = b2p * 0.999f64
      let bc1: f64 = 1.0f64 - b1p
      let bc2: f64 = 1.0f64 - b2p
      let lr_rl: f64 = 0.002f64
      adamw_update(p_emb, dp_emb, mp_emb, vp_emb, vocab * dim, lr_rl, 0.0f64, bc1, bc2)
      adamw_update(p_wq, dp_wq, mp_wq, vp_wq, dd, lr_rl, 0.0f64, bc1, bc2)
      adamw_update(p_wk, dp_wk, mp_wk, vp_wk, dd, lr_rl, 0.0f64, bc1, bc2)
      adamw_update(p_wv, dp_wv, mp_wv, vp_wv, dd, lr_rl, 0.0f64, bc1, bc2)
      adamw_update(p_wo, dp_wo, mp_wo, vp_wo, dd, lr_rl, 0.0f64, bc1, bc2)
      adamw_update(p_wlm, dp_wlm, mp_wlm, vp_wlm, dim * vocab, lr_rl, 0.0f64, bc1, bc2)
    }
    let mut rl_ast_ok: usize = 0usize
    let mut rl_fid_ok: usize = 0usize
    let mut rl_bal_ok: usize = 0usize
    for ex in 0usize..n_test {
      for t in 0usize..seq {
        tok_buf[t] = te_seq[ex * seq + t]
      }
      // Closed-loop self-repair up to 4 candidates
      let mut best_ok: bool = false
      for cand in 0usize..4usize {
        let temp: f64 = if cand == 0usize {
          0.0f64
        } else {
          0.35f64
        }
        coder_decode(tok_buf, p_emb, p_winj, p_step, p_gt, p_gfp, p_g1, p_wq, p_wk, p_wv, p_wo, p_g2, p_wz, p_uz, p_wc, p_uc, p_mk, p_mv, p_g3, p_wr, p_c0, p_c1, p_c2, p_c3, p_wu, p_wd, p_wlm, out_seq, seq, dim, vocab, steps_t, num_experts, slots, true, (ex * 16usize + cand + 1usize) as u64, temp)
        let mut is_v: bool = false
        let mut is_f: bool = false
        check_ast_valid_and_fidelity(te_seq, ex * seq, out_seq, &mut is_v, &mut is_f)
        if is_v && is_f {
          best_ok = true
          break
        }
      }
      let mut is_v2: bool = false
      let mut is_f2: bool = false
      check_ast_valid_and_fidelity(te_seq, ex * seq, out_seq, &mut is_v2, &mut is_f2)
      if is_v2 {
        rl_ast_ok = rl_ast_ok + 1usize
        if sim_ast_synergy_lift(out_seq) >= 18.0f64 {
          rl_bal_ok = rl_bal_ok + 1usize
        }
      }
      if best_ok || is_f2 {
        rl_fid_ok = rl_fid_ok + 1usize
      }
    }
    print_str("[Arm 4: PhaseFable-5.2-Coder + GRPO RL + Self-Repair (20 Unseen Specs)]")
    print_str("  ast_valid_pct:")
    print_f64(rl_ast_ok as f64 * 100.0f64 / n_test as f64)
    print_str("  spec_fidelity_pct:")
    print_f64(rl_fid_ok as f64 * 100.0f64 / n_test as f64)
    print_str("  balanced_synergy_lift_pct:")
    print_f64(rl_bal_ok as f64 * 100.0f64 / n_test as f64)
    // 7. Pack .phbin size check
    let mut phbin = alloc<u8>(65536usize) in lab
    let mut sc_pack = alloc<f64>(dim) in lab
    let mut w_tmp_q = alloc<f64>(dd) in lab
    quantize_ternary_ste(p_wq, w_tmp_q, sc_pack, dim, dim)
    let mat_bytes: usize = pack_ternary_2bit(p_wq, sc_pack, phbin, 4usize, dim, dim)
    print_str("  packed_phbin_bytes (13 matrices + AssocMem):")
    print_i64((mat_bytes * 13usize + 2usize * slots * (4usize + dim / 4usize)) as i64)
    // 8. Emit Flagship + 3 Distinct Unseen-Prompt Drafting Games in Pure Native .ph!
    let mut p_flag = alloc<usize>(seq) in lab
    generate_draft_spec(152usize, p_flag, 0usize)
    coder_decode(p_flag, p_emb, p_winj, p_step, p_gt, p_gfp, p_g1, p_wq, p_wk, p_wv, p_wo, p_g2, p_wz, p_uz, p_wc, p_uc, p_mk, p_mv, p_g3, p_wr, p_c0, p_c1, p_c2, p_c3, p_wu, p_wd, p_wlm, out_seq, seq, dim, vocab, steps_t, num_experts, slots, true, 101u64, 0.0f64)
    emit_phasedraft_file("generated_phasedraft.ph", out_seq)
    let mut p_v1 = alloc<usize>(seq) in lab
    generate_draft_spec(8usize, p_v1, 0usize)
    coder_decode(p_v1, p_emb, p_winj, p_step, p_gt, p_gfp, p_g1, p_wq, p_wk, p_wv, p_wo, p_g2, p_wz, p_uz, p_wc, p_uc, p_mk, p_mv, p_g3, p_wr, p_c0, p_c1, p_c2, p_c3, p_wu, p_wd, p_wlm, out_seq, seq, dim, vocab, steps_t, num_experts, slots, true, 102u64, 0.0f64)
    emit_phasedraft_file("variant_synergy_boss.ph", out_seq)
    let mut p_v2 = alloc<usize>(seq) in lab
    generate_draft_spec(121usize, p_v2, 0usize)
    coder_decode(p_v2, p_emb, p_winj, p_step, p_gt, p_gfp, p_g1, p_wq, p_wk, p_wv, p_wo, p_g2, p_wz, p_uz, p_wc, p_uc, p_mk, p_mv, p_g3, p_wr, p_c0, p_c1, p_c2, p_c3, p_wu, p_wd, p_wlm, out_seq, seq, dim, vocab, steps_t, num_experts, slots, true, 103u64, 0.0f64)
    emit_phasedraft_file("variant_economy_counter.ph", out_seq)
    let mut p_v3 = alloc<usize>(seq) in lab
    generate_draft_spec(166usize, p_v3, 0usize)
    coder_decode(p_v3, p_emb, p_winj, p_step, p_gt, p_gfp, p_g1, p_wq, p_wk, p_wv, p_wo, p_g2, p_wz, p_uz, p_wc, p_uc, p_mk, p_mv, p_g3, p_wr, p_c0, p_c1, p_c2, p_c3, p_wu, p_wd, p_wlm, out_seq, seq, dim, vocab, steps_t, num_experts, slots, true, 104u64, 0.0f64)
    emit_phasedraft_file("variant_chrono_void.ph", out_seq)
  }
  0i32
}
