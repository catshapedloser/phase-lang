#simd
#unroll(4)
pub fn xpbd_predict(
  px: &mut [f64], py: &mut [f64], pz: &mut [f64],
  ox: &mut [f64], oy: &mut [f64], oz: &mut [f64],
  vx: &mut [f64], vy: &mut [f64], vz: &mut [f64],
  inv_m: &[f64],
  dt: f64,
  w_t: f64
)
  requires px.len == 4096 && py.len == 4096 && pz.len == 4096 && ox.len == 4096 && oy.len == 4096 && oz.len == 4096 && vx.len == 4096 && vy.len == 4096 && vz.len == 4096 && inv_m.len == 4096
{
  par for i in 0usize..4096usize {
    let cur_x = px[i]
    let cur_y = py[i]
    let cur_z = pz[i]
    ox[i] = cur_x
    oy[i] = cur_y
    oz[i] = cur_z
    if inv_m[i] > 0.0 {
      let fx = 0.65 * w_t + 0.15 * cur_y
      let fy = -9.81
      let fz = 2.4 + 1.1 * w_t + 0.25 * (cur_x - 0.5)
      let nvx = vx[i] + fx * dt
      let nvy = vy[i] + fy * dt
      let nvz = vz[i] + fz * dt
      vx[i] = nvx
      vy[i] = nvy
      vz[i] = nvz
      px[i] = cur_x + nvx * dt
      py[i] = cur_y + nvy * dt
      pz[i] = cur_z + nvz * dt
    }
  }
}

pub fn solve_checkerboard_red(
  px: &[f64], py: &[f64], pz: &[f64],
  nx: &mut [f64], ny: &mut [f64], nz: &mut [f64],
  inv_m: &[f64],
  spacing: f64,
  diag_rest: f64,
  bend_rest: f64,
  alpha_struct: f64,
  alpha_shear: f64,
  alpha_bend: f64
)
  requires px.len == 4096 && py.len == 4096 && pz.len == 4096 && nx.len == 4096 && ny.len == 4096 && nz.len == 4096 && inv_m.len == 4096
{
  par for i in 0usize..4096usize {
    let mut x = px[i]
    let mut y = py[i]
    let mut z = pz[i]
    let wa = inv_m[i]
    let r = i / 64usize
    let c = i % 64usize
    if wa > 0.0 && ((r + c) % 2usize) == 0usize {
      let mut sdx = 0.0
      let mut sdy = 0.0
      let mut sdz = 0.0
      let mut cnt = 0.0

      if c > 0usize {
        let j = i - 1usize
        if j < 4096usize {
          let dx = x - px[j]
          let dy = y - py[j]
          let dz = z - pz[j]
          let dist = sqrt(dx * dx + dy * dy + dz * dz)
          if dist > 0.000000001 {
            let ca = wa * (-(dist - spacing) / (wa + inv_m[j] + alpha_struct)) / dist
            sdx += ca * dx
            sdy += ca * dy
            sdz += ca * dz
            cnt += 1.0
          }
        }
      }
      if c < 63usize {
        let j = i + 1usize
        if j < 4096usize {
          let dx = x - px[j]
          let dy = y - py[j]
          let dz = z - pz[j]
          let dist = sqrt(dx * dx + dy * dy + dz * dz)
          if dist > 0.000000001 {
            let ca = wa * (-(dist - spacing) / (wa + inv_m[j] + alpha_struct)) / dist
            sdx += ca * dx
            sdy += ca * dy
            sdz += ca * dz
            cnt += 1.0
          }
        }
      }
      if r > 0usize {
        let j = i - 64usize
        if j < 4096usize {
          let dx = x - px[j]
          let dy = y - py[j]
          let dz = z - pz[j]
          let dist = sqrt(dx * dx + dy * dy + dz * dz)
          if dist > 0.000000001 {
            let ca = wa * (-(dist - spacing) / (wa + inv_m[j] + alpha_struct)) / dist
            sdx += ca * dx
            sdy += ca * dy
            sdz += ca * dz
            cnt += 1.0
          }
        }
      }
      if r < 63usize {
        let j = i + 64usize
        if j < 4096usize {
          let dx = x - px[j]
          let dy = y - py[j]
          let dz = z - pz[j]
          let dist = sqrt(dx * dx + dy * dy + dz * dz)
          if dist > 0.000000001 {
            let ca = wa * (-(dist - spacing) / (wa + inv_m[j] + alpha_struct)) / dist
            sdx += ca * dx
            sdy += ca * dy
            sdz += ca * dz
            cnt += 1.0
          }
        }
      }

      if r > 0usize && c > 0usize {
        let j = i - 65usize
        if j < 4096usize {
          let dx = x - px[j]
          let dy = y - py[j]
          let dz = z - pz[j]
          let dist = sqrt(dx * dx + dy * dy + dz * dz)
          if dist > 0.000000001 {
            let ca = wa * (-(dist - diag_rest) / (wa + inv_m[j] + alpha_shear)) / dist
            sdx += ca * dx
            sdy += ca * dy
            sdz += ca * dz
            cnt += 1.0
          }
        }
      }
      if r > 0usize && c < 63usize {
        let j = i - 63usize
        if j < 4096usize {
          let dx = x - px[j]
          let dy = y - py[j]
          let dz = z - pz[j]
          let dist = sqrt(dx * dx + dy * dy + dz * dz)
          if dist > 0.000000001 {
            let ca = wa * (-(dist - diag_rest) / (wa + inv_m[j] + alpha_shear)) / dist
            sdx += ca * dx
            sdy += ca * dy
            sdz += ca * dz
            cnt += 1.0
          }
        }
      }
      if r < 63usize && c > 0usize {
        let j = i + 63usize
        if j < 4096usize {
          let dx = x - px[j]
          let dy = y - py[j]
          let dz = z - pz[j]
          let dist = sqrt(dx * dx + dy * dy + dz * dz)
          if dist > 0.000000001 {
            let ca = wa * (-(dist - diag_rest) / (wa + inv_m[j] + alpha_shear)) / dist
            sdx += ca * dx
            sdy += ca * dy
            sdz += ca * dz
            cnt += 1.0
          }
        }
      }
      if r < 63usize && c < 63usize {
        let j = i + 65usize
        if j < 4096usize {
          let dx = x - px[j]
          let dy = y - py[j]
          let dz = z - pz[j]
          let dist = sqrt(dx * dx + dy * dy + dz * dz)
          if dist > 0.000000001 {
            let ca = wa * (-(dist - diag_rest) / (wa + inv_m[j] + alpha_shear)) / dist
            sdx += ca * dx
            sdy += ca * dy
            sdz += ca * dz
            cnt += 1.0
          }
        }
      }

      if c > 1usize {
        let j = i - 2usize
        if j < 4096usize {
          let dx = x - px[j]
          let dy = y - py[j]
          let dz = z - pz[j]
          let dist = sqrt(dx * dx + dy * dy + dz * dz)
          if dist > 0.000000001 {
            let ca = wa * (-(dist - bend_rest) / (wa + inv_m[j] + alpha_bend)) / dist
            sdx += ca * dx
            sdy += ca * dy
            sdz += ca * dz
            cnt += 1.0
          }
        }
      }
      if c < 62usize {
        let j = i + 2usize
        if j < 4096usize {
          let dx = x - px[j]
          let dy = y - py[j]
          let dz = z - pz[j]
          let dist = sqrt(dx * dx + dy * dy + dz * dz)
          if dist > 0.000000001 {
            let ca = wa * (-(dist - bend_rest) / (wa + inv_m[j] + alpha_bend)) / dist
            sdx += ca * dx
            sdy += ca * dy
            sdz += ca * dz
            cnt += 1.0
          }
        }
      }
      if r > 1usize {
        let j = i - 128usize
        if j < 4096usize {
          let dx = x - px[j]
          let dy = y - py[j]
          let dz = z - pz[j]
          let dist = sqrt(dx * dx + dy * dy + dz * dz)
          if dist > 0.000000001 {
            let ca = wa * (-(dist - bend_rest) / (wa + inv_m[j] + alpha_bend)) / dist
            sdx += ca * dx
            sdy += ca * dy
            sdz += ca * dz
            cnt += 1.0
          }
        }
      }
      if r < 62usize {
        let j = i + 128usize
        if j < 4096usize {
          let dx = x - px[j]
          let dy = y - py[j]
          let dz = z - pz[j]
          let dist = sqrt(dx * dx + dy * dy + dz * dz)
          if dist > 0.000000001 {
            let ca = wa * (-(dist - bend_rest) / (wa + inv_m[j] + alpha_bend)) / dist
            sdx += ca * dx
            sdy += ca * dy
            sdz += ca * dz
            cnt += 1.0
          }
        }
      }

      if cnt > 0.0 {
        let inv_cnt = 1.0 / cnt
        x = x + sdx * inv_cnt
        y = y + sdy * inv_cnt
        z = z + sdz * inv_cnt
      }
    }
    nx[i] = x
    ny[i] = y
    nz[i] = z
  }
}

pub fn solve_checkerboard_black_and_collide(
  nx: &[f64], ny: &[f64], nz: &[f64],
  px: &mut [f64], py: &mut [f64], pz: &mut [f64],
  ox: &[f64], oy: &[f64], oz: &[f64],
  vx: &mut [f64], vy: &mut [f64], vz: &mut [f64],
  inv_m: &[f64],
  spacing: f64,
  diag_rest: f64,
  bend_rest: f64,
  alpha_struct: f64,
  alpha_shear: f64,
  alpha_bend: f64,
  sx: f64, sy: f64, sz: f64, sr: f64, sr2: f64,
  inv_dt_damp: f64
)
  requires nx.len == 4096 && ny.len == 4096 && nz.len == 4096 && px.len == 4096 && py.len == 4096 && pz.len == 4096 && ox.len == 4096 && oy.len == 4096 && oz.len == 4096 && vx.len == 4096 && vy.len == 4096 && vz.len == 4096 && inv_m.len == 4096
{
  par for i in 0usize..4096usize {
    let mut x = nx[i]
    let mut y = ny[i]
    let mut z = nz[i]
    let wa = inv_m[i]
    let r = i / 64usize
    let c = i % 64usize
    if wa > 0.0 {
      if ((r + c) % 2usize) == 1usize {
        let mut sdx = 0.0
        let mut sdy = 0.0
        let mut sdz = 0.0
        let mut cnt = 0.0

        if c > 0usize {
          let j = i - 1usize
          if j < 4096usize {
            let dx = x - nx[j]
            let dy = y - ny[j]
            let dz = z - nz[j]
            let dist = sqrt(dx * dx + dy * dy + dz * dz)
            if dist > 0.000000001 {
              let ca = wa * (-(dist - spacing) / (wa + inv_m[j] + alpha_struct)) / dist
              sdx += ca * dx
              sdy += ca * dy
              sdz += ca * dz
              cnt += 1.0
            }
          }
        }
        if c < 63usize {
          let j = i + 1usize
          if j < 4096usize {
            let dx = x - nx[j]
            let dy = y - ny[j]
            let dz = z - nz[j]
            let dist = sqrt(dx * dx + dy * dy + dz * dz)
            if dist > 0.000000001 {
              let ca = wa * (-(dist - spacing) / (wa + inv_m[j] + alpha_struct)) / dist
              sdx += ca * dx
              sdy += ca * dy
              sdz += ca * dz
              cnt += 1.0
            }
          }
        }
        if r > 0usize {
          let j = i - 64usize
          if j < 4096usize {
            let dx = x - nx[j]
            let dy = y - ny[j]
            let dz = z - nz[j]
            let dist = sqrt(dx * dx + dy * dy + dz * dz)
            if dist > 0.000000001 {
              let ca = wa * (-(dist - spacing) / (wa + inv_m[j] + alpha_struct)) / dist
              sdx += ca * dx
              sdy += ca * dy
              sdz += ca * dz
              cnt += 1.0
            }
          }
        }
        if r < 63usize {
          let j = i + 64usize
          if j < 4096usize {
            let dx = x - nx[j]
            let dy = y - ny[j]
            let dz = z - nz[j]
            let dist = sqrt(dx * dx + dy * dy + dz * dz)
            if dist > 0.000000001 {
              let ca = wa * (-(dist - spacing) / (wa + inv_m[j] + alpha_struct)) / dist
              sdx += ca * dx
              sdy += ca * dy
              sdz += ca * dz
              cnt += 1.0
            }
          }
        }

        if r > 0usize && c > 0usize {
          let j = i - 65usize
          if j < 4096usize {
            let dx = x - nx[j]
            let dy = y - ny[j]
            let dz = z - nz[j]
            let dist = sqrt(dx * dx + dy * dy + dz * dz)
            if dist > 0.000000001 {
              let ca = wa * (-(dist - diag_rest) / (wa + inv_m[j] + alpha_shear)) / dist
              sdx += ca * dx
              sdy += ca * dy
              sdz += ca * dz
              cnt += 1.0
            }
          }
        }
        if r > 0usize && c < 63usize {
          let j = i - 63usize
          if j < 4096usize {
            let dx = x - nx[j]
            let dy = y - ny[j]
            let dz = z - nz[j]
            let dist = sqrt(dx * dx + dy * dy + dz * dz)
            if dist > 0.000000001 {
              let ca = wa * (-(dist - diag_rest) / (wa + inv_m[j] + alpha_shear)) / dist
              sdx += ca * dx
              sdy += ca * dy
              sdz += ca * dz
              cnt += 1.0
            }
          }
        }
        if r < 63usize && c > 0usize {
          let j = i + 63usize
          if j < 4096usize {
            let dx = x - nx[j]
            let dy = y - ny[j]
            let dz = z - nz[j]
            let dist = sqrt(dx * dx + dy * dy + dz * dz)
            if dist > 0.000000001 {
              let ca = wa * (-(dist - diag_rest) / (wa + inv_m[j] + alpha_shear)) / dist
              sdx += ca * dx
              sdy += ca * dy
              sdz += ca * dz
              cnt += 1.0
            }
          }
        }
        if r < 63usize && c < 63usize {
          let j = i + 65usize
          if j < 4096usize {
            let dx = x - nx[j]
            let dy = y - ny[j]
            let dz = z - nz[j]
            let dist = sqrt(dx * dx + dy * dy + dz * dz)
            if dist > 0.000000001 {
              let ca = wa * (-(dist - diag_rest) / (wa + inv_m[j] + alpha_shear)) / dist
              sdx += ca * dx
              sdy += ca * dy
              sdz += ca * dz
              cnt += 1.0
            }
          }
        }

        if c > 1usize {
          let j = i - 2usize
          if j < 4096usize {
            let dx = x - nx[j]
            let dy = y - ny[j]
            let dz = z - nz[j]
            let dist = sqrt(dx * dx + dy * dy + dz * dz)
            if dist > 0.000000001 {
              let ca = wa * (-(dist - bend_rest) / (wa + inv_m[j] + alpha_bend)) / dist
              sdx += ca * dx
              sdy += ca * dy
              sdz += ca * dz
              cnt += 1.0
            }
          }
        }
        if c < 62usize {
          let j = i + 2usize
          if j < 4096usize {
            let dx = x - nx[j]
            let dy = y - ny[j]
            let dz = z - nz[j]
            let dist = sqrt(dx * dx + dy * dy + dz * dz)
            if dist > 0.000000001 {
              let ca = wa * (-(dist - bend_rest) / (wa + inv_m[j] + alpha_bend)) / dist
              sdx += ca * dx
              sdy += ca * dy
              sdz += ca * dz
              cnt += 1.0
            }
          }
        }
        if r > 1usize {
          let j = i - 128usize
          if j < 4096usize {
            let dx = x - nx[j]
            let dy = y - ny[j]
            let dz = z - nz[j]
            let dist = sqrt(dx * dx + dy * dy + dz * dz)
            if dist > 0.000000001 {
              let ca = wa * (-(dist - bend_rest) / (wa + inv_m[j] + alpha_bend)) / dist
              sdx += ca * dx
              sdy += ca * dy
              sdz += ca * dz
              cnt += 1.0
            }
          }
        }
        if r < 62usize {
          let j = i + 128usize
          if j < 4096usize {
            let dx = x - nx[j]
            let dy = y - ny[j]
            let dz = z - nz[j]
            let dist = sqrt(dx * dx + dy * dy + dz * dz)
            if dist > 0.000000001 {
              let ca = wa * (-(dist - bend_rest) / (wa + inv_m[j] + alpha_bend)) / dist
              sdx += ca * dx
              sdy += ca * dy
              sdz += ca * dz
              cnt += 1.0
            }
          }
        }

        if cnt > 0.0 {
          let inv_cnt = 1.0 / cnt
          x = x + sdx * inv_cnt
          y = y + sdy * inv_cnt
          z = z + sdz * inv_cnt
        }
      }

      let cdx = x - sx
      let cdy = y - sy
      let cdz = z - sz
      let d2 = cdx * cdx + cdy * cdy + cdz * cdz
      if d2 < sr2 && d2 > 0.000000000001 {
        let scale = sr / sqrt(d2)
        x = sx + cdx * scale
        y = sy + cdy * scale
        z = sz + cdz * scale
      }
      vx[i] = (x - ox[i]) * inv_dt_damp
      vy[i] = (y - oy[i]) * inv_dt_damp
      vz[i] = (z - oz[i]) * inv_dt_damp
    }
    px[i] = x
    py[i] = y
    pz[i] = z
  }
}

pub fn main() {
  region r {
    let n_verts: usize = 4096
    let spacing = 0.05
    let diag_rest = spacing * sqrt(2.0)
    let bend_rest = spacing * 2.0
    let dt = 0.004
    let inv_dt_damp = (1.0 / dt) * 0.996
    let alpha_struct = 0.000001 / (dt * dt)
    let alpha_shear = 0.000004 / (dt * dt)
    let alpha_bend = 0.000016 / (dt * dt)
    let sx = 0.0
    let sy = 0.75
    let sz = 0.45
    let sr = 0.55
    let sr2 = sr * sr
    let n_substeps: usize = 120

    let px = alloc<f64>(n_verts) in r
    let py = alloc<f64>(n_verts) in r
    let pz = alloc<f64>(n_verts) in r
    let nx = alloc<f64>(n_verts) in r
    let ny = alloc<f64>(n_verts) in r
    let nz = alloc<f64>(n_verts) in r
    let ox = alloc<f64>(n_verts) in r
    let oy = alloc<f64>(n_verts) in r
    let oz = alloc<f64>(n_verts) in r
    let vx = alloc<f64>(n_verts) in r
    let vy = alloc<f64>(n_verts) in r
    let vz = alloc<f64>(n_verts) in r
    let inv_m = alloc<f64>(n_verts) in r

    for row in 0usize..64usize {
      for col in 0usize..64usize {
        let i = row * 64usize + col
        let x0 = ((col as f64) - 31.5) * spacing
        let y0 = 2.0 - (row as f64) * spacing
        let z0 = 0.0
        px[i] = x0
        py[i] = y0
        pz[i] = z0
        nx[i] = x0
        ny[i] = y0
        nz[i] = z0
        ox[i] = x0
        oy[i] = y0
        oz[i] = z0
        vx[i] = 0.0
        vy[i] = 0.0
        vz[i] = 0.0
        if row == 0usize && (col == 0usize || col == 63usize) {
          inv_m[i] = 0.0
        } else {
          inv_m[i] = 1.0
        }
      }
    }

    for step in 0usize..n_substeps {
      let phase_t = ((step % 40usize) as f64) * 0.05 - 1.0
      let w_t = 1.0 - phase_t * phase_t
      xpbd_predict(px, py, pz, ox, oy, oz, vx, vy, vz, inv_m, dt, w_t)
      solve_checkerboard_red(px, py, pz, nx, ny, nz, inv_m, spacing, diag_rest, bend_rest, alpha_struct, alpha_shear, alpha_bend)
      solve_checkerboard_black_and_collide(nx, ny, nz, px, py, pz, ox, oy, oz, vx, vy, vz, inv_m, spacing, diag_rest, bend_rest, alpha_struct, alpha_shear, alpha_bend, sx, sy, sz, sr, sr2, inv_dt_damp)
    }

    let mut sum = 0.0
    for i in 0usize..n_verts {
      let w = 1.0 + ((i % 7usize) as f64) * 0.125
      sum += (px[i] * 1.1 + py[i] * 1.3 + pz[i] * 1.7) * w
    }
    print_i64((sum * 1000.0) as i64)
  }
}
