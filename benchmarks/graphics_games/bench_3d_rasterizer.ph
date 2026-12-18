fn clamp_f64(x: f64, lo: f64, hi: f64) -> f64 {
  if x < lo {
    return lo
  }
  if x > hi {
    return hi
  }
  return x
}

fn aces_gamma(x: f64) -> f64 {
  let cx = if x > 0.0 { x } else { 0.0 }
  let num = cx * (2.51 * cx + 0.03)
  let den = cx * (2.43 * cx + 0.59) + 0.14
  let mapped = clamp_f64(num / den, 0.0, 1.0)
  return sqrt(mapped)
}

fn abs_f64(x: f64) -> f64 {
  if x < 0.0 {
    return -x
  }
  return x
}

fn min3_f64(a: f64, b: f64, c: f64) -> f64 {
  let m = if a < b { a } else { b }
  return if m < c { m } else { c }
}

fn max3_f64(a: f64, b: f64, c: f64) -> f64 {
  let m = if a > b { a } else { b }
  return if m > c { m } else { c }
}

fn torus_x(u: f64, v: f64) -> f64 {
  let cu = cos(u)
  let su = sin(u)
  let cv = cos(v)
  let sv = sin(v)
  let rm = 0.26 * (1.0 + 0.13 * cos(6.0 * u) * cos(3.0 * v))
  let rad = 0.96 + rm * cv
  let px = rad * cu
  let py = rm * sv
  let pz = rad * su
  let cx = cos(0.55)
  let sx = sin(0.55)
  let z1 = py * sx + pz * cx
  let cy = cos(-0.35)
  let sy = sin(-0.35)
  return px * cy + z1 * sy
}

fn torus_y(u: f64, v: f64) -> f64 {
  let su = sin(u)
  let cv = cos(v)
  let sv = sin(v)
  let rm = 0.26 * (1.0 + 0.13 * cos(6.0 * u) * cos(3.0 * v))
  let rad = 0.96 + rm * cv
  let py = rm * sv
  let pz = rad * su
  let cx = cos(0.55)
  let sx = sin(0.55)
  return (py * cx - pz * sx) + 1.42
}

fn torus_z(u: f64, v: f64) -> f64 {
  let cu = cos(u)
  let su = sin(u)
  let cv = cos(v)
  let sv = sin(v)
  let rm = 0.26 * (1.0 + 0.13 * cos(6.0 * u) * cos(3.0 * v))
  let rad = 0.96 + rm * cv
  let px = rad * cu
  let py = rm * sv
  let pz = rad * su
  let cx = cos(0.55)
  let sx = sin(0.55)
  let z1 = py * sx + pz * cx
  let cy = cos(-0.35)
  let sy = sin(-0.35)
  return -px * sy + z1 * cy
}

fn build_scene(
  v0x: &mut [f64], v0y: &mut [f64], v0z: &mut [f64],
  v1x: &mut [f64], v1y: &mut [f64], v1z: &mut [f64],
  v2x: &mut [f64], v2y: &mut [f64], v2z: &mut [f64],
  mat_id: &mut [i64]
)
  requires v0x.len == 3728 && v0y.len == 3728 && v0z.len == 3728
  requires v1x.len == 3728 && v1y.len == 3728 && v1z.len == 3728
  requires v2x.len == 3728 && v2y.len == 3728 && v2z.len == 3728
  requires mat_id.len == 3728
{
  let pi = 3.14159265358979323846
  let two_pi = 6.28318530717958647692
  let mut idx: usize = 0usize

  // 1. Faceted crystalline torus: 48 x 24 x 2 = 2304 triangles
  for i in 0usize..48usize {
    let u0 = two_pi * ((i as f64) / 48.0)
    let u1 = two_pi * (((i + 1usize) as f64) / 48.0)
    for j in 0usize..24usize {
      let v0 = two_pi * ((j as f64) / 24.0)
      let v1 = two_pi * (((j + 1usize) as f64) / 24.0)

      let p00x = torus_x(u0, v0)
      let p00y = torus_y(u0, v0)
      let p00z = torus_z(u0, v0)

      let p10x = torus_x(u1, v0)
      let p10y = torus_y(u1, v0)
      let p10z = torus_z(u1, v0)

      let p11x = torus_x(u1, v1)
      let p11y = torus_y(u1, v1)
      let p11z = torus_z(u1, v1)

      let p01x = torus_x(u0, v1)
      let p01y = torus_y(u0, v1)
      let p01z = torus_z(u0, v1)

      v0x[idx] = p00x
      v0y[idx] = p00y
      v0z[idx] = p00z
      v1x[idx] = p01x
      v1y[idx] = p01y
      v1z[idx] = p01z
      v2x[idx] = p11x
      v2y[idx] = p11y
      v2z[idx] = p11z
      mat_id[idx] = 2i64
      idx = idx + 1usize

      v0x[idx] = p00x
      v0y[idx] = p00y
      v0z[idx] = p00z
      v1x[idx] = p11x
      v1y[idx] = p11y
      v1z[idx] = p11z
      v2x[idx] = p10x
      v2y[idx] = p10y
      v2z[idx] = p10z
      mat_id[idx] = 2i64
      idx = idx + 1usize
    }
  }

  // 2. Central gem core: 20 x 10 x 2 = 400 triangles
  for i in 0usize..20usize {
    let u0 = two_pi * ((i as f64) / 20.0)
    let u1 = two_pi * (((i + 1usize) as f64) / 20.0)
    let cu0 = cos(u0)
    let su0 = sin(u0)
    let cu1 = cos(u1)
    let su1 = sin(u1)
    for j in 0usize..10usize {
      let v0 = pi * ((j as f64) / 10.0)
      let v1 = pi * (((j + 1usize) as f64) / 10.0)
      let sv0 = sin(v0)
      let cv0 = cos(v0)
      let sv1 = sin(v1)
      let cv1 = cos(v1)

      let p00x = 0.43 * sv0 * cu0
      let p00y = 1.42 + 0.43 * cv0
      let p00z = 0.43 * sv0 * su0

      let p10x = 0.43 * sv0 * cu1
      let p10y = 1.42 + 0.43 * cv0
      let p10z = 0.43 * sv0 * su1

      let p11x = 0.43 * sv1 * cu1
      let p11y = 1.42 + 0.43 * cv1
      let p11z = 0.43 * sv1 * su1

      let p01x = 0.43 * sv1 * cu0
      let p01y = 1.42 + 0.43 * cv1
      let p01z = 0.43 * sv1 * su0

      v0x[idx] = p00x
      v0y[idx] = p00y
      v0z[idx] = p00z
      v1x[idx] = p10x
      v1y[idx] = p10y
      v1z[idx] = p10z
      v2x[idx] = p11x
      v2y[idx] = p11y
      v2z[idx] = p11z
      mat_id[idx] = 3i64
      idx = idx + 1usize

      v0x[idx] = p00x
      v0y[idx] = p00y
      v0z[idx] = p00z
      v1x[idx] = p11x
      v1y[idx] = p11y
      v1z[idx] = p11z
      v2x[idx] = p01x
      v2y[idx] = p01y
      v2z[idx] = p01z
      mat_id[idx] = 3i64
      idx = idx + 1usize
    }
  }

  // 3. Left cyan crystal moon: 16 x 8 x 2 = 256 triangles
  for i in 0usize..16usize {
    let u0 = two_pi * ((i as f64) / 16.0)
    let u1 = two_pi * (((i + 1usize) as f64) / 16.0)
    let cu0 = cos(u0)
    let su0 = sin(u0)
    let cu1 = cos(u1)
    let su1 = sin(u1)
    for j in 0usize..8usize {
      let v0 = pi * ((j as f64) / 8.0)
      let v1 = pi * (((j + 1usize) as f64) / 8.0)
      let sv0 = sin(v0)
      let cv0 = cos(v0)
      let sv1 = sin(v1)
      let cv1 = cos(v1)

      let p00x = -1.78 + 0.28 * sv0 * cu0
      let p00y = 0.92 + 0.39 * cv0
      let p00z = 0.72 + 0.28 * sv0 * su0

      let p10x = -1.78 + 0.28 * sv0 * cu1
      let p10y = 0.92 + 0.39 * cv0
      let p10z = 0.72 + 0.28 * sv0 * su1

      let p11x = -1.78 + 0.28 * sv1 * cu1
      let p11y = 0.92 + 0.39 * cv1
      let p11z = 0.72 + 0.28 * sv1 * su1

      let p01x = -1.78 + 0.28 * sv1 * cu0
      let p01y = 0.92 + 0.39 * cv1
      let p01z = 0.72 + 0.28 * sv1 * su0

      v0x[idx] = p00x
      v0y[idx] = p00y
      v0z[idx] = p00z
      v1x[idx] = p10x
      v1y[idx] = p10y
      v1z[idx] = p10z
      v2x[idx] = p11x
      v2y[idx] = p11y
      v2z[idx] = p11z
      mat_id[idx] = 3i64
      idx = idx + 1usize

      v0x[idx] = p00x
      v0y[idx] = p00y
      v0z[idx] = p00z
      v1x[idx] = p11x
      v1y[idx] = p11y
      v1z[idx] = p11z
      v2x[idx] = p01x
      v2y[idx] = p01y
      v2z[idx] = p01z
      mat_id[idx] = 3i64
      idx = idx + 1usize
    }
  }

  // 4. Right magenta crystal moon: 16 x 8 x 2 = 256 triangles
  for i in 0usize..16usize {
    let u0 = two_pi * ((i as f64) / 16.0)
    let u1 = two_pi * (((i + 1usize) as f64) / 16.0)
    let cu0 = cos(u0)
    let su0 = sin(u0)
    let cu1 = cos(u1)
    let su1 = sin(u1)
    for j in 0usize..8usize {
      let v0 = pi * ((j as f64) / 8.0)
      let v1 = pi * (((j + 1usize) as f64) / 8.0)
      let sv0 = sin(v0)
      let cv0 = cos(v0)
      let sv1 = sin(v1)
      let cv1 = cos(v1)

      let p00x = 1.82 + 0.26 * sv0 * cu0
      let p00y = 0.86 + 0.37 * cv0
      let p00z = 0.58 + 0.26 * sv0 * su0

      let p10x = 1.82 + 0.26 * sv0 * cu1
      let p10y = 0.86 + 0.37 * cv0
      let p10z = 0.58 + 0.26 * sv0 * su1

      let p11x = 1.82 + 0.26 * sv1 * cu1
      let p11y = 0.86 + 0.37 * cv1
      let p11z = 0.58 + 0.26 * sv1 * su1

      let p01x = 1.82 + 0.26 * sv1 * cu0
      let p01y = 0.86 + 0.37 * cv1
      let p01z = 0.58 + 0.26 * sv1 * su0

      v0x[idx] = p00x
      v0y[idx] = p00y
      v0z[idx] = p00z
      v1x[idx] = p10x
      v1y[idx] = p10y
      v1z[idx] = p10z
      v2x[idx] = p11x
      v2y[idx] = p11y
      v2z[idx] = p11z
      mat_id[idx] = 4i64
      idx = idx + 1usize

      v0x[idx] = p00x
      v0y[idx] = p00y
      v0z[idx] = p00z
      v1x[idx] = p11x
      v1y[idx] = p11y
      v1z[idx] = p11z
      v2x[idx] = p01x
      v2y[idx] = p01y
      v2z[idx] = p01z
      mat_id[idx] = 4i64
      idx = idx + 1usize
    }
  }

  // 5. Perspective ground grid: 16 x 16 x 2 = 512 triangles
  let span = 28.8
  let half = 14.4
  let step = span / 16.0
  for i in 0usize..16usize {
    let x0 = -half + (i as f64) * step
    let x1 = x0 + step
    for j in 0usize..16usize {
      let z0 = -half + (j as f64) * step
      let z1 = z0 + step
      let m = if ((i + j) % 2usize) == 0usize { 0i64 } else { 1i64 }

      v0x[idx] = x0
      v0y[idx] = 0.0
      v0z[idx] = z0
      v1x[idx] = x0
      v1y[idx] = 0.0
      v1z[idx] = z1
      v2x[idx] = x1
      v2y[idx] = 0.0
      v2z[idx] = z1
      mat_id[idx] = m
      idx = idx + 1usize

      v0x[idx] = x0
      v0y[idx] = 0.0
      v0z[idx] = z0
      v1x[idx] = x1
      v1y[idx] = 0.0
      v1z[idx] = z1
      v2x[idx] = x1
      v2y[idx] = 0.0
      v2z[idx] = z0
      mat_id[idx] = m
      idx = idx + 1usize
    }
  }
}

#simd
#tile(1)
pub fn render_rasterizer(
  v0x: &[f64], v0y: &[f64], v0z: &[f64],
  v1x: &[f64], v1y: &[f64], v1z: &[f64],
  v2x: &[f64], v2y: &[f64], v2z: &[f64],
  mat_id: &[i64],
  s0x: &mut [f64], s0y: &mut [f64], iw0: &mut [f64],
  s1x: &mut [f64], s1y: &mut [f64], iw1: &mut [f64],
  s2x: &mut [f64], s2y: &mut [f64], iw2: &mut [f64],
  fnx: &mut [f64], fny: &mut [f64], fnz: &mut [f64],
  inv_area: &mut [f64],
  t_min_x: &mut [i64], t_max_x: &mut [i64],
  t_min_y: &mut [i64], t_max_y: &mut [i64],
  t_valid: &mut [i64],
  p0xw: &mut [f64], p0yw: &mut [f64], p0zw: &mut [f64],
  p1xw: &mut [f64], p1yw: &mut [f64], p1zw: &mut [f64],
  p2xw: &mut [f64], p2yw: &mut [f64], p2zw: &mut [f64],
  skr_buf: &mut [f64], skg_buf: &mut [f64], skb_buf: &mut [f64],
  zbuf: &mut [f64],
  fb_r: &mut [u8], fb_g: &mut [u8], fb_b: &mut [u8]
)
  requires v0x.len == 3728 && v0y.len == 3728 && v0z.len == 3728
  requires v1x.len == 3728 && v1y.len == 3728 && v1z.len == 3728
  requires v2x.len == 3728 && v2y.len == 3728 && v2z.len == 3728
  requires mat_id.len == 3728
  requires s0x.len == 3728 && s0y.len == 3728 && iw0.len == 3728
  requires s1x.len == 3728 && s1y.len == 3728 && iw1.len == 3728
  requires s2x.len == 3728 && s2y.len == 3728 && iw2.len == 3728
  requires fnx.len == 3728 && fny.len == 3728 && fnz.len == 3728
  requires inv_area.len == 3728
  requires t_min_x.len == 3728 && t_max_x.len == 3728
  requires t_min_y.len == 3728 && t_max_y.len == 3728
  requires t_valid.len == 3728
  requires p0xw.len == 3728 && p0yw.len == 3728 && p0zw.len == 3728
  requires p1xw.len == 3728 && p1yw.len == 3728 && p1zw.len == 3728
  requires p2xw.len == 3728 && p2yw.len == 3728 && p2zw.len == 3728
  requires skr_buf.len == 230400 && skg_buf.len == 230400 && skb_buf.len == 230400
  requires zbuf.len == 230400
  requires fb_r.len == 230400 && fb_g.len == 230400 && fb_b.len == 230400
{
  let cam_x = 0.0
  let cam_y = 2.55
  let cam_z = 5.85
  let fx = 0.0 - cam_x
  let fy = 1.15 - cam_y
  let fz = 0.0 - cam_z
  let inv_f = 1.0 / sqrt(fx * fx + fy * fy + fz * fz)
  let fwx = fx * inv_f
  let fwy = fy * inv_f
  let fwz = fz * inv_f

  let rx_raw = -fwz
  let rz_raw = fwx
  let inv_r = 1.0 / sqrt(rx_raw * rx_raw + rz_raw * rz_raw)
  let rx = rx_raw * inv_r
  let ry = 0.0
  let rz = rz_raw * inv_r

  let ux = ry * fwz - rz * fwy
  let uy = rz * fwx - rx * fwz
  let uz = rx * fwy - ry * fwx

  let width = 640.0
  let height = 360.0
  let aspect = width / height
  let focal = 1.90
  let proj_x = focal / aspect
  let proj_y = focal

  let inv_l = 1.0 / sqrt(0.56 * 0.56 + 0.72 * 0.72 + 0.42 * 0.42)
  let lx = 0.56 * inv_l
  let ly = 0.72 * inv_l
  let lz = 0.42 * inv_l

  // Stage 1: MVP vertex transform, backface culling, flat normals, screen bbox
  for t in 0usize..3728usize {
    let x0 = v0x[t]
    let y0 = v0y[t]
    let z0 = v0z[t]
    let x1 = v1x[t]
    let y1 = v1y[t]
    let z1 = v1z[t]
    let x2 = v2x[t]
    let y2 = v2y[t]
    let z2 = v2z[t]

    let dx0 = x0 - cam_x
    let dy0 = y0 - cam_y
    let dz0 = z0 - cam_z
    let vx0 = dx0 * rx + dy0 * ry + dz0 * rz
    let vy0 = dx0 * ux + dy0 * uy + dz0 * uz
    let vz0 = dx0 * fwx + dy0 * fwy + dz0 * fwz

    let dx1 = x1 - cam_x
    let dy1 = y1 - cam_y
    let dz1 = z1 - cam_z
    let vx1 = dx1 * rx + dy1 * ry + dz1 * rz
    let vy1 = dx1 * ux + dy1 * uy + dz1 * uz
    let vz1 = dx1 * fwx + dy1 * fwy + dz1 * fwz

    let dx2 = x2 - cam_x
    let dy2 = y2 - cam_y
    let dz2 = z2 - cam_z
    let vx2 = dx2 * rx + dy2 * ry + dz2 * rz
    let vy2 = dx2 * ux + dy2 * uy + dz2 * uz
    let vz2 = dx2 * fwx + dy2 * fwy + dz2 * fwz

    t_valid[t] = 0i64
    if vz0 > 0.25 && vz1 > 0.25 && vz2 > 0.25 {
      let w0i = 1.0 / vz0
      let w1i = 1.0 / vz1
      let w2i = 1.0 / vz2
      let px0 = (vx0 * proj_x * w0i * 0.5 + 0.5) * width
      let py0 = (0.5 - vy0 * proj_y * w0i * 0.5) * height
      let px1 = (vx1 * proj_x * w1i * 0.5 + 0.5) * width
      let py1 = (0.5 - vy1 * proj_y * w1i * 0.5) * height
      let px2 = (vx2 * proj_x * w2i * 0.5 + 0.5) * width
      let py2 = (0.5 - vy2 * proj_y * w2i * 0.5) * height

      let ar = (px1 - px0) * (py2 - py0) - (py1 - py0) * (px2 - px0)
      if ar < -1e-6 {
        let mut mn_x = floor(min3_f64(px0, px1, px2)) as i64
        let mut mx_x = ceil(max3_f64(px0, px1, px2)) as i64
        let mut mn_y = floor(min3_f64(py0, py1, py2)) as i64
        let mut mx_y = ceil(max3_f64(py0, py1, py2)) as i64

        if mx_x >= 0i64 && mn_x < 640i64 && mx_y >= 0i64 && mn_y < 360i64 {
          if mn_x < 0i64 { mn_x = 0i64 }
          if mx_x >= 640i64 { mx_x = 639i64 }
          if mn_y < 0i64 { mn_y = 0i64 }
          if mx_y >= 360i64 { mx_y = 359i64 }

          let e1x = x1 - x0
          let e1y = y1 - y0
          let e1z = z1 - z0
          let e2x = x2 - x0
          let e2y = y2 - y0
          let e2z = z2 - z0
          let nx_r = e1y * e2z - e1z * e2y
          let ny_r = e1z * e2x - e1x * e2z
          let nz_r = e1x * e2y - e1y * e2x
          let fn_l = sqrt(nx_r * nx_r + ny_r * ny_r + nz_r * nz_r)
          let inv_fn = if fn_l > 1e-12 { 1.0 / fn_l } else { 1.0 / 1e-12 }

          s0x[t] = px0
          s0y[t] = py0
          iw0[t] = w0i
          s1x[t] = px1
          s1y[t] = py1
          iw1[t] = w1i
          s2x[t] = px2
          s2y[t] = py2
          iw2[t] = w2i
          fnx[t] = nx_r * inv_fn
          fny[t] = ny_r * inv_fn
          fnz[t] = nz_r * inv_fn
          inv_area[t] = 1.0 / ar
          t_min_x[t] = mn_x
          t_max_x[t] = mx_x
          t_min_y[t] = mn_y
          t_max_y[t] = mx_y
          p0xw[t] = x0 * w0i
          p0yw[t] = y0 * w0i
          p0zw[t] = z0 * w0i
          p1xw[t] = x1 * w1i
          p1yw[t] = y1 * w1i
          p1zw[t] = z1 * w1i
          p2xw[t] = x2 * w2i
          p2yw[t] = y2 * w2i
          p2zw[t] = z2 * w2i
          t_valid[t] = 1i64
        }
      }
    }
  }

  // Stage 2a: Race-free row-parallel sky gradient fill + Z-buffer clear
  par for y in 0usize..360usize {
    let ndc_y = 1.0 - 2.0 * (((y as f64) + 0.5) / height)
    let gy = ndc_y / proj_y
    for x in 0usize..640usize {
      let ndc_x = 2.0 * (((x as f64) + 0.5) / width) - 1.0
      let gx = ndc_x / proj_x
      let rdx_r = gx * rx + gy * ux + fwx
      let rdy_r = gx * ry + gy * uy + fwy
      let rdz_r = gx * rz + gy * uz + fwz
      let inv_rd = 1.0 / sqrt(rdx_r * rdx_r + rdy_r * rdy_r + rdz_r * rdz_r)
      let rdx = rdx_r * inv_rd
      let rdy = rdy_r * inv_rd
      let rdz = rdz_r * inv_rd

      let t_sky = clamp_f64(rdy * 0.85 + 0.15, 0.0, 1.0)
      let hz = 1.0 - clamp_f64(abs_f64(rdy) * 4.5, 0.0, 1.0)
      let hz2 = hz * hz
      let sd_r = rdx * lx + rdy * ly + rdz * lz
      let sd = if sd_r > 0.0 { sd_r } else { 0.0 }
      let s2 = sd * sd
      let s4 = s2 * s2
      let s8 = s4 * s4
      let s16 = s8 * s8
      let s32 = s16 * s16
      let s64 = s32 * s32
      let sun_k = s8 * 0.18 + s64 * 1.6

      let skr = 0.045 * (1.0 - t_sky) + 0.008 * t_sky + 0.14 * hz2 + 0.85 * sun_k
      let skg = 0.028 * (1.0 - t_sky) + 0.014 * t_sky + 0.055 * hz2 + 0.52 * sun_k
      let skb = 0.095 * (1.0 - t_sky) + 0.055 * t_sky + 0.13 * hz2 + 0.30 * sun_k

      skr_buf[y * 640usize + x] = skr
      skg_buf[y * 640usize + x] = skg
      skb_buf[y * 640usize + x] = skb
      zbuf[y * 640usize + x] = 1e9
      fb_r[y * 640usize + x] = (aces_gamma(skr) * 255.0) as u8
      fb_g[y * 640usize + x] = (aces_gamma(skg) * 255.0) as u8
      fb_b[y * 640usize + x] = (aces_gamma(skb) * 255.0) as u8
    }
  }

  // Stage 2b: Race-free row-parallel perspective-correct triangle rasterization
  par for y in 0usize..360usize {
    let y_i = y as i64
    let py_f = (y as f64) + 0.5
    for t in 0usize..3728usize {
      if t_valid[t] == 0i64 {
        continue
      }
      if y_i < t_min_y[t] || y_i > t_max_y[t] {
        continue
      }

      let px0 = t_min_x[t] as usize
      let px1 = t_max_x[t] as usize

      let x0 = s0x[t]
      let y0 = s0y[t]
      let x1 = s1x[t]
      let y1 = s1y[t]
      let x2 = s2x[t]
      let y2 = s2y[t]
      let inv_a = inv_area[t]
      let w0i = iw0[t]
      let w1i = iw1[t]
      let w2i = iw2[t]
      let nx = fnx[t]
      let ny = fny[t]
      let nz = fnz[t]
      let x0w = p0xw[t]
      let y0w = p0yw[t]
      let z0w = p0zw[t]
      let x1w = p1xw[t]
      let y1w = p1yw[t]
      let z1w = p1zw[t]
      let x2w = p2xw[t]
      let y2w = p2yw[t]
      let z2w = p2zw[t]
      let m = mat_id[t]

      let mut al_r = 0.018
      let mut al_g = 0.022
      let mut al_b = 0.042
      let mut er = 0.0
      let mut eg = 0.0
      let mut eb = 0.0
      let mut spec_k = 0.22
      let mut rim_k = 0.08
      if m == 1i64 {
        al_r = 0.14
        al_g = 0.15
        al_b = 0.20
        spec_k = 0.30
        rim_k = 0.10
      } else {
        if m == 2i64 {
          al_r = 0.78
          al_g = 0.42
          al_b = 0.14
          spec_k = 1.90
          rim_k = 0.55
        } else {
          if m == 3i64 {
            al_r = 0.06
            al_g = 0.72
            al_b = 0.92
            er = 0.06
            eg = 0.58
            eb = 0.85
            spec_k = 1.55
            rim_k = 0.95
          } else {
            if m == 4i64 {
              al_r = 0.88
              al_g = 0.12
              al_b = 0.42
              er = 0.78
              eg = 0.09
              eb = 0.36
              spec_k = 1.55
              rim_k = 0.95
            }
          }
        }
      }

      let ndotl_r = nx * lx + ny * ly + nz * lz
      let ndotl = if ndotl_r > 0.0 { ndotl_r } else { 0.0 }
      let sky_amb = 0.5 + 0.5 * ny

      let dx21 = x2 - x1
      let dy21 = y2 - y1
      let dx02 = x0 - x2
      let dy02 = y0 - y2
      let dx10 = x1 - x0
      let dy10 = y1 - y0
      let base0 = dx21 * (py_f - y1)
      let base1 = dx02 * (py_f - y2)
      let base2 = dx10 * (py_f - y0)

      for x in 0usize..640usize {
        if x < px0 {
          continue
        }
        if x > px1 {
          break
        }
        let px_f = (x as f64) + 0.5
        let w0 = base0 - dy21 * (px_f - x1)
        let w1 = base1 - dy02 * (px_f - x2)
        let w2 = base2 - dy10 * (px_f - x0)

        if w0 <= 0.0 && w1 <= 0.0 && w2 <= 0.0 {
          let b0 = w0 * inv_a
          let b1 = w1 * inv_a
          let b2 = w2 * inv_a
          let inv_w = b0 * w0i + b1 * w1i + b2 * w2i
          let z_view = 1.0 / inv_w

          if z_view < zbuf[y * 640usize + x] {
            zbuf[y * 640usize + x] = z_view
            let wx = (b0 * x0w + b1 * x1w + b2 * x2w) * z_view
            let wy = (b0 * y0w + b1 * y1w + b2 * y2w) * z_view
            let wz = (b0 * z0w + b1 * z1w + b2 * z2w) * z_view

            let vvx_r = cam_x - wx
            let vvy_r = cam_y - wy
            let vvz_r = cam_z - wz
            let inv_v = 1.0 / sqrt(vvx_r * vvx_r + vvy_r * vvy_r + vvz_r * vvz_r)
            let vvx = vvx_r * inv_v
            let vvy = vvy_r * inv_v
            let vvz = vvz_r * inv_v

            let hx = lx + vvx
            let hy = ly + vvy
            let hz_v = lz + vvz
            let inv_h = 1.0 / sqrt(hx * hx + hy * hy + hz_v * hz_v)
            let nh_r = (nx * hx + ny * hy + nz * hz_v) * inv_h
            let nh = if nh_r > 0.0 { nh_r } else { 0.0 }
            let sp2 = nh * nh
            let sp4 = sp2 * sp2
            let sp8 = sp4 * sp4
            let sp16 = sp8 * sp8
            let sp32 = sp16 * sp16

            let ndotv = clamp_f64(nx * vvx + ny * vvy + nz * vvz, 0.0, 1.0)
            let f1 = 1.0 - ndotv
            let f2 = f1 * f1
            let fresnel = f2 * f2 * f1

            let p1x = -1.78 - wx
            let p1y = 0.92 - wy
            let p1z = 0.72 - wz
            let d1_sq = p1x * p1x + p1y * p1y + p1z * p1z
            let inv_p1 = 1.0 / sqrt(d1_sq + 0.0001)
            let nl1_r = (nx * p1x + ny * p1y + nz * p1z) * inv_p1
            let nl1 = if nl1_r > 0.0 { nl1_r } else { 0.0 }
            let att1 = nl1 / (0.28 + d1_sq * 0.72)

            let p2x = 1.82 - wx
            let p2y = 0.86 - wy
            let p2z = 0.58 - wz
            let d2_sq = p2x * p2x + p2y * p2y + p2z * p2z
            let inv_p2 = 1.0 / sqrt(d2_sq + 0.0001)
            let nl2_r = (nx * p2x + ny * p2y + nz * p2z) * inv_p2
            let nl2 = if nl2_r > 0.0 { nl2_r } else { 0.0 }
            let att2 = nl2 / (0.28 + d2_sq * 0.72)

            let mut lr = al_r * (ndotl * 1.15 + sky_amb * 0.12 + att1 * 0.18 + att2 * 2.15) + sp32 * spec_k * 1.45 + er + rim_k * 0.42 * fresnel
            let mut lg = al_g * (ndotl * 1.02 + sky_amb * 0.14 + att1 * 1.65 + att2 * 0.25) + sp32 * spec_k * 1.15 + eg + rim_k * 0.68 * fresnel
            let mut lb = al_b * (ndotl * 0.88 + sky_amb * 0.22 + att1 * 2.15 + att2 * 0.72) + sp32 * spec_k * 0.88 + eb + rim_k * 1.05 * fresnel

            if m == 0i64 || m == 1i64 {
              let fx_g = abs_f64(wx / 1.8 - floor(wx / 1.8 + 0.5))
              let fz_g = abs_f64(wz / 1.8 - floor(wz / 1.8 + 0.5))
              if fx_g < 0.022 || fz_g < 0.022 {
                lr = lr + 0.025
                lg = lg + 0.055
                lb = lb + 0.11
              }
            }

            let fog = 1.0 / (1.0 + z_view * z_view * 0.0085)
            let cr = lr * fog + skr_buf[y * 640usize + x] * (1.0 - fog)
            let cg = lg * fog + skg_buf[y * 640usize + x] * (1.0 - fog)
            let cb = lb * fog + skb_buf[y * 640usize + x] * (1.0 - fog)

            fb_r[y * 640usize + x] = (aces_gamma(cr) * 255.0) as u8
            fb_g[y * 640usize + x] = (aces_gamma(cg) * 255.0) as u8
            fb_b[y * 640usize + x] = (aces_gamma(cb) * 255.0) as u8
          }
        }
      }
    }
  }
}

pub fn main() {
  region r {
    let v0x = alloc<f64>(3728) in r
    let v0y = alloc<f64>(3728) in r
    let v0z = alloc<f64>(3728) in r
    let v1x = alloc<f64>(3728) in r
    let v1y = alloc<f64>(3728) in r
    let v1z = alloc<f64>(3728) in r
    let v2x = alloc<f64>(3728) in r
    let v2y = alloc<f64>(3728) in r
    let v2z = alloc<f64>(3728) in r
    let mat_id = alloc<i64>(3728) in r

    let s0x = alloc<f64>(3728) in r
    let s0y = alloc<f64>(3728) in r
    let iw0 = alloc<f64>(3728) in r
    let s1x = alloc<f64>(3728) in r
    let s1y = alloc<f64>(3728) in r
    let iw1 = alloc<f64>(3728) in r
    let s2x = alloc<f64>(3728) in r
    let s2y = alloc<f64>(3728) in r
    let iw2 = alloc<f64>(3728) in r
    let fnx = alloc<f64>(3728) in r
    let fny = alloc<f64>(3728) in r
    let fnz = alloc<f64>(3728) in r
    let inv_area = alloc<f64>(3728) in r
    let t_min_x = alloc<i64>(3728) in r
    let t_max_x = alloc<i64>(3728) in r
    let t_min_y = alloc<i64>(3728) in r
    let t_max_y = alloc<i64>(3728) in r
    let t_valid = alloc<i64>(3728) in r
    let p0xw = alloc<f64>(3728) in r
    let p0yw = alloc<f64>(3728) in r
    let p0zw = alloc<f64>(3728) in r
    let p1xw = alloc<f64>(3728) in r
    let p1yw = alloc<f64>(3728) in r
    let p1zw = alloc<f64>(3728) in r
    let p2xw = alloc<f64>(3728) in r
    let p2yw = alloc<f64>(3728) in r
    let p2zw = alloc<f64>(3728) in r

    let skr_buf = alloc<f64>(230400) in r
    let skg_buf = alloc<f64>(230400) in r
    let skb_buf = alloc<f64>(230400) in r
    let zbuf = alloc<f64>(230400) in r
    let fb_r = alloc<u8>(230400) in r
    let fb_g = alloc<u8>(230400) in r
    let fb_b = alloc<u8>(230400) in r

    build_scene(v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z, mat_id)
    render_rasterizer(
      v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z, mat_id,
      s0x, s0y, iw0, s1x, s1y, iw1, s2x, s2y, iw2,
      fnx, fny, fnz, inv_area,
      t_min_x, t_max_x, t_min_y, t_max_y, t_valid,
      p0xw, p0yw, p0zw, p1xw, p1yw, p1zw, p2xw, p2yw, p2zw,
      skr_buf, skg_buf, skb_buf, zbuf, fb_r, fb_g, fb_b
    )

    let mut checksum: i64 = 0
    for i in 0usize..230400usize {
      let w = ((i % 7usize) as i64) + 1i64
      checksum = checksum + ((fb_r[i] as i64) * 3i64 + (fb_g[i] as i64) * 5i64 + (fb_b[i] as i64) * 7i64) * w
    }
    print_i64(checksum)
  }
}
