#simd
#schedule("sme2_gcd")
#fuse(3)
#assume_contracts
pub fn raymarch_batch(ox: &[f32], oy: &[f32], oz: &[f32], dx: &[f32], dy: &[f32], dz: &[f32], out_radiance: &mut [f32], n_rays: usize, time_t: f32)
  requires ox.len == n_rays && oy.len == n_rays && oz.len == n_rays && dx.len == n_rays && dy.len == n_rays && dz.len == n_rays && out_radiance.len == n_rays
{
  par for i in 0..n_rays {
    let rox = ox[i]
    let roy = oy[i]
    let roz = oz[i]
    let rdx = dx[i]
    let rdy = dy[i]
    let rdz = dz[i]
    let mut accum = 0.0f32
    let mut trans = 1.0f32
    for s in 0..32 {
      let t = 0.1f32 + s as f32 * 0.14f32
      let px = rox + rdx * t
      let py = roy + rdy * t
      let pz = roz + rdz * t
      let d0 = (px - 0.5f32) * (px - 0.5f32) + py * py + (pz - 2.0f32) * (pz - 2.0f32)
      let d1 = (px + 0.6f32) * (px + 0.6f32) + (py - 0.3f32) * (py - 0.3f32) + (pz - 2.4f32) * (pz - 2.4f32)
      let s0 = d0 - 0.36f32
      let s1 = d1 - 0.25f32
      let sdf = if s0 < s1 {
        s0
      } else {
        s1
      }
      let density = if sdf < 0.4f32 {
        (0.4f32 - sdf) * 0.22f32
      } else {
        0.02f32
      }
      let light = 0.5f32 + 0.25f32 * ((px + py + time_t) * 0.125f32)
      let contrib = trans * density * (if light > 0.05f32 {
        light
      } else {
        0.05f32
      })
      accum += contrib
      trans = trans * (1.0f32 - density * 0.35f32)
    }
    out_radiance[i] = accum + (1.0f32 - trans) * 0.15f32
  }
}

pub fn reduce_radiance(out_radiance: &[f32], n_rays: usize) -> f64
  requires out_radiance.len == n_rays
{
  par reduce(+, 0.0) for i in 0..n_rays {
    out_radiance[i] as f64
  }
}

pub fn main() {
  region frame {
    let n_rays: usize = 131072
    let ox = alloc<f32>(n_rays) in frame
    let oy = alloc<f32>(n_rays) in frame
    let oz = alloc<f32>(n_rays) in frame
    let dx = alloc<f32>(n_rays) in frame
    let dy = alloc<f32>(n_rays) in frame
    let dz = alloc<f32>(n_rays) in frame
    let out_radiance = alloc<f32>(n_rays) in frame
    for i in 0..n_rays {
      let u = (i % 512usize) as f32 * 0.00390625f32 - 1.0f32
      let v = (i / 512usize) as f32 * 0.0078125f32 - 1.0f32
      ox[i] = u * 0.25f32
      oy[i] = v * 0.25f32
      oz[i] = -1.5f32
      let inv_norm = 1.0f32 / (u * u + v * v + 1.0f32)
      dx[i] = u * inv_norm
      dy[i] = v * inv_norm
      dz[i] = inv_norm
    }
    let mut total = 0.0
    for pass in 0..32 {
      let time_t = pass as f32 * 0.125f32
      raymarch_batch(ox, oy, oz, dx, dy, dz, out_radiance, n_rays, time_t)
      total += reduce_radiance(out_radiance, n_rays)
    }
    print_f64(total)
  }
}
