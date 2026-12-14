pub fn raymarch_batch(ox: &[f32], oy: &[f32], oz: &[f32], dx: &[f32], dy: &[f32], dz: &[f32], out_radiance: &mut [f32], n_rays: usize, time_t: f32)
  requires ox.len == n_rays && oy.len == n_rays && oz.len == n_rays && dx.len == n_rays && dy.len == n_rays && dz.len == n_rays && out_radiance.len == n_rays
{
  par for i in 0..n_rays {
    out_radiance[n_rays - 1usize - i] = (ox[i] + oy[i] + oz[i] + dx[i] + dy[i] + dz[i]) * time_t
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
