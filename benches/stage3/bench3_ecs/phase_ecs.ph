#fast_math
pub fn ecs_ml_fused_soa(
  pos_x: &mut [f32],
  pos_y: &mut [f32],
  vel_x: &mut [f32],
  vel_y: &mut [f32],
  accel_x: &[f32],
  accel_y: &[f32],
  scores: &mut [f32],
  w: &[f32],
  bias: &[f32],
  dt: f32,
  f_bias: f32,
  n: usize,
) -> f64
  requires pos_x.len == n && pos_y.len == n && vel_x.len == n && vel_y.len == n
  requires accel_x.len == n && accel_y.len == n && scores.len == n
  requires w.len == 8 && bias.len == 2
{
  let w0 = w[0]; let w1 = w[1]; let w2 = w[2]; let w3 = w[3]
  let w4 = w[4]; let w5 = w[5]; let w6 = w[6]; let w7 = w[7]
  let b0 = bias[0]; let b1 = bias[1]

  par reduce(+, 0.0) for i in 0..n {
    let nvx = vel_x[i] + (accel_x[i] + f_bias) * dt
    let nvy = vel_y[i] + accel_y[i] * dt
    let npx = pos_x[i] + nvx * dt
    let npy = pos_y[i] + nvy * dt
    vel_x[i] = nvx
    vel_y[i] = nvy
    pos_x[i] = npx
    pos_y[i] = npy

    let z0 = w0 * npx + w1 * npy + w2 * nvx + w3 * nvy + b0
    let z1 = w4 * npx + w5 * npy + w6 * nvx + w7 * nvy + b1
    let a0 = if z0 > 0.0f32 { z0 } else { 0.0f32 }
    let a1 = if z1 > 0.0f32 { z1 } else { 0.0f32 }
    let sc = a0 + a1
    scores[i] = sc
    sc as f64
  }
}

pub fn init_entities(
  pos_x: &mut [f32],
  pos_y: &mut [f32],
  vel_x: &mut [f32],
  vel_y: &mut [f32],
  accel_x: &mut [f32],
  accel_y: &mut [f32],
  n: usize,
)
  requires pos_x.len == n && pos_y.len == n && vel_x.len == n && vel_y.len == n
  requires accel_x.len == n && accel_y.len == n
{
  par for i in 0..n {
    pos_x[i] = ((i % 256usize) as f32) * 0.25f32
    pos_y[i] = ((256usize - (i % 256usize)) as f32) * 0.125f32
    vel_x[i] = 0.5f32
    vel_y[i] = -0.25f32
    accel_x[i] = 0.125f32
    accel_y[i] = -0.0625f32
  }
}

pub fn main() {
  let n: usize = 1000000
  region sim {
    let pos_x = alloc<f32>(n) in sim
    let pos_y = alloc<f32>(n) in sim
    let vel_x = alloc<f32>(n) in sim
    let vel_y = alloc<f32>(n) in sim
    let accel_x = alloc<f32>(n) in sim
    let accel_y = alloc<f32>(n) in sim
    let scores = alloc<f32>(n) in sim
    let _cold_meta = alloc<u64>(n * 12usize) in sim
    let w = alloc<f32>(8) in sim
    let bias = alloc<f32>(2) in sim

    init_entities(pos_x, pos_y, vel_x, vel_y, accel_x, accel_y, n)
    w[0] = 0.5f32;  w[1] = -0.25f32; w[2] = 1.0f32;  w[3] = 0.25f32
    w[4] = -0.5f32; w[5] = 0.75f32;  w[6] = -0.25f32; w[7] = 1.5f32
    bias[0] = 0.125f32
    bias[1] = 0.25f32

    let dt = 0.016f32
    // 5 warmup frames
    for _w in 0..5 {
      let _ws = ecs_ml_fused_soa(pos_x, pos_y, vel_x, vel_y, accel_x, accel_y, scores, w, bias, dt, 0.0f32, n)
    }

    // 60 measured frames with loop-hoisted region reset (`phase_region_reset`)
    let mut total_checksum = 0.0
    let t0 = now_ns()
    for frame_idx in 0..60 {
      region frame {
        let scratch = alloc<f32>(256) in frame
        scratch[0] = (frame_idx as f32) * 0.001f32
        total_checksum += ecs_ml_fused_soa(
          pos_x, pos_y, vel_x, vel_y, accel_x, accel_y, scores, w, bias, dt, scratch[0], n
        )
      }
    }
    let t1 = now_ns()
    let total_ms = ((t1 - t0) as f64) / 1000000.0
    let per_frame_ms = total_ms / 60.0
    print_f64(per_frame_ms)
    print_f64(total_ms)
    print_f64(total_checksum)
  }
}
