pub fn ecs_step_soa(
  pos_x: &mut [f32],
  pos_y: &mut [f32],
  vel_x: &mut [f32],
  vel_y: &mut [f32],
  accel_x: &[f32],
  accel_y: &[f32],
  dt: f32,
  n: usize,
)
  requires pos_x.len == n && pos_y.len == n && vel_x.len == n && vel_y.len == n
  requires accel_x.len == n && accel_y.len == n
{
  par for i in 0..n {
    vel_x[i] = vel_x[i] + accel_x[i] * dt
    vel_y[i] = vel_y[i] + accel_y[i] * dt
    pos_x[i] = pos_x[i] + vel_x[i] * dt
    pos_y[i] = pos_y[i] + vel_y[i] * dt
  }
}

pub fn ml_score_entities(
  pos_x: &[f32],
  pos_y: &[f32],
  vel_x: &[f32],
  vel_y: &[f32],
  w: &[f32],
  bias: &[f32],
  scores: &mut [f32],
  n: usize,
)
  requires pos_x.len == n && pos_y.len == n && vel_x.len == n && vel_y.len == n
  requires w.len == 8 && bias.len == 2 && scores.len == n
{
  par for i in 0..n {
    let x0 = pos_x[i]
    let x1 = pos_y[i]
    let x2 = vel_x[i]
    let x3 = vel_y[i]

    let z0 = w[0] * x0 + w[1] * x1 + w[2] * x2 + w[3] * x3 + bias[0]
    let z1 = w[4] * x0 + w[5] * x1 + w[6] * x2 + w[7] * x3 + bias[1]

    let a0 = if z0 > 0.0f32 { z0 } else { 0.0f32 }
    let a1 = if z1 > 0.0f32 { z1 } else { 0.0f32 }
    scores[i] = a0 + a1
  }
}

pub fn sum_scores(scores: &[f32], n: usize) -> f64
  requires scores.len == n
{
  par reduce(+, 0.0) for i in 0..n {
    scores[i] as f64
  }
}

pub fn main() {
  region sim {
    let n: usize = 64
    let pos_x = alloc<f32>(n) in sim
    let pos_y = alloc<f32>(n) in sim
    let vel_x = alloc<f32>(n) in sim
    let vel_y = alloc<f32>(n) in sim
    let w = alloc<f32>(8) in sim
    let bias = alloc<f32>(2) in sim

    for i in 0..n {
      let fi = i as f32
      pos_x[i] = fi * 0.25f32
      pos_y[i] = (64usize - i) as f32 * 0.125f32
      vel_x[i] = 0.5f32
      vel_y[i] = -0.25f32
    }

    // 2x4 linear layer weights + bias
    w[0] = 0.5f32;  w[1] = -0.25f32; w[2] = 1.0f32;  w[3] = 0.25f32
    w[4] = -0.5f32; w[5] = 0.75f32;  w[6] = -0.25f32; w[7] = 1.5f32
    bias[0] = 0.125f32
    bias[1] = 0.25f32

    let mut total_checksum = 0.0
    let dt = 0.0625f32

    for frame_idx in 0..16 {
      region frame {
        let accel_x = alloc<f32>(n) in frame
        let accel_y = alloc<f32>(n) in frame
        let scores = alloc<f32>(n) in frame

        let f_bias = (frame_idx as f32) * 0.015625f32
        par for i in 0..n {
          accel_x[i] = 0.125f32 + f_bias
          accel_y[i] = -0.0625f32
        }

        ecs_step_soa(pos_x, pos_y, vel_x, vel_y, accel_x, accel_y, dt, n)
        ml_score_entities(pos_x, pos_y, vel_x, vel_y, w, bias, scores, n)
        total_checksum += sum_scores(scores, n)
      }
    }

    assert pos_x[0] > 0.5f32
    assert abs(total_checksum - 5057.30764770508) < 0.000001
    print_f64(total_checksum)
  }
}
