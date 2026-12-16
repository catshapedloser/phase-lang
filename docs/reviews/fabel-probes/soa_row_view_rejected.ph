soa table Bodies {
  x: f32,
  y: f32,
  vx: f32,
  vy: f32,
  @cold tag: u64,
}

fn step(b: &mut Bodies, dt: f32) {
  for i in 0usize..b.len {
    b[i].x = b[i].x + b[i].vx * dt
    b[i].y = b[i].y + b[i].vy * dt
  }
}

pub fn main() -> i32 { 0i32 }
