#simd
#tile(64)
pub fn build_grid(
  px: &[f64],
  py: &[f64],
  cell_count: &mut [usize],
  cell_offset: &mut [usize],
  cell_cursor: &mut [usize],
  entity_cell: &mut [usize],
  sorted_ids: &mut [usize]
)
  requires px.len == 8192 && py.len == 8192 && cell_count.len == 1024 && cell_offset.len == 1025 && cell_cursor.len == 1024 && entity_cell.len == 8192 && sorted_ids.len == 8192
{
  for c in 0usize..1024usize {
    cell_count[c] = 0usize
  }

  for i in 0usize..8192usize {
    let mut cx_i = (px[i] * 0.03125) as i64
    if cx_i < 0 { cx_i = 0 }
    if cx_i > 31 { cx_i = 31 }
    let mut cy_i = (py[i] * 0.03125) as i64
    if cy_i < 0 { cy_i = 0 }
    if cy_i > 31 { cy_i = 31 }
    let cid = (cy_i * 32 + cx_i) as usize
    entity_cell[i] = cid
    if cid < 1024usize {
      cell_count[cid] = cell_count[cid] + 1usize
    }
  }

  let mut acc: usize = 0
  for c in 0usize..1024usize {
    cell_offset[c] = acc
    cell_cursor[c] = acc
    acc = acc + cell_count[c]
  }
  cell_offset[1024usize] = acc

  for i in 0usize..8192usize {
    let cid = entity_cell[i]
    if cid < 1024usize {
      let dst = cell_cursor[cid]
      cell_cursor[cid] = dst + 1usize
      if dst < 8192usize {
        sorted_ids[dst] = i
      }
    }
  }
}

#simd
#tile(64)
pub fn boids_step(
  px: &[f64], py: &[f64], vx: &[f64], vy: &[f64],
  nx: &mut [f64], ny: &mut [f64], nvx: &mut [f64], nvy: &mut [f64],
  cell_offset: &[usize],
  sorted_ids: &[usize]
)
  requires px.len == 8192 && py.len == 8192 && vx.len == 8192 && vy.len == 8192 && nx.len == 8192 && ny.len == 8192 && nvx.len == 8192 && nvy.len == 8192 && cell_offset.len == 1025 && sorted_ids.len == 8192
{
  let dt = 1.0 / 60.0
  let r_sep2 = 144.0
  let r_perc2 = 1024.0
  let max_speed = 140.0
  let min_speed = 20.0
  let max_speed2 = 19600.0
  let min_speed2 = 400.0

  par for i in 0usize..8192usize {
    let x = px[i]
    let y = py[i]
    let vx_i = vx[i]
    let vy_i = vy[i]

    let mut cx_i = (x * 0.03125) as i64
    if cx_i < 0 { cx_i = 0 }
    if cx_i > 31 { cx_i = 31 }
    let mut cy_i = (y * 0.03125) as i64
    if cy_i < 0 { cy_i = 0 }
    if cy_i > 31 { cy_i = 31 }

    let mut sep_x = 0.0
    let mut sep_y = 0.0
    let mut sep_cnt = 0.0
    let mut ali_x = 0.0
    let mut ali_y = 0.0
    let mut coh_x = 0.0
    let mut coh_y = 0.0
    let mut cnt = 0.0

    for dy_c in 0usize..3usize {
      let ny_c = ((cy_i + (dy_c as i64) + 31) % 32) as usize
      let row_off = ny_c * 32usize
      for dx_c in 0usize..3usize {
        let nx_c = ((cx_i + (dx_c as i64) + 31) % 32) as usize
        let nc = row_off + nx_c
        if nc < 1024usize {
          let start = cell_offset[nc]
          let end = cell_offset[nc + 1usize]
          for k in start..end {
            if k < 8192usize {
              let j = sorted_ids[k]
              if j != i && j < 8192usize {
                let mut dx = px[j] - x
                let mut dy = py[j] - y
                if dx > 512.0 {
                  dx = dx - 1024.0
                } else if dx < -512.0 {
                  dx = dx + 1024.0
                }
                if dy > 512.0 {
                  dy = dy - 1024.0
                } else if dy < -512.0 {
                  dy = dy + 1024.0
                }
                let d2 = dx * dx + dy * dy
                if d2 < r_perc2 && d2 > 0.0001 {
                  if d2 < r_sep2 {
                    let inv_d2 = 1.0 / d2
                    sep_x = sep_x - dx * inv_d2
                    sep_y = sep_y - dy * inv_d2
                    sep_cnt = sep_cnt + 1.0
                  }
                  ali_x = ali_x + vx[j]
                  ali_y = ali_y + vy[j]
                  coh_x = coh_x + dx
                  coh_y = coh_y + dy
                  cnt = cnt + 1.0
                }
              }
            }
          }
        }
      }
    }

    let mut fx = 0.0
    let mut fy = 0.0
    if sep_cnt > 0.0 {
      let inv_s = 1.0 / sep_cnt
      fx = fx + sep_x * inv_s * 48.0
      fy = fy + sep_y * inv_s * 48.0
    }
    if cnt > 0.0 {
      let inv_c = 1.0 / cnt
      fx = fx + (ali_x * inv_c - vx_i) * 0.85
      fy = fy + (ali_y * inv_c - vy_i) * 0.85
      fx = fx + coh_x * inv_c * 0.45
      fy = fy + coh_y * inv_c * 0.45
    }

    let mut nvx_i = vx_i + fx * dt
    let mut nvy_i = vy_i + fy * dt
    let sp2 = nvx_i * nvx_i + nvy_i * nvy_i
    if sp2 > max_speed2 {
      let scale = max_speed / sqrt(sp2)
      nvx_i = nvx_i * scale
      nvy_i = nvy_i * scale
    } else if sp2 < min_speed2 && sp2 > 0.000001 {
      let scale = min_speed / sqrt(sp2)
      nvx_i = nvx_i * scale
      nvy_i = nvy_i * scale
    }

    let mut nx_i = x + nvx_i * dt
    let mut ny_i = y + nvy_i * dt
    if nx_i >= 1024.0 {
      nx_i = nx_i - 1024.0
    } else if nx_i < 0.0 {
      nx_i = nx_i + 1024.0
    }
    if ny_i >= 1024.0 {
      ny_i = ny_i - 1024.0
    } else if ny_i < 0.0 {
      ny_i = ny_i + 1024.0
    }

    nx[i] = nx_i
    ny[i] = ny_i
    nvx[i] = nvx_i
    nvy[i] = nvy_i
  }
}

pub fn main() {
  region r {
    let n_entities: usize = 8192
    let n_cells: usize = 1024
    let n_ticks: usize = 60

    let px = alloc<f64>(n_entities) in r
    let py = alloc<f64>(n_entities) in r
    let vx = alloc<f64>(n_entities) in r
    let vy = alloc<f64>(n_entities) in r
    let nx = alloc<f64>(n_entities) in r
    let ny = alloc<f64>(n_entities) in r
    let nvx = alloc<f64>(n_entities) in r
    let nvy = alloc<f64>(n_entities) in r

    let cell_count = alloc<usize>(n_cells) in r
    let cell_offset = alloc<usize>(1025usize) in r
    let cell_cursor = alloc<usize>(n_cells) in r
    let entity_cell = alloc<usize>(n_entities) in r
    let sorted_ids = alloc<usize>(n_entities) in r

    let mut s: i64 = 305419896
    for i in 0usize..n_entities {
      s = (s * 1664525 + 1013904223) % 4294967296
      let x0 = ((s % 1024000) as f64) * 0.001
      s = (s * 1664525 + 1013904223) % 4294967296
      let y0 = ((s % 1024000) as f64) * 0.001
      s = (s * 1664525 + 1013904223) % 4294967296
      let vx0 = ((s % 200000) as f64) * 0.001 - 100.0
      s = (s * 1664525 + 1013904223) % 4294967296
      let vy0 = ((s % 200000) as f64) * 0.001 - 100.0
      px[i] = x0
      py[i] = y0
      vx[i] = vx0
      vy[i] = vy0
      nx[i] = x0
      ny[i] = y0
      nvx[i] = vx0
      nvy[i] = vy0
    }

    for step in 0usize..n_ticks {
      if (step % 2usize) == 0usize {
        build_grid(px, py, cell_count, cell_offset, cell_cursor, entity_cell, sorted_ids)
        boids_step(px, py, vx, vy, nx, ny, nvx, nvy, cell_offset, sorted_ids)
      } else {
        build_grid(nx, ny, cell_count, cell_offset, cell_cursor, entity_cell, sorted_ids)
        boids_step(nx, ny, nvx, nvy, px, py, vx, vy, cell_offset, sorted_ids)
      }
    }

    let mut sum = 0.0
    for i in 0usize..n_entities {
      let w = 1.0 + ((i % 13usize) as f64) * 0.0625
      sum = sum + (px[i] * 0.13 + py[i] * 0.17 + vx[i] * 0.23 + vy[i] * 0.29) * w
    }
    print_i64((sum * 100.0) as i64)
  }
}
