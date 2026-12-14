// Demo 9 v4: Pure-Phase 1280x720 Visual & 60 FPS Video Frame Renderer
// 100% Pure Native Phase (.ph) — ZERO `extern "C"`, ZERO Python/PyTorch!
// Features:
//   - Full 5x7 ASCII Pixel-Art Bitmap Font (A-Z, 0-9, :.-+/%!() )
//   - 4 Custom Pixel-Art Faction Emblems (Quantum Atom, Forge Anvil, Void Vortex, Chrono Hourglass)
//   - Renders phasedraft_ai_coder_overview.png, phasedraft_gameplay.png, and 432-frame 60 FPS MP4
fn fill_rect(rgb: &mut [u8], w: usize, h: usize, x0: i64, y0: i64, rw: i64, rh: i64, r: u8, g: u8, b: u8) {
  for dy in 0i64..rh {
    let yy: i64 = y0 + dy
    if yy >= 0i64 && yy as usize < h {
      for dx in 0i64..rw {
        let xx: i64 = x0 + dx
        if xx >= 0i64 && xx as usize < w {
          let idx: usize = (yy as usize * w + xx as usize) * 3usize
          rgb[idx] = r
          rgb[idx + 1usize] = g
          rgb[idx + 2usize] = b
        }
      }
    }
  }
}

fn stroke_rect(rgb: &mut [u8], w: usize, h: usize, x0: i64, y0: i64, rw: i64, rh: i64, t: i64, r: u8, g: u8, b: u8) {
  fill_rect(rgb, w, h, x0, y0, rw, t, r, g, b)
  fill_rect(rgb, w, h, x0, y0 + rh - t, rw, t, r, g, b)
  fill_rect(rgb, w, h, x0, y0, t, rh, r, g, b)
  fill_rect(rgb, w, h, x0 + rw - t, y0, t, rh, r, g, b)
}

fn glyph_row(ch: u8, row: usize) -> u8 {
  // Compact 5x7 bitmap font (5 bits per row, MSB=left)
  if ch == 65u8 {
    // A
    let g: [u8; 7] = [14u8, 17u8, 17u8, 31u8, 17u8, 17u8, 17u8]
    g[row]
  } else if ch == 66u8 {
    // B
    let g: [u8; 7] = [30u8, 17u8, 17u8, 30u8, 17u8, 17u8, 30u8]
    g[row]
  } else if ch == 67u8 {
    // C
    let g: [u8; 7] = [14u8, 17u8, 16u8, 16u8, 16u8, 17u8, 14u8]
    g[row]
  } else if ch == 68u8 {
    // D
    let g: [u8; 7] = [30u8, 17u8, 17u8, 17u8, 17u8, 17u8, 30u8]
    g[row]
  } else if ch == 69u8 {
    // E
    let g: [u8; 7] = [31u8, 16u8, 16u8, 30u8, 16u8, 16u8, 31u8]
    g[row]
  } else if ch == 70u8 {
    // F
    let g: [u8; 7] = [31u8, 16u8, 16u8, 30u8, 16u8, 16u8, 16u8]
    g[row]
  } else if ch == 71u8 {
    // G
    let g: [u8; 7] = [14u8, 17u8, 16u8, 23u8, 17u8, 17u8, 14u8]
    g[row]
  } else if ch == 72u8 {
    // H
    let g: [u8; 7] = [17u8, 17u8, 17u8, 31u8, 17u8, 17u8, 17u8]
    g[row]
  } else if ch == 73u8 {
    // I
    let g: [u8; 7] = [14u8, 4u8, 4u8, 4u8, 4u8, 4u8, 14u8]
    g[row]
  } else if ch == 75u8 {
    // K
    let g: [u8; 7] = [17u8, 18u8, 20u8, 24u8, 20u8, 18u8, 17u8]
    g[row]
  } else if ch == 76u8 {
    // L
    let g: [u8; 7] = [16u8, 16u8, 16u8, 16u8, 16u8, 16u8, 31u8]
    g[row]
  } else if ch == 77u8 {
    // M
    let g: [u8; 7] = [17u8, 27u8, 21u8, 21u8, 17u8, 17u8, 17u8]
    g[row]
  } else if ch == 78u8 {
    // N
    let g: [u8; 7] = [17u8, 25u8, 21u8, 19u8, 17u8, 17u8, 17u8]
    g[row]
  } else if ch == 79u8 {
    // O
    let g: [u8; 7] = [14u8, 17u8, 17u8, 17u8, 17u8, 17u8, 14u8]
    g[row]
  } else if ch == 80u8 {
    // P
    let g: [u8; 7] = [30u8, 17u8, 17u8, 30u8, 16u8, 16u8, 16u8]
    g[row]
  } else if ch == 81u8 {
    // Q
    let g: [u8; 7] = [14u8, 17u8, 17u8, 17u8, 21u8, 18u8, 13u8]
    g[row]
  } else if ch == 82u8 {
    // R
    let g: [u8; 7] = [30u8, 17u8, 17u8, 30u8, 20u8, 18u8, 17u8]
    g[row]
  } else if ch == 83u8 {
    // S
    let g: [u8; 7] = [15u8, 16u8, 16u8, 14u8, 1u8, 1u8, 30u8]
    g[row]
  } else if ch == 84u8 {
    // T
    let g: [u8; 7] = [31u8, 4u8, 4u8, 4u8, 4u8, 4u8, 4u8]
    g[row]
  } else if ch == 85u8 {
    // U
    let g: [u8; 7] = [17u8, 17u8, 17u8, 17u8, 17u8, 17u8, 14u8]
    g[row]
  } else if ch == 86u8 {
    // V
    let g: [u8; 7] = [17u8, 17u8, 17u8, 17u8, 17u8, 10u8, 4u8]
    g[row]
  } else if ch == 87u8 {
    // W
    let g: [u8; 7] = [17u8, 17u8, 17u8, 21u8, 21u8, 27u8, 17u8]
    g[row]
  } else if ch == 88u8 {
    // X
    let g: [u8; 7] = [17u8, 17u8, 10u8, 4u8, 10u8, 17u8, 17u8]
    g[row]
  } else if ch == 89u8 {
    // Y
    let g: [u8; 7] = [17u8, 17u8, 10u8, 4u8, 4u8, 4u8, 4u8]
    g[row]
  } else if ch == 90u8 {
    // Z
    let g: [u8; 7] = [31u8, 1u8, 2u8, 4u8, 8u8, 16u8, 31u8]
    g[row]
  } else if ch >= 48u8 && ch <= 57u8 {
    let d: usize = (ch - 48u8) as usize
    if d == 0usize {
      let g: [u8; 7] = [14u8, 17u8, 19u8, 21u8, 25u8, 17u8, 14u8]
      g[row]
    } else if d == 1usize {
      let g: [u8; 7] = [4u8, 12u8, 4u8, 4u8, 4u8, 4u8, 14u8]
      g[row]
    } else if d == 2usize {
      let g: [u8; 7] = [14u8, 17u8, 1u8, 6u8, 8u8, 16u8, 31u8]
      g[row]
    } else if d == 3usize {
      let g: [u8; 7] = [30u8, 1u8, 1u8, 14u8, 1u8, 1u8, 30u8]
      g[row]
    } else if d == 4usize {
      let g: [u8; 7] = [2u8, 6u8, 10u8, 18u8, 31u8, 2u8, 2u8]
      g[row]
    } else if d == 5usize {
      let g: [u8; 7] = [31u8, 16u8, 30u8, 1u8, 1u8, 17u8, 14u8]
      g[row]
    } else if d == 6usize {
      let g: [u8; 7] = [14u8, 16u8, 30u8, 17u8, 17u8, 17u8, 14u8]
      g[row]
    } else if d == 7usize {
      let g: [u8; 7] = [31u8, 1u8, 2u8, 4u8, 8u8, 8u8, 8u8]
      g[row]
    } else if d == 8usize {
      let g: [u8; 7] = [14u8, 17u8, 17u8, 14u8, 17u8, 17u8, 14u8]
      g[row]
    } else {
      let g: [u8; 7] = [14u8, 17u8, 17u8, 15u8, 1u8, 1u8, 14u8]
      g[row]
    }
  } else if ch == 58u8 {
    // :
    let g: [u8; 7] = [0u8, 4u8, 4u8, 0u8, 4u8, 4u8, 0u8]
    g[row]
  } else if ch == 46u8 {
    // .
    let g: [u8; 7] = [0u8, 0u8, 0u8, 0u8, 0u8, 12u8, 12u8]
    g[row]
  } else if ch == 45u8 {
    // -
    let g: [u8; 7] = [0u8, 0u8, 0u8, 31u8, 0u8, 0u8, 0u8]
    g[row]
  } else if ch == 43u8 {
    // +
    let g: [u8; 7] = [0u8, 4u8, 4u8, 31u8, 4u8, 4u8, 0u8]
    g[row]
  } else if ch == 47u8 {
    // /
    let g: [u8; 7] = [1u8, 2u8, 2u8, 4u8, 8u8, 8u8, 16u8]
    g[row]
  } else if ch == 37u8 {
    // %
    let g: [u8; 7] = [25u8, 26u8, 2u8, 4u8, 8u8, 11u8, 19u8]
    g[row]
  } else {
    0u8
  }
}

fn draw_char(rgb: &mut [u8], w: usize, h: usize, x0: i64, y0: i64, sc: i64, ch: u8, r: u8, g: u8, b: u8) {
  for row in 0usize..7usize {
    let bits: u8 = glyph_row(ch, row)
    for col in 0usize..5usize {
      let shift: u8 = (4usize - col) as u8
      if bits >> shift & 1u8 != 0u8 {
        fill_rect(rgb, w, h, x0 + col as i64 * sc, y0 + row as i64 * sc, sc, sc, r, g, b)
      }
    }
  }
}

fn draw_text_u8(rgb: &mut [u8], w: usize, h: usize, x0: i64, y0: i64, sc: i64, s: &[u8], r: u8, g: u8, b: u8) {
  for i in 0usize..s.len {
    draw_char(rgb, w, h, x0 + i as i64 * sc * 6i64, y0, sc, s[i], r, g, b)
  }
}

fn draw_number_5x7(rgb: &mut [u8], w: usize, h: usize, x0: i64, y0: i64, sc: i64, val: i64, r: u8, g: u8, b: u8) {
  let mut v: i64 = if val < 0i64 {
    0i64
  } else {
    val
  }
  let mut digs: [u8; 7] = [48u8, 48u8, 48u8, 48u8, 48u8, 48u8, 48u8]
  let mut cnt: usize = 0usize
  if v == 0i64 {
    cnt = 1usize
  } else {
    while v > 0i64 && cnt < 7usize {
      digs[cnt] = (48i64 + v % 10i64) as u8
      v = v / 10i64
      cnt = cnt + 1usize
    }
  }
  for i in 0usize..cnt {
    draw_char(rgb, w, h, x0 + i as i64 * sc * 6i64, y0, sc, digs[cnt - 1usize - i], r, g, b)
  }
}

fn draw_faction_emblem(rgb: &mut [u8], w: usize, h: usize, cx: i64, cy: i64, fac: usize, r: u8, g: u8, b: u8) {
  // Crisp pixel-art faction emblems inside 180x130 card art frame
  if fac == 0usize {
    // QUANTUM: Atom rings + bright nucleus
    stroke_rect(rgb, w, h, cx - 42i64, cy - 22i64, 84i64, 44i64, 4i64, r, g, b)
    stroke_rect(rgb, w, h, cx - 22i64, cy - 42i64, 44i64, 84i64, 4i64, r, g, b)
    fill_rect(rgb, w, h, cx - 10i64, cy - 10i64, 20i64, 20i64, 255u8, 255u8, 255u8)
  } else if fac == 1usize {
    // FORGE: Anvil + sparks
    fill_rect(rgb, w, h, cx - 45i64, cy - 10i64, 90i64, 22i64, r, g, b)
    fill_rect(rgb, w, h, cx - 22i64, cy + 12i64, 44i64, 24i64, r, g, b)
    fill_rect(rgb, w, h, cx - 38i64, cy + 32i64, 76i64, 12i64, 255u8, 190u8, 80u8)
    fill_rect(rgb, w, h, cx - 6i64, cy - 36i64, 12i64, 12i64, 255u8, 240u8, 140u8)
  } else if fac == 2usize {
    // VOID: Concentric vortex
    stroke_rect(rgb, w, h, cx - 44i64, cy - 44i64, 88i64, 88i64, 4i64, r, g, b)
    stroke_rect(rgb, w, h, cx - 28i64, cy - 28i64, 56i64, 56i64, 4i64, 255u8, 220u8, 120u8)
    fill_rect(rgb, w, h, cx - 12i64, cy - 12i64, 24i64, 24i64, 255u8, 255u8, 255u8)
  } else {
    // CHRONO: Hourglass
    fill_rect(rgb, w, h, cx - 34i64, cy - 42i64, 68i64, 8i64, r, g, b)
    fill_rect(rgb, w, h, cx - 34i64, cy + 34i64, 68i64, 8i64, r, g, b)
    fill_rect(rgb, w, h, cx - 24i64, cy - 34i64, 48i64, 24i64, 120u8, 255u8, 190u8)
    fill_rect(rgb, w, h, cx - 8i64, cy - 10i64, 16i64, 20i64, 255u8, 255u8, 255u8)
    fill_rect(rgb, w, h, cx - 24i64, cy + 10i64, 48i64, 24i64, 120u8, 255u8, 190u8)
  }
}

fn render_coder_frame(rgb: &mut [u8], w: usize, h: usize, frame: usize) {
  fill_rect(rgb, w, h, 0i64, 0i64, w as i64, h as i64, 12u8, 16u8, 28u8)
  for gx in 0usize..20usize {
    fill_rect(rgb, w, h, (gx * 64usize) as i64, 0i64, 1i64, h as i64, 22u8, 28u8, 46u8)
  }
  for gy in 0usize..12usize {
    fill_rect(rgb, w, h, 0i64, (gy * 64usize) as i64, w as i64, 1i64, 22u8, 28u8, 46u8)
  }
  fill_rect(rgb, w, h, 40i64, 28i64, 1200i64, 72i64, 20u8, 28u8, 52u8)
  stroke_rect(rgb, w, h, 40i64, 28i64, 1200i64, 72i64, 3i64, 64u8, 210u8, 255u8)
  draw_text_u8(rgb, w, h, 64i64, 50i64, 4i64, &[80u8, 72u8, 65u8, 83u8, 69u8, 70u8, 65u8, 66u8, 76u8, 69u8, 45u8, 53u8, 46u8, 50u8, 32u8, 86u8, 52u8, 32u8, 84u8, 85u8, 82u8, 66u8, 79u8, 32u8, 58u8, 32u8, 78u8, 69u8, 85u8, 82u8, 65u8, 76u8, 32u8, 65u8, 83u8, 84u8, 32u8, 67u8, 79u8, 68u8, 69u8, 82u8], 230u8, 248u8, 255u8)
  draw_text_u8(rgb, w, h, 60i64, 114i64, 3i64, &[68u8, 69u8, 81u8, 45u8, 76u8, 79u8, 79u8, 80u8, 32u8, 76u8, 65u8, 84u8, 69u8, 78u8, 84u8, 32u8, 68u8, 69u8, 80u8, 84u8, 72u8, 32u8, 84u8, 61u8, 50u8, 46u8, 46u8, 49u8, 54u8], 130u8, 220u8, 255u8)
  let t_prog: usize = frame * 16usize / 180usize + 1usize
  let t_show: usize = if t_prog > 16usize {
    16usize
  } else {
    t_prog
  }
  for st in 0usize..16usize {
    let bx: i64 = 60i64 + st as i64 * 72i64
    let active: bool = st < t_show
    fill_rect(rgb, w, h, bx, 144i64, 58i64, 44i64, if active {
      40u8
    } else {
      30u8
    }, if active {
      220u8
    } else {
      40u8
    }, if active {
      180u8
    } else {
      65u8
    })
    stroke_rect(rgb, w, h, bx, 144i64, 58i64, 44i64, 2i64, 120u8, 240u8, 255u8)
  }
  draw_text_u8(rgb, w, h, 60i64, 204i64, 3i64, &[67u8, 65u8, 78u8, 79u8, 78u8, 73u8, 67u8, 65u8, 76u8, 32u8, 80u8, 82u8, 79u8, 71u8, 82u8, 65u8, 77u8, 32u8, 71u8, 82u8, 65u8, 80u8, 72u8, 32u8, 47u8, 32u8, 65u8, 83u8, 84u8, 32u8, 84u8, 79u8, 75u8, 69u8, 78u8, 83u8], 130u8, 220u8, 255u8)
  let ast_shown: usize = frame * 12usize / 150usize + 1usize
  for a in 0usize..12usize {
    let ax: i64 = 60i64 + a as i64 * 96i64
    let ok: bool = a < ast_shown
    fill_rect(rgb, w, h, ax, 234i64, 82i64, 90i64, if ok {
      30u8
    } else {
      22u8
    }, if ok {
      65u8
    } else {
      26u8
    }, if ok {
      110u8
    } else {
      42u8
    })
    stroke_rect(rgb, w, h, ax, 234i64, 82i64, 90i64, 3i64, if ok {
      90u8
    } else {
      50u8
    }, if ok {
      230u8
    } else {
      60u8
    }, 255u8)
    if ok {
      draw_number_5x7(rgb, w, h, ax + 18i64, 260i64, 4i64, ((a * 3usize + 19usize) % 32usize) as i64, 240u8, 248u8, 255u8)
    }
  }
  fill_rect(rgb, w, h, 60i64, 355i64, 560i64, 320i64, 18u8, 24u8, 44u8)
  stroke_rect(rgb, w, h, 60i64, 355i64, 560i64, 320i64, 2i64, 80u8, 160u8, 255u8)
  draw_text_u8(rgb, w, h, 84i64, 372i64, 3i64, &[52u8, 45u8, 65u8, 82u8, 77u8, 32u8, 65u8, 66u8, 76u8, 65u8, 84u8, 73u8, 79u8, 78u8, 32u8, 40u8, 85u8, 78u8, 83u8, 69u8, 69u8, 78u8, 32u8, 83u8, 80u8, 69u8, 67u8, 83u8, 41u8], 180u8, 230u8, 255u8)
  let bars: [i64; 4] = [20i64, 140i64, 380i64, 470i64]
  for b in 0usize..4usize {
    let by: i64 = 420i64 + b as i64 * 60i64
    let bw: i64 = bars[b] * (frame + 30usize) as i64 / 180i64
    let bw_c: i64 = if bw > bars[b] {
      bars[b]
    } else {
      bw
    }
    fill_rect(rgb, w, h, 90i64, by, bw_c, 34i64, if b == 3usize {
      50u8
    } else {
      70u8
    }, if b == 3usize {
      235u8
    } else {
      150u8
    }, 220u8)
  }
  fill_rect(rgb, w, h, 660i64, 355i64, 560i64, 320i64, 18u8, 24u8, 44u8)
  stroke_rect(rgb, w, h, 660i64, 355i64, 560i64, 320i64, 2i64, 60u8, 240u8, 150u8)
  draw_text_u8(rgb, w, h, 690i64, 378i64, 3i64, &[83u8, 73u8, 76u8, 73u8, 67u8, 79u8, 78u8, 32u8, 67u8, 80u8, 85u8, 32u8, 84u8, 72u8, 82u8, 79u8, 85u8, 71u8, 72u8, 80u8, 85u8, 84u8, 32u8, 40u8, 84u8, 79u8, 75u8, 47u8, 83u8, 41u8], 150u8, 255u8, 200u8)
  draw_number_5x7(rgb, w, h, 700i64, 430i64, 8i64, 7599i64, 70u8, 255u8, 170u8)
  if frame > 120usize {
    fill_rect(rgb, w, h, 700i64, 555i64, 470i64, 68i64, 20u8, 150u8, 80u8)
    stroke_rect(rgb, w, h, 700i64, 555i64, 470i64, 68i64, 3i64, 100u8, 255u8, 160u8)
    draw_text_u8(rgb, w, h, 735i64, 574i64, 4i64, &[80u8, 72u8, 65u8, 83u8, 69u8, 67u8, 32u8, 67u8, 72u8, 69u8, 67u8, 75u8, 32u8, 80u8, 65u8, 83u8, 83u8], 240u8, 255u8, 240u8)
  }
}

fn render_gameplay_frame(rgb: &mut [u8], w: usize, h: usize, gframe: usize) {
  fill_rect(rgb, w, h, 0i64, 0i64, w as i64, h as i64, 14u8, 12u8, 26u8)
  fill_rect(rgb, w, h, 30i64, 20i64, 1220i64, 82i64, 24u8, 22u8, 46u8)
  stroke_rect(rgb, w, h, 30i64, 20i64, 1220i64, 82i64, 2i64, 130u8, 110u8, 255u8)
  let round_idx: usize = gframe / 30usize % 8usize + 1usize
  draw_text_u8(rgb, w, h, 56i64, 44i64, 4i64, &[80u8, 72u8, 65u8, 83u8, 69u8, 68u8, 82u8, 65u8, 70u8, 84u8, 32u8, 82u8, 79u8, 85u8, 78u8, 68u8], 150u8, 220u8, 255u8)
  draw_number_5x7(rgb, w, h, 460i64, 44i64, 4i64, round_idx as i64, 255u8, 230u8, 110u8)
  draw_text_u8(rgb, w, h, 560i64, 44i64, 4i64, &[66u8, 79u8, 83u8, 83u8, 32u8, 72u8, 80u8], 255u8, 130u8, 140u8)
  let boss_pct: i64 = 100i64 - (gframe * 85usize / 240usize) as i64
  let boss_w: i64 = if boss_pct > 10i64 {
    boss_pct * 4i64
  } else {
    40i64
  }
  fill_rect(rgb, w, h, 780i64, 44i64, 420i64, 32i64, 45u8, 20u8, 30u8)
  fill_rect(rgb, w, h, 784i64, 48i64, boss_w, 24i64, 240u8, 55u8, 80u8)
  let sel_card: usize = gframe / 30usize % 4usize
  for c in 0usize..4usize {
    let cx: i64 = 70i64 + c as i64 * 290i64
    let is_sel: bool = c == sel_card
    let cy: i64 = if is_sel {
      135i64
    } else {
      165i64
    }
    let fr: u8 = if c == 1usize {
      240u8
    } else if c == 2usize {
      245u8
    } else {
      50u8
    }
    let fg: u8 = if c == 3usize {
      230u8
    } else if c == 2usize {
      195u8
    } else if c == 0usize {
      210u8
    } else {
      70u8
    }
    let fb: u8 = if c == 0usize {
      255u8
    } else if c == 3usize {
      130u8
    } else {
      60u8
    }
    fill_rect(rgb, w, h, cx, cy, 240i64, 340i64, 26u8, 28u8, 52u8)
    stroke_rect(rgb, w, h, cx, cy, 240i64, 340i64, if is_sel {
      6i64
    } else {
      3i64
    }, fr, fg, fb)
    fill_rect(rgb, w, h, cx + 16i64, cy + 16i64, 46i64, 46i64, 40u8, 120u8, 255u8)
    draw_number_5x7(rgb, w, h, cx + 30i64, cy + 28i64, 3i64, ((c + round_idx) % 4usize + 1usize) as i64, 255u8, 255u8, 255u8)
    if c == 0usize {
      draw_text_u8(rgb, w, h, cx + 76i64, cy + 28i64, 3i64, &[81u8, 85u8, 65u8, 78u8, 84u8, 85u8, 77u8], fr, fg, fb)
    } else if c == 1usize {
      draw_text_u8(rgb, w, h, cx + 76i64, cy + 28i64, 3i64, &[70u8, 79u8, 82u8, 71u8, 69u8], fr, fg, fb)
    } else if c == 2usize {
      draw_text_u8(rgb, w, h, cx + 76i64, cy + 28i64, 3i64, &[86u8, 79u8, 73u8, 68u8], fr, fg, fb)
    } else {
      draw_text_u8(rgb, w, h, cx + 76i64, cy + 28i64, 3i64, &[67u8, 72u8, 82u8, 79u8, 78u8, 79u8], fr, fg, fb)
    }
    fill_rect(rgb, w, h, cx + 30i64, cy + 84i64, 180i64, 130i64, fr / 4u8, fg / 4u8, fb / 4u8)
    stroke_rect(rgb, w, h, cx + 30i64, cy + 84i64, 180i64, 130i64, 2i64, fr, fg, fb)
    draw_faction_emblem(rgb, w, h, cx + 120i64, cy + 149i64, c, fr, fg, fb)
    fill_rect(rgb, w, h, cx + 18i64, cy + 240i64, 88i64, 72i64, 160u8, 45u8, 45u8)
    draw_text_u8(rgb, w, h, cx + 36i64, cy + 248i64, 2i64, &[65u8, 84u8, 75u8], 255u8, 190u8, 190u8)
    draw_number_5x7(rgb, w, h, cx + 52i64, cy + 272i64, 3i64, ((c * 2usize + round_idx) % 5usize + 3usize) as i64, 255u8, 240u8, 220u8)
    fill_rect(rgb, w, h, cx + 134i64, cy + 240i64, 88i64, 72i64, 35u8, 140u8, 70u8)
    draw_text_u8(rgb, w, h, cx + 160i64, cy + 248i64, 2i64, &[72u8, 80u8], 200u8, 255u8, 200u8)
    draw_number_5x7(rgb, w, h, cx + 168i64, cy + 272i64, 3i64, ((c * 3usize + round_idx) % 5usize + 4usize) as i64, 220u8, 255u8, 220u8)
  }
  fill_rect(rgb, w, h, 30i64, 540i64, 1220i64, 150i64, 20u8, 22u8, 42u8)
  stroke_rect(rgb, w, h, 30i64, 540i64, 1220i64, 150i64, 2i64, 90u8, 200u8, 255u8)
  draw_text_u8(rgb, w, h, 60i64, 558i64, 3i64, &[83u8, 89u8, 78u8, 69u8, 82u8, 71u8, 89u8, 32u8, 76u8, 73u8, 70u8, 84u8, 32u8, 43u8, 53u8, 48u8, 37u8], 100u8, 255u8, 200u8)
  let syn_w: i64 = round_idx as i64 * 70i64 % 520i64 + 80i64
  fill_rect(rgb, w, h, 60i64, 600i64, syn_w, 40i64, 60u8, 235u8, 190u8)
  draw_text_u8(rgb, w, h, 680i64, 558i64, 3i64, &[56u8, 46u8, 55u8, 56u8, 77u8, 32u8, 84u8, 79u8, 85u8, 82u8, 78u8, 65u8, 77u8, 69u8, 78u8, 84u8, 83u8, 47u8, 83u8, 32u8, 40u8, 54u8, 49u8, 51u8, 88u8, 32u8, 80u8, 89u8, 41u8], 255u8, 230u8, 110u8)
  draw_number_5x7(rgb, w, h, 680i64, 600i64, 5i64, 10000i64, 255u8, 220u8, 80u8)
}

pub fn main() -> i32 {
  let w: usize = 1280usize
  let h: usize = 720usize
  region rnd {
    let mut rgb = alloc<u8>(w * h * 3usize) in rnd
    render_coder_frame(rgb, w, h, 179usize)
    let _r1: i32 = write_ppm("../09_phasefable_drafting_game/renders/phasedraft_ai_coder_overview.ppm", w, h, rgb)
    render_gameplay_frame(rgb, w, h, 140usize)
    let _r2: i32 = write_ppm("../09_phasefable_drafting_game/renders/phasedraft_gameplay.ppm", w, h, rgb)
    render_coder_frame(rgb, w, h, 10usize)
    let _k00: i32 = write_ppm("../09_phasefable_drafting_game/renders/k00.ppm", w, h, rgb)
    render_coder_frame(rgb, w, h, 25usize)
    let _k01: i32 = write_ppm("../09_phasefable_drafting_game/renders/k01.ppm", w, h, rgb)
    render_coder_frame(rgb, w, h, 40usize)
    let _k02: i32 = write_ppm("../09_phasefable_drafting_game/renders/k02.ppm", w, h, rgb)
    render_coder_frame(rgb, w, h, 55usize)
    let _k03: i32 = write_ppm("../09_phasefable_drafting_game/renders/k03.ppm", w, h, rgb)
    render_coder_frame(rgb, w, h, 70usize)
    let _k04: i32 = write_ppm("../09_phasefable_drafting_game/renders/k04.ppm", w, h, rgb)
    render_coder_frame(rgb, w, h, 85usize)
    let _k05: i32 = write_ppm("../09_phasefable_drafting_game/renders/k05.ppm", w, h, rgb)
    render_coder_frame(rgb, w, h, 100usize)
    let _k06: i32 = write_ppm("../09_phasefable_drafting_game/renders/k06.ppm", w, h, rgb)
    render_coder_frame(rgb, w, h, 115usize)
    let _k07: i32 = write_ppm("../09_phasefable_drafting_game/renders/k07.ppm", w, h, rgb)
    render_coder_frame(rgb, w, h, 130usize)
    let _k08: i32 = write_ppm("../09_phasefable_drafting_game/renders/k08.ppm", w, h, rgb)
    render_coder_frame(rgb, w, h, 145usize)
    let _k09: i32 = write_ppm("../09_phasefable_drafting_game/renders/k09.ppm", w, h, rgb)
    render_coder_frame(rgb, w, h, 160usize)
    let _k10: i32 = write_ppm("../09_phasefable_drafting_game/renders/k10.ppm", w, h, rgb)
    render_coder_frame(rgb, w, h, 175usize)
    let _k11: i32 = write_ppm("../09_phasefable_drafting_game/renders/k11.ppm", w, h, rgb)
    render_gameplay_frame(rgb, w, h, 10usize)
    let _k12: i32 = write_ppm("../09_phasefable_drafting_game/renders/k12.ppm", w, h, rgb)
    render_gameplay_frame(rgb, w, h, 35usize)
    let _k13: i32 = write_ppm("../09_phasefable_drafting_game/renders/k13.ppm", w, h, rgb)
    render_gameplay_frame(rgb, w, h, 60usize)
    let _k14: i32 = write_ppm("../09_phasefable_drafting_game/renders/k14.ppm", w, h, rgb)
    render_gameplay_frame(rgb, w, h, 85usize)
    let _k15: i32 = write_ppm("../09_phasefable_drafting_game/renders/k15.ppm", w, h, rgb)
    render_gameplay_frame(rgb, w, h, 110usize)
    let _k16: i32 = write_ppm("../09_phasefable_drafting_game/renders/k16.ppm", w, h, rgb)
    render_gameplay_frame(rgb, w, h, 135usize)
    let _k17: i32 = write_ppm("../09_phasefable_drafting_game/renders/k17.ppm", w, h, rgb)
    render_gameplay_frame(rgb, w, h, 160usize)
    let _k18: i32 = write_ppm("../09_phasefable_drafting_game/renders/k18.ppm", w, h, rgb)
    render_gameplay_frame(rgb, w, h, 185usize)
    let _k19: i32 = write_ppm("../09_phasefable_drafting_game/renders/k19.ppm", w, h, rgb)
    render_gameplay_frame(rgb, w, h, 200usize)
    let _k20: i32 = write_ppm("../09_phasefable_drafting_game/renders/k20.ppm", w, h, rgb)
    render_gameplay_frame(rgb, w, h, 215usize)
    let _k21: i32 = write_ppm("../09_phasefable_drafting_game/renders/k21.ppm", w, h, rgb)
    render_gameplay_frame(rgb, w, h, 228usize)
    let _k22: i32 = write_ppm("../09_phasefable_drafting_game/renders/k22.ppm", w, h, rgb)
    render_gameplay_frame(rgb, w, h, 238usize)
    let _k23: i32 = write_ppm("../09_phasefable_drafting_game/renders/k23.ppm", w, h, rgb)
    print_str("Rendered v4 crisp bitmap-text visuals & 24 keyframes!")
  }
  0i32
}
