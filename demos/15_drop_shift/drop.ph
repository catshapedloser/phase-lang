extern "C" {
  fn SDL_Init(flags: u32) -> i32;
  fn SDL_CreateWindowAndRenderer(w: i32, h: i32, flags: u32, win: *mut u64, ren: *mut u64) -> i32;
  fn SDL_CreateTexture(ren: u64, fmt: u32, access: i32, w: i32, h: i32) -> u64;
  fn SDL_UpdateTexture(tex: u64, rect: u64, pixels: *mut u32, pitch: i32) -> i32;
  fn SDL_RenderCopy(ren: u64, tex: u64, src: u64, dst: u64) -> i32;
  fn SDL_RenderPresent(ren: u64);
  fn SDL_PollEvent(event: *mut u32) -> i32;
  fn SDL_GetMouseState(x: *mut i32, y: *mut i32) -> u32;
  fn SDL_Delay(ms: u32);
  fn SDL_PushEvent(event: *mut u32) -> i32;
  fn SDL_SetWindowTitle(win: u64, title: *mut u8);
  fn SDL_Quit();
}

// 480 by 270 logical pixels. The top bit marks detached rubble.
fn boxfill(p: &mut [u32], x: i64, y: i64, w: i64, h: i64, c: u32) {
  let mut v = y
  while v < y+h {
    if v >= 0 && v < 270 {
      let mut u = x
      while u < x+w {
        if u >= 0 && u < 480 { p[(v*480+u) as usize] = c }
        u = u+1
      }
    }
    v = v+1
  }
}

fn letter(p: &mut [u32], x: i64, y: i64, id: i64, s: i64, c: u32) {
  let bits = glyph(id)
  for j in 0usize..7usize {
    for i in 0usize..5usize {
      if ((bits >> (52u64-(j as u64)*8u64-(i as u64))) & 1u64) != 0u64 {
        boxfill(p,x+(i as i64)*s,y+(j as i64)*s,s,s,c)
      }
    }
  }
}

fn number(p: &mut [u32], right: i64, y: i64, val: i64, s: i64, c: u32) {
  let mut v = val
  let mut x = right
  while true {
    letter(p,x-5*s,y,v%10,s,c)
    if v < 10 { break }
    v = v/10
    x = x-6*s
  }
}
fn glyph(id: i64) -> u64 {
  if id == 0 { return 0x0e11131519110eu64 }
  if id == 1 { return 0x040c040404040eu64 }
  if id == 2 { return 0x0e11010204081fu64 }
  if id == 3 { return 0x1e01010e01011eu64 }
  if id == 4 { return 0x02060a121f0202u64 }
  if id == 5 { return 0x1f10101e01011eu64 }
  if id == 6 { return 0x0e10101e11110eu64 }
  if id == 7 { return 0x1f010204080808u64 }
  if id == 8 { return 0x0e11110e11110eu64 }
  if id == 9 { return 0x0e11110f01010eu64 }
  if id == 10 { return 0x0e11111f111111u64 }
  if id == 11 { return 0x1e11111e11111eu64 }
  if id == 12 { return 0x0f10101010100fu64 }
  if id == 13 { return 0x1e11111111111eu64 }
  if id == 14 { return 0x1f10101e10101fu64 }
  if id == 15 { return 0x1f10101e101010u64 }
  if id == 16 { return 0x0f10101711110fu64 }
  if id == 17 { return 0x1111111f111111u64 }
  if id == 18 { return 0x0e04040404040eu64 }
  if id == 19 { return 0x0702020212120cu64 }
  if id == 20 { return 0x11121418141211u64 }
  if id == 21 { return 0x1010101010101fu64 }
  if id == 22 { return 0x111b1515111111u64 }
  if id == 23 { return 0x11191513111111u64 }
  if id == 24 { return 0x0e11111111110eu64 }
  if id == 25 { return 0x1e11111e101010u64 }
  if id == 26 { return 0x0e11111115120du64 }
  if id == 27 { return 0x1e11111e141211u64 }
  if id == 28 { return 0x0f10100e01011eu64 }
  if id == 29 { return 0x1f040404040404u64 }
  if id == 30 { return 0x1111111111110eu64 }
  if id == 31 { return 0x11111111110a04u64 }
  if id == 32 { return 0x11111115151b11u64 }
  if id == 33 { return 0x11110a040a1111u64 }
  if id == 34 { return 0x11110a04040404u64 }
  if id == 35 { return 0x1f01020408101fu64 }
  if id == 36 { return 0x00000000000606u64 }
  if id == 37 { return 0x19190204081313u64 }
  if id == 38 { return 0x01010204081010u64 }
  0u64
}
fn label(p: &mut [u32], x: i64, y: i64, id: i64, s: i64, c: u32) {
  // DROP SHIFT
  if id == 0 {
    letter(p,x+0*s,y,13,s,c)
    letter(p,x+6*s,y,27,s,c)
    letter(p,x+12*s,y,24,s,c)
    letter(p,x+18*s,y,25,s,c)
    letter(p,x+30*s,y,28,s,c)
    letter(p,x+36*s,y,17,s,c)
    letter(p,x+42*s,y,18,s,c)
    letter(p,x+48*s,y,15,s,c)
    letter(p,x+54*s,y,29,s,c)
  }
  // FPS
  if id == 1 {
    letter(p,x+0*s,y,15,s,c)
    letter(p,x+6*s,y,25,s,c)
    letter(p,x+12*s,y,28,s,c)
  }
  // SIM MS
  if id == 2 {
    letter(p,x+0*s,y,28,s,c)
    letter(p,x+6*s,y,18,s,c)
    letter(p,x+12*s,y,22,s,c)
    letter(p,x+24*s,y,22,s,c)
    letter(p,x+30*s,y,28,s,c)
  }
  // M CELLS/S
  if id == 3 {
    letter(p,x+0*s,y,22,s,c)
    letter(p,x+12*s,y,12,s,c)
    letter(p,x+18*s,y,14,s,c)
    letter(p,x+24*s,y,21,s,c)
    letter(p,x+30*s,y,21,s,c)
    letter(p,x+36*s,y,28,s,c)
    letter(p,x+42*s,y,38,s,c)
    letter(p,x+48*s,y,28,s,c)
  }
  // DOWN
  if id == 4 {
    letter(p,x+0*s,y,13,s,c)
    letter(p,x+6*s,y,24,s,c)
    letter(p,x+12*s,y,32,s,c)
    letter(p,x+18*s,y,23,s,c)
  }
  // GOAL 70%
  if id == 5 {
    letter(p,x+0*s,y,16,s,c)
    letter(p,x+6*s,y,24,s,c)
    letter(p,x+12*s,y,10,s,c)
    letter(p,x+18*s,y,21,s,c)
    letter(p,x+30*s,y,7,s,c)
    letter(p,x+36*s,y,0,s,c)
    letter(p,x+42*s,y,37,s,c)
  }
  // CLICKS
  if id == 6 {
    letter(p,x+0*s,y,12,s,c)
    letter(p,x+6*s,y,21,s,c)
    letter(p,x+12*s,y,18,s,c)
    letter(p,x+18*s,y,12,s,c)
    letter(p,x+24*s,y,20,s,c)
    letter(p,x+30*s,y,28,s,c)
  }
  // CLICK TO CUT
  if id == 7 {
    letter(p,x+0*s,y,12,s,c)
    letter(p,x+6*s,y,21,s,c)
    letter(p,x+12*s,y,18,s,c)
    letter(p,x+18*s,y,12,s,c)
    letter(p,x+24*s,y,20,s,c)
    letter(p,x+36*s,y,29,s,c)
    letter(p,x+42*s,y,24,s,c)
    letter(p,x+54*s,y,12,s,c)
    letter(p,x+60*s,y,30,s,c)
    letter(p,x+66*s,y,29,s,c)
  }
  // R RESET
  if id == 8 {
    letter(p,x+0*s,y,27,s,c)
    letter(p,x+12*s,y,27,s,c)
    letter(p,x+18*s,y,14,s,c)
    letter(p,x+24*s,y,28,s,c)
    letter(p,x+30*s,y,14,s,c)
    letter(p,x+36*s,y,29,s,c)
  }
  // ESC EXIT
  if id == 9 {
    letter(p,x+0*s,y,14,s,c)
    letter(p,x+6*s,y,28,s,c)
    letter(p,x+12*s,y,12,s,c)
    letter(p,x+24*s,y,14,s,c)
    letter(p,x+30*s,y,33,s,c)
    letter(p,x+36*s,y,18,s,c)
    letter(p,x+42*s,y,29,s,c)
  }
  // CLEARED
  if id == 10 {
    letter(p,x+0*s,y,12,s,c)
    letter(p,x+6*s,y,21,s,c)
    letter(p,x+12*s,y,14,s,c)
    letter(p,x+18*s,y,10,s,c)
    letter(p,x+24*s,y,27,s,c)
    letter(p,x+30*s,y,14,s,c)
    letter(p,x+36*s,y,13,s,c)
  }
  // TRY AGAIN
  if id == 11 {
    letter(p,x+0*s,y,29,s,c)
    letter(p,x+6*s,y,27,s,c)
    letter(p,x+12*s,y,34,s,c)
    letter(p,x+24*s,y,10,s,c)
    letter(p,x+30*s,y,16,s,c)
    letter(p,x+36*s,y,10,s,c)
    letter(p,x+42*s,y,18,s,c)
    letter(p,x+48*s,y,23,s,c)
  }
  // SPACE MAX
  if id == 12 {
    letter(p,x+0*s,y,28,s,c)
    letter(p,x+6*s,y,25,s,c)
    letter(p,x+12*s,y,10,s,c)
    letter(p,x+18*s,y,12,s,c)
    letter(p,x+24*s,y,14,s,c)
    letter(p,x+36*s,y,22,s,c)
    letter(p,x+42*s,y,10,s,c)
    letter(p,x+48*s,y,33,s,c)
  }
  // SPACE CAP
  if id == 13 {
    letter(p,x+0*s,y,28,s,c)
    letter(p,x+6*s,y,25,s,c)
    letter(p,x+12*s,y,10,s,c)
    letter(p,x+18*s,y,12,s,c)
    letter(p,x+24*s,y,14,s,c)
    letter(p,x+36*s,y,12,s,c)
    letter(p,x+42*s,y,10,s,c)
    letter(p,x+48*s,y,25,s,c)
  }
}

fn skyline(p: &mut [u32]) {
  boxfill(p,0,0,480,270,0x101923u32)
  for row in 36usize..235usize {
    let y = row as i64
    let t = ((y-36)/4) as u32
    boxfill(p,0,y,480,1,0xce6049u32+t*0x010201u32)
    for col in 0usize..480usize {
      let dx = (col as i64)-318
      let dy = y-110
      if dx*dx+dy*dy < 3364 && (y < 121 || y%9 > 1) { p[row*480usize+col] = 0xffdb88u32 }
    }
  }
  for i in 0usize..24usize {
    let k = i as i64
    let x = (k*139)%480
    let y = 45+(k*31)%86
    boxfill(p,x,y,12+k%39,1,0xffac69u32)
  }
  for layer in 0usize..2usize {
    for i in 0usize..30usize {
      let k = i as i64
      let x = k*17-6
      let h = 17+(k*k*13+k*17)%56
      let mut c = 0xbf6250u32
      let mut y = 216-h
      if layer == 1usize { c = 0x854650u32; y = 234-h/2 }
      boxfill(p,x,y,19,h+20,c)
      boxfill(p,x+4,y-5,8,6,c)
      boxfill(p,x+6,y-12,1,10,c)
      for j in 0usize..5usize {
        boxfill(p,x+3,y+4+(j as i64)*6,9,1,0xd37856u32)
      }
    }
  }
  boxfill(p,0,234,480,36,0x101923u32)
  for i in 0usize..60usize {
    boxfill(p,(i as i64)*8,234,5,3,0xfbbd54u32)
  }
}

fn tower(g: &mut [u32], x: i64, y: i64, w: i64) {
  boxfill(g,x+w/2,y-24,2,24,0x252538u32)
  boxfill(g,x+w/2-1,y-25,4,3,0xfff9cdu32)
  boxfill(g,x+9,y-7,w-18,7,0x202233u32)
  boxfill(g,x,y,w,204-y,0x182436u32)
  boxfill(g,x,y,3,204-y,0x503444u32)
  boxfill(g,x+w-2,y,2,204-y,0xffbd68u32)
  let mut v = y+5
  while v < 198 {
    let mut u = x+5
    while u < x+w-6 {
      let mut color = 0x344156u32
      let t = (u*37+v*v+u*v)%29
      if t < 7 { color = 0xffb457u32 }
      if t == 9 { color = 0xffedd0u32 }
      if t > 21 { color = 0x744552u32 }
      boxfill(g,u,v,5,5,color)
      u = u+8
    }
    boxfill(g,x+2,v+7,w-4,1,0x394152u32)
    v = v+10
  }
  boxfill(g,x-3,201,w+6,5,0x202434u32)
  for j in 0usize..3usize {
    let base = x+6+(j as i64)*(w-20)/2
    boxfill(g,base,206,8,28,0x172133u32)
    boxfill(g,base+6,206,2,28,0x79404au32)
    boxfill(g,base,217,8,3,0xffcd5bu32)
  }
}

fn reset(g: &mut [u32]) -> i64 {
  for i in 0usize..129600usize { g[i] = 0u32 }
  tower(g,62,124,68)
  tower(g,184,74,92)
  tower(g,346,104,68)
  let mut count = 0
  for i in 0usize..129600usize {
    if g[i] != 0u32 { count = count+1 }
  }
  count
}

// Flood from the foundation. Mark visited cells in place, then release
// every remaining island in one pass. Only grounded masonry earns points.
fn anchor(g: &mut [u32], q: &mut [usize], end: usize, i: usize) -> usize {
  if g[i] > 0u32 && g[i] < 0x40000000u32 {
    g[i] = g[i] | 0x40000000u32
    q[end] = i
    return end+1usize
  }
  end
}

fn cut(g: &mut [u32], q: &mut [usize], cx: i64, cy: i64) -> i64 {
  for i in 17280usize..112320usize {
    let x = (i%480usize) as i64 - cx
    let y = (i/480usize) as i64 - cy
    if x*x+y*y <= 1156 { g[i] = 0u32 }
  }
  let mut end = 0usize
  for i in 111840usize..112320usize { end = anchor(g,q,end,i) }
  let mut j = 0usize
  while j < end {
    let k = q[j]
    end = anchor(g,q,end,k-480usize)
    end = anchor(g,q,end,k+480usize)
    end = anchor(g,q,end,k-1usize)
    end = anchor(g,q,end,k+1usize)
    j = j+1usize
  }
  for i in 17280usize..112320usize {
    if g[i] >= 0x40000000u32 {
      g[i] = g[i] & 0xbfffffffu32
    } else if g[i] != 0u32 {
      g[i] = g[i] | 0x80000000u32
    }
  }
  end as i64
}

// Sweep bottom up. Each grain can move at most one row per step.
fn fall(g: &mut [u32], tick: usize) {
  let mut y = 232usize
  while y >= 36usize {
    for col in 1usize..479usize {
      let mut x = col
      if tick%2usize == 1usize { x = 479usize-col }
      let i = y*480usize+x
      if g[i] >= 0x80000000u32 {
        let mut dest = i+480usize
        let mut side = 1usize
        if ((i*7919usize+tick*3571usize)%101usize)%2usize == 0usize { side = 0usize }
        if g[dest] != 0u32 {
          dest = i+479usize+side*2usize
          if g[dest] != 0u32 { dest = i+481usize-side*2usize }
        }
        if g[dest] == 0u32 {
          g[dest] = g[i]
          g[i] = 0u32
        }
      }
    }
    y = y-1usize
  }
}

fn ring(p: &mut [u32], cx: i64, cy: i64, r: i64, c: u32) {
  let mut y = cy-r
  while y <= cy+r {
    let mut x = cx-r
    while x <= cx+r {
      let d = (x-cx)*(x-cx)+(y-cy)*(y-cy)
      if d <= r*r && d > (r-1)*(r-1) && y >= 36 && y < 234 {
        boxfill(p,x,y,1,1,c)
      }
      x = x+1
    }
    y = y+1
  }
}

fn hud(p: &mut [u32], fps: i64, sim: i64, rate: i64, score: i64, left: i64, capped: bool) {
  let paper = 0xfff2d6u32
  let gold = 0xffbe4cu32
  let gray = 0xb6c4cbu32
  label(p,9,11,0,2,gold)
  label(p,153,5,1,1,gray)
  number(p,174,16,fps,2,paper)
  label(p,199,5,2,1,gray)
  number(p,222,16,sim/100,2,paper)
  letter(p,222,16,36,2,paper)
  letter(p,232,16,(sim/10)%10,2,paper)
  letter(p,244,16,sim%10,2,paper)
  label(p,274,5,3,1,gray)
  number(p,320,16,rate,2,paper)
  label(p,349,5,4,1,gray)
  number(p,374,16,score,2,gold)
  letter(p,377,16,37,2,gold)
  label(p,415,5,6,1,gray)
  for i in 0usize..5usize {
    let mut color = 0x3d4851u32
    if (i as i64) < left { color = gold }
    boxfill(p,415+(i as i64)*11,17,8,12,color)
  }
  label(p,10,250,5,1,gold)
  label(p,96,250,7,1,paper)
  if capped { label(p,203,250,12,1,paper) }
  else { label(p,203,250,13,1,gold) }
  label(p,306,250,8,1,paper)
  label(p,422,250,9,1,paper)
  if score >= 70 || left == 0 {
    boxfill(p,166,111,148,43,0x101923u32)
    boxfill(p,166,111,148,2,gold)
    if score >= 70 { label(p,199,119,10,2,gold) }
    else { label(p,187,119,11,2,paper) }
    label(p,219,140,8,1,gray)
  }
}

fn capture(p: &[u32], rgb: &mut [u8]) {
  for i in 0usize..129600usize {
    rgb[i*3usize] = (p[i] >> 16u32) as u8
    rgb[i*3usize+1usize] = (p[i] >> 8u32) as u8
    rgb[i*3usize+2usize] = p[i] as u8
  }
  let bytes = write_stdout_bytes(rgb)
}

// Replay uses SDL's actual event queue without touching the desktop.
fn replay(e: &mut [u32], frame: i64) {
  for i in 0usize..32usize { e[i] = 0u32 }
  if frame == 48 || frame == 106 || frame == 160 || frame == 202 || (frame >= 285 && frame < 290) {
    e[0] = 1025u32
    e[4] = 1u32
    e[5] = 192u32
    e[6] = 432u32
    if frame == 106 { e[5] = 760u32 }
    if frame == 160 { e[5] = 412u32 }
    if frame == 202 { e[5] = 508u32 }
    if frame >= 285 { e[5] = 8u32 }
  }
  if frame == 291 || frame == 302 {
    e[0] = 768u32
    e[5] = 32u32
  }
  if frame == 280 || frame == 310 {
    e[0] = 768u32
    e[5] = 114u32
    if frame == 310 { e[5] = 27u32 }
  }
  if e[0] != 0u32 { assert SDL_PushEvent(&e[0] as *mut u32) == 1i32 }
}

fn main() -> i64 {
  region r {
    let g = alloc<u32>(129600) in r
    let p = alloc<u32>(129600) in r
    let sky = alloc<u32>(129600) in r
    let q = alloc<usize>(129600) in r
    let rgb = alloc<u8>(388800) in r
    let handles = alloc<u64>(2) in r
    let e = alloc<u32>(32) in r
    let mouse = alloc<i32>(2) in r
    let arg = alloc<u8>(32) in r
    let mut test = false
    if cli_arg_count() > 1i64 {
      let n = cli_arg_bytes(1usize,arg)
      test = n == 6i64 && arg[0] == 114u8 && arg[1] == 101u8
    }
    let mut flags = 4u32
    if test { flags = 8u32 }
    assert SDL_Init(32u32) == 0i32
    assert SDL_CreateWindowAndRenderer(960i32,540i32,flags,&handles[0] as *mut u64,&handles[1] as *mut u64) == 0i32
    let title = alloc<u8>(11) in r
    title[0] = 68u8
    title[1] = 114u8
    title[2] = 111u8
    title[3] = 112u8
    title[4] = 32u8
    title[5] = 83u8
    title[6] = 104u8
    title[7] = 105u8
    title[8] = 102u8
    title[9] = 116u8
    title[10] = 0u8
    SDL_SetWindowTitle(handles[0],&title[0] as *mut u8)
    let ren = handles[1]
    let tex = SDL_CreateTexture(ren,372645892u32,1i32,480i32,270i32)
    assert tex != 0u64
    skyline(sky)
    let initial = reset(g)
    let mut score = 0
    let mut left = 5
    let mut fps = 0
    let mut sim = 0
    let mut rate = 0
    let mut tick = 0usize
    let mut frame = 0
    let mut samples = 0u64
    let mut cost = 0u64
    let mut steps = 0u64
    let mut last = now_ns()
    let mut window = last
    let mut debt = 0u64
    let mut hit = 0u64
    let mut hx = 0
    let mut hy = 0
    let mut capped = true
    let mut running = true
    while running {
      let start = now_ns()
      let elapsed = start-window
      if elapsed >= 250000000u64 && samples > 0u64 {
        fps = ((samples*1000000000u64)/elapsed) as i64
        sim = (cost/samples/10000u64) as i64
        rate = ((steps*94166u64*1000u64)/elapsed) as i64
        window = start
        samples = 0u64
        steps = 0u64
        cost = 0u64
      }
      if test { replay(e,frame) }
      let mut cutting = 0u64
      while SDL_PollEvent(&e[0] as *mut u32) > 0i32 {
        if e[0] == 256u32 { running = false }
        if e[0] == 512u32 && (e[3] & 255u32) == 14u32 { running = false }
        if e[0] == 768u32 {
          if e[5] == 32u32 && (e[3] & 65280u32) == 0u32 { capped = !capped }
          if e[5] == 27u32 { running = false }
          if e[5] == 114u32 {
            let count = reset(g)
            assert count == initial
            left = 5
            score = 0
            hit = 0u64
          }
        }
        if e[0] == 1025u32 && (e[4] & 255u32) == 1u32 && left > 0 && score < 70 {
          let x = (e[5] as i64)/2
          let y = (e[6] as i64)/2
          if y >= 36 && y < 234 && x < 480 {
            let t = now_ns()
            let standing = cut(g,q,x,y)
            cutting = cutting+(now_ns()-t)
            score = (initial-standing)*100/initial
            left = left-1
            hit = start
            hx = x
            hy = y
          }
        }
      }
      debt = debt+(start-last)
      last = start
      if debt > 50000000u64 { debt = 50000000u64 }
      let t0 = now_ns()
      while debt >= 4166667u64 {
        fall(g,tick)
        tick = tick+1usize
        steps = steps+1u64
        debt = debt-4166667u64
      }
      cost = cost+cutting+(now_ns()-t0)
      for i in 0usize..129600usize {
        p[i] = sky[i]
        if g[i] != 0u32 { p[i] = g[i] & 0xffffffu32 }
      }
      let buttons = SDL_GetMouseState(&mouse[0] as *mut i32,&mouse[1] as *mut i32)
      let mut mx = (mouse[0] as i64)/2
      let mut my = (mouse[1] as i64)/2
      if test {
        mx = 96
        my = 216
        if frame >= 65 { mx = 380 }
        if frame >= 127 { mx = 206 }
        if frame >= 173 { mx = 254 }
      }
      if my >= 36 && my < 234 && score < 70 && left > 0 {
        ring(p,mx,my,35,0x162131u32)
        ring(p,mx,my,34,0xfff3cdu32)
        boxfill(p,mx-4,my,9,1,0xfff3cdu32)
        boxfill(p,mx,my-4,1,9,0xfff3cdu32)
      }
      if hit != 0u64 && start-hit < 220000000u64 {
        let age = ((start-hit)/5000000u64) as i64
        ring(p,hx,hy,age+5,0xffea91u32)
        for j in 0usize..54usize {
          let k = j as i64
          let x = hx+(k*37%53-26)*age/16
          let y = hy-(k*k%47)*age/12+age*age/16
          if y >= 37 && y < 232 { boxfill(p,x,y,2,2,0xffe98au32) }
        }
      }
      hud(p,fps,sim,rate,score,left,capped)
      assert SDL_UpdateTexture(tex,0u64,&p[0] as *mut u32,1920i32) == 0i32
      assert SDL_RenderCopy(ren,tex,0u64,0u64) == 0i32
      SDL_RenderPresent(ren)
      if test {
        if frame == 45 { assert score == 0 && fps > 0 && rate > 0 }
        if frame == 100 { assert score > 0 && left == 4 }
        if frame == 266 { assert score >= 70 && left == 1 }
        if frame == 281 { assert score == 0 && left == 5 }
        if frame == 300 { assert score == 0 && left == 0 && !capped }
        if frame%4 == 1 { capture(p,rgb) }
        assert frame <= 310
      }
      frame = frame+1
      samples = samples+1u64
      let spent = now_ns()-start
      if capped && spent < 8333333u64 { SDL_Delay(((8333333u64-spent+999999u64)/1000000u64) as u32) }
    }
    if test { assert frame == 311 && capped }
    SDL_Quit()
  }
  0
}
