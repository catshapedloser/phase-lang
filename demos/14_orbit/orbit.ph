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
  fn SDL_Quit();
}

// Julia escape time. Binary fractions keep the sampling grid exact.
fn escape(i: usize, a: f64, b: f64, scale: f64) -> u32 {
  let mut x = ((i % 768usize) as f64 - 384.0) * scale
  let mut y = ((i / 768usize) as f64 - 216.0) * scale
  let mut n = 0u32
  while n < 192u32 {
    let xx = x*x
    let yy = y*y
    if xx+yy > 4.0 { break }
    y = (x+x)*y+b
    x = xx-yy+a
    n = n+1u32
  }
  n
}

fn bench(buf: &mut [u32], verify: bool, parallel: bool) {
  region tmp {
    let counts = alloc<u8>(331776) in tmp
    for pass in 0usize..6usize {
      let mut total = 0u64
      let mut hash = 0u64
      for k in 0usize..8usize {
        let a = -0.82 + (k as f64)*0.0078125
        let start = now_ns()
        if parallel {
          par for i in 0usize..331776usize {
            buf[i] = escape(i,a,0.15625,0.00390625)
          }
        } else {
          for i in 0usize..331776usize {
            buf[i] = escape(i,a,0.15625,0.00390625)
          }
        }
        total = total + (now_ns()-start)
        for j in 0usize..331776usize {
          hash = hash + (buf[j] as u64)*((j as u64)+1u64)
          if verify { counts[j] = buf[j] as u8 }
        }
        if verify { let sent = write_stdout_bytes(counts) }
      }
      if verify { return }
      print_i64(total as i64)
      print_i64(hash as i64)
    }
  }
}

fn ink(n: u32) -> u32 {
  if n == 192u32 { return 0x090e18u32 }
  if n < 16u32 { return 0x081124u32 + n*0x030b0au32 }
  let t = (n-16u32)%48u32
  if t < 12u32 { return 0x35c0c0u32 + t*0x100400u32 }
  if t < 24u32 { return 0xf5f0c0u32 - (t-12u32)*0x000b0cu32 }
  if t < 36u32 { return 0xf56c30u32 - (t-24u32)*0x130703u32 }
  0x11200cu32 + (t-36u32)*0x030d0fu32
}

fn main() -> i64 {
  region r {
    let buf = alloc<u32>(331776) in r
    let argc = cli_arg_count()
    let arg = alloc<u8>(64) in r
    let mut mode = 0u8
    if argc > 1i64 {
      let length = cli_arg_bytes(1usize,arg)
      assert length == 2i64 && arg[0] == 45u8
      mode = arg[1]
      assert mode == 98u8 || mode == 118u8 || mode == 112u8 || mode == 109u8 || mode == 119u8
    }
    // -m and -w are parallel equivalents of -b and -v.
    // -b times the serial kernel, -v exports counts, -p streams a preview.
    if mode != 0u8 && mode != 112u8 {
      bench(buf,mode == 118u8 || mode == 119u8,mode == 109u8 || mode == 119u8)
    } else {
      let handles = alloc<u64>(2) in r
      let event = alloc<u32>(32) in r
      let mouse = alloc<i32>(2) in r
      let rgb = alloc<u8>(995328) in r
      let mut flags = 4u32
      if mode == 112u8 { flags = 8u32 }
      assert SDL_Init(32u32) == 0i32
      assert SDL_CreateWindowAndRenderer(768i32,432i32,flags,&handles[0] as *mut u64,&handles[1] as *mut u64) == 0i32
      let ren = handles[1]
      let tex = SDL_CreateTexture(ren,372645892u32,1i32,768i32,432i32)
      assert tex != 0u64
      let mut frame = 0usize
      let mut a = -0.8
      let mut b = 0.15625
      let mut scale = 0.00390625
      let mut running = true
      while running {
        while SDL_PollEvent(&event[0] as *mut u32) > 0i32 {
          if event[0] == 256u32 { running = false }
          if event[0] == 768u32 {
            if event[5] == 27u32 { running = false }
          }
        }
        let mut buttons = SDL_GetMouseState(&mouse[0] as *mut i32,&mouse[1] as *mut i32)
        // Replay a drag through the same controls for the headless preview.
        if mode == 112u8 {
          mouse[0] = 384i32 + (frame as i32)*2i32
          mouse[1] = 216i32
          buttons = 1u32
        }
        if buttons == 1u32 {
          a = -0.8 + ((mouse[0] as f64)-384.0)*0.0005
          b = 0.15625 + ((mouse[1] as f64)-216.0)*0.001
        }
        if buttons == 4u32 {
          if scale > 0.0001 { scale = scale*0.96 }
        } else { scale = 0.00390625 }
        if mode == 0u8 { SDL_Delay(12u32) }
        par for i in 0usize..331776usize {
          buf[i] = ink(escape(i,a,b,scale))
        }
        assert SDL_UpdateTexture(tex,0u64,&buf[0] as *mut u32,3072i32) == 0i32
        assert SDL_RenderCopy(ren,tex,0u64,0u64) == 0i32
        SDL_RenderPresent(ren)
        if mode == 112u8 {
          for p in 0usize..331776usize {
            rgb[p*3usize] = (buf[p] >> 16u32) as u8
            rgb[p*3usize+1usize] = (buf[p] >> 8u32) as u8
            rgb[p*3usize+2usize] = buf[p] as u8
          }
          let wrote = write_stdout_bytes(rgb)
          if frame == 23usize { running = false }
        }
        frame = frame+1usize
      }
      SDL_Quit()
    }
  }
  0
}
