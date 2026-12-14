# Phase Language & Compiler Feedback — 3D GameDev & Tri-Teacher ML (Demo 10)

Observed during building `PhaseFable-5.2 v4` (Tri-Teacher Distilled) and `PhaseDrift 3D` (`phasedrift_neo_touge.ph`, `phasedrift_alpine_ice.ph`, `phasedrift_cyber_skyway.ph`, `phasedrift_video_render.ph`) on `phasec 0.1.0` (Apple M5 Pro).

## 1. Missing Trig & Math Builtins for 3D Physics / Rendering
- **`atan` / `atan2` unbound**: `phasec check` rejects `atan(...)` with `[E_UNBOUND_VAR]`. For Pacejka Magic-Formula tire slip (`atan(vy / vx)`) and 3D camera/steering angles, we implemented a pure-Phase rational `atan_f64` approximation. Native `atan`, `atan2`, `tan`, and `floor` / `ceil` builtins mapped to `libm` would eliminate boilerplate.
- **`pow` & `prng_u64` pass `check` but fail `build`**: Both symbols pass typechecking (`phasec check`) yet fail at link time (`undefined symbol`). Workaround: `exp(y * log(x))` and `(prng_f64(seed, iter) * 65536.0f64) as u64`.

## 2. `par for` Alias Analysis (`[E_PAR_ALIAS]`) on Interleaved RGB Buffers
- Writing `rgb[idx]`, `rgb[idx + 1usize]`, `rgb[idx + 2usize]` inside `par for py in 0usize..rh` triggers `[E_PAR_ALIAS]` ("not provably injective in loop variable `py` / writes at multiple distinct index expressions"), even though `idx = (py * rw + px) * 3usize` is disjoint across `py` rows.
- Allowing row-strided `par for` proofs (e.g., `rgb[(py * w + px) * 3 + c]` when `c < 3` and `px < w`) or a native `u32` packed-pixel framebuffer would unlock multi-core `par for` scanline & Z-buffer rasterization directly in Phase.

## 3. String Escaping & Array-to-Slice Coercion
- **No `\"` escape in string literals**: `\"` inside `"..."` causes a lexer error (`unexpected character '\'`), complicating self-hosting / AST-to-`.ph` code emitters.
- **No `print_f64` trailing `.0` guarantee**: `print_f64(6.0f64)` prints `6` (parsed as `Int(64)` if emitted into generated `.ph` code!).
- **Fixed-size array `[u8; N]` -> `&[u8]`**: Passing `hdr` directly to `s: &[u8]` fails (`expected Ref<Slice<UInt(8)>>, got Array<UInt(8), N>`), requiring `&hdr`.

## 4. Video & Streaming I/O
- **`write_stdout_bytes(&[u8])` / `write_ppm_fd(fd, ...)`**: Currently `write_ppm(path: str, ...)` requires a compile-time `str` literal and cannot stream raw RGB24 to `stdout` for `rgb2mp4`, forcing per-frame `write_ppm` files. Adding `write_stdout_bytes(&[u8])` would let Phase pipe 60 FPS `1280x720` video directly into `rgb2mp4` with zero disk I/O!
