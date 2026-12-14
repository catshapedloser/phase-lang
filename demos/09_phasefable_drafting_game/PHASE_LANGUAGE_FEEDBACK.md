# Phase Language Feedback Loop (`phasec 0.1.0`)

Empirical friction points, compiler bugs, and ergonomic gaps directly observed while building `PhaseFable-5.2` (v1/v2/v3 Turbo) and `09_phasefable_drafting_game` in 100% pure native Phase (`.ph`, zero `extern "C"`):

1. **Compiler Bug — `prng_u64` passes `phasec check` but fails `phasec build` codegen**:
   - `phasec check` type-checks `prng_u64(seed, iter)` cleanly, but `phasec build` aborts with `error: undefined symbol in codegen: variable prng_u64`.
   - **Workaround**: Use `(prng_f64(seed, iter) * 65536.0f64) as u64`.
   - **Fix**: Wire `prng_u64` lowering in `phase-codegen/src/emit.rs` to `phase_prng_tls_u64` / `phase_splitmix64`.

2. **Codegen Bug — Multiplication inside `requires` clauses**:
   - `requires x.len >= seq * dim` causes clang LLVM IR failure: `error: '%req_mul_ovf_41' is not a basic block`.
   - **Fix**: Ensure `phase-codegen` emits unique basic-block labels for overflow checks inside `requires` preconditions.

3. **No `fopen` / `fread` / `fwrite` / `argv` / `stdin` Builtins**:
   - `phasec 0.1.0` only exposes `write_ppm(path, w, h, rgb)` for disk output and has no file-read, binary-write, or CLI `argv`/`stdin` builtins.
   - **Impact**: Pure `.ph` programs cannot load `.phbin` checkpoints from disk or accept CLI `--effort` flags without `extern "C"`.
   - **Fix**: Add safe region-scoped `fs_read_bytes`, `fs_write_bytes`, and `cli_arg(i)` builtins.

4. **No Dynamic String Construction / Subslice Range Syntax**:
   - `write_ppm(path, ...)` requires a `str` literal; `&mut buf[a..b]` fails typechecking (`expected Slice, got MutRef { region: Some(..), inner: Float }`).
   - **Impact**: Required explicit `(buf, offset)` parameters throughout neural kernels and fixed literal paths for video keyframes.
   - **Fix**: Support `&buf[a..b]` / `&mut buf[a..b]` subslice expressions and `str` formatting into region `alloc<u8>` buffers.

5. **Return-Type Consistency in Runtime Builtins**:
   - `mpo_forward` returns `i32` while `mpo_backward_adamw` returns `f64` (loss). Documenting exact builtin return types in `phasec agent-spec` prevents trial-and-error.
