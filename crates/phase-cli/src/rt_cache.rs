//! Content-hashed persistent object cache for the compiled Phase C runtime (`phase_rt.c`).
//!
//! Avoids recompiling `runtime/phase_rt.c` on every `phasec build` / `phasec run` / `phasec test`
//! invocation while staying 100% sound under source, header, compiler, or flag changes and
//! race-free under concurrent builds (atomic same-directory temp file + `rename(2)`).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use phase_codegen::Target;

const CACHE_SCHEMA_VERSION: &str = "phase_rt_cache_v1";

/// Pure-Rust FIPS 180-4 SHA-256 hasher (zero external crate dependencies).
pub(crate) struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    pub(crate) fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c,
                0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    pub(crate) fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub(crate) fn update_field(&mut self, tag: &str, bytes: &[u8]) {
        self.update(&(tag.len() as u64).to_le_bytes());
        self.update(tag.as_bytes());
        self.update(&(bytes.len() as u64).to_le_bytes());
        self.update(bytes);
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, chunk) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }

    pub(crate) fn finalize_hex(mut self) -> String {
        let total_bits = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let block = self.buf;
            self.compress(&block);
            self.buf = [0u8; 64];
            self.buf_len = 0;
        } else {
            for b in &mut self.buf[self.buf_len..56] {
                *b = 0;
            }
        }
        self.buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = String::with_capacity(64);
        for word in self.state {
            use std::fmt::Write;
            let _ = write!(&mut out, "{word:08x}");
        }
        out
    }
}

/// Returns the clang compile flags for compiling `runtime/phase_rt.c` into an object file.
///
/// Matches `phase-codegen`'s optimization and sanitizer configuration across macOS ARM64 and
/// Linux x86_64.
pub(crate) fn clang_rt_compile_flags(opt_level: u8, sanitize: bool) -> Vec<String> {
    let mut flags = Vec::new();
    if sanitize {
        flags.push("-O1".to_string());
        flags.push("-g".to_string());
        flags.push("-fsanitize=address,undefined".to_string());
    } else {
        let clamped = opt_level.min(3);
        flags.push(format!("-O{clamped}"));
        if clamped >= 2 {
            if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
                flags.push("-mcpu=native".to_string());
            } else {
                flags.push("-march=native".to_string());
            }
        }
    }
    flags.push("-Wno-override-module".to_string());
    flags
}

fn resolve_executable_on_path(bin_name: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let candidate = dir.join(bin_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn hash_file_identity(hasher: &mut Sha256, label: &str, path: &Path) {
    hasher.update_field(label, path.to_string_lossy().as_bytes());
    if let Ok(meta) = fs::metadata(path) {
        hasher.update_field("len", &meta.len().to_le_bytes());
        if let Ok(mtime) = meta.modified() {
            if let Ok(dur) = mtime.duration_since(UNIX_EPOCH) {
                hasher.update_field("mtime_s", &dur.as_secs().to_le_bytes());
                hasher.update_field("mtime_ns", &dur.subsec_nanos().to_le_bytes());
            }
        }
        // If clang on PATH is a small wrapper/shim script, hash its exact contents so
        // edits to the shim immediately invalidate the cache without spawning a subprocess.
        if meta.len() <= 8192 {
            if let Ok(bytes) = fs::read(path) {
                hasher.update_field("shim_bytes", &bytes);
            }
        }
    }
}

fn resolve_runtime_c_path() -> Option<PathBuf> {
    if let Some(override_path) = env::var_os("PHASE_RUNTIME_C") {
        let p = PathBuf::from(override_path);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(cwd) = env::current_dir() {
        for ancestor in cwd.ancestors() {
            let candidate = ancestor.join("runtime").join("phase_rt.c");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    if let Ok(exe) = env::current_exe() {
        for ancestor in exe.ancestors() {
            let candidate = ancestor.join("runtime").join("phase_rt.c");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    let manifest_fallback = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("runtime")
        .join("phase_rt.c");
    if manifest_fallback.is_file() {
        return Some(manifest_fallback);
    }
    None
}

fn resolve_cache_dir() -> Option<PathBuf> {
    if let Ok(v) = env::var("PHASE_NO_RT_CACHE") {
        let trimmed = v.trim();
        if trimmed == "1" || trimmed.eq_ignore_ascii_case("true") {
            return None;
        }
    }
    if let Ok(dir) = env::var("PHASE_RT_CACHE_DIR") {
        let trimmed = dir.trim();
        if trimmed.is_empty()
            || trimmed == "0"
            || trimmed.eq_ignore_ascii_case("off")
            || trimmed.eq_ignore_ascii_case("disable")
        {
            return None;
        }
        return Some(PathBuf::from(trimmed));
    }
    if let Some(xdg) = env::var_os("XDG_CACHE_HOME") {
        if !xdg.is_empty() {
            let p = PathBuf::from(xdg).join("phase").join("rt_cache");
            if fs::create_dir_all(&p).is_ok() {
                return Some(p);
            }
        }
    }
    if let Some(home) = env::var_os("HOME") {
        if !home.is_empty() {
            let p = PathBuf::from(home)
                .join(".cache")
                .join("phase")
                .join("rt_cache");
            if fs::create_dir_all(&p).is_ok() {
                return Some(p);
            }
        }
    }
    Some(env::temp_dir().join("phase_rt_cache"))
}

fn collect_runtime_source_files(runtime_dir: &Path) -> Option<Vec<PathBuf>> {
    let entries = fs::read_dir(runtime_dir).ok()?;
    let mut files = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        if ext == "c" || ext == "h" {
            files.push(path);
        }
    }
    files.sort();
    Some(files)
}

pub(crate) fn compute_cache_key(
    compiler_path: &Path,
    target: Target,
    flags: &[String],
    runtime_c_path: &Path,
) -> Option<String> {
    let runtime_dir = runtime_c_path.parent()?;
    let source_files = collect_runtime_source_files(runtime_dir)?;
    if source_files.is_empty() {
        return None;
    }

    let mut hasher = Sha256::new();
    hasher.update_field("schema", CACHE_SCHEMA_VERSION.as_bytes());
    hasher.update_field("host_os", env::consts::OS.as_bytes());
    hasher.update_field("host_arch", env::consts::ARCH.as_bytes());
    hasher.update_field("target", format!("{target:?}").as_bytes());

    hash_file_identity(&mut hasher, "compiler", compiler_path);
    if let Ok(canon) = fs::canonicalize(compiler_path) {
        if canon != compiler_path {
            hash_file_identity(&mut hasher, "compiler_canon", &canon);
        }
    }

    for flag in flags {
        hasher.update_field("flag", flag.as_bytes());
    }

    hasher.update_field(
        "rt_entry",
        runtime_c_path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .as_bytes(),
    );

    for src in source_files {
        let name = src
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let bytes = fs::read(&src).ok()?;
        hasher.update_field("src_name", name.as_bytes());
        hasher.update_field("src_bytes", &bytes);
    }

    Some(hasher.finalize_hex())
}

/// Core implementation parameterized by compiler, runtime_c_path, and cache_dir for deterministic
/// unit testing as well as production CLI use.
pub(crate) fn get_or_compile_runtime_object_in(
    compiler_path: &Path,
    runtime_c_path: &Path,
    cache_dir: &Path,
    target: Target,
    opt_level: u8,
    sanitize: bool,
) -> Option<PathBuf> {
    let flags = clang_rt_compile_flags(opt_level, sanitize);
    let key = compute_cache_key(compiler_path, target, &flags, runtime_c_path)?;
    let cached_obj = cache_dir.join(format!("phase_rt_{key}.o"));

    if let Ok(meta) = fs::metadata(&cached_obj) {
        if meta.is_file() && meta.len() > 0 {
            return Some(cached_obj);
        }
    }

    fs::create_dir_all(cache_dir).ok()?;

    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_obj = cache_dir.join(format!(".phase_rt_{key}.{pid}.{nanos}.tmp.o"));

    let runtime_dir = runtime_c_path.parent()?;
    let mut cmd = Command::new(compiler_path);
    cmd.arg("-c");
    for flag in &flags {
        cmd.arg(flag);
    }
    cmd.arg("-I")
        .arg(runtime_dir)
        .arg(runtime_c_path)
        .arg("-o")
        .arg(&tmp_obj);

    let output = cmd.output().ok()?;
    if !output.status.success() {
        let _ = fs::remove_file(&tmp_obj);
        return None;
    }

    // Atomic same-directory rename so concurrent `phasec` processes never observe partial objects.
    if fs::rename(&tmp_obj, &cached_obj).is_err() {
        let _ = fs::remove_file(&tmp_obj);
        if cached_obj.is_file() {
            return Some(cached_obj);
        }
        return None;
    }

    Some(cached_obj)
}

/// Returns a precompiled, content-hashed `phase_rt_<hash>.o` path when caching is applicable,
/// or `None` to fall back cleanly to `phase-codegen`'s default `runtime/phase_rt.c` compilation.
pub fn cached_runtime_object(
    target: Target,
    opt_level: u8,
    sanitize: bool,
    extra_c_sources_empty: bool,
) -> Option<PathBuf> {
    if !extra_c_sources_empty {
        return None;
    }
    if matches!(target, Target::Wasm32 | Target::Nvptx64) {
        return None;
    }

    let cache_dir = resolve_cache_dir()?;
    let runtime_c_path = resolve_runtime_c_path()?;
    let compiler_path = resolve_executable_on_path("clang")?;

    get_or_compile_runtime_object_in(
        &compiler_path,
        &runtime_c_path,
        &cache_dir,
        target,
        opt_level,
        sanitize,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn sha256_matches_fips_vectors() {
        let h_empty = Sha256::new().finalize_hex();
        assert_eq!(
            h_empty,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );

        let mut h_abc = Sha256::new();
        h_abc.update(b"abc");
        assert_eq!(
            h_abc.finalize_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[cfg(unix)]
    fn make_counting_compiler(dir: &Path, count_file: &Path) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;

        let script = dir.join("fake_clang.sh");
        let body = format!(
            "#!/bin/sh\n\
             echo x >> \"{}\"\n\
             out=\"\"\n\
             while [ $# -gt 0 ]; do\n\
               if [ \"$1\" = \"-o\" ]; then\n\
                 shift\n\
                 out=\"$1\"\n\
               fi\n\
               shift\n\
             done\n\
             printf 'FAKE_OBJ_PAYLOAD' > \"$out\"\n",
            count_file.display()
        );
        fs::write(&script, body).expect("write fake clang");
        let mut perms = fs::metadata(&script).expect("meta").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&script, perms).expect("chmod");
        script
    }

    #[test]
    #[cfg(unix)]
    fn cache_hit_and_invalidation_on_source_header_and_flags() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let rt_dir = tmp.path().join("runtime");
        let cache_dir = tmp.path().join("cache");
        let count_file = tmp.path().join("compile_count.txt");
        fs::create_dir_all(&rt_dir).expect("mkdir rt");

        let rt_c = rt_dir.join("phase_rt.c");
        let rt_h = rt_dir.join("phase_rt.h");
        fs::write(&rt_h, "#define PHASE_VER 1\n").expect("write h");
        fs::write(&rt_c, "#include \"phase_rt.h\"\nint rt_fn(void) { return PHASE_VER; }\n")
            .expect("write c");

        let fake_clang = make_counting_compiler(tmp.path(), &count_file);

        // 1. Cold miss -> compiles once.
        let obj1 = get_or_compile_runtime_object_in(
            &fake_clang,
            &rt_c,
            &cache_dir,
            Target::NativeArm64,
            2,
            false,
        )
        .expect("cold compile");
        assert!(obj1.is_file());
        assert_eq!(fs::read_to_string(&count_file).unwrap().lines().count(), 1);

        // 2. Warm hit -> zero recompilation, exact same path.
        let obj2 = get_or_compile_runtime_object_in(
            &fake_clang,
            &rt_c,
            &cache_dir,
            Target::NativeArm64,
            2,
            false,
        )
        .expect("warm hit");
        assert_eq!(obj1, obj2);
        assert_eq!(fs::read_to_string(&count_file).unwrap().lines().count(), 1);

        // 3. Flag change (opt_level 2 -> 3) -> invalidates and recompiles.
        let obj3 = get_or_compile_runtime_object_in(
            &fake_clang,
            &rt_c,
            &cache_dir,
            Target::NativeArm64,
            3,
            false,
        )
        .expect("opt3 compile");
        assert_ne!(obj1, obj3);
        assert_eq!(fs::read_to_string(&count_file).unwrap().lines().count(), 2);

        // 4. Header edit -> invalidates even with same opt_level=2.
        fs::write(&rt_h, "#define PHASE_VER 2\n").expect("edit h");
        let obj4 = get_or_compile_runtime_object_in(
            &fake_clang,
            &rt_c,
            &cache_dir,
            Target::NativeArm64,
            2,
            false,
        )
        .expect("header invalidation");
        assert_ne!(obj1, obj4);
        assert_eq!(fs::read_to_string(&count_file).unwrap().lines().count(), 3);

        // 5. C source edit -> invalidates again.
        fs::write(&rt_c, "#include \"phase_rt.h\"\nint rt_fn(void) { return PHASE_VER + 1; }\n")
            .expect("edit c");
        let obj5 = get_or_compile_runtime_object_in(
            &fake_clang,
            &rt_c,
            &cache_dir,
            Target::NativeArm64,
            2,
            false,
        )
        .expect("source invalidation");
        assert_ne!(obj4, obj5);
        assert_eq!(fs::read_to_string(&count_file).unwrap().lines().count(), 4);
    }

    #[test]
    #[cfg(unix)]
    fn concurrent_cold_cache_builds_are_race_free() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let rt_dir = tmp.path().join("runtime");
        let cache_dir = Arc::new(tmp.path().join("cache"));
        let count_file = tmp.path().join("compile_count.txt");
        fs::create_dir_all(&rt_dir).expect("mkdir rt");

        let rt_c = Arc::new(rt_dir.join("phase_rt.c"));
        fs::write(&*rt_c, "int rt_fn(void) { return 7; }\n").expect("write c");
        let fake_clang = Arc::new(make_counting_compiler(tmp.path(), &count_file));

        let mut handles = Vec::new();
        for _ in 0..4 {
            let clang = Arc::clone(&fake_clang);
            let c_path = Arc::clone(&rt_c);
            let c_dir = Arc::clone(&cache_dir);
            handles.push(thread::spawn(move || {
                get_or_compile_runtime_object_in(
                    &clang,
                    &c_path,
                    &c_dir,
                    Target::NativeArm64,
                    2,
                    false,
                )
                .expect("concurrent compile")
            }));
        }

        let results: Vec<PathBuf> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        for p in &results {
            assert_eq!(p, &results[0]);
            assert_eq!(fs::read(p).unwrap(), b"FAKE_OBJ_PAYLOAD");
        }

        // Verify no stray .tmp.o files remain in cache_dir.
        let leftover_temps: Vec<_> = fs::read_dir(&*cache_dir)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(leftover_temps.is_empty(), "leftover temp files: {leftover_temps:?}");
    }
}
