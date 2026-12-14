use std::process::Command;

use phase_codegen::{CompileOptions, Target, compile_to_executable, emit_llvm_ir_with_options};
use phase_hir::check_program;
use phase_lexer::tokenize;
use phase_parser::parse_program;

fn compile_and_run_status(
    src: &str,
    opt_level: u8,
    sanitize: bool,
    name: &str,
) -> (String, std::process::Output) {
    let toks = tokenize(0, src).expect("tokenize");
    let prog = parse_program(&toks).expect("parse");
    let hir = check_program(&prog).expect("hir check");
    let ir = emit_llvm_ir_with_options(
        &prog,
        &hir,
        Target::NativeArm64,
        &format!("{name}.ph"),
        sanitize,
        opt_level,
    )
    .expect("emit llvm ir");

    let tmp = tempfile::tempdir().expect("tempdir");
    let bin = tmp.path().join(name);
    let opts = CompileOptions {
        target: Target::NativeArm64,
        opt_level,
        sanitize,
        emit_obj: false,
        runtime_c_path: None,
        extra_c_sources: Vec::new(),
    };
    compile_to_executable(&ir, &opts, &bin).expect("compile_to_executable");

    let mut cmd = Command::new(&bin);
    if sanitize {
        cmd.env("ASAN_OPTIONS", "symbolize=0:detect_leaks=0");
    }
    let out = cmd.output().expect("run binary");
    (ir, out)
}

#[test]
fn test_v25a_all_24_re_builtins_native_zero_extern() {
    let src = r#"
#orig_addr(0x140001200)
#orig_sym("sub_140001200")
pub fn mix_re(a: u32, b: u32) -> u32 {
    let s1: u32 = wrapping_add(a, b)
    let s2: u32 = wrapping_sub(s1, 3u32)
    let s3: u32 = wrapping_mul(s2, 2654435761u32)
    let r1: u32 = rotl32(s3, 13u32)
    let r2: u32 = rotr32(r1, 5u32)
    bswap32(r2)
}

pub fn main() {
    // 1. wrapping_add/sub/mul on u32, i32, u64, i64 (exact wraparound, zero UB)
    let w_u32_add: u32 = wrapping_add(4294967295u32, 1u32)
    let w_u32_sub: u32 = wrapping_sub(0u32, 1u32)
    let w_u32_mul: u32 = wrapping_mul(65536u32, 65536u32)
    assert(w_u32_add == 0u32)
    assert(w_u32_sub == 4294967295u32)
    assert(w_u32_mul == 0u32)

    let w_i32_add: i32 = wrapping_add(2147483647i32, 1i32)
    let w_i32_sub: i32 = wrapping_sub(w_i32_add, 1i32)
    let w_i32_mul: i32 = wrapping_mul(100000i32, 100000i32)
    assert(w_i32_add == -2147483648i32)
    assert(w_i32_sub == 2147483647i32)
    assert(w_i32_mul == 1410065408i32)

    let w_u64_add: u64 = wrapping_add(18446744073709551615u64, 5u64)
    let w_u64_sub: u64 = wrapping_sub(2u64, 5u64)
    let w_u64_mul: u64 = wrapping_mul(4294967296u64, 4294967296u64)
    assert(w_u64_add == 4u64)
    assert(w_u64_sub == 18446744073709551613u64)
    assert(w_u64_mul == 0u64)

    let w_i64_add: i64 = wrapping_add(9223372036854775807i64, 1i64)
    let w_i64_sub: i64 = wrapping_sub(w_i64_add, 1i64)
    let w_i64_mul: i64 = wrapping_mul(3037000500i64, 3037000500i64)
    assert(w_i64_sub == 9223372036854775807i64)
    assert(w_i64_mul != 0i64)

    // 2. rotl/rotr 32 & 64 (including shift >= width)
    assert(rotl32(0x12345678u32, 8u32) == 0x34567812u32)
    assert(rotr32(0x12345678u32, 8u32) == 0x78123456u32)
    assert(rotl32(0x12345678u32, 40u32) == 0x34567812u32)
    assert(rotl64(0x0123456789ABCDEFu64, 16u32) == 0x456789ABCDEF0123u64)
    assert(rotr64(0x0123456789ABCDEFu64, 16u32) == 0xCDEF0123456789ABu64)

    // 3. bswap 16 / 32 / 64
    assert(bswap16(0x1234u16) == 0x3412u16)
    assert(bswap32(0x12345678u32) == 0x78563412u32)
    assert(bswap64(0x0123456789ABCDEFu64) == 0xEFCDAB8967452301u64)

    // 4. clz / ctz / popcnt 32 & 64 (including 0 boundary!)
    assert(clz32(0u32) == 32u32)
    assert(ctz32(0u32) == 32u32)
    assert(clz32(0x00800000u32) == 8u32)
    assert(ctz32(0x00800000u32) == 23u32)
    assert(popcnt32(0xF0F055AAu32) == 16u32)
    assert(clz64(0u64) == 64u64)
    assert(ctz64(0u64) == 64u64)
    assert(clz64(1u64) == 63u64)
    assert(ctz64(8u64) == 3u64)
    assert(popcnt64(0xFFFF0000FFFF0000u64) == 32u64)

    // 5. bitcast f32<->u32, f64<->u64 (exact IEEE-754 bits)
    let bits32: u32 = bitcast_f32_u32(1.5f32)
    assert(bits32 == 0x3FC00000u32)
    let f32_back: f32 = bitcast_u32_f32(0xBF800000u32)
    assert(f32_back == -1.0f32)
    let bits64: u64 = bitcast_f64_u64(-2.0)
    assert(bits64 == 0xC000000000000000u64)
    let f64_back: f64 = bitcast_u64_f64(0x3FF8000000000000u64)
    assert(f64_back == 1.5)

    // 6. load_le32 / load_be32 / store_le32 / store_be32 (aligned + unaligned)
    region r {
        let mut buf = alloc<u8>(12) in r
        for i in 0..12 {
            buf[i] = 0u8
        }
        store_le32(buf, 0usize, 0x11223344u32)
        store_be32(buf, 5usize, 0xAABBCCDDu32)
        assert(buf[0] == 0x44u8)
        assert(buf[1] == 0x33u8)
        assert(buf[2] == 0x22u8)
        assert(buf[3] == 0x11u8)
        assert(buf[5] == 0xAAu8)
        assert(buf[6] == 0xBBu8)
        assert(buf[7] == 0xCCu8)
        assert(buf[8] == 0xDDu8)
        assert(load_le32(buf, 0usize) == 0x11223344u32)
        assert(load_be32(buf, 0usize) == 0x44332211u32)
        assert(load_be32(buf, 5usize) == 0xAABBCCDDu32)
        assert(load_le32(buf, 5usize) == 0xDDCCBBAAu32)
        // Unaligned middle read at offset 1: bytes [0x33, 0x22, 0x11, 0x00]
        assert(load_le32(buf, 1usize) == 0x00112233u32)
    }

    print_i64(mix_re(12345u32, 67890u32) as i64)
}
"#;
    let (ir, out) = compile_and_run_status(src, 2, true, "re_all24");
    assert!(
        out.status.success(),
        "re_all24 failed under ASan+UBSan: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    // Verify direct LLVM intrinsics (zero extern "C" wrapper calls for RE primitives)
    for intr in [
        "@llvm.fshl.i32",
        "@llvm.fshr.i32",
        "@llvm.fshl.i64",
        "@llvm.fshr.i64",
        "@llvm.bswap.i16",
        "@llvm.bswap.i32",
        "@llvm.bswap.i64",
        "@llvm.ctlz.i32",
        "@llvm.cttz.i32",
        "@llvm.ctlz.i64",
        "@llvm.cttz.i64",
        "@llvm.ctpop.i32",
        "@llvm.ctpop.i64",
    ] {
        assert!(ir.contains(intr), "expected LLVM intrinsic {intr} in IR");
    }
    assert!(ir.contains("bitcast float "), "expected bitcast float in IR");
    assert!(ir.contains("bitcast double "), "expected bitcast double in IR");
    assert!(ir.contains("load i32, ptr "), "expected direct i32 load in IR");
    assert!(ir.contains("store i32 "), "expected direct i32 store in IR");
}

#[test]
fn test_v25a_load_le32_oob_traps_cleanly() {
    let src = r#"
pub fn main() {
    region r {
        let mut buf = alloc<u8>(6) in r
        // Offset 3 with len 6 needs bytes 3..7 -> OOB!
        let v: u32 = load_le32(buf, 3usize)
        print_i64(v as i64)
    }
}
"#;
    let (_ir, out) = compile_and_run_status(src, 1, false, "re_oob");
    assert!(
        !out.status.success(),
        "expected OOB trap for load_le32(len=6, off=3), got exit 0"
    );
}

#[test]
fn test_v25a_packed_and_explicit_offset_struct_layout() {
    let src = r#"
#repr(C)
#packed
pub copy struct PackedHeader {
    tag: u8,
    magic: u32,
    ver: u16,
}

#repr(C)
pub copy struct ReGameEntity {
    #offset(0)
    id: u32,
    #offset(16)
    hp: f32,
    #offset(32)
    flags: u64,
}

pub fn main() {
    let mut p: PackedHeader = PackedHeader(0x7Fu8, 0xDEADBEEFu32, 0x1234u16)
    p.magic = wrapping_add(p.magic, 1u32)
    assert(p.tag == 0x7Fu8)
    assert(p.magic == 0xDEADBEF0u32)
    assert(p.ver == 0x1234u16)

    let mut e: ReGameEntity = ReGameEntity(42u32, 99.5f32, 0xCAFEBABE00000001u64)
    e.hp = 100.0f32
    assert(e.id == 42u32)
    assert(e.hp == 100.0f32)
    assert(e.flags == 0xCAFEBABE00000001u64)

    // Verify exact byte offsets via raw pointer arithmetic in unsafe
    unsafe {
        let base_p: usize = (&p as *PackedHeader) as usize
        let magic_p: usize = (&p.magic as *u32) as usize
        let ver_p: usize = (&p.ver as *u16) as usize
        assert(magic_p - base_p == 1usize)
        assert(ver_p - base_p == 5usize)

        let base_e: usize = (&e as *ReGameEntity) as usize
        let hp_e: usize = (&e.hp as *f32) as usize
        let flags_e: usize = (&e.flags as *u64) as usize
        assert(hp_e - base_e == 16usize)
        assert(flags_e - base_e == 32usize)
        print_i64((flags_e - base_e) as i64)
    }
}
"#;
    let (ir, out) = compile_and_run_status(src, 2, true, "re_layout");
    assert!(
        out.status.success(),
        "re_layout failed under ASan+UBSan:\nstderr: {}\nstdout: {}",
        String::from_utf8_lossy(&out.stderr),
        String::from_utf8_lossy(&out.stdout),
    );
    assert!(
        ir.contains("%struct.PackedHeader = type <{ i8, i32, i16 }>"),
        "expected packed LLVM struct type, got IR:\n{}",
        &ir[..ir.len().min(1200)]
    );
    assert!(
        ir.contains("%struct.ReGameEntity = type <{ i32, [12 x i8], float, [12 x i8], i64 }>"),
        "expected explicit-offset padded LLVM struct type, got IR:\n{}",
        &ir[..ir.len().min(1200)]
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "32");
}

#[test]
fn test_v25a_nested_packed_and_explicit_offset_align1_and_layout() {
    let src = r#"
#packed
pub copy struct InnerPacked {
    a: u8,
    b: u64,
}

#repr(C)
pub copy struct OuterWithPacked {
    x: u8,
    inner: InnerPacked,
}

#repr(C)
pub copy struct ExplicitOff {
    #offset(0)
    a: u8,
    #offset(8)
    b: u64,
}

#repr(C)
pub copy struct WrapExplicit {
    tag: u8,
    ex: ExplicitOff,
}

pub fn set_nested(arr: &mut [InnerPacked], o: &mut OuterWithPacked) {
    arr[0].b = 0x1122334455667788u64
    o.inner.b = 0xAABBCCDDEEFF0011u64
}

pub fn main() {
    region r {
        let mut arr = alloc<InnerPacked>(2) in r
        let mut o: OuterWithPacked = OuterWithPacked(7u8, InnerPacked(1u8, 2u64))
        set_nested(arr, &mut o)
        assert(arr[0].b == 0x1122334455667788u64)
        assert(o.inner.b == 0xAABBCCDDEEFF0011u64)

        let w: WrapExplicit = WrapExplicit(9u8, ExplicitOff(3u8, 0xCAFEBABE12345678u64))
        assert(w.ex.b == 0xCAFEBABE12345678u64)
        unsafe {
            let p_base: usize = (&w as *WrapExplicit) as usize
            let p_ex: usize = (&w.ex as *ExplicitOff) as usize
            let p_b: usize = (&w.ex.b as *u64) as usize
            assert(p_ex - p_base == 8usize)
            assert(p_b - p_base == 16usize)
            print_i64((p_ex - p_base) as i64)
        }
    }
}
"#;
    let (ir, out) = compile_and_run_status(src, 2, true, "re_nested_packed");
    assert!(
        out.status.success(),
        "re_nested_packed failed under ASan+UBSan:\nstderr: {}\nstdout: {}",
        String::from_utf8_lossy(&out.stderr),
        String::from_utf8_lossy(&out.stdout),
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "8");
    assert!(
        ir.contains("%struct.WrapExplicit = type <{ i8, [7 x i8], %struct.ExplicitOff }>"),
        "WrapExplicit must preserve 8-byte alignment of ExplicitOff via explicit padding"
    );
    // Verify BOTH stores inside @set_nested have explicit `, align 1`
    let set_fn_start = ir.find("define void @set_nested(").expect("set_nested IR");
    let set_fn_end = ir[set_fn_start..].find("\n}\n").expect("end set_nested") + set_fn_start;
    let set_fn_ir = &ir[set_fn_start..set_fn_end];
    let i64_stores: Vec<&str> = set_fn_ir
        .lines()
        .filter(|l| l.trim_start().starts_with("store i64 "))
        .collect();
    assert_eq!(i64_stores.len(), 2, "expected 2 i64 stores in set_nested:\n{set_fn_ir}");
    for st in i64_stores {
        assert!(
            st.contains(", align 1"),
            "store to nested/indexed #packed field MUST carry `, align 1`: {st}"
        );
    }
}
