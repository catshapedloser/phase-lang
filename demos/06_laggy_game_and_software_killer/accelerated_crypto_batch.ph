// Auto-lifted by `phasec lift` (Lossless Structured CFG -> Phase)
// 100% parseable & compilable Phase `.ph` with native RE primitives.
#orig_addr(0x0)
#orig_sym("_legacy_chacha_digest")
pub fn lifted_legacy_chacha_digest(v_0: u32, v_1: u32, v_2: u32, v_3: u32) -> u32 {
  let mut v_10: u32 = 0u32
  let mut v_11: u32 = 0u32
  let mut v_12: u32 = 0u32
  let mut v_13: u32 = 0u32
  let mut v_14: u32 = 0u32
  let mut v_15: u32 = 0u32
  let mut v_16: u32 = 0u32
  let mut v_17: u32 = 0u32
  let mut v_18: u32 = 0u32
  let mut v_19: u32 = 0u32
  let mut v_20: u32 = 0u32
  let mut v_21: u32 = 0u32
  let mut v_22: u32 = 0u32
  let mut v_23: u32 = 0u32
  let mut v_24: u32 = 0u32
  let mut v_25: u32 = 0u32
  let mut v_26: u32 = 0u32
  let mut v_27: u32 = 0u32
  let mut v_28: u32 = 0u32
  let mut v_29: u32 = 0u32
  let mut v_30: u32 = 0u32
  let mut v_31: u32 = 0u32
  let mut v_32: u32 = 0u32
  let mut v_33: u32 = 0u32
  let mut v_34: u32 = 0u32
  let mut v_35: u32 = 0u32
  let mut v_36: u32 = 0u32
  let mut v_37: u32 = 0u32
  let mut v_38: u32 = 0u32
  let mut v_39: u32 = 0u32
  let mut v_40: u32 = 0u32
  let mut v_41: u32 = 0u32
  let mut v_42: u32 = 0u32
  let mut v_43: u32 = 0u32
  let mut v_44: u32 = 0u32
  let mut v_45: u32 = 0u32
  let mut v_46: u32 = 0u32
  let mut v_47: u32 = 0u32
  let mut v_48: u32 = 0u32
  let mut v_49: u32 = 0u32
  let mut v_5: u32 = 0u32
  let mut v_50: u32 = 0u32
  let mut v_51: u32 = 0u32
  let mut v_52: u32 = 0u32
  let mut v_53: u32 = 0u32
  let mut v_54: u32 = 0u32
  let mut v_55: u32 = 0u32
  let mut v_56: u32 = 0u32
  let mut v_57: u32 = 0u32
  let mut v_58: u32 = 0u32
  let mut v_59: u32 = 0u32
  let mut v_6: u32 = 0u32
  let mut v_60: u32 = 0u32
  let mut v_61: u32 = 0u32
  let mut v_62: u32 = 0u32
  let mut v_63: u32 = 0u32
  let mut v_7: u32 = 0u32
  let mut v_8: u32 = 0u32
  let mut v_9: u32 = 0u32
  v_5 = wrapping_add(v_0, 0x61707865u32)
  v_6 = wrapping_add(v_1, 0x3320646eu32)
  v_7 = wrapping_add(v_2, 0x79622d32u32)
  v_8 = wrapping_add(v_3, 0x6b206574u32)
  v_9 = wrapping_add(v_5, v_6)
  v_10 = v_9 ^ v_8
  v_11 = rotl32(v_10, 0x00000010u32)
  v_12 = wrapping_add(v_11, v_7)
  v_13 = v_12 ^ v_6
  v_14 = rotl32(v_13, 0x0000000cu32)
  v_15 = wrapping_add(v_14, v_9)
  v_16 = v_15 ^ v_11
  v_17 = rotl32(v_16, 0x00000008u32)
  v_18 = wrapping_add(v_17, v_12)
  v_19 = v_18 ^ v_14
  v_20 = rotl32(v_19, 0x00000007u32)
  v_21 = wrapping_add(v_15, v_20)
  v_22 = v_21 ^ v_17
  v_23 = rotl32(v_22, 0x00000010u32)
  v_24 = wrapping_add(v_23, v_18)
  v_25 = v_24 ^ v_20
  v_26 = rotl32(v_25, 0x0000000cu32)
  v_27 = wrapping_add(v_26, v_21)
  v_28 = v_27 ^ v_23
  v_29 = rotl32(v_28, 0x00000008u32)
  v_30 = wrapping_add(v_29, v_24)
  v_31 = v_30 ^ v_26
  v_32 = rotl32(v_31, 0x00000007u32)
  v_33 = wrapping_add(v_27, v_32)
  v_34 = v_33 ^ v_29
  v_35 = rotl32(v_34, 0x00000010u32)
  v_36 = wrapping_add(v_35, v_30)
  v_37 = v_36 ^ v_32
  v_38 = rotl32(v_37, 0x0000000cu32)
  v_39 = wrapping_add(v_38, v_33)
  v_40 = v_39 ^ v_35
  v_41 = rotl32(v_40, 0x00000008u32)
  v_42 = wrapping_add(v_41, v_36)
  v_43 = v_42 ^ v_38
  v_44 = rotl32(v_43, 0x00000007u32)
  v_45 = wrapping_add(v_39, v_44)
  v_46 = v_45 ^ v_41
  v_47 = rotl32(v_46, 0x00000010u32)
  v_48 = wrapping_add(v_47, v_42)
  v_49 = v_48 ^ v_44
  v_50 = rotl32(v_49, 0x0000000cu32)
  v_51 = wrapping_add(v_50, v_45)
  v_52 = v_51 ^ v_47
  v_53 = rotl32(v_52, 0x00000008u32)
  v_54 = wrapping_add(v_53, v_48)
  v_55 = v_54 ^ v_50
  v_56 = rotl32(v_55, 0x00000007u32)
  v_57 = v_51 ^ v_56
  v_58 = v_53 ^ v_54
  v_59 = wrapping_add(v_57, v_58)
  v_60 = bswap32(v_59)
  v_61 = v_51 | 0x00000001u32
  v_62 = clz32(v_61)
  v_63 = wrapping_add(v_60, v_62)
  return v_63
}

#orig_addr(0x10c)
#orig_sym("_legacy_dsp_crc_filter")
pub fn lifted_legacy_dsp_crc_filter(v_0: u32, v_1: u32, v_2: u32) -> u32 {
  let mut v_10: u32 = 0u32
  let mut v_100: u32 = 0u32
  let mut v_101: u32 = 0u32
  let mut v_102: u32 = 0u32
  let mut v_103: u32 = 0u32
  let mut v_104: u32 = 0u32
  let mut v_105: u32 = 0u32
  let mut v_106: u32 = 0u32
  let mut v_107: u32 = 0u32
  let mut v_108: u32 = 0u32
  let mut v_109: u32 = 0u32
  let mut v_11: u32 = 0u32
  let mut v_110: u32 = 0u32
  let mut v_111: bool = false
  let mut v_112: u32 = 0u32
  let mut v_113: u32 = 0u32
  let mut v_114: u32 = 0u32
  let mut v_115: u32 = 0u32
  let mut v_116: u32 = 0u32
  let mut v_117: u32 = 0u32
  let mut v_118: u32 = 0u32
  let mut v_119: u32 = 0u32
  let mut v_12: u32 = 0u32
  let mut v_120: u32 = 0u32
  let mut v_121: u32 = 0u32
  let mut v_13: bool = false
  let mut v_14: u32 = 0u32
  let mut v_15: u32 = 0u32
  let mut v_16: u32 = 0u32
  let mut v_17: u32 = 0u32
  let mut v_18: u32 = 0u32
  let mut v_19: u32 = 0u32
  let mut v_20: u32 = 0u32
  let mut v_21: u32 = 0u32
  let mut v_22: u32 = 0u32
  let mut v_23: u32 = 0u32
  let mut v_24: u32 = 0u32
  let mut v_25: u32 = 0u32
  let mut v_26: u32 = 0u32
  let mut v_27: bool = false
  let mut v_28: u32 = 0u32
  let mut v_29: u32 = 0u32
  let mut v_30: u32 = 0u32
  let mut v_31: u32 = 0u32
  let mut v_32: u32 = 0u32
  let mut v_33: u32 = 0u32
  let mut v_34: u32 = 0u32
  let mut v_35: u32 = 0u32
  let mut v_36: u32 = 0u32
  let mut v_37: u32 = 0u32
  let mut v_38: u32 = 0u32
  let mut v_39: u32 = 0u32
  let mut v_4: u32 = 0u32
  let mut v_40: u32 = 0u32
  let mut v_41: bool = false
  let mut v_42: u32 = 0u32
  let mut v_43: u32 = 0u32
  let mut v_44: u32 = 0u32
  let mut v_45: u32 = 0u32
  let mut v_46: u32 = 0u32
  let mut v_47: u32 = 0u32
  let mut v_48: u32 = 0u32
  let mut v_49: u32 = 0u32
  let mut v_5: u32 = 0u32
  let mut v_50: u32 = 0u32
  let mut v_51: u32 = 0u32
  let mut v_52: u32 = 0u32
  let mut v_53: u32 = 0u32
  let mut v_54: u32 = 0u32
  let mut v_55: bool = false
  let mut v_56: u32 = 0u32
  let mut v_57: u32 = 0u32
  let mut v_58: u32 = 0u32
  let mut v_59: u32 = 0u32
  let mut v_6: u32 = 0u32
  let mut v_60: u32 = 0u32
  let mut v_61: u32 = 0u32
  let mut v_62: u32 = 0u32
  let mut v_63: u32 = 0u32
  let mut v_64: u32 = 0u32
  let mut v_65: u32 = 0u32
  let mut v_66: u32 = 0u32
  let mut v_67: u32 = 0u32
  let mut v_68: u32 = 0u32
  let mut v_69: bool = false
  let mut v_7: u32 = 0u32
  let mut v_70: u32 = 0u32
  let mut v_71: u32 = 0u32
  let mut v_72: u32 = 0u32
  let mut v_73: u32 = 0u32
  let mut v_74: u32 = 0u32
  let mut v_75: u32 = 0u32
  let mut v_76: u32 = 0u32
  let mut v_77: u32 = 0u32
  let mut v_78: u32 = 0u32
  let mut v_79: u32 = 0u32
  let mut v_8: u32 = 0u32
  let mut v_80: u32 = 0u32
  let mut v_81: u32 = 0u32
  let mut v_82: u32 = 0u32
  let mut v_83: bool = false
  let mut v_84: u32 = 0u32
  let mut v_85: u32 = 0u32
  let mut v_86: u32 = 0u32
  let mut v_87: u32 = 0u32
  let mut v_88: u32 = 0u32
  let mut v_89: u32 = 0u32
  let mut v_9: u32 = 0u32
  let mut v_90: u32 = 0u32
  let mut v_91: u32 = 0u32
  let mut v_92: u32 = 0u32
  let mut v_93: u32 = 0u32
  let mut v_94: u32 = 0u32
  let mut v_95: u32 = 0u32
  let mut v_96: u32 = 0u32
  let mut v_97: bool = false
  let mut v_98: u32 = 0u32
  let mut v_99: u32 = 0u32
  v_4 = wrapping_mul(v_1, 0x9e3779b1u32)
  v_5 = v_4 ^ v_0
  v_6 = v_2 | 0x00000001u32
  v_7 = wrapping_mul(v_5, v_6)
  v_8 = wrapping_add(v_7, v_1)
  v_9 = rotl32(v_8, 0x00000005u32)
  v_10 = v_8 >> (0x0000000bu32 & 31u32)
  v_11 = v_9 ^ v_10
  v_12 = v_11 & 0x00000001u32
  v_13 = v_12 == 0x00000000u32
  v_14 = v_11 >> (0x00000001u32 & 31u32)
  v_15 = v_14 ^ 0xedb88320u32
  v_16 = if v_13 {
    v_14
  } else {
    v_15
  }
  v_17 = wrapping_add(v_6, 0x7feb352du32)
  v_18 = v_16 >> (0x00000003u32 & 31u32)
  v_19 = v_18 ^ v_17
  v_20 = wrapping_mul(v_16, v_19)
  v_21 = v_1 ^ 0x9e3779b9u32
  v_22 = wrapping_add(v_20, v_21)
  v_23 = rotl32(v_22, 0x00000005u32)
  v_24 = v_22 >> (0x0000000bu32 & 31u32)
  v_25 = v_23 ^ v_24
  v_26 = v_25 & 0x00000001u32
  v_27 = v_26 == 0x00000000u32
  v_28 = v_25 >> (0x00000001u32 & 31u32)
  v_29 = v_28 ^ 0xedb88320u32
  v_30 = if v_27 {
    v_28
  } else {
    v_29
  }
  v_31 = wrapping_add(v_19, 0x7feb352du32)
  v_32 = v_30 >> (0x00000003u32 & 31u32)
  v_33 = v_32 ^ v_31
  v_34 = wrapping_mul(v_30, v_33)
  v_35 = v_1 ^ 0x3c6ef372u32
  v_36 = wrapping_add(v_34, v_35)
  v_37 = rotl32(v_36, 0x00000005u32)
  v_38 = v_36 >> (0x0000000bu32 & 31u32)
  v_39 = v_37 ^ v_38
  v_40 = v_39 & 0x00000001u32
  v_41 = v_40 == 0x00000000u32
  v_42 = v_39 >> (0x00000001u32 & 31u32)
  v_43 = v_42 ^ 0xedb88320u32
  v_44 = if v_41 {
    v_42
  } else {
    v_43
  }
  v_45 = wrapping_add(v_33, 0x7feb352du32)
  v_46 = v_44 >> (0x00000003u32 & 31u32)
  v_47 = v_46 ^ v_45
  v_48 = wrapping_mul(v_44, v_47)
  v_49 = v_1 ^ 0xdaa66d2bu32
  v_50 = wrapping_add(v_48, v_49)
  v_51 = rotl32(v_50, 0x00000005u32)
  v_52 = v_50 >> (0x0000000bu32 & 31u32)
  v_53 = v_51 ^ v_52
  v_54 = v_53 & 0x00000001u32
  v_55 = v_54 == 0x00000000u32
  v_56 = v_53 >> (0x00000001u32 & 31u32)
  v_57 = v_56 ^ 0xedb88320u32
  v_58 = if v_55 {
    v_56
  } else {
    v_57
  }
  v_59 = wrapping_add(v_47, 0x7feb352du32)
  v_60 = v_58 >> (0x00000003u32 & 31u32)
  v_61 = v_60 ^ v_59
  v_62 = wrapping_mul(v_58, v_61)
  v_63 = v_1 ^ 0x78dde6e4u32
  v_64 = wrapping_add(v_62, v_63)
  v_65 = rotl32(v_64, 0x00000005u32)
  v_66 = v_64 >> (0x0000000bu32 & 31u32)
  v_67 = v_65 ^ v_66
  v_68 = v_67 & 0x00000001u32
  v_69 = v_68 == 0x00000000u32
  v_70 = v_67 >> (0x00000001u32 & 31u32)
  v_71 = v_70 ^ 0xedb88320u32
  v_72 = if v_69 {
    v_70
  } else {
    v_71
  }
  v_73 = wrapping_add(v_61, 0x7feb352du32)
  v_74 = v_72 >> (0x00000003u32 & 31u32)
  v_75 = v_74 ^ v_73
  v_76 = wrapping_mul(v_72, v_75)
  v_77 = v_1 ^ 0x1715609du32
  v_78 = wrapping_add(v_76, v_77)
  v_79 = rotl32(v_78, 0x00000005u32)
  v_80 = v_78 >> (0x0000000bu32 & 31u32)
  v_81 = v_79 ^ v_80
  v_82 = v_81 & 0x00000001u32
  v_83 = v_82 == 0x00000000u32
  v_84 = v_81 >> (0x00000001u32 & 31u32)
  v_85 = v_84 ^ 0xedb88320u32
  v_86 = if v_83 {
    v_84
  } else {
    v_85
  }
  v_87 = wrapping_add(v_75, 0x7feb352du32)
  v_88 = v_86 >> (0x00000003u32 & 31u32)
  v_89 = v_88 ^ v_87
  v_90 = wrapping_mul(v_86, v_89)
  v_91 = v_1 ^ 0xb54cda56u32
  v_92 = wrapping_add(v_90, v_91)
  v_93 = rotl32(v_92, 0x00000005u32)
  v_94 = v_92 >> (0x0000000bu32 & 31u32)
  v_95 = v_93 ^ v_94
  v_96 = v_95 & 0x00000001u32
  v_97 = v_96 == 0x00000000u32
  v_98 = v_95 >> (0x00000001u32 & 31u32)
  v_99 = v_98 ^ 0xedb88320u32
  v_100 = if v_97 {
    v_98
  } else {
    v_99
  }
  v_101 = wrapping_add(v_89, 0x7feb352du32)
  v_102 = v_100 >> (0x00000003u32 & 31u32)
  v_103 = v_102 ^ v_101
  v_104 = wrapping_mul(v_100, v_103)
  v_105 = v_1 ^ 0x5384540fu32
  v_106 = wrapping_add(v_104, v_105)
  v_107 = rotl32(v_106, 0x00000005u32)
  v_108 = v_106 >> (0x0000000bu32 & 31u32)
  v_109 = v_107 ^ v_108
  v_110 = v_109 & 0x00000001u32
  v_111 = v_110 == 0x00000000u32
  v_112 = v_109 >> (0x00000001u32 & 31u32)
  v_113 = v_112 ^ 0xedb88320u32
  v_114 = if v_111 {
    v_112
  } else {
    v_113
  }
  v_115 = wrapping_add(v_103, 0x7feb352du32)
  v_116 = v_114 >> (0x00000003u32 & 31u32)
  v_117 = v_116 ^ v_115
  v_118 = bswap32(v_114)
  v_119 = v_117 | 0x00000001u32
  v_120 = clz32(v_119)
  v_121 = v_118 ^ v_120
  return v_121
}

fn fnv1a_u64(h: u64, x: u64) -> u64 {
  wrapping_mul(h ^ x, 0x00000100000001b3u64)
}

fn sort_f64(arr: &mut [f64], n: usize)
  requires n <= arr.len
{
  for i in 1usize..n {
    let key: f64 = arr[i]
    let mut j: usize = i
    while j > 0usize && arr[j - 1usize] > key {
      arr[j] = arr[j - 1usize]
      j = j - 1usize
    }
    arr[j] = key
  }
}

#tile(15)
fn run_lifted_batch_par(out: &mut [u32]) {
  par for i in 0usize..out.len {
    let iu: u32 = i as u32
    let h: u32 = lifted_legacy_chacha_digest(wrapping_add(wrapping_mul(iu, 0x9e3779b1u32), 1u32), wrapping_add(wrapping_mul(iu, 0x85ebca77u32), 3u32), wrapping_add(wrapping_mul(iu, 0xc2b2ae3du32), 5u32), wrapping_add(wrapping_mul(iu, 0x27d4eb2fu32), 7u32))
    let s: u32 = lifted_legacy_dsp_crc_filter(h, iu ^ 0xa5a55a5au32, wrapping_add(0x04c11db7u32, iu & 255u32))
    out[i] = h ^ s
  }
}

pub fn main() -> i32 {
  let n: usize = 4000000usize
  let warmup: usize = 3usize
  let reps: usize = 7usize
  region mem {
    let mut out = alloc<u32>(n) in mem
    let mut times = alloc<f64>(reps) in mem
    let mut chk: u64 = 0u64
    for r in 0usize..warmup + reps {
      let t0: u64 = now_ns()
      run_lifted_batch_par(out)
      let t1: u64 = now_ns()
      if r >= warmup {
        times[r - warmup] = (t1 - t0) as f64 / 1000000.0
      }
      if r + 1usize == warmup + reps {
        let mut h: u64 = 0xcbf29ce484222325u64
        for i in 0usize..n {
          h = fnv1a_u64(h, out[i] as u64)
        }
        chk = h
      }
    }
    sort_f64(times, reps)
    print_str("PHASE_LIFTED_PAR_MS")
    print_f64(times[reps / 2usize])
    print_str("PHASE_LIFTED_PAR_MIN_MS")
    print_f64(times[0usize])
    print_str("PHASE_LIFTED_PAR_CHK_HI_LO")
    print_i64((chk >> 32u64 & 0xffffffffu64) as i64)
    print_i64((chk & 0xffffffffu64) as i64)
  }
  0i32
}
