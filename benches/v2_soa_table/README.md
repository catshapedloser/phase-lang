# Phase v2 Milestone V2.2 / V2.4H — Native `soa table` + `@cold` Archetype Splitting Benchmark

Compares a first-class Phase `soa table Entities` (32B hot physics columns + 96B `@cold` metadata columns = 128B total entity footprint, 128B-aligned segregated hot/cold slabs inside `region sim`, LLVM `noalias align 128` column pointers, 25/25 inner-loop bounds checks statically elided by `phasec verify`, **ZERO `vector.memcheck`** blocks, **ZERO `extern "C"`**, **ZERO Metal/Foundation link**) against BOTH:

1. **Fair C++20 SoA (32B hot / 96B cold) parity baseline** (`cpp_soa32.cpp`): hand-written segregated 128B-aligned hot & cold slabs (avoiding 16 KB page-offset L1D cache-set aliasing across 8 column streams), `__restrict` + `__builtin_assume_aligned(128)` pointers, and `QOS_CLASS_USER_INITIATED` GCD dispatch across `sysconf(_SC_NPROCESSORS_ONLN)` (`15`) chunks matching `phase_par_for_ranges`.
2. **Standard 128B AAA C++20 AoS baseline** (`cpp_aos128.cpp`): `struct alignas(128) EntityAoS128`, compiled with `clang++ -std=c++20 -O3 -mcpu=native -ffast-math`.

Workload: **1,000,000 entities x 100 integration ticks** (5 warmup ticks, energy + cold-column checksums verified).

## Measured Results (Apple M5 Pro 15-core, `-O3 -mcpu=native`, 5-Trial Interleaved Medians, Sprint V2.4H)

| Implementation | 100 Ticks Median (1M Entities) | Throughput | Ratio vs C++20 SoA MT | Speedup vs C++20 AoS ST | Energy Checksum | Cold Checksum |
|---|---:|---:|---:|---:|---:|---:|
| **Phase native `soa table` (`@cold` 32B/128B)** | **24.678 ms** *(best 21.744)* | **4,052.2 M ent/s** | **1.07x (parity)** | **24.56x** | `180,646,943.18` | `3000014` |
| **C++20 32B SoA (MT GCD 15-chunk, single hot/cold slab, `__restrict`)** | **26.429 ms** *(best 23.426)* | **3,783.7 M ent/s** | **1.00x** | **22.93x** | `180,646,943.36` | `3000014` |
| C++20 32B SoA (ST, single hot/cold slab, `-O3 -ffast-math`) | 51.529 ms *(best 51.182)* | 1,940.7 M ent/s | 0.51x | 11.76x | `180,646,943.36` | `3000014` |
| C++20 128B AoS (MT GCD 16-chunk, `-O3 -ffast-math`) | 125.808 ms *(best 121.592)* | 794.9 M ent/s | 0.21x (Phase **5.10x** faster) | 4.82x | `180,646,943.51` | `3000014` |
| C++20 128B AoS (ST, `-O3 -ffast-math`) | 605.977 ms *(best 590.363)* | 165.0 M ent/s | 0.04x | 1.00x | `180,646,952.65` | `3000014` |

### Fair Methodology Note (`[V22-11]`)

- Against a **hand-written C++20 SoA baseline** with identical 32B/96B hot/cold slab segregation, `__restrict` aliasing hints, 128B alignment, and `ncpu`-matched GCD chunking, Phase native `soa table` achieves **full native parity (`24.678 ms` vs `26.429 ms`, 1.07x)** without manual slab arithmetic, raw pointers, or `__restrict` annotations, while retaining static bounds-check elision (`25/25` inner-loop checks proven) and compile-time race/borrow checking.
- The `5.10x` (MT) and `24.56x` (ST) gains over `cpp_aos128.cpp` reflect the architectural cache-line bandwidth win of SoA + `@cold` splitting (`32B` hot vs `128B` interleaved AoS) rather than a language overhead penalty in C++.
- Note on allocator layout: allocating 8 separate `posix_memalign(128, 4 MB)` buffers in C++20 causes macOS's large allocator to align each column to a `16 KB` page boundary, inducing 8-way L1D cache-set conflict misses (`53.6 ms` MT / `293.9 ms` ST). Packing all hot columns into one contiguous 128B-padded hot slab (as Phase `soa table` generates automatically) removes the conflict misses and restores `26.429 ms` MT / `51.529 ms` ST in C++20.

## Verification Receipts

- `phasec fmt --check benches/v2_soa_table/phase_soa_table.ph`: PASS
- `phasec check benches/v2_soa_table/phase_soa_table.ph`: PASS (`0` diagnostics)
- `phasec verify benches/v2_soa_table/phase_soa_table.ph`: VERIFIED (`25` elided inner-loop bounds checks, `30` proven no-overflow ops)
- `otool -L`: links ONLY `/usr/lib/libSystem.B.dylib` (zero Metal/Foundation dependency)
- `phasec build --sanitize` (ASan + UBSan): CLEAN (`0` errors)
- ThreadSanitizer (`-fsanitize=thread`): CLEAN (`0` data races)

## Reproduce

```bash
target/release/phasec check benches/v2_soa_table/phase_soa_table.ph
target/release/phasec verify benches/v2_soa_table/phase_soa_table.ph
target/release/phasec build --opt-level 3 benches/v2_soa_table/phase_soa_table.ph -o /tmp/bench_phase_soa
clang++ -std=c++20 -O3 -mcpu=native -ffast-math benches/v2_soa_table/cpp_soa32.cpp -o /tmp/bench_cpp_soa32
clang++ -std=c++20 -O3 -mcpu=native -ffast-math benches/v2_soa_table/cpp_aos128.cpp -o /tmp/bench_cpp_aos128
/tmp/bench_phase_soa
/tmp/bench_cpp_soa32
/tmp/bench_cpp_aos128
```
