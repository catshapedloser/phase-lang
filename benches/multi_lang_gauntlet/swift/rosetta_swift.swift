// Wave 9 Track 9A — Zero-Defect Symmetric 6-Language Rosetta Suite (Swift 6.4.2 Reference)
// Location: benches/multi_lang_gauntlet/swift/
// Build: swiftc -O -whole-module-optimization -Xcc -DACCELERATE_NEW_LAPACK \
//        -warnings-as-errors rosetta_swift.swift -o rosetta_swift
// Parallelism: Apple GCD (`DispatchQueue.global(qos: .userInteractive)` + `concurrentPerform`),
// matching C++20 `*_15c_gcd` and Rust `*_15c_gcd` apples-to-apples!
import Accelerate
import Dispatch
import Foundation

let kThreads = 15
let kQosQueue = DispatchQueue.global(qos: .userInteractive)
@inline(__always)
func parallelFor(_ n: Int, _ body: (Int) -> Void) {
    kQosQueue.sync {
        DispatchQueue.concurrentPerform(iterations: n, execute: body)
    }
}
let kFnvOffset: UInt64 = 0xcbf29ce484222325
let kFnvPrime: UInt64  = 0x00000100000001b3

struct SendPtr<T>: @unchecked Sendable {
    let p: UnsafeMutablePointer<T>
}
struct SendCPtr<T>: @unchecked Sendable {
    let p: UnsafePointer<T>
}

@inline(__always)
func fnv1a_u64(_ h: UInt64, _ x: UInt64) -> UInt64 {
    return (h ^ x) &* kFnvPrime
}
@inline(__always)
func f64BitsNorm(_ v: Double) -> UInt64 {
    return v == 0.0 ? 0 : v.bitPattern
}
@inline(__always)
func f32BitsNorm(_ v: Float) -> UInt32 {
    return v == 0.0 ? 0 : v.bitPattern
}
@inline(__always)
func mix32(_ x0: UInt32) -> UInt32 {
    var x = x0
    x ^= x >> 16
    x = x &* 0x7feb352d
    x ^= x >> 15
    x = x &* 0x846ca68b
    x ^= x >> 16
    return x
}
@inline(__always)
func nowMs() -> Double {
    return Double(DispatchTime.now().uptimeNanoseconds) / 1_000_000.0
}
func emitResult(_ variant: String, _ timesIn: [Double], _ chk: UInt64) {
    let times = timesIn.sorted()
    let med = times[times.count / 2]
    let mn = times[0]
    let mx = times[times.count - 1]
    let hex = String(format: "0x%016llx", chk)
    print(String(format: "RESULT %@ %.4f %.4f %.4f %@ %d", variant, med, mn, mx, hex, times.count))
}

// ============================================================================
// R1: 100K-Entity Spatial Physics Swarm Tick (10 ticks)
// ============================================================================
let kR1N = 100_000
let kR1Ticks = 10
let kR1Cells = 4096

struct EntityAoS {
    var px: Double, py: Double, pz: Double
    var vx: Double, vy: Double, vz: Double
    var mass: Double, hp: Double
    var flags: UInt32, cell: UInt32
}

func makeInitEntities() -> [EntityAoS] {
    var e = [EntityAoS]()
    e.reserveCapacity(kR1N)
    for i in 0..<kR1N {
        let u = UInt32(i)
        let h0 = mix32(u &+ 1)
        let h1 = mix32(u &+ 100_001)
        let h2 = mix32(u &+ 200_001)
        let h3 = mix32(u &+ 300_001)
        e.append(EntityAoS(
            px: Double(h0 & 1023) + Double((h0 >> 10) & 15) * 0.0625,
            py: Double((h0 >> 14) & 1023) + Double((h0 >> 24) & 15) * 0.0625,
            pz: Double(h1 & 255) + Double((h1 >> 8) & 15) * 0.0625,
            vx: (Double(h2 & 63) - 32.0) * 0.25,
            vy: (Double((h2 >> 6) & 63) - 32.0) * 0.25,
            vz: (Double((h2 >> 12) & 31) - 16.0) * 0.25,
            mass: 1.0 + Double(h3 & 7) * 0.25,
            hp: 100.0,
            flags: h3 & 255,
            cell: 0
        ))
    }
    return e
}

func runR1Oop1T(_ reps: Int, _ warmup: Int) {
    let DT = 0.015625, DRAG = 0.9921875, VORTEX = 0.03125
    let REPULSE = 0.0001220703125, GRAV = -0.125, RESTORE_Z = 0.015625
    let initE = makeInitEntities()
    var e = initE
    var grid = [UInt32](repeating: 0, count: kR1Cells)
    var times = [Double]()
    var chk: UInt64 = 0

    for r in 0..<(warmup + reps) {
        e = initE
        let t0 = nowMs()
        e.withUnsafeMutableBufferPointer { eb in
            grid.withUnsafeMutableBufferPointer { gb in
                let ep = eb.baseAddress!
                let gp = gb.baseAddress!
                for _ in 0..<kR1Ticks {
                    gp.initialize(repeating: 0, count: kR1Cells)
                    for i in 0..<kR1N {
                        let cx = UInt32(bitPattern: Int32(ep[i].px * 0.0625)) & 63
                        let cy = UInt32(bitPattern: Int32(ep[i].py * 0.0625)) & 63
                        let c = (cy << 6) | cx
                        ep[i].cell = c
                        gp[Int(c)] &+= 1
                    }
                    for i in 0..<kR1N {
                        let density = Double(gp[Int(ep[i].cell)])
                        let dx = ep[i].px - 512.0
                        let dy = ep[i].py - 512.0
                        let ax = ((-dy) * VORTEX) + ((dx * density) * REPULSE)
                        let ay = (dx * VORTEX) + ((dy * density) * REPULSE)
                        let az = GRAV - (ep[i].pz * RESTORE_Z)
                        var nvx = (ep[i].vx + (ax * DT)) * DRAG
                        var nvy = (ep[i].vy + (ay * DT)) * DRAG
                        var nvz = (ep[i].vz + (az * DT)) * DRAG
                        var npx = ep[i].px + (nvx * DT)
                        var npy = ep[i].py + (nvy * DT)
                        var npz = ep[i].pz + (nvz * DT)
                        if npx < 0.0 { npx = -npx; nvx = -nvx * 0.5 }
                        else if npx >= 1024.0 { npx = 2048.0 - npx; nvx = -nvx * 0.5 }
                        if npy < 0.0 { npy = -npy; nvy = -nvy * 0.5 }
                        else if npy >= 1024.0 { npy = 2048.0 - npy; nvy = -nvy * 0.5 }
                        if npz < 0.0 { npz = -npz; nvz = -nvz * 0.5 }
                        else if npz >= 256.0 { npz = 512.0 - npz; nvz = -nvz * 0.5 }
                        ep[i].px = npx; ep[i].py = npy; ep[i].pz = npz
                        ep[i].vx = nvx; ep[i].vy = nvy; ep[i].vz = nvz
                    }
                }
            }
        }
        let t1 = nowMs()
        if r >= warmup { times.append(t1 - t0) }
        if r + 1 == warmup + reps {
            var h = kFnvOffset
            for i in 0..<kR1N {
                h = fnv1a_u64(h, f64BitsNorm(e[i].px))
                h = fnv1a_u64(h, f64BitsNorm(e[i].py))
                h = fnv1a_u64(h, f64BitsNorm(e[i].pz))
                h = fnv1a_u64(h, f64BitsNorm(e[i].vx))
                h = fnv1a_u64(h, f64BitsNorm(e[i].vy))
                h = fnv1a_u64(h, f64BitsNorm(e[i].vz))
            }
            for c in 0..<kR1Cells { h = fnv1a_u64(h, UInt64(grid[c])) }
            chk = h
        }
    }
    emitResult("r1_oop_1t", times, chk)
}

func runR1Soa(_ reps: Int, _ warmup: Int, _ parallel: Bool) {
    let DT = 0.015625, DRAG = 0.9921875, VORTEX = 0.03125
    let REPULSE = 0.0001220703125, GRAV = -0.125, RESTORE_Z = 0.015625
    // Direct SoA initialization — zero temporary AoS `initE` allocation!
    let ipx = UnsafeMutablePointer<Double>.allocate(capacity: kR1N)
    let ipy = UnsafeMutablePointer<Double>.allocate(capacity: kR1N)
    let ipz = UnsafeMutablePointer<Double>.allocate(capacity: kR1N)
    let ivx = UnsafeMutablePointer<Double>.allocate(capacity: kR1N)
    let ivy = UnsafeMutablePointer<Double>.allocate(capacity: kR1N)
    let ivz = UnsafeMutablePointer<Double>.allocate(capacity: kR1N)
    for i in 0..<kR1N {
        let u = UInt32(i)
        let h0 = mix32(u &+ 1)
        let h1 = mix32(u &+ 100_001)
        let h2 = mix32(u &+ 200_001)
        ipx[i] = Double(h0 & 1023) + Double((h0 >> 10) & 15) * 0.0625
        ipy[i] = Double((h0 >> 14) & 1023) + Double((h0 >> 24) & 15) * 0.0625
        ipz[i] = Double(h1 & 255) + Double((h1 >> 8) & 15) * 0.0625
        ivx[i] = (Double(h2 & 63) - 32.0) * 0.25
        ivy[i] = (Double((h2 >> 6) & 63) - 32.0) * 0.25
        ivz[i] = (Double((h2 >> 12) & 31) - 16.0) * 0.25
    }
    let px = UnsafeMutablePointer<Double>.allocate(capacity: kR1N)
    let py = UnsafeMutablePointer<Double>.allocate(capacity: kR1N)
    let pz = UnsafeMutablePointer<Double>.allocate(capacity: kR1N)
    let vx = UnsafeMutablePointer<Double>.allocate(capacity: kR1N)
    let vy = UnsafeMutablePointer<Double>.allocate(capacity: kR1N)
    let vz = UnsafeMutablePointer<Double>.allocate(capacity: kR1N)
    let cell = UnsafeMutablePointer<UInt32>.allocate(capacity: kR1N)
    let grid = UnsafeMutablePointer<UInt32>.allocate(capacity: kR1Cells)
    let tgrid = UnsafeMutablePointer<UInt32>.allocate(capacity: parallel ? kThreads * kR1Cells : 1)
    defer {
        ipx.deallocate(); ipy.deallocate(); ipz.deallocate()
        ivx.deallocate(); ivy.deallocate(); ivz.deallocate()
        px.deallocate(); py.deallocate(); pz.deallocate()
        vx.deallocate(); vy.deallocate(); vz.deallocate()
        cell.deallocate(); grid.deallocate(); tgrid.deallocate()
    }
    let spx = SendPtr(p: px), spy = SendPtr(p: py), spz = SendPtr(p: pz)
    let svx = SendPtr(p: vx), svy = SendPtr(p: vy), svz = SendPtr(p: vz)
    let scell = SendPtr(p: cell), sgrid = SendPtr(p: grid), stgrid = SendPtr(p: tgrid)

    var times = [Double]()
    var chk: UInt64 = 0

    for r in 0..<(warmup + reps) {
        px.update(from: ipx, count: kR1N)
        py.update(from: ipy, count: kR1N)
        pz.update(from: ipz, count: kR1N)
        vx.update(from: ivx, count: kR1N)
        vy.update(from: ivy, count: kR1N)
        vz.update(from: ivz, count: kR1N)
        let t0 = nowMs()
        for _ in 0..<kR1Ticks {
            if !parallel {
                grid.initialize(repeating: 0, count: kR1Cells)
                for i in 0..<kR1N {
                    let cx = UInt32(bitPattern: Int32(px[i] * 0.0625)) & 63
                    let cy = UInt32(bitPattern: Int32(py[i] * 0.0625)) & 63
                    let c = (cy << 6) | cx
                    cell[i] = c
                    grid[Int(c)] &+= 1
                }
                for i in 0..<kR1N {
                    let density = Double(grid[Int(cell[i])])
                    let dx = px[i] - 512.0, dy = py[i] - 512.0
                    let ax = ((-dy) * VORTEX) + ((dx * density) * REPULSE)
                    let ay = (dx * VORTEX) + ((dy * density) * REPULSE)
                    let az = GRAV - (pz[i] * RESTORE_Z)
                    var nvx = (vx[i] + (ax * DT)) * DRAG
                    var nvy = (vy[i] + (ay * DT)) * DRAG
                    var nvz = (vz[i] + (az * DT)) * DRAG
                    var npx = px[i] + (nvx * DT)
                    var npy = py[i] + (nvy * DT)
                    var npz = pz[i] + (nvz * DT)
                    if npx < 0.0 { npx = -npx; nvx = -nvx * 0.5 }
                    else if npx >= 1024.0 { npx = 2048.0 - npx; nvx = -nvx * 0.5 }
                    if npy < 0.0 { npy = -npy; nvy = -nvy * 0.5 }
                    else if npy >= 1024.0 { npy = 2048.0 - npy; nvy = -nvy * 0.5 }
                    if npz < 0.0 { npz = -npz; nvz = -nvz * 0.5 }
                    else if npz >= 256.0 { npz = 512.0 - npz; nvz = -nvz * 0.5 }
                    px[i] = npx; py[i] = npy; pz[i] = npz
                    vx[i] = nvx; vy[i] = nvy; vz[i] = nvz
                }
            } else {
                parallelFor(kThreads) { t in
                    let i0 = kR1N * t / kThreads, i1 = kR1N * (t + 1) / kThreads
                    let lg = stgrid.p.advanced(by: t * kR1Cells)
                    lg.initialize(repeating: 0, count: kR1Cells)
                    for i in i0..<i1 {
                        let cx = UInt32(bitPattern: Int32(spx.p[i] * 0.0625)) & 63
                        let cy = UInt32(bitPattern: Int32(spy.p[i] * 0.0625)) & 63
                        let c = (cy << 6) | cx
                        scell.p[i] = c
                        lg[Int(c)] &+= 1
                    }
                }
                for c in 0..<kR1Cells {
                    var sum: UInt32 = 0
                    for t in 0..<kThreads { sum &+= tgrid[t * kR1Cells + c] }
                    grid[c] = sum
                }
                parallelFor(kThreads) { t in
                    let i0 = kR1N * t / kThreads, i1 = kR1N * (t + 1) / kThreads
                    for i in i0..<i1 {
                        let pxi = spx.p[i], pyi = spy.p[i], pzi = spz.p[i]
                        let density = Double(sgrid.p[Int(scell.p[i])])
                        let dx = pxi - 512.0, dy = pyi - 512.0
                        let ax = ((-dy) * VORTEX) + ((dx * density) * REPULSE)
                        let ay = (dx * VORTEX) + ((dy * density) * REPULSE)
                        let az = GRAV - (pzi * RESTORE_Z)
                        var nvx = (svx.p[i] + (ax * DT)) * DRAG
                        var nvy = (svy.p[i] + (ay * DT)) * DRAG
                        var nvz = (svz.p[i] + (az * DT)) * DRAG
                        var npx = pxi + (nvx * DT)
                        var npy = pyi + (nvy * DT)
                        var npz = pzi + (nvz * DT)
                        if npx < 0.0 { npx = -npx; nvx = -nvx * 0.5 }
                        else if npx >= 1024.0 { npx = 2048.0 - npx; nvx = -nvx * 0.5 }
                        if npy < 0.0 { npy = -npy; nvy = -nvy * 0.5 }
                        else if npy >= 1024.0 { npy = 2048.0 - npy; nvy = -nvy * 0.5 }
                        if npz < 0.0 { npz = -npz; nvz = -nvz * 0.5 }
                        else if npz >= 256.0 { npz = 512.0 - npz; nvz = -nvz * 0.5 }
                        spx.p[i] = npx; spy.p[i] = npy; spz.p[i] = npz
                        svx.p[i] = nvx; svy.p[i] = nvy; svz.p[i] = nvz
                    }
                }
            }
        }
        let t1 = nowMs()
        if r >= warmup { times.append(t1 - t0) }
        if r + 1 == warmup + reps {
            var h = kFnvOffset
            for i in 0..<kR1N {
                h = fnv1a_u64(h, f64BitsNorm(px[i]))
                h = fnv1a_u64(h, f64BitsNorm(py[i]))
                h = fnv1a_u64(h, f64BitsNorm(pz[i]))
                h = fnv1a_u64(h, f64BitsNorm(vx[i]))
                h = fnv1a_u64(h, f64BitsNorm(vy[i]))
                h = fnv1a_u64(h, f64BitsNorm(vz[i]))
            }
            for c in 0..<kR1Cells { h = fnv1a_u64(h, UInt64(grid[c])) }
            chk = h
        }
    }
    emitResult(parallel ? "r1_soa_15c_gcd" : "r1_soa_1t", times, chk)
}

// ============================================================================
// R2: 4K (4096x4096) 3x3 Stencil Filter + 256-Bin Histogram Analytics
// ============================================================================
let kR2W = 4096
let kR2H = 4096
let kR2N = kR2W * kR2H

func stencilRows(_ img: UnsafePointer<UInt8>, _ out: UnsafeMutablePointer<UInt8>,
                 _ hist: UnsafeMutablePointer<UInt32>, _ y0: Int, _ y1: Int) {
    hist.initialize(repeating: 0, count: 256)
    for y in y0..<y1 {
        let row = y * kR2W
        if y == 0 || y == kR2H - 1 {
            out.advanced(by: row).update(from: img.advanced(by: row), count: kR2W)
            for x in 0..<kR2W { hist[Int(out[row + x])] &+= 1 }
            continue
        }
        let b0 = img[row]
        out[row] = b0; hist[Int(b0)] &+= 1
        let r0 = img.advanced(by: row - kR2W)
        let r1 = img.advanced(by: row)
        let r2 = img.advanced(by: row + kR2W)
        let dst = out.advanced(by: row)
        for x in 1..<(kR2W - 1) {
            let p00 = Int32(r0[x - 1]), p01 = Int32(r0[x]), p02 = Int32(r0[x + 1])
            let p10 = Int32(r1[x - 1]), p11 = Int32(r1[x]), p12 = Int32(r1[x + 1])
            let p20 = Int32(r2[x - 1]), p21 = Int32(r2[x]), p22 = Int32(r2[x + 1])
            let blur = (p00 &+ (p01 << 1) &+ p02 &+ (p10 << 1) &+ (p11 << 2) &+ (p12 << 1) &+ p20 &+ (p21 << 1) &+ p22) >> 4
            let gx = (p02 &+ (p12 << 1) &+ p22) &- (p00 &+ (p10 << 1) &+ p20)
            let gy = (p20 &+ (p21 << 1) &+ p22) &- (p00 &+ (p01 << 1) &+ p02)
            let agx = gx < 0 ? -gx : gx
            let agy = gy < 0 ? -gy : gy
            let edge = (agx &+ agy) >> 3
            let v = blur &+ edge
            let px = UInt8(v > 255 ? 255 : v)
            dst[x] = px
            hist[Int(px)] &+= 1
        }
        let bl = img[row + kR2W - 1]
        out[row + kR2W - 1] = bl; hist[Int(bl)] &+= 1
    }
}

func runR2(_ reps: Int, _ warmup: Int, _ parallel: Bool) {
    let img = UnsafeMutablePointer<UInt8>.allocate(capacity: kR2N)
    let out = UnsafeMutablePointer<UInt8>.allocate(capacity: kR2N)
    let hist = UnsafeMutablePointer<UInt32>.allocate(capacity: 256)
    let thist = UnsafeMutablePointer<UInt32>.allocate(capacity: parallel ? kThreads * 256 : 1)
    defer { img.deallocate(); out.deallocate(); hist.deallocate(); thist.deallocate() }
    for i in 0..<kR2N { img[i] = UInt8((mix32(UInt32(i) &+ 0x12345) >> 16) & 255) }
    let simg = SendCPtr(p: UnsafePointer(img)), sout = SendPtr(p: out), sth = SendPtr(p: thist)
    var times = [Double]()
    var chk: UInt64 = 0

    for r in 0..<(warmup + reps) {
        let t0 = nowMs()
        if !parallel {
            stencilRows(img, out, hist, 0, kR2H)
        } else {
            parallelFor(kThreads) { t in
                let y0 = kR2H * t / kThreads, y1 = kR2H * (t + 1) / kThreads
                stencilRows(simg.p, sout.p, sth.p.advanced(by: t * 256), y0, y1)
            }
            for b in 0..<256 {
                var s: UInt32 = 0
                for t in 0..<kThreads { s &+= thist[t * 256 + b] }
                hist[b] = s
            }
        }
        var totalSum: UInt64 = 0, bright: UInt64 = 0, cum: UInt64 = 0, medianBin: UInt64 = 255
        var found = false
        for b in 0..<256 {
            let cnt = UInt64(hist[b])
            totalSum &+= UInt64(b) &* cnt
            if b >= 200 { bright &+= cnt }
            cum &+= cnt
            if !found && cum >= UInt64(kR2N / 2) { medianBin = UInt64(b); found = true }
        }
        let t1 = nowMs()
        if r >= warmup { times.append(t1 - t0) }
        if r + 1 == warmup + reps {
            var h = kFnvOffset
            for b in 0..<256 { h = fnv1a_u64(h, UInt64(hist[b])) }
            h = fnv1a_u64(h, totalSum)
            h = fnv1a_u64(h, bright)
            h = fnv1a_u64(h, medianBin)
            var idx = 0
            while idx < kR2N { h = fnv1a_u64(h, UInt64(out[idx])); idx += 1021 }
            chk = h
        }
    }
    emitResult(parallel ? "r2_15c_gcd" : "r2_1t", times, chk)
}

// ============================================================================
// R3a: ML Dense f32 GEMV (4096x4096) + R3b: Quantized 2-Bit Ternary GEMV
// ============================================================================
let kR3M = 4096
let kR3K = 4096
let kR3Bytes = kR3K / 4

func runR3Dense(_ reps: Int, _ warmup: Int, _ mode: String) {
    let w = UnsafeMutablePointer<Float>.allocate(capacity: kR3M * kR3K)
    let x = UnsafeMutablePointer<Float>.allocate(capacity: kR3K)
    let y = UnsafeMutablePointer<Float>.allocate(capacity: kR3M)
    defer { w.deallocate(); x.deallocate(); y.deallocate() }
    for i in 0..<(kR3M * kR3K) {
        w[i] = Float(Int32((mix32(UInt32(i) &+ 7) >> 20) & 7) - 3) * 0.25
    }
    for c in 0..<kR3K {
        x[c] = Float(Int32((mix32(UInt32(c) &+ 99991) >> 20) & 7) - 3) * 0.5
    }
    let sw = SendCPtr(p: UnsafePointer(w)), sx = SendCPtr(p: UnsafePointer(x)), sy = SendPtr(p: y)
    var times = [Double]()
    var chk: UInt64 = 0

    for r in 0..<(warmup + reps) {
        let t0 = nowMs()
        if mode == "r3_dense_accel" {
            cblas_sgemv(CblasRowMajor, CblasNoTrans, Int32(kR3M), Int32(kR3K),
                        1.0, w, Int32(kR3K), x, 1, 0.0, y, 1)
        } else if mode == "r3_dense_1t" {
            for row in 0..<kR3M {
                let wr = w.advanced(by: row * kR3K)
                var s0: SIMD4<Float> = .zero, s1: SIMD4<Float> = .zero
                var s2: SIMD4<Float> = .zero, s3: SIMD4<Float> = .zero
                var c = 0
                while c < kR3K {
                    let w0 = SIMD4<Float>(wr[c], wr[c+1], wr[c+2], wr[c+3])
                    let x0 = SIMD4<Float>(x[c], x[c+1], x[c+2], x[c+3])
                    let w1 = SIMD4<Float>(wr[c+4], wr[c+5], wr[c+6], wr[c+7])
                    let x1 = SIMD4<Float>(x[c+4], x[c+5], x[c+6], x[c+7])
                    let w2 = SIMD4<Float>(wr[c+8], wr[c+9], wr[c+10], wr[c+11])
                    let x2 = SIMD4<Float>(x[c+8], x[c+9], x[c+10], x[c+11])
                    let w3 = SIMD4<Float>(wr[c+12], wr[c+13], wr[c+14], wr[c+15])
                    let x3 = SIMD4<Float>(x[c+12], x[c+13], x[c+14], x[c+15])
                    s0 += w0 * x0; s1 += w1 * x1; s2 += w2 * x2; s3 += w3 * x3
                    c += 16
                }
                let tot = (s0 + s1) + (s2 + s3)
                y[row] = tot.sum()
            }
        } else {
            parallelFor(kThreads) { t in
                let r0 = kR3M * t / kThreads, r1 = kR3M * (t + 1) / kThreads
                let xp = sx.p
                for row in r0..<r1 {
                    let wr = sw.p.advanced(by: row * kR3K)
                    var s0: SIMD4<Float> = .zero, s1: SIMD4<Float> = .zero
                    var s2: SIMD4<Float> = .zero, s3: SIMD4<Float> = .zero
                    var c = 0
                    while c < kR3K {
                        let w0 = SIMD4<Float>(wr[c], wr[c+1], wr[c+2], wr[c+3])
                        let x0 = SIMD4<Float>(xp[c], xp[c+1], xp[c+2], xp[c+3])
                        let w1 = SIMD4<Float>(wr[c+4], wr[c+5], wr[c+6], wr[c+7])
                        let x1 = SIMD4<Float>(xp[c+4], xp[c+5], xp[c+6], xp[c+7])
                        let w2 = SIMD4<Float>(wr[c+8], wr[c+9], wr[c+10], wr[c+11])
                        let x2 = SIMD4<Float>(xp[c+8], xp[c+9], xp[c+10], xp[c+11])
                        let w3 = SIMD4<Float>(wr[c+12], wr[c+13], wr[c+14], wr[c+15])
                        let x3 = SIMD4<Float>(xp[c+12], xp[c+13], xp[c+14], xp[c+15])
                        s0 += w0 * x0; s1 += w1 * x1; s2 += w2 * x2; s3 += w3 * x3
                        c += 16
                    }
                    let tot = (s0 + s1) + (s2 + s3)
                    sy.p[row] = tot.sum()
                }
            }
        }
        let t1 = nowMs()
        if r >= warmup { times.append(t1 - t0) }
        if r + 1 == warmup + reps {
            var h = kFnvOffset
            for row in 0..<kR3M { h = fnv1a_u64(h, UInt64(f32BitsNorm(y[row]))) }
            chk = h
        }
    }
    emitResult(mode, times, chk)
}

func buildTernaryLut(_ x: UnsafePointer<Int32>, _ lut: UnsafeMutablePointer<Int32>) {
    let dec: (Int32, Int32, Int32, Int32) = (0, 1, -1, 0)
    @inline(__always) func d(_ idx: Int) -> Int32 {
        switch idx { case 1: return dec.1; case 2: return dec.2; default: return 0 }
    }
    for b in 0..<kR3Bytes {
        let x0 = x[b * 4], x1 = x[b * 4 + 1], x2 = x[b * 4 + 2], x3 = x[b * 4 + 3]
        let dst = lut.advanced(by: b * 256)
        for code in 0..<256 {
            dst[code] = d(code & 3) &* x0
                &+ d((code >> 2) & 3) &* x1
                &+ d((code >> 4) & 3) &* x2
                &+ d((code >> 6) & 3) &* x3
        }
    }
}

func runR3Ternary(_ reps: Int, _ warmup: Int, _ parallel: Bool) {
    let wt = UnsafeMutablePointer<UInt8>.allocate(capacity: kR3M * kR3Bytes)
    let x = UnsafeMutablePointer<Int32>.allocate(capacity: kR3K)
    let y = UnsafeMutablePointer<Int32>.allocate(capacity: kR3M)
    let lut = UnsafeMutablePointer<Int32>.allocate(capacity: kR3Bytes * 256)
    defer { wt.deallocate(); x.deallocate(); y.deallocate(); lut.deallocate() }
    for i in 0..<(kR3M * kR3Bytes) { wt[i] = UInt8((mix32(UInt32(i) &+ 31337) >> 16) & 255) }
    for c in 0..<kR3K { x[c] = Int32((mix32(UInt32(c) &+ 55555) >> 16) & 255) - 128 }
    let swt = SendCPtr(p: UnsafePointer(wt)), slut = SendCPtr(p: UnsafePointer(lut)), sy = SendPtr(p: y)
    var times = [Double]()
    var chk: UInt64 = 0

    for r in 0..<(warmup + reps) {
        let t0 = nowMs()
        buildTernaryLut(x, lut)
        if !parallel {
            for row in 0..<kR3M {
                let wr = wt.advanced(by: row * kR3Bytes)
                var s0: Int32 = 0, s1: Int32 = 0, s2: Int32 = 0, s3: Int32 = 0
                var b = 0
                while b < kR3Bytes {
                    s0 &+= lut[b * 256 + Int(wr[b])]
                    s1 &+= lut[(b + 1) * 256 + Int(wr[b + 1])]
                    s2 &+= lut[(b + 2) * 256 + Int(wr[b + 2])]
                    s3 &+= lut[(b + 3) * 256 + Int(wr[b + 3])]
                    b += 4
                }
                y[row] = (s0 &+ s1) &+ (s2 &+ s3)
            }
        } else {
            parallelFor(kThreads) { t in
                let r0 = kR3M * t / kThreads, r1 = kR3M * (t + 1) / kThreads
                let lp = slut.p
                for row in r0..<r1 {
                    let wr = swt.p.advanced(by: row * kR3Bytes)
                    var s0: Int32 = 0, s1: Int32 = 0, s2: Int32 = 0, s3: Int32 = 0
                    var b = 0
                    while b < kR3Bytes {
                        s0 &+= lp[b * 256 + Int(wr[b])]
                        s1 &+= lp[(b + 1) * 256 + Int(wr[b + 1])]
                        s2 &+= lp[(b + 2) * 256 + Int(wr[b + 2])]
                        s3 &+= lp[(b + 3) * 256 + Int(wr[b + 3])]
                        b += 4
                    }
                    sy.p[row] = (s0 &+ s1) &+ (s2 &+ s3)
                }
            }
        }
        let t1 = nowMs()
        if r >= warmup { times.append(t1 - t0) }
        if r + 1 == warmup + reps {
            var h = kFnvOffset
            for row in 0..<kR3M { h = fnv1a_u64(h, UInt64(UInt32(bitPattern: y[row]))) }
            chk = h
        }
    }
    emitResult(parallel ? "r3_ternary_15c_gcd" : "r3_ternary_1t", times, chk)
}

// ============================================================================
// R4: Bitwise Crypto Batch — ChaCha 2xQR + IEEE 802.3 CRC32 (2M blocks)
// ============================================================================
let kR4N = 2_000_000

@inline(__always) func rotl32(_ x: UInt32, _ n: UInt32) -> UInt32 { (x << n) | (x >> (32 &- n)) }
@inline(__always) func crc32U32(_ crc0: UInt32, _ w: UInt32, _ tbl: UnsafePointer<UInt32>) -> UInt32 {
    var crc = crc0
    crc = (crc >> 8) ^ tbl[Int((crc ^ (w & 0xFF)) & 0xFF)]
    crc = (crc >> 8) ^ tbl[Int((crc ^ ((w >> 8) & 0xFF)) & 0xFF)]
    crc = (crc >> 8) ^ tbl[Int((crc ^ ((w >> 16) & 0xFF)) & 0xFF)]
    crc = (crc >> 8) ^ tbl[Int((crc ^ ((w >> 24) & 0xFF)) & 0xFF)]
    return crc
}

func runR4(_ reps: Int, _ warmup: Int, _ parallel: Bool) {
    let tbl = UnsafeMutablePointer<UInt32>.allocate(capacity: 256)
    let out = UnsafeMutablePointer<UInt32>.allocate(capacity: kR4N)
    defer { tbl.deallocate(); out.deallocate() }
    for i in 0..<256 {
        var c = UInt32(i)
        for _ in 0..<8 { c = (c & 1) != 0 ? (0xEDB88320 ^ (c >> 1)) : (c >> 1) }
        tbl[i] = c
    }
    let stbl = SendCPtr(p: UnsafePointer(tbl)), sout = SendPtr(p: out)
    var times = [Double]()
    var chk: UInt64 = 0

    for r in 0..<(warmup + reps) {
        let t0 = nowMs()
        if !parallel {
            for i in 0..<kR4N {
                let u = UInt32(i)
                var a = u &* 0x9E3779B1 &+ 0x61707865
                var b = u &* 0x85EBCA77 &+ 0x3320646E
                var c = u &* 0xC2B2AE3D &+ 0x79622D32
                var d = u &* 0x27D4EB2F &+ 0x6B206574
                for _ in 0..<2 {
                    a &+= b; d ^= a; d = rotl32(d, 16)
                    c &+= d; b ^= c; b = rotl32(b, 12)
                    a &+= b; d ^= a; d = rotl32(d, 8)
                    c &+= d; b ^= c; b = rotl32(b, 7)
                }
                var crc: UInt32 = 0xFFFFFFFF
                crc = crc32U32(crc, a, tbl); crc = crc32U32(crc, b, tbl)
                crc = crc32U32(crc, c, tbl); crc = crc32U32(crc, d, tbl)
                out[i] = crc ^ 0xFFFFFFFF
            }
        } else {
            parallelFor(kThreads) { t in
                let i0 = kR4N * t / kThreads, i1 = kR4N * (t + 1) / kThreads
                let tp = stbl.p
                for i in i0..<i1 {
                    let u = UInt32(i)
                    var a = u &* 0x9E3779B1 &+ 0x61707865
                    var b = u &* 0x85EBCA77 &+ 0x3320646E
                    var c = u &* 0xC2B2AE3D &+ 0x79622D32
                    var d = u &* 0x27D4EB2F &+ 0x6B206574
                    for _ in 0..<2 {
                        a &+= b; d ^= a; d = rotl32(d, 16)
                        c &+= d; b ^= c; b = rotl32(b, 12)
                        a &+= b; d ^= a; d = rotl32(d, 8)
                        c &+= d; b ^= c; b = rotl32(b, 7)
                    }
                    var crc: UInt32 = 0xFFFFFFFF
                    crc = crc32U32(crc, a, tp); crc = crc32U32(crc, b, tp)
                    crc = crc32U32(crc, c, tp); crc = crc32U32(crc, d, tp)
                    sout.p[i] = crc ^ 0xFFFFFFFF
                }
            }
        }
        let t1 = nowMs()
        if r >= warmup { times.append(t1 - t0) }
        if r + 1 == warmup + reps {
            var h = kFnvOffset
            for i in 0..<kR4N { h = fnv1a_u64(h, UInt64(out[i])) }
            chk = h
        }
    }
    emitResult(parallel ? "r4_15c_lut_gcd" : "r4_1t_lut", times, chk)
}

let args = CommandLine.arguments
if args.count < 2 { fputs("Usage: rosetta_swift <bench> [reps] [warmup]\n", stderr); exit(1) }
let bench = args[1]
let reps = args.count >= 3 ? (Int(args[2]) ?? 7) : 7
let warmup = args.count >= 4 ? (Int(args[3]) ?? 3) : 3
switch bench {
case "r1_oop_1t": runR1Oop1T(reps, warmup)
case "r1_soa_1t": runR1Soa(reps, warmup, false)
case "r1_soa_15c_gcd": runR1Soa(reps, warmup, true)
case "r2_1t": runR2(reps, warmup, false)
case "r2_15c_gcd": runR2(reps, warmup, true)
case "r3_dense_1t": runR3Dense(reps, warmup, "r3_dense_1t")
case "r3_dense_15c_neon_gcd": runR3Dense(reps, warmup, "r3_dense_15c_neon_gcd")
case "r3_dense_accel": runR3Dense(reps, warmup, "r3_dense_accel")
case "r3_ternary_1t": runR3Ternary(reps, warmup, false)
case "r3_ternary_15c_gcd": runR3Ternary(reps, warmup, true)
case "r4_1t_lut": runR4(reps, warmup, false)
case "r4_15c_lut_gcd": runR4(reps, warmup, true)
default: fputs("Unknown bench: \(bench)\n", stderr); exit(1)
}
