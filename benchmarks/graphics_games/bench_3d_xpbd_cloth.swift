import Foundation

let GRID_N = 64
let N_VERTS = GRID_N * GRID_N
let N_SUBSTEPS = 120

@inline(__always)
func accumConstraint(
    _ x: Double, _ y: Double, _ z: Double, _ wa: Double,
    _ px: UnsafePointer<Double>, _ py: UnsafePointer<Double>, _ pz: UnsafePointer<Double>,
    _ invM: UnsafePointer<Double>,
    _ j: Int, _ rest: Double, _ alpha: Double,
    _ sdx: inout Double, _ sdy: inout Double, _ sdz: inout Double, _ cnt: inout Double
) {
    let dx = x - px[j]
    let dy = y - py[j]
    let dz = z - pz[j]
    let dist = sqrt(dx * dx + dy * dy + dz * dz)
    if dist > 0.000000001 {
        let ca = wa * (-(dist - rest) / (wa + invM[j] + alpha)) / dist
        sdx += ca * dx
        sdy += ca * dy
        sdz += ca * dz
        cnt += 1.0
    }
}

func xpbdPredict(
    _ px: UnsafeMutablePointer<Double>, _ py: UnsafeMutablePointer<Double>, _ pz: UnsafeMutablePointer<Double>,
    _ ox: UnsafeMutablePointer<Double>, _ oy: UnsafeMutablePointer<Double>, _ oz: UnsafeMutablePointer<Double>,
    _ vx: UnsafeMutablePointer<Double>, _ vy: UnsafeMutablePointer<Double>, _ vz: UnsafeMutablePointer<Double>,
    _ invM: UnsafePointer<Double>,
    _ dt: Double, _ wT: Double
) {
    for i in 0..<N_VERTS {
        let curX = px[i]
        let curY = py[i]
        let curZ = pz[i]
        ox[i] = curX
        oy[i] = curY
        oz[i] = curZ
        if invM[i] > 0.0 {
            let fx = 0.65 * wT + 0.15 * curY
            let fy = -9.81
            let fz = 2.4 + 1.1 * wT + 0.25 * (curX - 0.5)
            let nvx = vx[i] + fx * dt
            let nvy = vy[i] + fy * dt
            let nvz = vz[i] + fz * dt
            vx[i] = nvx
            vy[i] = nvy
            vz[i] = nvz
            px[i] = curX + nvx * dt
            py[i] = curY + nvy * dt
            pz[i] = curZ + nvz * dt
        }
    }
}

func solveCheckerboardRed(
    _ px: UnsafePointer<Double>, _ py: UnsafePointer<Double>, _ pz: UnsafePointer<Double>,
    _ nx: UnsafeMutablePointer<Double>, _ ny: UnsafeMutablePointer<Double>, _ nz: UnsafeMutablePointer<Double>,
    _ invM: UnsafePointer<Double>,
    _ spacing: Double, _ diagRest: Double, _ bendRest: Double,
    _ alphaStruct: Double, _ alphaShear: Double, _ alphaBend: Double
) {
    for i in 0..<N_VERTS {
        var x = px[i]
        var y = py[i]
        var z = pz[i]
        let wa = invM[i]
        let r = i / GRID_N
        let c = i % GRID_N
        if wa > 0.0 && ((r + c) % 2) == 0 {
            var sdx = 0.0
            var sdy = 0.0
            var sdz = 0.0
            var cnt = 0.0
            if c > 0 { accumConstraint(x, y, z, wa, px, py, pz, invM, i - 1, spacing, alphaStruct, &sdx, &sdy, &sdz, &cnt) }
            if c < 63 { accumConstraint(x, y, z, wa, px, py, pz, invM, i + 1, spacing, alphaStruct, &sdx, &sdy, &sdz, &cnt) }
            if r > 0 { accumConstraint(x, y, z, wa, px, py, pz, invM, i - 64, spacing, alphaStruct, &sdx, &sdy, &sdz, &cnt) }
            if r < 63 { accumConstraint(x, y, z, wa, px, py, pz, invM, i + 64, spacing, alphaStruct, &sdx, &sdy, &sdz, &cnt) }
            if r > 0 && c > 0 { accumConstraint(x, y, z, wa, px, py, pz, invM, i - 65, diagRest, alphaShear, &sdx, &sdy, &sdz, &cnt) }
            if r > 0 && c < 63 { accumConstraint(x, y, z, wa, px, py, pz, invM, i - 63, diagRest, alphaShear, &sdx, &sdy, &sdz, &cnt) }
            if r < 63 && c > 0 { accumConstraint(x, y, z, wa, px, py, pz, invM, i + 63, diagRest, alphaShear, &sdx, &sdy, &sdz, &cnt) }
            if r < 63 && c < 63 { accumConstraint(x, y, z, wa, px, py, pz, invM, i + 65, diagRest, alphaShear, &sdx, &sdy, &sdz, &cnt) }
            if c > 1 { accumConstraint(x, y, z, wa, px, py, pz, invM, i - 2, bendRest, alphaBend, &sdx, &sdy, &sdz, &cnt) }
            if c < 62 { accumConstraint(x, y, z, wa, px, py, pz, invM, i + 2, bendRest, alphaBend, &sdx, &sdy, &sdz, &cnt) }
            if r > 1 { accumConstraint(x, y, z, wa, px, py, pz, invM, i - 128, bendRest, alphaBend, &sdx, &sdy, &sdz, &cnt) }
            if r < 62 { accumConstraint(x, y, z, wa, px, py, pz, invM, i + 128, bendRest, alphaBend, &sdx, &sdy, &sdz, &cnt) }
            if cnt > 0.0 {
                let invCnt = 1.0 / cnt
                x += sdx * invCnt
                y += sdy * invCnt
                z += sdz * invCnt
            }
        }
        nx[i] = x
        ny[i] = y
        nz[i] = z
    }
}

func solveCheckerboardBlackAndCollide(
    _ nx: UnsafePointer<Double>, _ ny: UnsafePointer<Double>, _ nz: UnsafePointer<Double>,
    _ px: UnsafeMutablePointer<Double>, _ py: UnsafeMutablePointer<Double>, _ pz: UnsafeMutablePointer<Double>,
    _ ox: UnsafePointer<Double>, _ oy: UnsafePointer<Double>, _ oz: UnsafePointer<Double>,
    _ vx: UnsafeMutablePointer<Double>, _ vy: UnsafeMutablePointer<Double>, _ vz: UnsafeMutablePointer<Double>,
    _ invM: UnsafePointer<Double>,
    _ spacing: Double, _ diagRest: Double, _ bendRest: Double,
    _ alphaStruct: Double, _ alphaShear: Double, _ alphaBend: Double,
    _ sx: Double, _ sy: Double, _ sz: Double, _ sr: Double, _ sr2: Double,
    _ invDtDamp: Double
) {
    for i in 0..<N_VERTS {
        var x = nx[i]
        var y = ny[i]
        var z = nz[i]
        let wa = invM[i]
        let r = i / GRID_N
        let c = i % GRID_N
        if wa > 0.0 {
            if ((r + c) % 2) == 1 {
                var sdx = 0.0
                var sdy = 0.0
                var sdz = 0.0
                var cnt = 0.0
                if c > 0 { accumConstraint(x, y, z, wa, nx, ny, nz, invM, i - 1, spacing, alphaStruct, &sdx, &sdy, &sdz, &cnt) }
                if c < 63 { accumConstraint(x, y, z, wa, nx, ny, nz, invM, i + 1, spacing, alphaStruct, &sdx, &sdy, &sdz, &cnt) }
                if r > 0 { accumConstraint(x, y, z, wa, nx, ny, nz, invM, i - 64, spacing, alphaStruct, &sdx, &sdy, &sdz, &cnt) }
                if r < 63 { accumConstraint(x, y, z, wa, nx, ny, nz, invM, i + 64, spacing, alphaStruct, &sdx, &sdy, &sdz, &cnt) }
                if r > 0 && c > 0 { accumConstraint(x, y, z, wa, nx, ny, nz, invM, i - 65, diagRest, alphaShear, &sdx, &sdy, &sdz, &cnt) }
                if r > 0 && c < 63 { accumConstraint(x, y, z, wa, nx, ny, nz, invM, i - 63, diagRest, alphaShear, &sdx, &sdy, &sdz, &cnt) }
                if r < 63 && c > 0 { accumConstraint(x, y, z, wa, nx, ny, nz, invM, i + 63, diagRest, alphaShear, &sdx, &sdy, &sdz, &cnt) }
                if r < 63 && c < 63 { accumConstraint(x, y, z, wa, nx, ny, nz, invM, i + 65, diagRest, alphaShear, &sdx, &sdy, &sdz, &cnt) }
                if c > 1 { accumConstraint(x, y, z, wa, nx, ny, nz, invM, i - 2, bendRest, alphaBend, &sdx, &sdy, &sdz, &cnt) }
                if c < 62 { accumConstraint(x, y, z, wa, nx, ny, nz, invM, i + 2, bendRest, alphaBend, &sdx, &sdy, &sdz, &cnt) }
                if r > 1 { accumConstraint(x, y, z, wa, nx, ny, nz, invM, i - 128, bendRest, alphaBend, &sdx, &sdy, &sdz, &cnt) }
                if r < 62 { accumConstraint(x, y, z, wa, nx, ny, nz, invM, i + 128, bendRest, alphaBend, &sdx, &sdy, &sdz, &cnt) }
                if cnt > 0.0 {
                    let invCnt = 1.0 / cnt
                    x += sdx * invCnt
                    y += sdy * invCnt
                    z += sdz * invCnt
                }
            }
            let cdx = x - sx
            let cdy = y - sy
            let cdz = z - sz
            let d2 = cdx * cdx + cdy * cdy + cdz * cdz
            if d2 < sr2 && d2 > 0.000000000001 {
                let scale = sr / sqrt(d2)
                x = sx + cdx * scale
                y = sy + cdy * scale
                z = sz + cdz * scale
            }
            vx[i] = (x - ox[i]) * invDtDamp
            vy[i] = (y - oy[i]) * invDtDamp
            vz[i] = (z - oz[i]) * invDtDamp
        }
        px[i] = x
        py[i] = y
        pz[i] = z
    }
}

let spacing = 0.05
let diagRest = spacing * sqrt(2.0)
let bendRest = spacing * 2.0
let dt = 0.004
let invDtDamp = (1.0 / dt) * 0.996
let alphaStruct = 0.000001 / (dt * dt)
let alphaShear = 0.000004 / (dt * dt)
let alphaBend = 0.000016 / (dt * dt)
let sx = 0.0
let sy = 0.75
let sz = 0.45
let sr = 0.55
let sr2 = sr * sr

var px = [Double](repeating: 0.0, count: N_VERTS)
var py = [Double](repeating: 0.0, count: N_VERTS)
var pz = [Double](repeating: 0.0, count: N_VERTS)
var nx = [Double](repeating: 0.0, count: N_VERTS)
var ny = [Double](repeating: 0.0, count: N_VERTS)
var nz = [Double](repeating: 0.0, count: N_VERTS)
var ox = [Double](repeating: 0.0, count: N_VERTS)
var oy = [Double](repeating: 0.0, count: N_VERTS)
var oz = [Double](repeating: 0.0, count: N_VERTS)
var vx = [Double](repeating: 0.0, count: N_VERTS)
var vy = [Double](repeating: 0.0, count: N_VERTS)
var vz = [Double](repeating: 0.0, count: N_VERTS)
var invM = [Double](repeating: 1.0, count: N_VERTS)

for row in 0..<GRID_N {
    for col in 0..<GRID_N {
        let i = row * GRID_N + col
        let x0 = (Double(col) - 31.5) * spacing
        let y0 = 2.0 - Double(row) * spacing
        px[i] = x0; nx[i] = x0; ox[i] = x0
        py[i] = y0; ny[i] = y0; oy[i] = y0
        if row == 0 && (col == 0 || col == GRID_N - 1) {
            invM[i] = 0.0
        }
    }
}

px.withUnsafeMutableBufferPointer { pxp in
  py.withUnsafeMutableBufferPointer { pyp in
    pz.withUnsafeMutableBufferPointer { pzp in
      nx.withUnsafeMutableBufferPointer { nxp in
        ny.withUnsafeMutableBufferPointer { nyp in
          nz.withUnsafeMutableBufferPointer { nzp in
            ox.withUnsafeMutableBufferPointer { oxp in
              oy.withUnsafeMutableBufferPointer { oyp in
                oz.withUnsafeMutableBufferPointer { ozp in
                  vx.withUnsafeMutableBufferPointer { vxp in
                    vy.withUnsafeMutableBufferPointer { vyp in
                      vz.withUnsafeMutableBufferPointer { vzp in
                        invM.withUnsafeBufferPointer { imp in
                          for step in 0..<N_SUBSTEPS {
                              let phaseT = Double(step % 40) * 0.05 - 1.0
                              let wT = 1.0 - phaseT * phaseT
                              xpbdPredict(pxp.baseAddress!, pyp.baseAddress!, pzp.baseAddress!, oxp.baseAddress!, oyp.baseAddress!, ozp.baseAddress!, vxp.baseAddress!, vyp.baseAddress!, vzp.baseAddress!, imp.baseAddress!, dt, wT)
                              solveCheckerboardRed(pxp.baseAddress!, pyp.baseAddress!, pzp.baseAddress!, nxp.baseAddress!, nyp.baseAddress!, nzp.baseAddress!, imp.baseAddress!, spacing, diagRest, bendRest, alphaStruct, alphaShear, alphaBend)
                              solveCheckerboardBlackAndCollide(nxp.baseAddress!, nyp.baseAddress!, nzp.baseAddress!, pxp.baseAddress!, pyp.baseAddress!, pzp.baseAddress!, oxp.baseAddress!, oyp.baseAddress!, ozp.baseAddress!, vxp.baseAddress!, vyp.baseAddress!, vzp.baseAddress!, imp.baseAddress!, spacing, diagRest, bendRest, alphaStruct, alphaShear, alphaBend, sx, sy, sz, sr, sr2, invDtDamp)
                          }
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

var sum = 0.0
for i in 0..<N_VERTS {
    let w = 1.0 + Double(i % 7) * 0.125
    sum += (px[i] * 1.1 + py[i] * 1.3 + pz[i] * 1.7) * w
}
print(Int64(sum * 1000.0))
