import Foundation

let nEntities = 8192
let gridDim = 32
let nCells = 1024
let nTicks = 60

func buildGrid(
    _ px: [Double],
    _ py: [Double],
    _ cellCount: inout [Int],
    _ cellOffset: inout [Int],
    _ cellCursor: inout [Int],
    _ entityCell: inout [Int],
    _ sortedIds: inout [Int]
) {
    for c in 0..<nCells {
        cellCount[c] = 0
    }

    for i in 0..<nEntities {
        var cx = Int64(px[i] * 0.03125)
        if cx < 0 { cx = 0 }
        if cx > 31 { cx = 31 }
        var cy = Int64(py[i] * 0.03125)
        if cy < 0 { cy = 0 }
        if cy > 31 { cy = 31 }
        let cid = Int(cy * 32 + cx)
        entityCell[i] = cid
        cellCount[cid] += 1
    }

    var acc = 0
    for c in 0..<nCells {
        cellOffset[c] = acc
        cellCursor[c] = acc
        acc += cellCount[c]
    }
    cellOffset[nCells] = acc

    for i in 0..<nEntities {
        let cid = entityCell[i]
        let dst = cellCursor[cid]
        cellCursor[cid] = dst + 1
        sortedIds[dst] = i
    }
}

func boidsStep(
    _ px: [Double], _ py: [Double],
    _ vx: [Double], _ vy: [Double],
    _ nx: inout [Double], _ ny: inout [Double],
    _ nvx: inout [Double], _ nvy: inout [Double],
    _ cellOffset: [Int],
    _ sortedIds: [Int]
) {
    let dt = 1.0 / 60.0
    let rSep2 = 144.0
    let rPerc2 = 1024.0
    let maxSpeed = 140.0
    let minSpeed = 20.0
    let maxSpeed2 = 19600.0
    let minSpeed2 = 400.0

    for i in 0..<nEntities {
        let x = px[i]
        let y = py[i]
        let vxI = vx[i]
        let vyI = vy[i]

        var cx = Int64(x * 0.03125)
        if cx < 0 { cx = 0 }
        if cx > 31 { cx = 31 }
        var cy = Int64(y * 0.03125)
        if cy < 0 { cy = 0 }
        if cy > 31 { cy = 31 }

        var sepX = 0.0
        var sepY = 0.0
        var sepCnt = 0.0
        var aliX = 0.0
        var aliY = 0.0
        var cohX = 0.0
        var cohY = 0.0
        var cnt = 0.0

        for dyC in 0..<3 {
            let nyC = Int((cy + Int64(dyC) + 31) % 32)
            let rowOff = nyC * gridDim
            for dxC in 0..<3 {
                let nxC = Int((cx + Int64(dxC) + 31) % 32)
                let nc = rowOff + nxC
                let start = cellOffset[nc]
                let end = cellOffset[nc + 1]
                for k in start..<end {
                    let j = sortedIds[k]
                    if j != i {
                        var dx = px[j] - x
                        var dy = py[j] - y
                        if dx > 512.0 {
                            dx -= 1024.0
                        } else if dx < -512.0 {
                            dx += 1024.0
                        }
                        if dy > 512.0 {
                            dy -= 1024.0
                        } else if dy < -512.0 {
                            dy += 1024.0
                        }
                        let d2 = dx * dx + dy * dy
                        if d2 < rPerc2 && d2 > 0.0001 {
                            if d2 < rSep2 {
                                let invD2 = 1.0 / d2
                                sepX -= dx * invD2
                                sepY -= dy * invD2
                                sepCnt += 1.0
                            }
                            aliX += vx[j]
                            aliY += vy[j]
                            cohX += dx
                            cohY += dy
                            cnt += 1.0
                        }
                    }
                }
            }
        }

        var fx = 0.0
        var fy = 0.0
        if sepCnt > 0.0 {
            let invS = 1.0 / sepCnt
            fx += sepX * invS * 48.0
            fy += sepY * invS * 48.0
        }
        if cnt > 0.0 {
            let invC = 1.0 / cnt
            fx += (aliX * invC - vxI) * 0.85
            fy += (aliY * invC - vyI) * 0.85
            fx += cohX * invC * 0.45
            fy += cohY * invC * 0.45
        }

        var nvxI = vxI + fx * dt
        var nvyI = vyI + fy * dt
        let sp2 = nvxI * nvxI + nvyI * nvyI
        if sp2 > maxSpeed2 {
            let scale = maxSpeed / sp2.squareRoot()
            nvxI *= scale
            nvyI *= scale
        } else if sp2 < minSpeed2 && sp2 > 0.000001 {
            let scale = minSpeed / sp2.squareRoot()
            nvxI *= scale
            nvyI *= scale
        }

        var nxI = x + nvxI * dt
        var nyI = y + nvyI * dt
        if nxI >= 1024.0 {
            nxI -= 1024.0
        } else if nxI < 0.0 {
            nxI += 1024.0
        }
        if nyI >= 1024.0 {
            nyI -= 1024.0
        } else if nyI < 0.0 {
            nyI += 1024.0
        }

        nx[i] = nxI
        ny[i] = nyI
        nvx[i] = nvxI
        nvy[i] = nvyI
    }
}

var px = [Double](repeating: 0.0, count: nEntities)
var py = [Double](repeating: 0.0, count: nEntities)
var vx = [Double](repeating: 0.0, count: nEntities)
var vy = [Double](repeating: 0.0, count: nEntities)
var nx = [Double](repeating: 0.0, count: nEntities)
var ny = [Double](repeating: 0.0, count: nEntities)
var nvx = [Double](repeating: 0.0, count: nEntities)
var nvy = [Double](repeating: 0.0, count: nEntities)

var cellCount = [Int](repeating: 0, count: nCells)
var cellOffset = [Int](repeating: 0, count: nCells + 1)
var cellCursor = [Int](repeating: 0, count: nCells)
var entityCell = [Int](repeating: 0, count: nEntities)
var sortedIds = [Int](repeating: 0, count: nEntities)

var s: Int64 = 305419896
for i in 0..<nEntities {
    s = (s * 1664525 + 1013904223) % 4294967296
    let x0 = Double(s % 1024000) * 0.001
    s = (s * 1664525 + 1013904223) % 4294967296
    let y0 = Double(s % 1024000) * 0.001
    s = (s * 1664525 + 1013904223) % 4294967296
    let vx0 = Double(s % 200000) * 0.001 - 100.0
    s = (s * 1664525 + 1013904223) % 4294967296
    let vy0 = Double(s % 200000) * 0.001 - 100.0
    px[i] = x0; py[i] = y0; vx[i] = vx0; vy[i] = vy0
    nx[i] = x0; ny[i] = y0; nvx[i] = vx0; nvy[i] = vy0
}

for step in 0..<nTicks {
    if step % 2 == 0 {
        buildGrid(px, py, &cellCount, &cellOffset, &cellCursor, &entityCell, &sortedIds)
        boidsStep(px, py, vx, vy, &nx, &ny, &nvx, &nvy, cellOffset, sortedIds)
    } else {
        buildGrid(nx, ny, &cellCount, &cellOffset, &cellCursor, &entityCell, &sortedIds)
        boidsStep(nx, ny, nvx, nvy, &px, &py, &vx, &vy, cellOffset, sortedIds)
    }
}

var sum = 0.0
for i in 0..<nEntities {
    let w = 1.0 + Double(i % 13) * 0.0625
    sum += (px[i] * 0.13 + py[i] * 0.17 + vx[i] * 0.23 + vy[i] * 0.29) * w
}
print(Int64(sum * 100.0))
