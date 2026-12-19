import Foundation

let N = 2048
let STEPS = 40

func initBodies(
    _ px: inout [Double],
    _ py: inout [Double],
    _ pz: inout [Double],
    _ vx: inout [Double],
    _ vy: inout [Double],
    _ vz: inout [Double],
    _ mass: inout [Double]
) {
    var s: Int64 = 123456789
    let inv: Double = 1.0 / 2147483648.0
    for i in 0..<N {
        s = (s * 1664525 + 1013904223) & 2147483647
        px[i] = Double(s) * inv * 10.0 - 5.0
        s = (s * 1664525 + 1013904223) & 2147483647
        py[i] = Double(s) * inv * 10.0 - 5.0
        s = (s * 1664525 + 1013904223) & 2147483647
        pz[i] = Double(s) * inv * 10.0 - 5.0
        s = (s * 1664525 + 1013904223) & 2147483647
        vx[i] = Double(s) * inv * 0.2 - 0.1
        s = (s * 1664525 + 1013904223) & 2147483647
        vy[i] = Double(s) * inv * 0.2 - 0.1
        s = (s * 1664525 + 1013904223) & 2147483647
        vz[i] = Double(s) * inv * 0.2 - 0.1
        s = (s * 1664525 + 1013904223) & 2147483647
        mass[i] = 0.5 + Double(s) * inv * 1.5
    }
}

func computeAccelerations(
    _ px: [Double],
    _ py: [Double],
    _ pz: [Double],
    _ mass: [Double],
    _ ax: inout [Double],
    _ ay: inout [Double],
    _ az: inout [Double]
) {
    for i in 0..<N {
        let xi = px[i]
        let yi = py[i]
        let zi = pz[i]
        var fx = 0.0
        var fy = 0.0
        var fz = 0.0
        for j in 0..<N {
            let dx = px[j] - xi
            let dy = py[j] - yi
            let dz = pz[j] - zi
            let r2 = dx * dx + dy * dy + dz * dz + 0.01
            let invR = 1.0 / r2.squareRoot()
            let invR3 = invR * invR * invR
            let f = mass[j] * invR3
            fx += dx * f
            fy += dy * f
            fz += dz * f
        }
        ax[i] = fx
        ay[i] = fy
        az[i] = fz
    }
}

func integrateBodies(
    _ px: inout [Double],
    _ py: inout [Double],
    _ pz: inout [Double],
    _ vx: inout [Double],
    _ vy: inout [Double],
    _ vz: inout [Double],
    _ ax: [Double],
    _ ay: [Double],
    _ az: [Double]
) {
    for i in 0..<N {
        let vxi = vx[i] + ax[i] * 0.005
        let vyi = vy[i] + ay[i] * 0.005
        let vzi = vz[i] + az[i] * 0.005
        vx[i] = vxi
        vy[i] = vyi
        vz[i] = vzi
        px[i] += vxi * 0.005
        py[i] += vyi * 0.005
        pz[i] += vzi * 0.005
    }
}

func checksumBodies(_ px: [Double], _ py: [Double], _ pz: [Double]) -> Int64 {
    var sum: Int64 = 0
    for i in 0..<N {
        let qx = Int64((px[i] * 1000.0).rounded(.down))
        let qy = Int64((py[i] * 1000.0).rounded(.down))
        let qz = Int64((pz[i] * 1000.0).rounded(.down))
        sum &+= qx &+ qy &+ qz
    }
    return sum
}

var px = [Double](repeating: 0.0, count: N)
var py = [Double](repeating: 0.0, count: N)
var pz = [Double](repeating: 0.0, count: N)
var vx = [Double](repeating: 0.0, count: N)
var vy = [Double](repeating: 0.0, count: N)
var vz = [Double](repeating: 0.0, count: N)
var ax = [Double](repeating: 0.0, count: N)
var ay = [Double](repeating: 0.0, count: N)
var az = [Double](repeating: 0.0, count: N)
var mass = [Double](repeating: 0.0, count: N)

initBodies(&px, &py, &pz, &vx, &vy, &vz, &mass)

for _ in 0..<STEPS {
    computeAccelerations(px, py, pz, mass, &ax, &ay, &az)
    integrateBodies(&px, &py, &pz, &vx, &vy, &vz, ax, ay, az)
}

print(checksumBodies(px, py, pz))
