package main

import (
	"fmt"
	"math"
)

const (
	gridN    = 64
	nVerts   = gridN * gridN
	nSubstep = 120
)

func accumConstraint(
	x, y, z, wa float64,
	px, py, pz, invM []float64,
	j int, rest, alpha float64,
	sdx, sdy, sdz, cnt *float64,
) {
	dx := x - px[j]
	dy := y - py[j]
	dz := z - pz[j]
	dist := math.Sqrt(dx*dx + dy*dy + dz*dz)
	if dist > 0.000000001 {
		ca := wa * (-(dist - rest) / (wa + invM[j] + alpha)) / dist
		*sdx += ca * dx
		*sdy += ca * dy
		*sdz += ca * dz
		*cnt += 1.0
	}
}

func xpbdPredict(
	px, py, pz, ox, oy, oz, vx, vy, vz, invM []float64,
	dt, wT float64,
) {
	for i := 0; i < nVerts; i++ {
		curX := px[i]
		curY := py[i]
		curZ := pz[i]
		ox[i] = curX
		oy[i] = curY
		oz[i] = curZ
		if invM[i] > 0.0 {
			fx := 0.65*wT + 0.15*curY
			fy := -9.81
			fz := 2.4 + 1.1*wT + 0.25*(curX-0.5)
			nvx := vx[i] + fx*dt
			nvy := vy[i] + fy*dt
			nvz := vz[i] + fz*dt
			vx[i] = nvx
			vy[i] = nvy
			vz[i] = nvz
			px[i] = curX + nvx*dt
			py[i] = curY + nvy*dt
			pz[i] = curZ + nvz*dt
		}
	}
}

func solveCheckerboardRed(
	px, py, pz, nx, ny, nz, invM []float64,
	spacing, diagRest, bendRest, alphaStruct, alphaShear, alphaBend float64,
) {
	for i := 0; i < nVerts; i++ {
		x, y, z := px[i], py[i], pz[i]
		wa := invM[i]
		r := i / gridN
		c := i % gridN
		if wa > 0.0 && ((r+c)%2) == 0 {
			sdx, sdy, sdz, cnt := 0.0, 0.0, 0.0, 0.0
			if c > 0 {
				accumConstraint(x, y, z, wa, px, py, pz, invM, i-1, spacing, alphaStruct, &sdx, &sdy, &sdz, &cnt)
			}
			if c < 63 {
				accumConstraint(x, y, z, wa, px, py, pz, invM, i+1, spacing, alphaStruct, &sdx, &sdy, &sdz, &cnt)
			}
			if r > 0 {
				accumConstraint(x, y, z, wa, px, py, pz, invM, i-64, spacing, alphaStruct, &sdx, &sdy, &sdz, &cnt)
			}
			if r < 63 {
				accumConstraint(x, y, z, wa, px, py, pz, invM, i+64, spacing, alphaStruct, &sdx, &sdy, &sdz, &cnt)
			}
			if r > 0 && c > 0 {
				accumConstraint(x, y, z, wa, px, py, pz, invM, i-65, diagRest, alphaShear, &sdx, &sdy, &sdz, &cnt)
			}
			if r > 0 && c < 63 {
				accumConstraint(x, y, z, wa, px, py, pz, invM, i-63, diagRest, alphaShear, &sdx, &sdy, &sdz, &cnt)
			}
			if r < 63 && c > 0 {
				accumConstraint(x, y, z, wa, px, py, pz, invM, i+63, diagRest, alphaShear, &sdx, &sdy, &sdz, &cnt)
			}
			if r < 63 && c < 63 {
				accumConstraint(x, y, z, wa, px, py, pz, invM, i+65, diagRest, alphaShear, &sdx, &sdy, &sdz, &cnt)
			}
			if c > 1 {
				accumConstraint(x, y, z, wa, px, py, pz, invM, i-2, bendRest, alphaBend, &sdx, &sdy, &sdz, &cnt)
			}
			if c < 62 {
				accumConstraint(x, y, z, wa, px, py, pz, invM, i+2, bendRest, alphaBend, &sdx, &sdy, &sdz, &cnt)
			}
			if r > 1 {
				accumConstraint(x, y, z, wa, px, py, pz, invM, i-128, bendRest, alphaBend, &sdx, &sdy, &sdz, &cnt)
			}
			if r < 62 {
				accumConstraint(x, y, z, wa, px, py, pz, invM, i+128, bendRest, alphaBend, &sdx, &sdy, &sdz, &cnt)
			}
			if cnt > 0.0 {
				invCnt := 1.0 / cnt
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
	nx, ny, nz, px, py, pz, ox, oy, oz, vx, vy, vz, invM []float64,
	spacing, diagRest, bendRest, alphaStruct, alphaShear, alphaBend float64,
	sx, sy, sz, sr, sr2, invDtDamp float64,
) {
	for i := 0; i < nVerts; i++ {
		x, y, z := nx[i], ny[i], nz[i]
		wa := invM[i]
		r := i / gridN
		c := i % gridN
		if wa > 0.0 {
			if ((r + c) % 2) == 1 {
				sdx, sdy, sdz, cnt := 0.0, 0.0, 0.0, 0.0
				if c > 0 {
					accumConstraint(x, y, z, wa, nx, ny, nz, invM, i-1, spacing, alphaStruct, &sdx, &sdy, &sdz, &cnt)
				}
				if c < 63 {
					accumConstraint(x, y, z, wa, nx, ny, nz, invM, i+1, spacing, alphaStruct, &sdx, &sdy, &sdz, &cnt)
				}
				if r > 0 {
					accumConstraint(x, y, z, wa, nx, ny, nz, invM, i-64, spacing, alphaStruct, &sdx, &sdy, &sdz, &cnt)
				}
				if r < 63 {
					accumConstraint(x, y, z, wa, nx, ny, nz, invM, i+64, spacing, alphaStruct, &sdx, &sdy, &sdz, &cnt)
				}
				if r > 0 && c > 0 {
					accumConstraint(x, y, z, wa, nx, ny, nz, invM, i-65, diagRest, alphaShear, &sdx, &sdy, &sdz, &cnt)
				}
				if r > 0 && c < 63 {
					accumConstraint(x, y, z, wa, nx, ny, nz, invM, i-63, diagRest, alphaShear, &sdx, &sdy, &sdz, &cnt)
				}
				if r < 63 && c > 0 {
					accumConstraint(x, y, z, wa, nx, ny, nz, invM, i+63, diagRest, alphaShear, &sdx, &sdy, &sdz, &cnt)
				}
				if r < 63 && c < 63 {
					accumConstraint(x, y, z, wa, nx, ny, nz, invM, i+65, diagRest, alphaShear, &sdx, &sdy, &sdz, &cnt)
				}
				if c > 1 {
					accumConstraint(x, y, z, wa, nx, ny, nz, invM, i-2, bendRest, alphaBend, &sdx, &sdy, &sdz, &cnt)
				}
				if c < 62 {
					accumConstraint(x, y, z, wa, nx, ny, nz, invM, i+2, bendRest, alphaBend, &sdx, &sdy, &sdz, &cnt)
				}
				if r > 1 {
					accumConstraint(x, y, z, wa, nx, ny, nz, invM, i-128, bendRest, alphaBend, &sdx, &sdy, &sdz, &cnt)
				}
				if r < 62 {
					accumConstraint(x, y, z, wa, nx, ny, nz, invM, i+128, bendRest, alphaBend, &sdx, &sdy, &sdz, &cnt)
				}
				if cnt > 0.0 {
					invCnt := 1.0 / cnt
					x += sdx * invCnt
					y += sdy * invCnt
					z += sdz * invCnt
				}
			}
			cdx, cdy, cdz := x-sx, y-sy, z-sz
			d2 := cdx*cdx + cdy*cdy + cdz*cdz
			if d2 < sr2 && d2 > 0.000000000001 {
				scale := sr / math.Sqrt(d2)
				x = sx + cdx*scale
				y = sy + cdy*scale
				z = sz + cdz*scale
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

func main() {
	spacing := 0.05
	diagRest := spacing * math.Sqrt(2.0)
	bendRest := spacing * 2.0
	dt := 0.004
	invDtDamp := (1.0 / dt) * 0.996
	alphaStruct := 0.000001 / (dt * dt)
	alphaShear := 0.000004 / (dt * dt)
	alphaBend := 0.000016 / (dt * dt)
	sx, sy, sz, sr := 0.0, 0.75, 0.45, 0.55
	sr2 := sr * sr

	px := make([]float64, nVerts)
	py := make([]float64, nVerts)
	pz := make([]float64, nVerts)
	nx := make([]float64, nVerts)
	ny := make([]float64, nVerts)
	nz := make([]float64, nVerts)
	ox := make([]float64, nVerts)
	oy := make([]float64, nVerts)
	oz := make([]float64, nVerts)
	vx := make([]float64, nVerts)
	vy := make([]float64, nVerts)
	vz := make([]float64, nVerts)
	invM := make([]float64, nVerts)

	for row := 0; row < gridN; row++ {
		for col := 0; col < gridN; col++ {
			i := row*gridN + col
			x0 := (float64(col) - 31.5) * spacing
			y0 := 2.0 - float64(row)*spacing
			px[i], nx[i], ox[i] = x0, x0, x0
			py[i], ny[i], oy[i] = y0, y0, y0
			if row == 0 && (col == 0 || col == gridN-1) {
				invM[i] = 0.0
			} else {
				invM[i] = 1.0
			}
		}
	}

	for step := 0; step < nSubstep; step++ {
		phaseT := float64(step%40)*0.05 - 1.0
		wT := 1.0 - phaseT*phaseT
		xpbdPredict(px, py, pz, ox, oy, oz, vx, vy, vz, invM, dt, wT)
		solveCheckerboardRed(px, py, pz, nx, ny, nz, invM, spacing, diagRest, bendRest, alphaStruct, alphaShear, alphaBend)
		solveCheckerboardBlackAndCollide(nx, ny, nz, px, py, pz, ox, oy, oz, vx, vy, vz, invM, spacing, diagRest, bendRest, alphaStruct, alphaShear, alphaBend, sx, sy, sz, sr, sr2, invDtDamp)
	}

	sum := 0.0
	for i := 0; i < nVerts; i++ {
		w := 1.0 + float64(i%7)*0.125
		sum += (px[i]*1.1 + py[i]*1.3 + pz[i]*1.7) * w
	}
	fmt.Println(int64(sum * 1000.0))
}
