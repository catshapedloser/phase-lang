package main

import (
	"fmt"
	"math"
)

const (
	nEntities = 8192
	gridDim   = 32
	nCells    = 1024
	nTicks    = 60
)

func buildGrid(px, py []float64, cellCount, cellOffset, cellCursor, entityCell, sortedIds []int) {
	for c := 0; c < nCells; c++ {
		cellCount[c] = 0
	}

	for i := 0; i < nEntities; i++ {
		cx := int64(px[i] * 0.03125)
		if cx < 0 {
			cx = 0
		}
		if cx > 31 {
			cx = 31
		}
		cy := int64(py[i] * 0.03125)
		if cy < 0 {
			cy = 0
		}
		if cy > 31 {
			cy = 31
		}
		cid := int(cy*32 + cx)
		entityCell[i] = cid
		cellCount[cid]++
	}

	acc := 0
	for c := 0; c < nCells; c++ {
		cellOffset[c] = acc
		cellCursor[c] = acc
		acc += cellCount[c]
	}
	cellOffset[nCells] = acc

	for i := 0; i < nEntities; i++ {
		cid := entityCell[i]
		dst := cellCursor[cid]
		cellCursor[cid] = dst + 1
		sortedIds[dst] = i
	}
}

func boidsStep(px, py, vx, vy, nx, ny, nvx, nvy []float64, cellOffset, sortedIds []int) {
	const (
		dt        = 1.0 / 60.0
		rSep2     = 144.0
		rPerc2    = 1024.0
		maxSpeed  = 140.0
		minSpeed  = 20.0
		maxSpeed2 = 19600.0
		minSpeed2 = 400.0
	)

	for i := 0; i < nEntities; i++ {
		x := px[i]
		y := py[i]
		vxI := vx[i]
		vyI := vy[i]

		cx := int64(x * 0.03125)
		if cx < 0 {
			cx = 0
		}
		if cx > 31 {
			cx = 31
		}
		cy := int64(y * 0.03125)
		if cy < 0 {
			cy = 0
		}
		if cy > 31 {
			cy = 31
		}

		var sepX, sepY, sepCnt float64
		var aliX, aliY, cohX, cohY, cnt float64

		for dyC := int64(0); dyC < 3; dyC++ {
			nyC := int((cy + dyC + 31) % 32)
			rowOff := nyC * gridDim
			for dxC := int64(0); dxC < 3; dxC++ {
				nxC := int((cx + dxC + 31) % 32)
				nc := rowOff + nxC
				start := cellOffset[nc]
				end := cellOffset[nc+1]
				for k := start; k < end; k++ {
					j := sortedIds[k]
					if j != i {
						dx := px[j] - x
						dy := py[j] - y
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
						d2 := dx*dx + dy*dy
						if d2 < rPerc2 && d2 > 0.0001 {
							if d2 < rSep2 {
								invD2 := 1.0 / d2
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

		var fx, fy float64
		if sepCnt > 0.0 {
			invS := 1.0 / sepCnt
			fx += sepX * invS * 48.0
			fy += sepY * invS * 48.0
		}
		if cnt > 0.0 {
			invC := 1.0 / cnt
			fx += (aliX*invC - vxI) * 0.85
			fy += (aliY*invC - vyI) * 0.85
			fx += cohX * invC * 0.45
			fy += cohY * invC * 0.45
		}

		nvxI := vxI + fx*dt
		nvyI := vyI + fy*dt
		sp2 := nvxI*nvxI + nvyI*nvyI
		if sp2 > maxSpeed2 {
			scale := maxSpeed / math.Sqrt(sp2)
			nvxI *= scale
			nvyI *= scale
		} else if sp2 < minSpeed2 && sp2 > 0.000001 {
			scale := minSpeed / math.Sqrt(sp2)
			nvxI *= scale
			nvyI *= scale
		}

		nxI := x + nvxI*dt
		nyI := y + nvyI*dt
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

func main() {
	px := make([]float64, nEntities)
	py := make([]float64, nEntities)
	vx := make([]float64, nEntities)
	vy := make([]float64, nEntities)
	nx := make([]float64, nEntities)
	ny := make([]float64, nEntities)
	nvx := make([]float64, nEntities)
	nvy := make([]float64, nEntities)

	cellCount := make([]int, nCells)
	cellOffset := make([]int, nCells+1)
	cellCursor := make([]int, nCells)
	entityCell := make([]int, nEntities)
	sortedIds := make([]int, nEntities)

	var s int64 = 305419896
	for i := 0; i < nEntities; i++ {
		s = (s*1664525 + 1013904223) % 4294967296
		x0 := float64(s%1024000) * 0.001
		s = (s*1664525 + 1013904223) % 4294967296
		y0 := float64(s%1024000) * 0.001
		s = (s*1664525 + 1013904223) % 4294967296
		vx0 := float64(s%200000)*0.001 - 100.0
		s = (s*1664525 + 1013904223) % 4294967296
		vy0 := float64(s%200000)*0.001 - 100.0
		px[i], py[i], vx[i], vy[i] = x0, y0, vx0, vy0
		nx[i], ny[i], nvx[i], nvy[i] = x0, y0, vx0, vy0
	}

	for step := 0; step < nTicks; step++ {
		if step%2 == 0 {
			buildGrid(px, py, cellCount, cellOffset, cellCursor, entityCell, sortedIds)
			boidsStep(px, py, vx, vy, nx, ny, nvx, nvy, cellOffset, sortedIds)
		} else {
			buildGrid(nx, ny, cellCount, cellOffset, cellCursor, entityCell, sortedIds)
			boidsStep(nx, ny, nvx, nvy, px, py, vx, vy, cellOffset, sortedIds)
		}
	}

	sum := 0.0
	for i := 0; i < nEntities; i++ {
		w := 1.0 + float64(i%13)*0.0625
		sum += (px[i]*0.13 + py[i]*0.17 + vx[i]*0.23 + vy[i]*0.29) * w
	}
	fmt.Println(int64(sum * 100.0))
}
