package main

import "fmt"

const (
	gridW = 256
	gridH = 256
	gridN = gridW * gridH
	steps = 80
)

func initMedium(c2 []float64) {
	for y := 0; y < gridH; y++ {
		row := y * gridW
		dy := int64(y) - 128
		dy2 := dy * dy
		var base float64
		if y < 88 {
			base = 0.15
		} else if y < 176 {
			base = 0.19
		} else {
			base = 0.13
		}
		for x := 0; x < gridW; x++ {
			dx := int64(x) - 128
			r2 := dx*dx + dy2
			if r2 <= 676 {
				c2[row+x] = 0.22
			} else {
				c2[row+x] = base
			}
		}
	}
}

func fdtdStep(uPrev, uCurr, uNext, c2 []float64) {
	for idx := 0; idx < gridN; idx++ {
		y := idx >> 8
		x := idx & 255
		if y >= 1 && y < 255 && x >= 1 && x < 255 {
			center := uCurr[idx]
			lap := uCurr[idx-1] + uCurr[idx+1] + uCurr[idx-256] + uCurr[idx+256] - 4.0*center
			damp := 1.0
			if y < 8 || y >= 248 || x < 8 || x >= 248 {
				damp = 0.996
			}
			uNext[idx] = damp * (2.0*center - uPrev[idx] + c2[idx]*lap)
		} else {
			uNext[idx] = 0.0
		}
	}
}

func checksumField(u []float64) int64 {
	var sum int64
	for idx := 0; idx < gridN; idx++ {
		q := int64(u[idx] * 1000000.0)
		w := int64((idx % 131) + 1)
		sum += q * w
	}
	return sum
}

func main() {
	u0 := make([]float64, gridN)
	u1 := make([]float64, gridN)
	u2 := make([]float64, gridN)
	c2 := make([]float64, gridN)

	initMedium(c2)

	src1 := 100*gridW + 100
	src2 := 100*gridW + 156

	for t := 0; t < steps; t++ {
		d := (float64(t) - 12.0) * 0.22
		a := d * d
		amp := (1.0 - 2.0*a) / (1.0 + a*a*2.5)
		switch t % 3 {
		case 0:
			u1[src1] += amp
			u1[src2] += amp
			fdtdStep(u0, u1, u2, c2)
		case 1:
			u2[src1] += amp
			u2[src2] += amp
			fdtdStep(u1, u2, u0, c2)
		default:
			u0[src1] += amp
			u0[src2] += amp
			fdtdStep(u2, u0, u1, c2)
		}
	}

	var ck int64
	switch (steps - 1) % 3 {
	case 0:
		ck = checksumField(u2)
	case 1:
		ck = checksumField(u0)
	default:
		ck = checksumField(u1)
	}
	fmt.Println(ck)
}
