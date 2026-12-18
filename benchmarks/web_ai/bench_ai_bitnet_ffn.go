package main

import (
	"fmt"
	"math"
)

const (
	tCount  = 512
	dModel  = 128
	dFF     = 256
	nLayers = 2
)

func bitnetFFNLayer(
	x []float64,
	xNorm []float64,
	hidden []float64,
	gamma []float64,
	wGate []int8,
	wUp []int8,
	wDown []int8,
	scaleUp float64,
	scaleDown float64,
) {
	invDModel := 1.0 / float64(dModel)
	for t := 0; t < tCount; t++ {
		tOff := t * dModel
		hOff := t * dFF
		ss := 0.0
		for j := 0; j < dModel; j++ {
			v := x[tOff+j]
			ss += v * v
		}
		invRMS := 1.0 / math.Sqrt(ss*invDModel+0.00001)
		for j := 0; j < dModel; j++ {
			xNorm[tOff+j] = x[tOff+j] * invRMS * gamma[j]
		}
		for o := 0; o < dFF; o++ {
			wOff := o * dModel
			accG := 0.0
			accU := 0.0
			for k := 0; k < dModel; k++ {
				xk := xNorm[tOff+k]
				accG += xk * float64(wGate[wOff+k])
				accU += xk * float64(wUp[wOff+k])
			}
			g := accG * scaleUp
			u := accU * scaleUp
			siluG := g / (1.0 + math.Exp(-g))
			hidden[hOff+o] = siluG * u
		}
		for j := 0; j < dModel; j++ {
			wdOff := j * dFF
			accD := 0.0
			for o := 0; o < dFF; o++ {
				accD += hidden[hOff+o] * float64(wDown[wdOff+o])
			}
			x[tOff+j] += accD * scaleDown
		}
	}
}

func main() {
	x := make([]float64, tCount*dModel)
	xNorm := make([]float64, tCount*dModel)
	hidden := make([]float64, tCount*dFF)
	gamma := make([]float64, dModel)
	wGate := make([]int8, dFF*dModel)
	wUp := make([]int8, dFF*dModel)
	wDown := make([]int8, dModel*dFF)

	for i := 0; i < tCount*dModel; i++ {
		x[i] = (float64((i*17+13)%251) - 125.0) * 0.008
	}
	for j := 0; j < dModel; j++ {
		gamma[j] = 0.85 + float64(j%31)*0.01
	}
	for o := 0; o < dFF; o++ {
		for k := 0; k < dModel; k++ {
			vg := (o*31 + k*17 + (o%7)*(k%5) + 1) % 3
			vu := (o*23 + k*29 + (o%11)*(k%7) + 2) % 3
			wGate[o*dModel+k] = int8(vg) - 1
			wUp[o*dModel+k] = int8(vu) - 1
		}
	}
	for j := 0; j < dModel; j++ {
		for o := 0; o < dFF; o++ {
			vd := (j*19 + o*37 + (j%13)*(o%5)) % 3
			wDown[j*dFF+o] = int8(vd) - 1
		}
	}

	scaleUp := 1.0 / math.Sqrt(float64(dModel))
	scaleDown := 1.0 / math.Sqrt(float64(dFF))

	for layer := 0; layer < nLayers; layer++ {
		bitnetFFNLayer(x, xNorm, hidden, gamma, wGate, wUp, wDown, scaleUp, scaleDown)
	}

	sum := 0.0
	for i := 0; i < tCount*dModel; i++ {
		sum += x[i] * (1.0 + float64(i%7)*0.125)
	}
	fmt.Println(int64(sum * 1000.0))
}
