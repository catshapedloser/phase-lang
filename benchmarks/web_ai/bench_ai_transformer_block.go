package main

import (
	"fmt"
	"math"
)

const (
	SEQ      = 128
	D_MODEL  = 256
	N_HEADS  = 8
	HEAD_DIM = 32
	HALF_DIM = 16
	D_FF     = 512
	N_LAYERS = 2
	LN_10000 = 9.210340371976184
)

func qkvProjPhase(x, xNorm, q, k, v, wNormAttn, wq, wk, wv []float64) {
	const invDModel = 1.0 / 256.0
	for t := 0; t < SEQ; t++ {
		tOff := t * D_MODEL
		ss := 0.0
		for j := 0; j < D_MODEL; j++ {
			xv := x[tOff+j]
			ss += xv * xv
		}
		invRMS := 1.0 / math.Sqrt(ss*invDModel+0.00001)
		for j := 0; j < D_MODEL; j++ {
			xNorm[tOff+j] = x[tOff+j] * invRMS * wNormAttn[j]
		}
		for o := 0; o < D_MODEL; o++ {
			wOff := o * D_MODEL
			accQ := 0.0
			accK := 0.0
			accV := 0.0
			for j := 0; j < D_MODEL; j++ {
				xj := xNorm[tOff+j]
				accQ += xj * wq[wOff+j]
				accK += xj * wk[wOff+j]
				accV += xj * wv[wOff+j]
			}
			q[tOff+o] = accQ
			k[tOff+o] = accK
			v[tOff+o] = accV
		}
	}
}

func ropePhase(q, k, ropeCos, ropeSin []float64) {
	for t := 0; t < SEQ; t++ {
		tOff := t * D_MODEL
		rOff := t * HALF_DIM
		for h := 0; h < N_HEADS; h++ {
			base := tOff + h*HEAD_DIM
			for p := 0; p < HALF_DIM; p++ {
				c := ropeCos[rOff+p]
				s := ropeSin[rOff+p]
				idx0 := base + p*2
				idx1 := idx0 + 1
				q0 := q[idx0]
				q1 := q[idx1]
				q[idx0] = q0*c - q1*s
				q[idx1] = q0*s + q1*c
				k0 := k[idx0]
				k1 := k[idx1]
				k[idx0] = k0*c - k1*s
				k[idx1] = k0*s + k1*c
			}
		}
	}
}

func attentionPhase(q, k, v, attnOut []float64, scaleAttn float64) {
	for th := 0; th < SEQ*N_HEADS; th++ {
		t := th / N_HEADS
		h := th % N_HEADS
		hOff := h * HEAD_DIM
		outBase := th * HEAD_DIM
		qBase := t*D_MODEL + hOff
		for d := 0; d < HEAD_DIM; d++ {
			attnOut[outBase+d] = 0.0
		}
		m := -1.0e30
		l := 0.0
		sEnd := t + 1
		for s := 0; s < sEnd; s++ {
			kBase := s*D_MODEL + hOff
			dot := 0.0
			for d := 0; d < HEAD_DIM; d++ {
				dot += q[qBase+d] * k[kBase+d]
			}
			score := dot * scaleAttn
			if score > m {
				alpha := math.Exp(m - score)
				l = l*alpha + 1.0
				for d := 0; d < HEAD_DIM; d++ {
					attnOut[outBase+d] = attnOut[outBase+d]*alpha + v[kBase+d]
				}
				m = score
			} else {
				w := math.Exp(score - m)
				l += w
				for d := 0; d < HEAD_DIM; d++ {
					attnOut[outBase+d] += w * v[kBase+d]
				}
			}
		}
		invL := 1.0 / l
		for d := 0; d < HEAD_DIM; d++ {
			attnOut[outBase+d] *= invL
		}
	}
}

func outProjFFNPhase(x, xNorm, attnOut, hidden, wo, wNormFFN, wGate, wUp, wDown []float64) {
	const invDModel = 1.0 / 256.0
	for t := 0; t < SEQ; t++ {
		tOff := t * D_MODEL
		hOff := t * D_FF
		for o := 0; o < D_MODEL; o++ {
			wOff := o * D_MODEL
			accO := 0.0
			for j := 0; j < D_MODEL; j++ {
				accO += attnOut[tOff+j] * wo[wOff+j]
			}
			x[tOff+o] += accO
		}
		ss := 0.0
		for j := 0; j < D_MODEL; j++ {
			xv := x[tOff+j]
			ss += xv * xv
		}
		invRMS := 1.0 / math.Sqrt(ss*invDModel+0.00001)
		for j := 0; j < D_MODEL; j++ {
			xNorm[tOff+j] = x[tOff+j] * invRMS * wNormFFN[j]
		}
		for o := 0; o < D_FF; o++ {
			wOff := o * D_MODEL
			accG := 0.0
			accU := 0.0
			for j := 0; j < D_MODEL; j++ {
				xj := xNorm[tOff+j]
				accG += xj * wGate[wOff+j]
				accU += xj * wUp[wOff+j]
			}
			siluG := accG / (1.0 + math.Exp(-accG))
			hidden[hOff+o] = siluG * accU
		}
		for o := 0; o < D_MODEL; o++ {
			wOff := o * D_FF
			accD := 0.0
			for j := 0; j < D_FF; j++ {
				accD += hidden[hOff+j] * wDown[wOff+j]
			}
			x[tOff+o] += accD
		}
	}
}

func main() {
	x := make([]float64, SEQ*D_MODEL)
	xNorm := make([]float64, SEQ*D_MODEL)
	q := make([]float64, SEQ*D_MODEL)
	k := make([]float64, SEQ*D_MODEL)
	v := make([]float64, SEQ*D_MODEL)
	attnOut := make([]float64, SEQ*D_MODEL)
	hidden := make([]float64, SEQ*D_FF)

	wNormAttn := make([]float64, D_MODEL)
	wNormFFN := make([]float64, D_MODEL)
	wq := make([]float64, D_MODEL*D_MODEL)
	wk := make([]float64, D_MODEL*D_MODEL)
	wv := make([]float64, D_MODEL*D_MODEL)
	wo := make([]float64, D_MODEL*D_MODEL)
	wGate := make([]float64, D_FF*D_MODEL)
	wUp := make([]float64, D_FF*D_MODEL)
	wDown := make([]float64, D_MODEL*D_FF)
	ropeCos := make([]float64, SEQ*HALF_DIM)
	ropeSin := make([]float64, SEQ*HALF_DIM)

	for i := 0; i < SEQ*D_MODEL; i++ {
		x[i] = (float64((i*17+13)%251) - 125.0) * 0.008
	}
	for d := 0; d < D_MODEL; d++ {
		wNormAttn[d] = 0.9 + float64(d%23)*0.01
		wNormFFN[d] = 0.85 + float64(d%29)*0.01
	}
	for o := 0; o < D_MODEL; o++ {
		for j := 0; j < D_MODEL; j++ {
			idx := o*D_MODEL + j
			wq[idx] = (float64((o*13+j*7+3)%31) - 15.0) * 0.004
			wk[idx] = (float64((o*11+j*19+5)%31) - 15.0) * 0.004
			wv[idx] = (float64((o*23+j*5+7)%31) - 15.0) * 0.004
			wo[idx] = (float64((o*29+j*17+11)%31) - 15.0) * 0.004
		}
	}
	for o := 0; o < D_FF; o++ {
		for j := 0; j < D_MODEL; j++ {
			idx := o*D_MODEL + j
			wGate[idx] = (float64((o*31+j*13+1)%31) - 15.0) * 0.004
			wUp[idx] = (float64((o*17+j*29+2)%31) - 15.0) * 0.004
		}
	}
	for o := 0; o < D_MODEL; o++ {
		for j := 0; j < D_FF; j++ {
			idx := o*D_FF + j
			wDown[idx] = (float64((o*19+j*37+4)%31) - 15.0) * 0.0028
		}
	}
	for t := 0; t < SEQ; t++ {
		for p := 0; p < HALF_DIM; p++ {
			freq := math.Exp(-((2.0 * float64(p)) / 32.0) * LN_10000)
			angle := float64(t) * freq
			ropeCos[t*HALF_DIM+p] = math.Cos(angle)
			ropeSin[t*HALF_DIM+p] = math.Sin(angle)
		}
	}

	scaleAttn := 1.0 / math.Sqrt(32.0)
	for layer := 0; layer < N_LAYERS; layer++ {
		qkvProjPhase(x, xNorm, q, k, v, wNormAttn, wq, wk, wv)
		ropePhase(q, k, ropeCos, ropeSin)
		attentionPhase(q, k, v, attnOut, scaleAttn)
		outProjFFNPhase(x, xNorm, attnOut, hidden, wo, wNormFFN, wGate, wUp, wDown)
	}

	sum := 0.0
	for i := 0; i < SEQ*D_MODEL; i++ {
		sum += x[i] * (1.0 + float64(i%7)*0.125)
	}
	fmt.Println(int64(sum * 1000.0))
}
