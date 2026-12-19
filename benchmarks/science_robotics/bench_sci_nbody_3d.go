package main

import (
	"fmt"
	"math"
)

const (
	numBodies = 2048
	numSteps  = 40
)

func initBodies(px, py, pz, vx, vy, vz, mass []float64) {
	var s int64 = 123456789
	inv := 1.0 / 2147483648.0
	for i := 0; i < numBodies; i++ {
		s = (s*1664525 + 1013904223) & 2147483647
		px[i] = float64(s)*inv*10.0 - 5.0
		s = (s*1664525 + 1013904223) & 2147483647
		py[i] = float64(s)*inv*10.0 - 5.0
		s = (s*1664525 + 1013904223) & 2147483647
		pz[i] = float64(s)*inv*10.0 - 5.0
		s = (s*1664525 + 1013904223) & 2147483647
		vx[i] = float64(s)*inv*0.2 - 0.1
		s = (s*1664525 + 1013904223) & 2147483647
		vy[i] = float64(s)*inv*0.2 - 0.1
		s = (s*1664525 + 1013904223) & 2147483647
		vz[i] = float64(s)*inv*0.2 - 0.1
		s = (s*1664525 + 1013904223) & 2147483647
		mass[i] = 0.5 + float64(s)*inv*1.5
	}
}

func computeAccelerations(px, py, pz, mass, ax, ay, az []float64) {
	for i := 0; i < numBodies; i++ {
		xi := px[i]
		yi := py[i]
		zi := pz[i]
		fx := 0.0
		fy := 0.0
		fz := 0.0
		for j := 0; j < numBodies; j++ {
			dx := px[j] - xi
			dy := py[j] - yi
			dz := pz[j] - zi
			r2 := dx*dx + dy*dy + dz*dz + 0.01
			invR := 1.0 / math.Sqrt(r2)
			invR3 := invR * invR * invR
			f := mass[j] * invR3
			fx += dx * f
			fy += dy * f
			fz += dz * f
		}
		ax[i] = fx
		ay[i] = fy
		az[i] = fz
	}
}

func integrateBodies(px, py, pz, vx, vy, vz, ax, ay, az []float64) {
	for i := 0; i < numBodies; i++ {
		vxi := vx[i] + ax[i]*0.005
		vyi := vy[i] + ay[i]*0.005
		vzi := vz[i] + az[i]*0.005
		vx[i] = vxi
		vy[i] = vyi
		vz[i] = vzi
		px[i] += vxi * 0.005
		py[i] += vyi * 0.005
		pz[i] += vzi * 0.005
	}
}

func checksumBodies(px, py, pz []float64) int64 {
	var sum int64
	for i := 0; i < numBodies; i++ {
		qx := int64(math.Floor(px[i] * 1000.0))
		qy := int64(math.Floor(py[i] * 1000.0))
		qz := int64(math.Floor(pz[i] * 1000.0))
		sum += qx + qy + qz
	}
	return sum
}

func main() {
	px := make([]float64, numBodies)
	py := make([]float64, numBodies)
	pz := make([]float64, numBodies)
	vx := make([]float64, numBodies)
	vy := make([]float64, numBodies)
	vz := make([]float64, numBodies)
	ax := make([]float64, numBodies)
	ay := make([]float64, numBodies)
	az := make([]float64, numBodies)
	mass := make([]float64, numBodies)

	initBodies(px, py, pz, vx, vy, vz, mass)

	for step := 0; step < numSteps; step++ {
		computeAccelerations(px, py, pz, mass, ax, ay, az)
		integrateBodies(px, py, pz, vx, vy, vz, ax, ay, az)
	}

	fmt.Println(checksumBodies(px, py, pz))
}
