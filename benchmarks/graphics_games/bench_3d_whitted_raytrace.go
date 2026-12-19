package main

import (
	"fmt"
	"math"
)

func clampF64(x, lo, hi float64) float64 {
	if x < lo {
		return lo
	}
	if x > hi {
		return hi
	}
	return x
}

func absF64(x float64) float64 {
	if x < 0.0 {
		return -x
	}
	return x
}

func lerpF64(a, b, t float64) float64 {
	return a + (b-a)*t
}

func acesGamma(x float64) float64 {
	cx := 0.0
	if x > 0.0 {
		cx = x
	}
	num := cx * (2.51*cx + 0.03)
	den := cx*(2.43*cx+0.59) + 0.14
	mapped := clampF64(num/den, 0.0, 1.0)
	return math.Sqrt(mapped)
}

func hitSphere(ox, oy, oz, dx, dy, dz, cx, cy, cz, r, tMax float64) float64 {
	ocx := ox - cx
	ocy := oy - cy
	ocz := oz - cz
	b := ocx*dx + ocy*dy + ocz*dz
	c := ocx*ocx + ocy*ocy + ocz*ocz - r*r
	disc := b*b - c
	if disc <= 0.0 {
		return -1.0
	}
	sq := math.Sqrt(disc)
	t0 := -b - sq
	if t0 > 0.001 && t0 < tMax {
		return t0
	}
	t1 := -b + sq
	if t1 > 0.001 && t1 < tMax {
		return t1
	}
	return -1.0
}

func inShadow(ox, oy, oz, lx, ly, lz, maxDist float64) float64 {
	if hitSphere(ox, oy, oz, lx, ly, lz, 0.05, 0.38, -0.55, 1.38, maxDist) > 0.0 {
		return 0.18
	}
	if hitSphere(ox, oy, oz, lx, ly, lz, -2.05, 0.05, 0.95, 1.05, maxDist) > 0.0 {
		return 0.58
	}
	if hitSphere(ox, oy, oz, lx, ly, lz, 2.10, -0.02, 0.55, 0.98, maxDist) > 0.0 {
		return 0.18
	}
	return 1.0
}

func checkerDark(px, pz float64) int64 {
	s := math.Floor(px*0.90) + math.Floor(pz*0.90)
	halfS := math.Floor(s * 0.5)
	rem := s - 2.0*halfS
	if rem < 0.5 {
		return 1
	}
	return 0
}

func evalSkyR(dx, dy, dz float64) float64 {
	t := clampF64(dy*0.85+0.15, 0.0, 1.0)
	hz := 1.0 - clampF64(absF64(dy)*4.0, 0.0, 1.0)
	hz2 := hz * hz
	ld := clampF64(dx*0.52+dy*0.68+dz*0.51, 0.0, 1.0)
	l2 := ld * ld
	l4 := l2 * l2
	l8 := l4 * l4
	l16 := l8 * l8
	return lerpF64(0.10, 0.02, t) + 0.18*hz2 + 0.42*l16
}

func evalSkyG(dx, dy, dz float64) float64 {
	t := clampF64(dy*0.85+0.15, 0.0, 1.0)
	hz := 1.0 - clampF64(absF64(dy)*4.0, 0.0, 1.0)
	hz2 := hz * hz
	ld := clampF64(dx*0.52+dy*0.68+dz*0.51, 0.0, 1.0)
	l2 := ld * ld
	l4 := l2 * l2
	l8 := l4 * l4
	l16 := l8 * l8
	return lerpF64(0.13, 0.05, t) + 0.21*hz2 + 0.36*l16
}

func evalSkyB(dx, dy, dz float64) float64 {
	t := clampF64(dy*0.85+0.15, 0.0, 1.0)
	hz := 1.0 - clampF64(absF64(dy)*4.0, 0.0, 1.0)
	hz2 := hz * hz
	ld := clampF64(dx*0.52+dy*0.68+dz*0.51, 0.0, 1.0)
	l2 := ld * ld
	l4 := l2 * l2
	l8 := l4 * l4
	l16 := l8 * l8
	return lerpF64(0.22, 0.14, t) + 0.28*hz2 + 0.30*l16
}

func renderWhittedRaytrace(fbR, fbG, fbB []uint8) {
	const floorY = -1.0

	const camX = 0.0
	const camY = 1.05
	const camZ = 5.20

	fxRaw := 0.0 - camX
	fyRaw := 0.30 - camY
	fzRaw := -0.35 - camZ
	invF := 1.0 / math.Sqrt(fxRaw*fxRaw+fyRaw*fyRaw+fzRaw*fzRaw)
	fwdX := fxRaw * invF
	fwdY := fyRaw * invF
	fwdZ := fzRaw * invF

	invRX := 1.0 / math.Sqrt(fwdZ*fwdZ+fwdX*fwdX)
	rgtX := -fwdZ * invRX
	rgtY := 0.0
	rgtZ := fwdX * invRX

	upX := rgtY*fwdZ - rgtZ*fwdY
	upY := rgtZ*fwdX - rgtX*fwdZ
	upZ := rgtX*fwdY - rgtY*fwdX

	const l1x, l1y, l1z = 4.8, 6.4, 4.2
	const l2x, l2y, l2z = -5.2, 4.2, -1.8

	const invW = 1.0 / 512.0
	const invH = 1.0 / 288.0
	const aspect = 512.0 * invH
	const pi = 3.14159265358979323846
	const f0Glass = 0.042580332409972295

	for idx := 0; idx < 147456; idx++ {
		pyI := idx / 512
		pxI := idx - pyI*512

		u := ((float64(pxI)+0.5)*invW*2.0 - 1.0) * aspect * 0.46
		v := (1.0 - (float64(pyI)+0.5)*invH*2.0) * 0.46

		rdxR := fwdX + rgtX*u + upX*v
		rdyR := fwdY + rgtY*u + upY*v
		rdzR := fwdZ + rgtZ*u + upZ*v
		invRD := 1.0 / math.Sqrt(rdxR*rdxR+rdyR*rdyR+rdzR*rdzR)

		ox, oy, oz := camX, camY, camZ
		dx, dy, dz := rdxR*invRD, rdyR*invRD, rdzR*invRD

		accR, accG, accB := 0.0, 0.0, 0.0
		trR, trG, trB := 1.0, 1.0, 1.0

		for bounce := 0; bounce < 5; bounce++ {
			tBest := 100.0
			hitMat := int64(-1)

			ts0 := hitSphere(ox, oy, oz, dx, dy, dz, 0.05, 0.38, -0.55, 1.38, tBest)
			if ts0 > 0.0 {
				tBest = ts0
				hitMat = 1
			}
			ts1 := hitSphere(ox, oy, oz, dx, dy, dz, -2.05, 0.05, 0.95, 1.05, tBest)
			if ts1 > 0.0 {
				tBest = ts1
				hitMat = 2
			}
			ts2 := hitSphere(ox, oy, oz, dx, dy, dz, 2.10, -0.02, 0.55, 0.98, tBest)
			if ts2 > 0.0 {
				tBest = ts2
				hitMat = 3
			}
			ts3 := hitSphere(ox, oy, oz, dx, dy, dz, -0.85, 2.25, -2.65, 0.58, tBest)
			if ts3 > 0.0 {
				tBest = ts3
				hitMat = 4
			}

			if absF64(dy) > 0.0001 {
				tf := (floorY - oy) / dy
				if tf > 0.001 && tf < tBest {
					tBest = tf
					hitMat = 0
				}
			}

			if hitMat < 0 {
				accR += trR * evalSkyR(dx, dy, dz)
				accG += trG * evalSkyG(dx, dy, dz)
				accB += trB * evalSkyB(dx, dy, dz)
				break
			}

			hx := ox + dx*tBest
			hy := oy + dy*tBest
			hz := oz + dz*tBest

			nx, ny, nz := 0.0, 1.0, 0.0
			switch hitMat {
			case 1:
				invN := 1.0 / 1.38
				nx, ny, nz = (hx-0.05)*invN, (hy-0.38)*invN, (hz+0.55)*invN
			case 2:
				invN := 1.0 / 1.05
				nx, ny, nz = (hx+2.05)*invN, (hy-0.05)*invN, (hz-0.95)*invN
			case 3:
				invN := 1.0 / 0.98
				nx, ny, nz = (hx-2.10)*invN, (hy+0.02)*invN, (hz-0.55)*invN
			case 4:
				invN := 1.0 / 0.58
				nx, ny, nz = (hx+0.85)*invN, (hy-2.25)*invN, (hz+2.65)*invN
			}

			vx, vy, vz := -dx, -dy, -dz

			if hitMat == 4 {
				ndvE := clampF64(nx*vx+ny*vy+nz*vz, 0.0, 1.0)
				rim := 1.0 - ndvE
				accR += trR * lerpF64(1.40, 3.80, rim)
				accG += trG * lerpF64(3.40, 2.10, rim)
				accB += trB * lerpF64(4.20, 0.55, rim)
				break
			}

			if hitMat == 2 {
				rdnG := dx*nx + dy*ny + dz*nz
				nex, ney, nez := -nx, -ny, -nz
				eta := 1.52
				if rdnG < 0.0 {
					nex, ney, nez = nx, ny, nz
					eta = 1.0 / 1.52
				}

				cosI := clampF64(-(dx*nex + dy*ney + dz*nez), 0.0, 1.0)
				omc := 1.0 - cosI
				omc2 := omc * omc
				fres := f0Glass + (1.0-f0Glass)*(omc2*omc2*omc)

				rdnEff := dx*nex + dy*ney + dz*nez
				rfx := dx - 2.0*rdnEff*nex
				rfy := dy - 2.0*rdnEff*ney
				rfz := dz - 2.0*rdnEff*nez

				sr := evalSkyR(rfx, rfy, rfz)
				sg := evalSkyG(rfx, rfy, rfz)
				sb := evalSkyB(rfx, rfy, rfz)

				l1dxG, l1dyG, l1dzG := l1x-hx, l1y-hy, l1z-hz
				invL1G := 1.0 / math.Sqrt(l1dxG*l1dxG+l1dyG*l1dyG+l1dzG*l1dzG)
				rdl1 := clampF64((rfx*l1dxG+rfy*l1dyG+rfz*l1dzG)*invL1G, 0.0, 1.0)
				sg2 := rdl1 * rdl1
				sg4 := sg2 * sg2
				sg8 := sg4 * sg4
				sg16 := sg8 * sg8
				sg32 := sg16 * sg16
				specG := sg32 * 2.8

				accR += trR * (fres*sr + specG*1.1)
				accG += trG * (fres*sg + specG*1.05)
				accB += trB * (fres*sb + specG*1.0)

				kTir := 1.0 - eta*eta*(1.0-cosI*cosI)
				if kTir < 0.0 {
					ox, oy, oz = hx+nex*0.002, hy+ney*0.002, hz+nez*0.002
					dx, dy, dz = rfx, rfy, rfz
				} else {
					sqK := math.Sqrt(kTir)
					coeff := eta*cosI - sqK
					txR := eta*dx + coeff*nex
					tyR := eta*dy + coeff*ney
					tzR := eta*dz + coeff*nez
					invT := 1.0 / math.Sqrt(txR*txR+tyR*tyR+tzR*tzR)
					ox, oy, oz = hx-nex*0.002, hy-ney*0.002, hz-nez*0.002
					dx, dy, dz = txR*invT, tyR*invT, tzR*invT
				}
				att := 1.0 - fres*0.45
				trR *= att * 0.93
				trG *= att * 0.97
				trB *= att * 1.00
			} else {
				ar, ag, ab := 0.72, 0.70, 0.66
				rough, metallic, reflK := 0.30, 0.0, 0.24

				if hitMat == 0 {
					if checkerDark(hx, hz) == 1 {
						ar, ag, ab, rough, reflK = 0.06, 0.08, 0.12, 0.22, 0.32
					} else {
						ar, ag, ab, rough, reflK = 0.62, 0.61, 0.58, 0.36, 0.18
					}
				} else if hitMat == 1 {
					ar, ag, ab, rough, metallic, reflK = 0.95, 0.76, 0.36, 0.08, 0.95, 0.84
				} else {
					ar, ag, ab, rough, metallic, reflK = 0.92, 0.24, 0.26, 0.44, 0.05, 0.14
				}

				ndvR := nx*vx + ny*vy + nz*vz
				ndv := 0.001
				if ndvR > 0.001 {
					ndv = ndvR
				}

				l1dxR, l1dyR, l1dzR := l1x-hx, l1y-hy, l1z-hz
				d1Sq := l1dxR*l1dxR + l1dyR*l1dyR + l1dzR*l1dzR
				d1 := math.Sqrt(d1Sq)
				invD1 := 1.0 / d1
				l1dx, l1dy, l1dz := l1dxR*invD1, l1dyR*invD1, l1dzR*invD1

				sh1 := inShadow(hx+nx*0.003, hy+ny*0.003, hz+nz*0.003, l1dx, l1dy, l1dz, d1)
				ndl1R := nx*l1dx + ny*l1dy + nz*l1dz
				ndl1 := 0.0
				if ndl1R > 0.0 {
					ndl1 = ndl1R
				}

				h1xR, h1yR, h1zR := vx+l1dx, vy+l1dy, vz+l1dz
				invH1 := 1.0 / math.Sqrt(h1xR*h1xR+h1yR*h1yR+h1zR*h1zR+0.000000000001)
				ndh1R := (nx*h1xR + ny*h1yR + nz*h1zR) * invH1
				ndh1 := 0.0
				if ndh1R > 0.0 {
					ndh1 = ndh1R
				}

				aR := rough * rough
				a2 := aR * aR
				den1 := ndh1*ndh1*(a2-1.0) + 1.0
				ndf1 := a2 / (pi*den1*den1 + 0.000000000001)
				kg := (rough + 1.0) * (rough + 1.0) * 0.125
				g1 := (ndv / (ndv*(1.0-kg) + kg)) * (ndl1 / (ndl1*(1.0-kg) + kg))
				spec1 := (ndf1 * g1) / (4.0*ndv*ndl1 + 0.001)
				att1 := 38.0 / (1.0 + d1Sq*0.18)

				l2dxR, l2dyR, l2dzR := l2x-hx, l2y-hy, l2z-hz
				d2Sq := l2dxR*l2dxR + l2dyR*l2dyR + l2dzR*l2dzR
				d2 := math.Sqrt(d2Sq)
				invD2 := 1.0 / d2
				l2dx, l2dy, l2dz := l2dxR*invD2, l2dyR*invD2, l2dzR*invD2

				sh2 := inShadow(hx+nx*0.003, hy+ny*0.003, hz+nz*0.003, l2dx, l2dy, l2dz, d2)
				ndl2R := nx*l2dx + ny*l2dy + nz*l2dz
				ndl2 := 0.0
				if ndl2R > 0.0 {
					ndl2 = ndl2R
				}

				h2xR, h2yR, h2zR := vx+l2dx, vy+l2dy, vz+l2dz
				invH2 := 1.0 / math.Sqrt(h2xR*h2xR+h2yR*h2yR+h2zR*h2zR+0.000000000001)
				ndh2R := (nx*h2xR + ny*h2yR + nz*h2zR) * invH2
				ndh2 := 0.0
				if ndh2R > 0.0 {
					ndh2 = ndh2R
				}

				den2 := ndh2*ndh2*(a2-1.0) + 1.0
				ndf2 := a2 / (pi*den2*den2 + 0.000000000001)
				g2 := (ndv / (ndv*(1.0-kg) + kg)) * (ndl2 / (ndl2*(1.0-kg) + kg))
				spec2 := (ndf2 * g2) / (4.0*ndv*ndl2 + 0.001)
				att2 := 22.0 / (1.0 + d2Sq*0.22)

				f0r := lerpF64(0.04, ar, metallic)
				f0g := lerpF64(0.04, ag, metallic)
				f0b := lerpF64(0.04, ab, metallic)
				omv := 1.0 - ndv
				omv2 := omv * omv
				fk := omv2 * omv2 * omv
				fr := f0r + (1.0-f0r)*fk
				fg := f0g + (1.0-f0g)*fk
				fb := f0b + (1.0-f0b)*fk

				kdr := (1.0 - fr) * (1.0 - metallic) / pi
				kdg := (1.0 - fg) * (1.0 - metallic) / pi
				kdb := (1.0 - fb) * (1.0 - metallic) / pi

				lr := (kdr*ar + fr*spec1) * 1.15 * att1 * ndl1 * sh1
				lg := (kdg*ag + fg*spec1) * 0.96 * att1 * ndl1 * sh1
				lb := (kdb*ab + fb*spec1) * 0.74 * att1 * ndl1 * sh1

				lr += (kdr*ar + fr*spec2) * 0.42 * att2 * ndl2 * sh2
				lg += (kdg*ag + fg*spec2) * 0.72 * att2 * ndl2 * sh2
				lb += (kdb*ab + fb*spec2) * 1.12 * att2 * ndl2 * sh2

				exD, eyD, ezD := -0.85-hx, 2.25-hy, -2.65-hz
				deSq := exD*exD + eyD*eyD + ezD*ezD
				invDE := 1.0 / math.Sqrt(deSq+0.001)
				ndleR := (nx*exD + ny*eyD + nz*ezD) * invDE
				ndle := 0.0
				if ndleR > 0.0 {
					ndle = ndleR
				}
				attE := ndle / (0.35 + deSq*0.55)
				lr += ar * attE * 0.55
				lg += ag * attE * 1.10
				lb += ab * attE * 1.45

				hemi := ny*0.5 + 0.5
				lr += ar * lerpF64(0.06, 0.14, hemi)
				lg += ag * lerpF64(0.07, 0.16, hemi)
				lb += ab * lerpF64(0.10, 0.22, hemi)

				if hitMat == 0 {
					fog := 1.0 / (1.0 + tBest*tBest*0.0045)
					lr = lerpF64(evalSkyR(dx, dy, dz), lr, fog)
					lg = lerpF64(evalSkyG(dx, dy, dz), lg, fog)
					lb = lerpF64(evalSkyB(dx, dy, dz), lb, fog)
				}

				accR += trR * lr
				accG += trG * lg
				accB += trB * lb

				trR *= reflK * lerpF64(1.0, ar, metallic)
				trG *= reflK * lerpF64(1.0, ag, metallic)
				trB *= reflK * lerpF64(1.0, ab, metallic)

				if trR < 0.01 && trG < 0.01 && trB < 0.01 {
					break
				}

				rdn := dx*nx + dy*ny + dz*nz
				ox, oy, oz = hx+nx*0.002, hy+ny*0.002, hz+nz*0.002
				dx = dx - 2.0*rdn*nx
				dy = dy - 2.0*rdn*ny
				dz = dz - 2.0*rdn*nz
			}
		}

		fbR[idx] = uint8(clampF64(acesGamma(accR)*255.0+0.5, 0.0, 255.0))
		fbG[idx] = uint8(clampF64(acesGamma(accG)*255.0+0.5, 0.0, 255.0))
		fbB[idx] = uint8(clampF64(acesGamma(accB)*255.0+0.5, 0.0, 255.0))
	}
}

func main() {
	fbR := make([]uint8, 147456)
	fbG := make([]uint8, 147456)
	fbB := make([]uint8, 147456)
	renderWhittedRaytrace(fbR, fbG, fbB)

	var checksum int64
	for idx := 0; idx < 147456; idx++ {
		pyI := idx / 512
		pxI := idx - pyI*512
		w := int64((pyI*31+pxI*17)&255) + 1
		checksum += (int64(fbR[idx])*3 + int64(fbG[idx])*5 + int64(fbB[idx])*7) * w
	}
	fmt.Printf("checksum=%d\n", checksum)
}
