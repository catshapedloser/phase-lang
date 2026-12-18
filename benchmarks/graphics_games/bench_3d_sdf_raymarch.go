package main

import (
	"fmt"
	"math"
)

const (
	W     = 640
	H     = 360
	N_PIX = W * H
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

func smin(a, b, k float64) float64 {
	diff := a - b
	absD := diff
	if absD < 0.0 {
		absD = -absD
	}
	hRaw := k - absD
	h := 0.0
	if hRaw > 0.0 {
		h = hRaw / k
	}
	m := b
	if a < b {
		m = a
	}
	return m - h*h*k*0.25
}

func sdfMetal(px, py, pz float64) float64 {
	qx := px
	qy := py - 1.32
	qz := pz
	ty := 0.8*qy - 0.6*qz
	tz := 0.6*qy + 0.8*qz
	tx := 0.96*qx - 0.28*ty
	ty2 := 0.28*qx + 0.96*ty
	qXZ := math.Sqrt(tx*tx+tz*tz) - 0.86
	dTorus := math.Sqrt(qXZ*qXZ+ty2*ty2) - 0.25
	dCore := math.Sqrt(qx*qx+qy*qy+qz*qz) - 0.50
	return smin(dTorus, dCore, 0.45)
}

func sdfC1(px, py, pz float64) float64 {
	dx := px + 1.38
	dy := py - 0.72
	dz := pz - 0.65
	return math.Sqrt(dx*dx+dy*dy+dz*dz) - 0.34
}

func sdfC2(px, py, pz float64) float64 {
	dx := px - 1.42
	dy := py - 0.68
	dz := pz - 0.55
	return math.Sqrt(dx*dx+dy*dy+dz*dz) - 0.32
}

func sdfScene(px, py, pz float64) float64 {
	d := py
	by := py - 1.32
	bs := px*px + by*by + pz*pz
	if bs > 5.76 {
		db := math.Sqrt(bs) - 2.05
		if db < d {
			return db
		}
		return d
	}
	dm := sdfMetal(px, py, pz)
	if dm < d {
		d = dm
	}
	d1 := sdfC1(px, py, pz)
	if d1 < d {
		d = d1
	}
	d2 := sdfC2(px, py, pz)
	if d2 < d {
		d = d2
	}
	return d
}

func sceneMat(px, py, pz float64) int64 {
	d := py
	var mat int64 = 0
	dm := sdfMetal(px, py, pz)
	if dm < d {
		d = dm
		mat = 1
	}
	d1 := sdfC1(px, py, pz)
	if d1 < d {
		d = d1
		mat = 2
	}
	d2 := sdfC2(px, py, pz)
	if d2 < d {
		mat = 3
	}
	return mat
}

func acesGamma(x float64) float64 {
	cx := 0.0
	if x > 0.0 {
		cx = x
	}
	num := cx * (2.51*cx + 0.03)
	den := cx*(2.43*cx+0.59) + 0.14
	return math.Sqrt(clampF64(num/den, 0.0, 1.0))
}

func checkerDark(px, pz float64) int64 {
	s := math.Floor(px*1.25) + math.Floor(pz*1.25)
	halfS := math.Floor(s * 0.5)
	rem := s - 2.0*halfS
	if rem < 0.5 {
		return 1
	}
	return 0
}

func softShadow(ox, oy, oz, lx, ly, lz float64) float64 {
	sh := 1.0
	st := 0.08
	for i := 0; i < 6; i++ {
		sd := sdfScene(ox+lx*st, oy+ly*st, oz+lz*st)
		if sd < 0.003 {
			return 0.0
		}
		cand := 8.0 * sd / st
		if cand < sh {
			sh = cand
		}
		st += clampF64(sd, 0.10, 0.85)
		if st > 6.5 {
			break
		}
	}
	return clampF64(sh, 0.0, 1.0)
}

func calcAO(px, py, pz, nx, ny, nz float64) float64 {
	dd1 := sdfScene(px+nx*0.06, py+ny*0.06, pz+nz*0.06)
	dd2 := sdfScene(px+nx*0.22, py+ny*0.22, pz+nz*0.22)
	ao := (0.06 - dd1) + (0.22-dd2)*0.65
	return clampF64(1.0-2.4*ao, 0.08, 1.0)
}

func renderSDF(fbR, fbG, fbB []uint8) {
	const rox = 0.0
	const roy = 1.85
	const roz = 4.6

	fy := 1.12 - roy
	fz := 0.0 - roz
	invF := 1.0 / math.Sqrt(fy*fy+fz*fz)
	wwy := fy * invF
	wwz := fz * invF
	vy := -wwz
	vz := wwy
	const fl = 1.85

	invL := 1.0 / math.Sqrt(0.58*0.58+0.72*0.72+0.38*0.38)
	lx := 0.58 * invL
	ly := 0.72 * invL
	lz := 0.38 * invL

	for y := 0; y < H; y++ {
		v := (360.0 - 2.0*(float64(y)+0.5)) / 360.0
		for x := 0; x < W; x++ {
			u := (2.0*(float64(x)+0.5) - 640.0) / 360.0
			rx := u
			ry := v*vy + fl*wwy
			rz := v*vz + fl*wwz
			invR := 1.0 / math.Sqrt(rx*rx+ry*ry+rz*rz)
			rdx := rx * invR
			rdy := ry * invR
			rdz := rz * invR

			t := 0.0
			var hit int64 = 0

			for step := 0; step < 20; step++ {
				px := rox + rdx*t
				py := roy + rdy*t
				pz := roz + rdz*t
				d := sdfScene(px, py, pz)
				if d < 0.004 {
					hit = 1
					break
				}
				t += d
				if t > 14.0 {
					break
				}
			}

			if hit == 0 && rdy < -0.002 {
				tFl := -roy / rdy
				if tFl > 0.0 && tFl < 38.0 {
					t = tFl
					hit = 1
				}
			}

			tSky := clampF64(rdy*0.85+0.15, 0.0, 1.0)
			ay := rdy
			if ay < 0.0 {
				ay = -ay
			}
			hz := 1.0 - clampF64(ay*4.5, 0.0, 1.0)
			hz2 := hz * hz
			sdRaw := rdx*lx + rdy*ly + rdz*lz
			sd := 0.0
			if sdRaw > 0.0 {
				sd = sdRaw
			}
			s2 := sd * sd
			s4 := s2 * s2
			s8 := s4 * s4
			s16 := s8 * s8
			s32 := s16 * s16
			s64 := s32 * s32
			sunK := s8*0.18 + s64*1.8

			skr := 0.11*(1.0-tSky) + 0.015*tSky + 0.34*hz2 + 1.35*sunK
			skg := 0.08*(1.0-tSky) + 0.030*tSky + 0.15*hz2 + 0.88*sunK
			skb := 0.20*(1.0-tSky) + 0.110*tSky + 0.22*hz2 + 0.52*sunK

			cr := skr
			cg := skg
			cb := skb

			tMax := 14.0
			if hit == 1 {
				tMax = t
			}
			tc1 := clampF64((-1.38-rox)*rdx+(0.72-roy)*rdy+(0.65-roz)*rdz, 0.0, tMax)
			vc1x := rox + rdx*tc1 + 1.38
			vc1y := roy + rdy*tc1 - 0.72
			vc1z := roz + rdz*tc1 - 0.65
			g1 := 0.085 / (0.07 + (vc1x*vc1x+vc1y*vc1y+vc1z*vc1z)*5.2)

			tc2 := clampF64((1.42-rox)*rdx+(0.68-roy)*rdy+(0.55-roz)*rdz, 0.0, tMax)
			vc2x := rox + rdx*tc2 - 1.42
			vc2y := roy + rdy*tc2 - 0.68
			vc2z := roz + rdz*tc2 - 0.55
			g2 := 0.085 / (0.07 + (vc2x*vc2x+vc2y*vc2y+vc2z*vc2z)*5.2)

			glowR := g2*1.65 + g1*0.08
			glowG := g1*1.18 + g2*0.22
			glowB := g1*1.68 + g2*0.62

			if hit == 1 {
				px := rox + rdx*t
				py := roy + rdy*t
				pz := roz + rdz*t

				var mat int64 = 0
				if py >= 0.006 {
					mat = sceneMat(px, py, pz)
				}
				nx, ny, nz := 0.0, 1.0, 0.0
				if mat != 0 {
					eps := 0.0012
					e1 := sdfScene(px+eps, py-eps, pz-eps)
					e2 := sdfScene(px-eps, py-eps, pz+eps)
					e3 := sdfScene(px-eps, py+eps, pz-eps)
					e4 := sdfScene(px+eps, py+eps, pz+eps)
					nxRaw := e1 - e2 - e3 + e4
					nyRaw := -e1 - e2 + e3 + e4
					nzRaw := -e1 + e2 - e3 + e4
					invN := 1.0 / math.Sqrt(nxRaw*nxRaw+nyRaw*nyRaw+nzRaw*nzRaw)
					nx = nxRaw * invN
					ny = nyRaw * invN
					nz = nzRaw * invN
				}

				ar, ag, ab := 0.44, 0.43, 0.47
				er, eg, eb := 0.0, 0.0, 0.0
				reflK, specK := 0.48, 0.55

				if mat == 0 {
					if checkerDark(px, pz) == 1 {
						ar, ag, ab = 0.035, 0.042, 0.068
					}
				} else if mat == 1 {
					ar, ag, ab = 0.88, 0.58, 0.30
					reflK, specK = 0.68, 1.65
				} else if mat == 2 {
					ar, ag, ab = 0.12, 0.88, 1.00
					er, eg, eb = 0.18, 1.25, 1.65
					reflK, specK = 0.38, 1.30
				} else {
					ar, ag, ab = 1.00, 0.22, 0.54
					er, eg, eb = 1.60, 0.26, 0.68
					reflK, specK = 0.38, 1.30
				}

				r2XZ := px*px + pz*pz
				sh, occ := 1.0, 1.0
				if mat != 0 || r2XZ < 16.0 {
					sh = softShadow(px+nx*0.01, py+ny*0.01, pz+nz*0.01, lx, ly, lz)
					occ = calcAO(px, py, pz, nx, ny, nz)
				}

				ndotlRaw := nx*lx + ny*ly + nz*lz
				ndotl := 0.0
				if ndotlRaw > 0.0 {
					ndotl = ndotlRaw
				}

				hx := lx - rdx
				hy := ly - rdy
				hzV := lz - rdz
				invH := 1.0 / math.Sqrt(hx*hx+hy*hy+hzV*hzV)
				nhRaw := (nx*hx + ny*hy + nz*hzV) * invH
				nh := 0.0
				if nhRaw > 0.0 {
					nh = nhRaw
				}
				sp2 := nh * nh
				sp4 := sp2 * sp2
				sp8 := sp4 * sp4
				sp16 := sp8 * sp8
				sp32 := sp16 * sp16

				ndotv := clampF64(-(nx*rdx + ny*rdy + nz*rdz), 0.0, 1.0)
				f1 := 1.0 - ndotv
				f2 := f1 * f1
				fresnel := f2 * f2 * f1

				sunD := ndotl * sh
				skyAmb := (0.5 + 0.5*ny) * occ

				lr := ar*(sunD*1.35+skyAmb*0.14) + sp32*sh*specK*1.4 + er
				lg := ag*(sunD*1.22+skyAmb*0.16) + sp32*sh*specK*1.15 + eg
				lb := ab*(sunD*1.05+skyAmb*0.28) + sp32*sh*specK*0.90 + eb

				p1x := -1.38 - px
				p1y := 0.72 - py
				p1z := 0.65 - pz
				d1Sq := p1x*p1x + p1y*p1y + p1z*p1z
				invP1 := 1.0 / math.Sqrt(d1Sq+0.0001)
				nl1Raw := (nx*p1x + ny*p1y + nz*p1z) * invP1
				nl1 := 0.0
				if nl1Raw > 0.0 {
					nl1 = nl1Raw
				}
				att1 := nl1 / (0.28 + d1Sq*0.72)

				p2x := 1.42 - px
				p2y := 0.68 - py
				p2z := 0.55 - pz
				d2Sq := p2x*p2x + p2y*p2y + p2z*p2z
				invP2 := 1.0 / math.Sqrt(d2Sq+0.0001)
				nl2Raw := (nx*p2x + ny*p2y + nz*p2z) * invP2
				nl2 := 0.0
				if nl2Raw > 0.0 {
					nl2 = nl2Raw
				}
				att2 := nl2 / (0.28 + d2Sq*0.72)

				lr += ar*(att1*0.22+att2*1.85) + 0.55*fresnel*occ
				lg += ag*(att1*1.45+att2*0.30) + 0.72*fresnel*occ
				lb += ab*(att1*1.90+att2*0.75) + 1.15*fresnel*occ

				rdotn := rdx*nx + rdy*ny + rdz*nz
				refx := rdx - 2.0*rdotn*nx
				refy := rdy - 2.0*rdotn*ny
				refz := rdz - 2.0*rdotn*nz

				rtSky := clampF64(refy*0.85+0.15, 0.0, 1.0)
				rayAbs := refy
				if rayAbs < 0.0 {
					rayAbs = -rayAbs
				}
				rhz := 1.0 - clampF64(rayAbs*4.5, 0.0, 1.0)
				rhz2 := rhz * rhz
				rsdRaw := refx*lx + refy*ly + refz*lz
				rsd := 0.0
				if rsdRaw > 0.0 {
					rsd = rsdRaw
				}
				rs2 := rsd * rsd
				rs4 := rs2 * rs2
				rs8 := rs4 * rs4
				rs16 := rs8 * rs8
				rs32 := rs16 * rs16
				rs64 := rs32 * rs32
				rsun := rs8*0.18 + rs64*1.8

				rr := 0.11*(1.0-rtSky) + 0.015*rtSky + 0.34*rhz2 + 1.35*rsun
				rg := 0.08*(1.0-rtSky) + 0.030*rtSky + 0.15*rhz2 + 0.88*rsun
				rb := 0.20*(1.0-rtSky) + 0.110*rtSky + 0.22*rhz2 + 0.52*rsun

				if refy < -0.002 {
					trFl := -py / refy
					if trFl > 0.0 && trFl < 24.0 {
						rfx := px + refx*trFl
						rfz := pz + refz*trFl
						if checkerDark(rfx, rfz) == 1 {
							rr, rg, rb = 0.04, 0.05, 0.08
						} else {
							rr, rg, rb = 0.38, 0.37, 0.40
						}
					}
				} else {
					rtcM := clampF64((0.0-px)*refx+(1.32-py)*refy+(0.0-pz)*refz, 0.0, 10.0)
					rmx := px + refx*rtcM
					rmy := py + refy*rtcM - 1.32
					rmz := pz + refz*rtcM
					rmD2 := rmx*rmx + rmy*rmy + rmz*rmz
					if rmD2 < 1.35 {
						wM := 1.0 - rmD2/1.35
						rr = rr*(1.0-wM) + 0.92*wM
						rg = rg*(1.0-wM) + 0.62*wM
						rb = rb*(1.0-wM) + 0.34*wM
					}
					rtc1 := clampF64((-1.38-px)*refx+(0.72-py)*refy+(0.65-pz)*refz, 0.0, 10.0)
					rc1x := px + refx*rtc1 + 1.38
					rc1y := py + refy*rtc1 - 0.72
					rc1z := pz + refz*rtc1 - 0.65
					rg1 := 0.24 / (0.08 + (rc1x*rc1x+rc1y*rc1y+rc1z*rc1z)*4.2)

					rtc2 := clampF64((1.42-px)*refx+(0.68-py)*refy+(0.55-pz)*refz, 0.0, 10.0)
					rc2x := px + refx*rtc2 - 1.42
					rc2y := py + refy*rtc2 - 0.68
					rc2z := pz + refz*rtc2 - 0.55
					rg2 := 0.24 / (0.08 + (rc2x*rc2x+rc2y*rc2y+rc2z*rc2z)*4.2)

					rr += rg2*1.55 + rg1*0.12
					rg += rg1*1.25 + rg2*0.22
					rb += rg1*1.65 + rg2*0.62
				}

				rmix := reflK * (0.35 + 0.65*fresnel)
				lr = lr*(1.0-rmix) + rr*rmix
				lg = lg*(1.0-rmix) + rg*rmix
				lb = lb*(1.0-rmix) + rb*rmix

				fog := 1.0 / (1.0 + t*t*0.0055)
				cr = lr*fog + skr*(1.0-fog)
				cg = lg*fog + skg*(1.0-fog)
				cb = lb*fog + skb*(1.0-fog)
			}

			idx := y*W + x
			fbR[idx] = uint8(acesGamma(cr+glowR) * 255.0)
			fbG[idx] = uint8(acesGamma(cg+glowG) * 255.0)
			fbB[idx] = uint8(acesGamma(cb+glowB) * 255.0)
		}
	}
}

func main() {
	fbR := make([]uint8, N_PIX)
	fbG := make([]uint8, N_PIX)
	fbB := make([]uint8, N_PIX)
	renderSDF(fbR, fbG, fbB)
	var checksum int64 = 0
	for i := 0; i < N_PIX; i++ {
		w := int64(i%7) + 1
		checksum += (int64(fbR[i])*3 + int64(fbG[i])*5 + int64(fbB[i])*7) * w
	}
	fmt.Println(checksum)
}
