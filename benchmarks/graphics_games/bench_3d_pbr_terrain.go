package main

import (
	"fmt"
	"math"
)

const (
	width   = 512
	height  = 256
	nPixels = width * height
	rgbLen  = nPixels * 3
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

func smoothstepF64(edge0, edge1, x float64) float64 {
	t := clampF64((x-edge0)/(edge1-edge0), 0.0, 1.0)
	return t * t * (3.0 - 2.0*t)
}

func smoothWave(t float64) float64 {
	f := t - math.Floor(t)
	var u float64
	if f < 0.5 {
		u = f * 2.0
	} else {
		u = (1.0 - f) * 2.0
	}
	return u*u*(3.0-2.0*u)*2.0 - 1.0
}

func hash2d(ix, iz int64) float64 {
	const mask32 int64 = 4294967295
	h0 := (ix*374761393 + iz*668265263) & mask32
	h1 := ((h0 ^ (h0 >> 13)) * 1274126177) & mask32
	h2 := (h1 ^ (h1 >> 16)) & 16777215
	return float64(h2) * (1.0 / 16777216.0)
}

func valueNoise(x, z float64) float64 {
	fxFloor := math.Floor(x)
	fzFloor := math.Floor(z)
	ix := int64(fxFloor)
	iz := int64(fzFloor)
	fx := x - fxFloor
	fz := z - fzFloor
	ux := fx * fx * (3.0 - 2.0*fx)
	uz := fz * fz * (3.0 - 2.0*fz)

	a := hash2d(ix, iz)
	b := hash2d(ix+1, iz)
	c := hash2d(ix, iz+1)
	d := hash2d(ix+1, iz+1)

	ab := a + (b-a)*ux
	cd := c + (d-c)*ux
	return ab + (cd-ab)*uz
}

func fbm4(x, z float64) float64 {
	sum := 0.0
	amp := 0.50
	freq := 1.0
	for i := 0; i < 4; i++ {
		sum += amp * valueNoise(x*freq, z*freq)
		freq *= 2.03
		amp *= 0.48
	}
	return sum
}

func terrainH(x, z float64) float64 {
	cx := 1.15*smoothWave(z*0.095+0.18) + 0.35*smoothWave(z*0.21-0.10)
	dRiver := absF64(x - cx)
	canyonWall := smoothstepF64(0.55, 3.65, dRiver)
	n := fbm4(x*0.42+11.7, z*0.42+5.3)
	ridge := 1.0 - absF64(n*2.0-1.0)
	ridge2 := ridge * ridge

	plateau := smoothstepF64(0.25, 0.85, canyonWall)
	distRise := smoothstepF64(4.0, 26.0, z)
	hBase := 0.10 + canyonWall*1.45 + plateau*0.55
	hDetail := (0.38 + canyonWall*0.92 + distRise*1.65) * (0.55*n + 0.45*ridge2)
	hPeaks := distRise * canyonWall * 1.25 * ridge2
	return hBase + hDetail + hPeaks
}

func waterRipple(x, z float64) float64 {
	w1 := smoothWave(x*1.4 + z*0.9)
	w2 := smoothWave(x*2.3 - z*2.1 + 0.31)
	return (w1*0.65 + w2*0.35) * 0.0038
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

func renderPbrTerrain(rgb []uint8) {
	const waterY = 0.46

	const rox = 0.10
	const roy = 2.18
	const roz = -1.60

	const fx = 0.02
	const fy = -0.09
	const fz = 0.995
	invF := 1.0 / math.Sqrt(fx*fx+fy*fy+fz*fz)
	fwdx := fx * invF
	fwdy := fy * invF
	fwdz := fz * invF

	invRx := 1.0 / math.Sqrt(fwdz*fwdz+fwdx*fwdx)
	rgtX := fwdz * invRx
	rgtY := 0.0
	rgtZ := -fwdx * invRx

	upX := fwdy*rgtZ - fwdz*rgtY
	upY := fwdz*rgtX - fwdx*rgtZ
	upZ := fwdx*rgtY - fwdy*rgtX

	const lxRaw = 0.62
	const lyRaw = 0.34
	const lzRaw = 0.71
	invL := 1.0 / math.Sqrt(lxRaw*lxRaw+lyRaw*lyRaw+lzRaw*lzRaw)
	lx := lxRaw * invL
	ly := lyRaw * invL
	lz := lzRaw * invL

	invW := 1.0 / float64(width)
	invH := 1.0 / float64(height)
	aspect := float64(width) * invH
	const pi = 3.14159265358979323846

	for idx := 0; idx < nPixels; idx++ {
		pyI := idx / width
		pxI := idx - pyI*width

		u := ((float64(pxI)+0.5)*invW*2.0 - 1.0) * aspect * 0.72
		v := (1.0 - (float64(pyI)+0.5)*invH*2.0) * 0.72

		rdxR := fwdx + rgtX*u + upX*v
		rdyR := fwdy + rgtY*u + upY*v
		rdzR := fwdz + rgtZ*u + upZ*v
		invRd := 1.0 / math.Sqrt(rdxR*rdxR+rdyR*rdyR+rdzR*rdzR)
		rdx := rdxR * invRd
		rdy := rdyR * invRd
		rdz := rdzR * invRd

		skyT := clampF64(rdy*1.15+0.08, 0.0, 1.0)
		hz := 1.0 - clampF64(absF64(rdy)*3.8, 0.0, 1.0)
		hz2 := hz * hz
		sdotRaw := rdx*lx + rdy*ly + rdz*lz
		sdot := 0.0
		if sdotRaw > 0.0 {
			sdot = sdotRaw
		}
		s2 := sdot * sdot
		s4 := s2 * s2
		s8 := s4 * s4
		s16 := s8 * s8
		s64 := s16 * s16 * s16 * s16

		skr := lerpF64(0.42, 0.06, skyT) + 0.58*hz2 + 0.35*s8 + 2.80*s64
		skg := lerpF64(0.32, 0.14, skyT) + 0.30*hz2 + 0.22*s8 + 1.85*s64
		skb := lerpF64(0.36, 0.34, skyT) + 0.12*hz2 + 0.09*s8 + 0.72*s64

		t := 0.65
		tPrev := 0.65
		hit := false
		for step := 0; step < 28; step++ {
			px := rox + rdx*t
			py := roy + rdy*t
			pz := roz + rdz*t
			h := terrainH(px, pz)
			surf := waterY
			if h > waterY {
				surf = h
			}
			if py <= surf {
				hit = true
				break
			}
			tPrev = t
			diff := py - surf
			dt := 0.22 + t*0.055
			if diff > 0.18 {
				cand := diff * 0.52
				if cand > dt {
					dt = cand
				}
			}
			if dt > 1.85 {
				dt = 1.85
			}
			t += dt
			if t > 28.0 {
				break
			}
		}

		cr := skr
		cg := skg
		cb := skb

		if hit {
			tLo := tPrev
			tHi := t
			for r := 0; r < 3; r++ {
				tm := 0.5 * (tLo + tHi)
				mpx := rox + rdx*tm
				mpy := roy + rdy*tm
				mpz := roz + rdz*tm
				mh := terrainH(mpx, mpz)
				msurf := waterY
				if mh > waterY {
					msurf = mh
				}
				if mpy <= msurf {
					tHi = tm
				} else {
					tLo = tm
				}
			}
			t = tHi
			px := rox + rdx*t
			pz := roz + rdz*t
			h := terrainH(px, pz)
			isWater := h <= waterY+0.002
			py := h
			if isWater {
				py = waterY
			}

			var nx, ny, nz, ar, ag, ab, rough, metallic float64
			if isWater {
				epsW := 0.04
				wx0 := waterRipple(px-epsW, pz)
				wx1 := waterRipple(px+epsW, pz)
				wz0 := waterRipple(px, pz-epsW)
				wz1 := waterRipple(px, pz+epsW)
				wnx := wx0 - wx1
				wny := 2.0 * epsW
				wnz := wz0 - wz1
				invWn := 1.0 / math.Sqrt(wnx*wnx+wny*wny+wnz*wnz)
				nx = wnx * invWn
				ny = wny * invWn
				nz = wnz * invWn

				ar = 0.03
				ag = 0.11
				ab = 0.16
				rough = 0.09
				metallic = 0.02
			} else {
				eps := 0.018 + t*0.0025
				hx0 := terrainH(px-eps, pz)
				hx1 := terrainH(px+eps, pz)
				hz0 := terrainH(px, pz-eps)
				hz1 := terrainH(px, pz+eps)
				gnx := hx0 - hx1
				gny := 2.0 * eps
				gnz := hz0 - hz1
				invGn := 1.0 / math.Sqrt(gnx*gnx+gny*gny+gnz*gnz)
				nx = gnx * invGn
				ny = gny * invGn
				nz = gnz * invGn

				strata := smoothWave(py*4.5+valueNoise(px*0.9, pz*0.9)*0.7)*0.5 + 0.5
				sandK := 1.0 - smoothstepF64(waterY+0.02, waterY+0.24, py)
				cliffK := smoothstepF64(0.84, 0.56, ny)
				snowK := smoothstepF64(1.95, 2.55, py) * smoothstepF64(0.50, 0.80, ny)
				mossK := smoothstepF64(0.76, 0.92, ny) * smoothstepF64(waterY+0.18, waterY+0.55, py) * (1.0 - smoothstepF64(1.35, 1.85, py))

				ar = lerpF64(0.36, 0.62, strata)
				ag = lerpF64(0.18, 0.34, strata)
				ab = lerpF64(0.12, 0.20, strata)
				rough = lerpF64(0.82, 0.68, strata)

				vein := smoothstepF64(0.82, 0.96, strata) * (1.0 - cliffK*0.5)
				ar = lerpF64(ar, 0.82, vein*0.45)
				ag = lerpF64(ag, 0.58, vein*0.45)
				ab = lerpF64(ab, 0.26, vein*0.45)
				metallic = vein * 0.38
				rough = lerpF64(rough, 0.32, vein*0.55)

				ar = lerpF64(ar, 0.18, cliffK*0.72)
				ag = lerpF64(ag, 0.15, cliffK*0.72)
				ab = lerpF64(ab, 0.14, cliffK*0.72)
				rough = lerpF64(rough, 0.88, cliffK*0.5)

				ar = lerpF64(ar, 0.16, mossK*0.65)
				ag = lerpF64(ag, 0.27, mossK*0.65)
				ab = lerpF64(ab, 0.12, mossK*0.65)

				ar = lerpF64(ar, 0.29, sandK)
				ag = lerpF64(ag, 0.23, sandK)
				ab = lerpF64(ab, 0.16, sandK)
				rough = lerpF64(rough, 0.45, sandK)

				ar = lerpF64(ar, 0.88, snowK)
				ag = lerpF64(ag, 0.90, snowK)
				ab = lerpF64(ab, 0.94, snowK)
				rough = lerpF64(rough, 0.42, snowK)
				metallic = lerpF64(metallic, 0.0, snowK)
			}

			shadow := 1.0
			st := 0.22
			for s := 0; s < 4; s++ {
				sx := px + lx*st
				sy := py + ly*st
				sz := pz + lz*st
				sh := terrainH(sx, sz)
				gap := sy - sh
				if gap < 0.01 {
					shadow = 0.16
					break
				}
				cand := 2.6 * gap / st
				if cand < shadow {
					shadow = cand
				}
				st += 0.48 + float64(s)*0.35
			}
			shadow = clampF64(shadow, 0.16, 1.0)

			vx := -rdx
			vy := -rdy
			vz := -rdz
			hxR := vx + lx
			hyR := vy + ly
			hzR := vz + lz
			invHVec := 1.0 / math.Sqrt(hxR*hxR+hyR*hyR+hzR*hzR+1e-12)
			hx := hxR * invHVec
			hy := hyR * invHVec
			hzV := hzR * invHVec

			ndlRaw := nx*lx + ny*ly + nz*lz
			ndl := 0.0
			if ndlRaw > 0.0 {
				ndl = ndlRaw
			}
			ndvRaw := nx*vx + ny*vy + nz*vz
			ndv := 0.001
			if ndvRaw > 0.001 {
				ndv = ndvRaw
			}
			ndhRaw := nx*hx + ny*hy + nz*hzV
			ndh := 0.0
			if ndhRaw > 0.0 {
				ndh = ndhRaw
			}
			hdv := clampF64(hx*vx+hy*vy+hzV*vz, 0.0, 1.0)

			a := rough * rough
			a2 := a * a
			denomD := ndh*ndh*(a2-1.0) + 1.0
			ndf := a2 / (pi*denomD*denomD + 1e-12)

			kG := (rough + 1.0) * (rough + 1.0) * 0.125
			g1v := ndv / (ndv*(1.0-kG) + kG)
			g1l := ndl / (ndl*(1.0-kG) + kG)
			geom := g1v * g1l

			f0r := lerpF64(0.04, ar, metallic)
			f0g := lerpF64(0.04, ag, metallic)
			f0b := lerpF64(0.04, ab, metallic)
			omh := 1.0 - hdv
			omh2 := omh * omh
			fresK := omh2 * omh2 * omh
			fr := f0r + (1.0-f0r)*fresK
			fg := f0g + (1.0-f0g)*fresK
			fb := f0b + (1.0-f0b)*fresK

			specScale := (ndf * geom) / (4.0*ndv*ndl + 0.001)
			kdr := (1.0 - fr) * (1.0 - metallic) / pi
			kdg := (1.0 - fg) * (1.0 - metallic) / pi
			kdb := (1.0 - fb) * (1.0 - metallic) / pi

			const sunR = 4.10
			const sunG = 2.65
			const sunB = 1.45

			lr := (kdr*ar + fr*specScale) * sunR * ndl * shadow
			lg := (kdg*ag + fg*specScale) * sunG * ndl * shadow
			lb := (kdb*ab + fb*specScale) * sunB * ndl * shadow

			hemi := ny*0.5 + 0.5
			lr += ar * lerpF64(0.16, 0.22, hemi)
			lg += ag * lerpF64(0.10, 0.20, hemi)
			lb += ab * lerpF64(0.08, 0.30, hemi)

			if isWater {
				rdn := rdx*nx + rdy*ny + rdz*nz
				rfx := rdx - 2.0*rdn*nx
				rfy := rdy - 2.0*rdn*ny
				rfz := rdz - 2.0*rdn*nz
				rt := clampF64(rfy*1.1+0.08, 0.0, 1.0)
				rhz := 1.0 - clampF64(absF64(rfy)*3.8, 0.0, 1.0)
				rsdR := rfx*lx + rfy*ly + rfz*lz
				rsd := 0.0
				if rsdR > 0.0 {
					rsd = rsdR
				}
				rs2 := rsd * rsd
				rs4 := rs2 * rs2
				rs8 := rs4 * rs4
				rs16 := rs8 * rs8
				rs64 := rs16 * rs16 * rs16 * rs16

				refR := lerpF64(0.42, 0.06, rt) + 0.58*rhz*rhz + 2.6*rs64
				refG := lerpF64(0.32, 0.14, rt) + 0.30*rhz*rhz + 1.7*rs64
				refB := lerpF64(0.36, 0.34, rt) + 0.12*rhz*rhz + 0.65*rs64

				omv := 1.0 - ndv
				omv2 := omv * omv
				wFres := 0.06 + 0.88*(omv2*omv2*omv)
				lr = lerpF64(lr, refR, wFres)
				lg = lerpF64(lg, refG, wFres)
				lb = lerpF64(lb, refB, wFres)
			}

			fog := 1.0 / (1.0 + t*t*0.0042)
			fogR := lerpF64(0.42, 0.58, sdot)
			fogG := lerpF64(0.32, 0.40, sdot)
			fogB := lerpF64(0.36, 0.28, sdot)
			cr = lerpF64(fogR, lr, fog)
			cg = lerpF64(fogG, lg, fog)
			cb = lerpF64(fogB, lb, fog)
		}

		gr := acesGamma(cr)
		gg := acesGamma(cg)
		gb := acesGamma(cb)

		ri := uint8(clampF64(gr*255.0+0.5, 0.0, 255.0))
		gi := uint8(clampF64(gg*255.0+0.5, 0.0, 255.0))
		bi := uint8(clampF64(gb*255.0+0.5, 0.0, 255.0))

		base := idx * 3
		rgb[base] = ri
		rgb[base+1] = gi
		rgb[base+2] = bi
	}
}

func main() {
	rgb := make([]uint8, rgbLen)
	renderPbrTerrain(rgb)

	var checksum int64 = 0
	for idx := 0; idx < nPixels; idx++ {
		base := idx * 3
		r := int64(rgb[base])
		g := int64(rgb[base+1])
		b := int64(rgb[base+2])
		w := int64(idx%251) + 1
		checksum += (r*3 + g*5 + b*7) * w
	}

	fmt.Println(checksum)
}
