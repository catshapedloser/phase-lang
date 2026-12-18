package main

import (
	"fmt"
	"math"
)

const (
	W      = 640
	H      = 360
	NPix   = W * H
	NTris  = 3728
	PI     = 3.14159265358979323846
	TwoPI  = 6.28318530717958647692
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

func acesGamma(x float64) float64 {
	cx := x
	if cx < 0.0 {
		cx = 0.0
	}
	num := cx * (2.51*cx + 0.03)
	den := cx*(2.43*cx+0.59) + 0.14
	return math.Sqrt(clampF64(num/den, 0.0, 1.0))
}

func torusPos(u, v float64) (float64, float64, float64) {
	cu, su := math.Cos(u), math.Sin(u)
	cv, sv := math.Cos(v), math.Sin(v)
	rm := 0.26 * (1.0 + 0.13*math.Cos(6.0*u)*math.Cos(3.0*v))
	rad := 0.96 + rm*cv
	px, py, pz := rad*cu, rm*sv, rad*su
	cx, sx := math.Cos(0.55), math.Sin(0.55)
	y1 := py*cx - pz*sx
	z1 := py*sx + pz*cx
	cy, sy := math.Cos(-0.35), math.Sin(-0.35)
	return px*cy + z1*sy, y1 + 1.42, -px*sy + z1*cy
}

func main() {
	v0x := make([]float64, NTris)
	v0y := make([]float64, NTris)
	v0z := make([]float64, NTris)
	v1x := make([]float64, NTris)
	v1y := make([]float64, NTris)
	v1z := make([]float64, NTris)
	v2x := make([]float64, NTris)
	v2y := make([]float64, NTris)
	v2z := make([]float64, NTris)
	matID := make([]int64, NTris)

	idx := 0
	push := func(ax, ay, az, bx, by, bz, cx, cy, cz float64, m int64) {
		v0x[idx], v0y[idx], v0z[idx] = ax, ay, az
		v1x[idx], v1y[idx], v1z[idx] = bx, by, bz
		v2x[idx], v2y[idx], v2z[idx] = cx, cy, cz
		matID[idx] = m
		idx++
	}

	for i := 0; i < 48; i++ {
		u0 := TwoPI * (float64(i) / 48.0)
		u1 := TwoPI * (float64(i+1) / 48.0)
		for j := 0; j < 24; j++ {
			v0 := TwoPI * (float64(j) / 24.0)
			v1 := TwoPI * (float64(j+1) / 24.0)
			p00x, p00y, p00z := torusPos(u0, v0)
			p10x, p10y, p10z := torusPos(u1, v0)
			p11x, p11y, p11z := torusPos(u1, v1)
			p01x, p01y, p01z := torusPos(u0, v1)
			push(p00x, p00y, p00z, p01x, p01y, p01z, p11x, p11y, p11z, 2)
			push(p00x, p00y, p00z, p11x, p11y, p11z, p10x, p10y, p10z, 2)
		}
	}

	addEllipsoid := func(su, sv int, ox, oy, oz, rx, ry, rz float64, m int64) {
		for i := 0; i < su; i++ {
			u0 := TwoPI * (float64(i) / float64(su))
			u1 := TwoPI * (float64(i+1) / float64(su))
			cu0, su0, cu1, su1 := math.Cos(u0), math.Sin(u0), math.Cos(u1), math.Sin(u1)
			for j := 0; j < sv; j++ {
				v0 := PI * (float64(j) / float64(sv))
				v1 := PI * (float64(j+1) / float64(sv))
				sv0, cv0, sv1, cv1 := math.Sin(v0), math.Cos(v0), math.Sin(v1), math.Cos(v1)
				p00x, p00y, p00z := ox+rx*sv0*cu0, oy+ry*cv0, oz+rz*sv0*su0
				p10x, p10y, p10z := ox+rx*sv0*cu1, oy+ry*cv0, oz+rz*sv0*su1
				p11x, p11y, p11z := ox+rx*sv1*cu1, oy+ry*cv1, oz+rz*sv1*su1
				p01x, p01y, p01z := ox+rx*sv1*cu0, oy+ry*cv1, oz+rz*sv1*su0
				push(p00x, p00y, p00z, p10x, p10y, p10z, p11x, p11y, p11z, m)
				push(p00x, p00y, p00z, p11x, p11y, p11z, p01x, p01y, p01z, m)
			}
		}
	}

	addEllipsoid(20, 10, 0.0, 1.42, 0.0, 0.43, 0.43, 0.43, 3)
	addEllipsoid(16, 8, -1.78, 0.92, 0.72, 0.28, 0.39, 0.28, 3)
	addEllipsoid(16, 8, 1.82, 0.86, 0.58, 0.26, 0.37, 0.26, 4)

	span, half := 28.8, 14.4
	step := span / 16.0
	for i := 0; i < 16; i++ {
		x0 := -half + float64(i)*step
		x1 := x0 + step
		for j := 0; j < 16; j++ {
			z0 := -half + float64(j)*step
			z1 := z0 + step
			m := int64(1)
			if (i+j)%2 == 0 {
				m = 0
			}
			push(x0, 0.0, z0, x0, 0.0, z1, x1, 0.0, z1, m)
			push(x0, 0.0, z0, x1, 0.0, z1, x1, 0.0, z0, m)
		}
	}

	s0x := make([]float64, NTris)
	s0y := make([]float64, NTris)
	iw0 := make([]float64, NTris)
	s1x := make([]float64, NTris)
	s1y := make([]float64, NTris)
	iw1 := make([]float64, NTris)
	s2x := make([]float64, NTris)
	s2y := make([]float64, NTris)
	iw2 := make([]float64, NTris)
	fnx := make([]float64, NTris)
	fny := make([]float64, NTris)
	fnz := make([]float64, NTris)
	invArea := make([]float64, NTris)
	tMinX := make([]int64, NTris)
	tMaxX := make([]int64, NTris)
	tMinY := make([]int64, NTris)
	tMaxY := make([]int64, NTris)
	tValid := make([]bool, NTris)
	p0xw := make([]float64, NTris)
	p0yw := make([]float64, NTris)
	p0zw := make([]float64, NTris)
	p1xw := make([]float64, NTris)
	p1yw := make([]float64, NTris)
	p1zw := make([]float64, NTris)
	p2xw := make([]float64, NTris)
	p2yw := make([]float64, NTris)
	p2zw := make([]float64, NTris)

	skrBuf := make([]float64, NPix)
	skgBuf := make([]float64, NPix)
	skbBuf := make([]float64, NPix)
	zbuf := make([]float64, NPix)
	fbR := make([]uint8, NPix)
	fbG := make([]uint8, NPix)
	fbB := make([]uint8, NPix)

	camX, camY, camZ := 0.0, 2.55, 5.85
	fx, fy, fz := -camX, 1.15-camY, -camZ
	invF := 1.0 / math.Sqrt(fx*fx+fy*fy+fz*fz)
	fwx, fwy, fwz := fx*invF, fy*invF, fz*invF
	invR := 1.0 / math.Sqrt(fwz*fwz+fwx*fwx)
	rx, ry, rz := -fwz*invR, 0.0, fwx*invR
	ux, uy, uz := ry*fwz-rz*fwy, rz*fwx-rx*fwz, rx*fwy-ry*fwx

	width, height, focal := 640.0, 360.0, 1.90
	projX, projY := focal/(width/height), focal
	invL := 1.0 / math.Sqrt(0.56*0.56+0.72*0.72+0.42*0.42)
	lx, ly, lz := 0.56*invL, 0.72*invL, 0.42*invL

	for t := 0; t < NTris; t++ {
		x0, y0, z0 := v0x[t], v0y[t], v0z[t]
		x1, y1, z1 := v1x[t], v1y[t], v1z[t]
		x2, y2, z2 := v2x[t], v2y[t], v2z[t]

		dx0, dy0, dz0 := x0-camX, y0-camY, z0-camZ
		vx0, vy0, vz0 := dx0*rx+dy0*ry+dz0*rz, dx0*ux+dy0*uy+dz0*uz, dx0*fwx+dy0*fwy+dz0*fwz
		dx1, dy1, dz1 := x1-camX, y1-camY, z1-camZ
		vx1, vy1, vz1 := dx1*rx+dy1*ry+dz1*rz, dx1*ux+dy1*uy+dz1*uz, dx1*fwx+dy1*fwy+dz1*fwz
		dx2, dy2, dz2 := x2-camX, y2-camY, z2-camZ
		vx2, vy2, vz2 := dx2*rx+dy2*ry+dz2*rz, dx2*ux+dy2*uy+dz2*uz, dx2*fwx+dy2*fwy+dz2*fwz

		if vz0 > 0.25 && vz1 > 0.25 && vz2 > 0.25 {
			w0i, w1i, w2i := 1.0/vz0, 1.0/vz1, 1.0/vz2
			px0 := (vx0*projX*w0i*0.5 + 0.5) * width
			py0 := (0.5 - vy0*projY*w0i*0.5) * height
			px1 := (vx1*projX*w1i*0.5 + 0.5) * width
			py1 := (0.5 - vy1*projY*w1i*0.5) * height
			px2 := (vx2*projX*w2i*0.5 + 0.5) * width
			py2 := (0.5 - vy2*projY*w2i*0.5) * height
			ar := (px1-px0)*(py2-py0) - (py1-py0)*(px2-px0)
			if ar < -1e-6 {
				mnX := int64(math.Floor(math.Min(px0, math.Min(px1, px2))))
				mxX := int64(math.Ceil(math.Max(px0, math.Max(px1, px2))))
				mnY := int64(math.Floor(math.Min(py0, math.Min(py1, py2))))
				mxY := int64(math.Ceil(math.Max(py0, math.Max(py1, py2))))
				if mxX >= 0 && mnX < W && mxY >= 0 && mnY < H {
					if mnX < 0 {
						mnX = 0
					}
					if mxX >= W {
						mxX = W - 1
					}
					if mnY < 0 {
						mnY = 0
					}
					if mxY >= H {
						mxY = H - 1
					}
					e1x, e1y, e1z := x1-x0, y1-y0, z1-z0
					e2x, e2y, e2z := x2-x0, y2-y0, z2-z0
					nxR, nyR, nzR := e1y*e2z-e1z*e2y, e1z*e2x-e1x*e2z, e1x*e2y-e1y*e2x
					fnL := math.Sqrt(nxR*nxR + nyR*nyR + nzR*nzR)
					invFn := 1.0 / 1e-12
					if fnL > 1e-12 {
						invFn = 1.0 / fnL
					}
					s0x[t], s0y[t], iw0[t] = px0, py0, w0i
					s1x[t], s1y[t], iw1[t] = px1, py1, w1i
					s2x[t], s2y[t], iw2[t] = px2, py2, w2i
					fnx[t], fny[t], fnz[t] = nxR*invFn, nyR*invFn, nzR*invFn
					invArea[t] = 1.0 / ar
					tMinX[t], tMaxX[t], tMinY[t], tMaxY[t] = mnX, mxX, mnY, mxY
					p0xw[t], p0yw[t], p0zw[t] = x0*w0i, y0*w0i, z0*w0i
					p1xw[t], p1yw[t], p1zw[t] = x1*w1i, y1*w1i, z1*w1i
					p2xw[t], p2yw[t], p2zw[t] = x2*w2i, y2*w2i, z2*w2i
					tValid[t] = true
				}
			}
		}
	}

	for y := 0; y < H; y++ {
		gy := (1.0 - 2.0*((float64(y)+0.5)/height)) / projY
		row := y * W
		for x := 0; x < W; x++ {
			gx := (2.0*((float64(x)+0.5)/width) - 1.0) / projX
			rdxR, rdyR, rdzR := gx*rx+gy*ux+fwx, gx*ry+gy*uy+fwy, gx*rz+gy*uz+fwz
			invRd := 1.0 / math.Sqrt(rdxR*rdxR+rdyR*rdyR+rdzR*rdzR)
			rdx, rdy, rdz := rdxR*invRd, rdyR*invRd, rdzR*invRd
			tSky := clampF64(rdy*0.85+0.15, 0.0, 1.0)
			hz := 1.0 - clampF64(math.Abs(rdy)*4.5, 0.0, 1.0)
			hz2 := hz * hz
			sd := math.Max(0.0, rdx*lx+rdy*ly+rdz*lz)
			s2 := sd * sd
			s4 := s2 * s2
			s8 := s4 * s4
			s16 := s8 * s8
			s32 := s16 * s16
			s64 := s32 * s32
			sunK := s8*0.18 + s64*1.6
			skr := 0.045*(1.0-tSky) + 0.008*tSky + 0.14*hz2 + 0.85*sunK
			skg := 0.028*(1.0-tSky) + 0.014*tSky + 0.055*hz2 + 0.52*sunK
			skb := 0.095*(1.0-tSky) + 0.055*tSky + 0.13*hz2 + 0.30*sunK
			pidx := row + x
			skrBuf[pidx], skgBuf[pidx], skbBuf[pidx] = skr, skg, skb
			zbuf[pidx] = 1e9
			fbR[pidx] = uint8(acesGamma(skr) * 255.0)
			fbG[pidx] = uint8(acesGamma(skg) * 255.0)
			fbB[pidx] = uint8(acesGamma(skb) * 255.0)
		}
	}

	for t := 0; t < NTris; t++ {
		if !tValid[t] {
			continue
		}
		py0, py1, px0, px1 := tMinY[t], tMaxY[t], tMinX[t], tMaxX[t]
		x0, y0, x1, y1, x2, y2 := s0x[t], s0y[t], s1x[t], s1y[t], s2x[t], s2y[t]
		invA, w0i, w1i, w2i := invArea[t], iw0[t], iw1[t], iw2[t]
		nx, ny, nz := fnx[t], fny[t], fnz[t]
		x0w, y0w, z0w := p0xw[t], p0yw[t], p0zw[t]
		x1w, y1w, z1w := p1xw[t], p1yw[t], p1zw[t]
		x2w, y2w, z2w := p2xw[t], p2yw[t], p2zw[t]
		m := matID[t]

		alR, alG, alB, er, eg, eb, specK, rimK := 0.018, 0.022, 0.042, 0.0, 0.0, 0.0, 0.22, 0.08
		switch m {
		case 1:
			alR, alG, alB, specK, rimK = 0.14, 0.15, 0.20, 0.30, 0.10
		case 2:
			alR, alG, alB, specK, rimK = 0.78, 0.42, 0.14, 1.90, 0.55
		case 3:
			alR, alG, alB, er, eg, eb, specK, rimK = 0.06, 0.72, 0.92, 0.06, 0.58, 0.85, 1.55, 0.95
		case 4:
			alR, alG, alB, er, eg, eb, specK, rimK = 0.88, 0.12, 0.42, 0.78, 0.09, 0.36, 1.55, 0.95
		}

		ndotl := math.Max(0.0, nx*lx+ny*ly+nz*lz)
		skyAmb := 0.5 + 0.5*ny
		dx21, dy21, dx02, dy02, dx10, dy10 := x2-x1, y2-y1, x0-x2, y0-y2, x1-x0, y1-y0

		for y := py0; y <= py1; y++ {
			pyF := float64(y) + 0.5
			base0, base1, base2 := dx21*(pyF-y1), dx02*(pyF-y2), dx10*(pyF-y0)
			row := int(y) * W
			for x := px0; x <= px1; x++ {
				pxF := float64(x) + 0.5
				w0 := base0 - dy21*(pxF-x1)
				w1 := base1 - dy02*(pxF-x2)
				w2 := base2 - dy10*(pxF-x0)
				if w0 <= 0.0 && w1 <= 0.0 && w2 <= 0.0 {
					b0, b1, b2 := w0*invA, w1*invA, w2*invA
					zView := 1.0 / (b0*w0i + b1*w1i + b2*w2i)
					pidx := row + int(x)
					if zView < zbuf[pidx] {
						zbuf[pidx] = zView
						wx := (b0*x0w + b1*x1w + b2*x2w) * zView
						wy := (b0*y0w + b1*y1w + b2*y2w) * zView
						wz := (b0*z0w + b1*z1w + b2*z2w) * zView

						vvxR, vvyR, vvzR := camX-wx, camY-wy, camZ-wz
						invV := 1.0 / math.Sqrt(vvxR*vvxR+vvyR*vvyR+vvzR*vvzR)
						vvx, vvy, vvz := vvxR*invV, vvyR*invV, vvzR*invV

						hx, hy, hzV := lx+vvx, ly+vvy, lz+vvz
						invH := 1.0 / math.Sqrt(hx*hx+hy*hy+hzV*hzV)
						nh := math.Max(0.0, (nx*hx+ny*hy+nz*hzV)*invH)
						sp2 := nh * nh
						sp4 := sp2 * sp2
						sp8 := sp4 * sp4
						sp16 := sp8 * sp8
						sp32 := sp16 * sp16

						f1 := 1.0 - clampF64(nx*vvx+ny*vvy+nz*vvz, 0.0, 1.0)
						f2 := f1 * f1
						fresnel := f2 * f2 * f1

						p1x, p1y, p1z := -1.78-wx, 0.92-wy, 0.72-wz
						d1Sq := p1x*p1x + p1y*p1y + p1z*p1z
						att1 := math.Max(0.0, (nx*p1x+ny*p1y+nz*p1z)/math.Sqrt(d1Sq+0.0001)) / (0.28 + d1Sq*0.72)

						p2x, p2y, p2z := 1.82-wx, 0.86-wy, 0.58-wz
						d2Sq := p2x*p2x + p2y*p2y + p2z*p2z
						att2 := math.Max(0.0, (nx*p2x+ny*p2y+nz*p2z)/math.Sqrt(d2Sq+0.0001)) / (0.28 + d2Sq*0.72)

						lr := alR*(ndotl*1.15+skyAmb*0.12+att1*0.18+att2*2.15) + sp32*specK*1.45 + er + rimK*0.42*fresnel
						lg := alG*(ndotl*1.02+skyAmb*0.14+att1*1.65+att2*0.25) + sp32*specK*1.15 + eg + rimK*0.68*fresnel
						lb := alB*(ndotl*0.88+skyAmb*0.22+att1*2.15+att2*0.72) + sp32*specK*0.88 + eb + rimK*1.05*fresnel

						if m == 0 || m == 1 {
							fxG := math.Abs(wx/1.8 - math.Floor(wx/1.8+0.5))
							fzG := math.Abs(wz/1.8 - math.Floor(wz/1.8+0.5))
							if fxG < 0.022 || fzG < 0.022 {
								lr += 0.025
								lg += 0.055
								lb += 0.11
							}
						}

						fog := 1.0 / (1.0 + zView*zView*0.0085)
						cr := lr*fog + skrBuf[pidx]*(1.0-fog)
						cg := lg*fog + skgBuf[pidx]*(1.0-fog)
						cb := lb*fog + skbBuf[pidx]*(1.0-fog)

						fbR[pidx] = uint8(acesGamma(cr) * 255.0)
						fbG[pidx] = uint8(acesGamma(cg) * 255.0)
						fbB[pidx] = uint8(acesGamma(cb) * 255.0)
					}
				}
			}
		}
	}

	var checksum int64
	for i := 0; i < NPix; i++ {
		w := int64(i%7) + 1
		checksum += (int64(fbR[i])*3 + int64(fbG[i])*5 + int64(fbB[i])*7) * w
	}
	fmt.Println(checksum)
}
