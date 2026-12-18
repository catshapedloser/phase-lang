// Scientific Computing: 2D Heat-Equation PDE Stencil (1024x1024 grid, 40 time steps)
// Explicit 5-point finite-difference thermal diffusion using Phase `region` double-buffering
// + `par for` row-disjoint parallelism + 2D 5-point interior stencil BCE + LLVM 19 `getelementptr inbounds nuw`.

fn main() -> i32 {
    let w: usize = 1024;
    let h: usize = 1024;
    let total: usize = w * h;
    let steps: usize = 40;
    let alpha: f64 = 0.2;

    region r {
        let mut u0: &mut [f64] = alloc<f64>(total) in r;
        let mut u1: &mut [f64] = alloc<f64>(total) in r;

        // Initialize deterministic thermal field (hot center + boundary gradient)
        par for y in 0..h {
            for x in 0..w {
                let mut v: f64 = 0.0;
                if y == 0 || x == 0 {
                    v = 100.0;
                } else if y > 400 && y < 624 && x > 400 && x < 624 {
                    v = 500.0;
                } else {
                    v = ((x + y) % 64) as f64;
                }
                u0[y * w + x] = v;
                u1[y * w + x] = v;
            }
        }

        // 40 explicit 5-point stencil diffusion steps (ping-pong double buffer)
        let mut s: usize = 0;
        while s < steps {
            if (s & 1) == 0 {
                par for y in 0..h {
                    if y > 0 && y + 1 < h {
                        for x in 1..w {
                            if x > 0 && x + 1 < w {
                                let c: f64 = u0[y * w + x];
                                let lr: f64 = u0[y * w + (x - 1)] + u0[y * w + (x + 1)];
                                let ud: f64 = u0[(y - 1) * w + x] + u0[(y + 1) * w + x];
                                let lap: f64 = lr + ud - 4.0 * c;
                                u1[y * w + x] = c + alpha * lap;
                            }
                        }
                    }
                }
            } else {
                par for y in 0..h {
                    if y > 0 && y + 1 < h {
                        for x in 1..w {
                            if x > 0 && x + 1 < w {
                                let c: f64 = u1[y * w + x];
                                let lr: f64 = u1[y * w + (x - 1)] + u1[y * w + (x + 1)];
                                let ud: f64 = u1[(y - 1) * w + x] + u1[(y + 1) * w + x];
                                let lap: f64 = lr + ud - 4.0 * c;
                                u0[y * w + x] = c + alpha * lap;
                            }
                        }
                    }
                }
            }
            s = s + 1;
        }

        // Deterministic strided integer checksum (scaled by 1000)
        let mut chk: i64 = 0;
        let mut i: usize = 0;
        while i < total {
            chk = chk + ((u0[i] * 1000.0) as i64);
            i = i + 997;
        }
        print_i64(chk);
    }
    return 0;
}
