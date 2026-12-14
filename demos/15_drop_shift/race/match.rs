use std::io::{self, Write};
use std::time::Instant;
fn main() {
    run();
}
// 480 by 270 logical pixels. The top bit marks detached rubble.
fn boxfill(p: &mut [u32], x: i64, y: i64, w: i64, h: i64, c: u32) {
    let mut v = y;
    while v < y + h {
        if v >= 0 && v < 270 {
            let mut u = x;
            while u < x + w {
                if u >= 0 && u < 480 {
                    p[(v * 480 + u) as usize] = c;
                }
                u = u + 1;
            }
        }
        v = v + 1;
    }
}

fn skyline(p: &mut [u32]) {
    boxfill(p, 0, 0, 480, 270, 0x101923u32);
    for row in 36usize..235usize {
        let y = row as i64;
        let t = ((y - 36) / 4) as u32;
        boxfill(p, 0, y, 480, 1, 0xce6049u32 + t * 0x010201u32);
        for col in 0usize..480usize {
            let dx = (col as i64) - 318;
            let dy = y - 110;
            if dx * dx + dy * dy < 3364 && (y < 121 || y % 9 > 1) {
                p[row * 480usize + col] = 0xffdb88u32;
            }
        }
    }
    for i in 0usize..24usize {
        let k = i as i64;
        let x = (k * 139) % 480;
        let y = 45 + (k * 31) % 86;
        boxfill(p, x, y, 12 + k % 39, 1, 0xffac69u32);
    }
    for layer in 0usize..2usize {
        for i in 0usize..30usize {
            let k = i as i64;
            let x = k * 17 - 6;
            let h = 17 + (k * k * 13 + k * 17) % 56;
            let mut c = 0xbf6250u32;
            let mut y = 216 - h;
            if layer == 1usize {
                c = 0x854650u32;
                y = 234 - h / 2;
            }
            boxfill(p, x, y, 19, h + 20, c);
            boxfill(p, x + 4, y - 5, 8, 6, c);
            boxfill(p, x + 6, y - 12, 1, 10, c);
            for j in 0usize..5usize {
                boxfill(p, x + 3, y + 4 + (j as i64) * 6, 9, 1, 0xd37856u32);
            }
        }
    }
    boxfill(p, 0, 234, 480, 36, 0x101923u32);
    for i in 0usize..60usize {
        boxfill(p, (i as i64) * 8, 234, 5, 3, 0xfbbd54u32);
    }
}

fn tower(g: &mut [u32], x: i64, y: i64, w: i64) {
    boxfill(g, x + w / 2, y - 24, 2, 24, 0x252538u32);
    boxfill(g, x + w / 2 - 1, y - 25, 4, 3, 0xfff9cdu32);
    boxfill(g, x + 9, y - 7, w - 18, 7, 0x202233u32);
    boxfill(g, x, y, w, 204 - y, 0x182436u32);
    boxfill(g, x, y, 3, 204 - y, 0x503444u32);
    boxfill(g, x + w - 2, y, 2, 204 - y, 0xffbd68u32);
    let mut v = y + 5;
    while v < 198 {
        let mut u = x + 5;
        while u < x + w - 6 {
            let mut color = 0x344156u32;
            let t = (u * 37 + v * v + u * v) % 29;
            if t < 7 {
                color = 0xffb457u32;
            }
            if t == 9 {
                color = 0xffedd0u32;
            }
            if t > 21 {
                color = 0x744552u32;
            }
            boxfill(g, u, v, 5, 5, color);
            u = u + 8;
        }
        boxfill(g, x + 2, v + 7, w - 4, 1, 0x394152u32);
        v = v + 10;
    }
    boxfill(g, x - 3, 201, w + 6, 5, 0x202434u32);
    for j in 0usize..3usize {
        let base = x + 6 + (j as i64) * (w - 20) / 2;
        boxfill(g, base, 206, 8, 28, 0x172133u32);
        boxfill(g, base + 6, 206, 2, 28, 0x79404au32);
        boxfill(g, base, 217, 8, 3, 0xffcd5bu32);
    }
}

fn reset(g: &mut [u32]) -> i64 {
    for i in 0usize..129600usize {
        g[i] = 0u32;
    }
    tower(g, 62, 124, 68);
    tower(g, 184, 74, 92);
    tower(g, 346, 104, 68);
    let mut count = 0;
    for i in 0usize..129600usize {
        if g[i] != 0u32 {
            count = count + 1;
        }
    }
    return count;
}

// Flood from the foundation. Mark visited cells in place, then release
// every remaining island in one pass. Only grounded masonry earns points.
fn anchor(g: &mut [u32], q: &mut [usize], end: usize, i: usize) -> usize {
    if g[i] > 0u32 && g[i] < 0x40000000u32 {
        g[i] = g[i] | 0x40000000u32;
        q[end] = i;
        return end + 1usize;
    }
    return end;
}

fn cut(g: &mut [u32], q: &mut [usize], cx: i64, cy: i64) -> i64 {
    for i in 17280usize..112320usize {
        let x = (i % 480usize) as i64 - cx;
        let y = (i / 480usize) as i64 - cy;
        if x * x + y * y <= 1156 {
            g[i] = 0u32;
        }
    }
    let mut end = 0usize;
    for i in 111840usize..112320usize {
        end = anchor(g, q, end, i);
    }
    let mut j = 0usize;
    while j < end {
        let k = q[j];
        end = anchor(g, q, end, k - 480usize);
        end = anchor(g, q, end, k + 480usize);
        end = anchor(g, q, end, k - 1usize);
        end = anchor(g, q, end, k + 1usize);
        j = j + 1usize;
    }
    for i in 17280usize..112320usize {
        if g[i] >= 0x40000000u32 {
            g[i] = g[i] & 0xbfffffffu32;
        } else if g[i] != 0u32 {
            g[i] = g[i] | 0x80000000u32;
        }
    }
    return end as i64;
}

// Sweep bottom up. Each grain can move at most one row per step.
fn fall(g: &mut [u32], tick: usize) {
    let mut y = 232usize;
    while y >= 36usize {
        for col in 1usize..479usize {
            let mut x = col;
            if tick % 2usize == 1usize {
                x = 479usize - col;
            }
            let i = y * 480usize + x;
            if g[i] >= 0x80000000u32 {
                let mut dest = i + 480usize;
                let mut side = 1usize;
                if ((i * 7919usize + tick * 3571usize) % 101usize) % 2usize == 0usize {
                    side = 0usize;
                }
                if g[dest] != 0u32 {
                    dest = i + 479usize + side * 2usize;
                    if g[dest] != 0u32 {
                        dest = i + 481usize - side * 2usize;
                    }
                }
                if g[dest] == 0u32 {
                    g[dest] = g[i];
                    g[i] = 0u32;
                }
            }
        }
        y = y - 1usize;
    }
}

fn ring(p: &mut [u32], cx: i64, cy: i64, r: i64, c: u32) {
    let mut y = cy - r;
    while y <= cy + r {
        let mut x = cx - r;
        while x <= cx + r {
            let d = (x - cx) * (x - cx) + (y - cy) * (y - cy);
            if d <= r * r && d > (r - 1) * (r - 1) && y >= 36 && y < 234 {
                boxfill(p, x, y, 1, 1, c);
            }
            x = x + 1;
        }
        y = y + 1;
    }
}

// Scripted match. Output each RGB frame followed by 3 little endian
// 64 bit values: physics ns, total ns, and percentage demolished.
fn run() {
    let clock = Instant::now();
    let mut out = io::stdout().lock();

    let g = &mut vec![0u32; 129600][..];
    let sky = &mut vec![0u32; 129600][..];
    let p = &mut vec![0u32; 129600][..];
    let q = &mut vec![0usize; 129600][..];
    let rgb = &mut vec![0u8; 388824][..];
    skyline(sky);
    let initial = reset(g);
    let mut score = 0i64;
    let mut tick = 0usize;
    let mut hit = 0;
    let mut hx = 0;
    let mut hy = 0;
    for f in 0usize..480usize {
        let frame = f as i64;
        let mut mx = 230;
        let mut my = 71;
        if frame > 65 {
            mx = 96;
            my = 216;
        }
        if frame > 145 {
            mx = 380;
        }
        if frame > 225 {
            mx = 206;
        }
        if frame > 305 {
            mx = 254;
        }
        let start = clock.elapsed().as_nanos() as u64;
        if frame == 54 || frame == 134 || frame == 214 || frame == 294 || frame == 374 {
            let standing = cut(g, q, mx, my);
            score = (initial - standing) * 100 / initial;
            hit = frame;
            hx = mx;
            hy = my;
        }
        for _step in 0usize..4usize {
            fall(g, tick);
            tick = tick + 1usize;
        }
        let physics = clock.elapsed().as_nanos() as u64 - start;
        for i in 0usize..129600usize {
            p[i] = sky[i];
            if g[i] != 0u32 {
                p[i] = g[i] & 0xffffffu32;
            }
        }
        if score < 70 {
            ring(p, mx, my, 35, 0x162131u32);
            ring(p, mx, my, 34, 0xfff3cdu32);
            boxfill(p, mx - 4, my, 9, 1, 0xfff3cdu32);
            boxfill(p, mx, my - 4, 1, 9, 0xfff3cdu32);
        }
        if hit > 0 && frame - hit < 14 {
            let age = (frame - hit) * 3;
            ring(p, hx, hy, age + 5, 0xffea91u32);
            for j in 0usize..54usize {
                let k = j as i64;
                let x = hx + (k * 37 % 53 - 26) * age / 16;
                let y = hy - (k * k % 47) * age / 12 + age * age / 16;
                if y >= 37 && y < 232 {
                    boxfill(p, x, y, 2, 2, 0xffe98au32);
                }
            }
        }
        let total = clock.elapsed().as_nanos() as u64 - start;
        for i in 0usize..129600usize {
            rgb[i * 3usize] = (p[i] >> 16u32) as u8;
            rgb[i * 3usize + 1usize] = (p[i] >> 8u32) as u8;
            rgb[i * 3usize + 2usize] = p[i] as u8;
        }
        for b in 0usize..8usize {
            let shift = (b as u64) * 8u64;
            rgb[388800usize + b] = (physics >> shift) as u8;
            rgb[388808usize + b] = (total >> shift) as u8;
            rgb[388816usize + b] = ((score as u64) >> shift) as u8;
        }
        out.write_all(rgb).unwrap();
    }
    assert!(score >= 70);
}
