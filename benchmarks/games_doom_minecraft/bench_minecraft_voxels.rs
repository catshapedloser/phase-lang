fn main() {
    let sx: usize = 256;
    let sy: usize = 64;
    let sz: usize = 256;
    let total: usize = sx * sy * sz;
    let mut blocks = vec![0u8; total];

    for z in 0..sz {
        for x in 0..sx {
            let h1 = (((x as i64) * 7 + (z as i64) * 13) % 19) - 9;
            let h2 = ((((x as i64) ^ (z as i64)) * 3) % 11) - 5;
            let surface = 32 + (h1 + h2) / 2;
            for y in 0..sy {
                let yi = y as i64;
                let idx = (z * sy + y) * sx + x;
                let b: u8 = if yi == 0 {
                    1
                } else if yi < surface - 3 {
                    let cave = ((x as i64) * 31 + yi * 17 + (z as i64) * 43) % 29;
                    if cave < 4 && yi > 4 { 0 } else { 2 }
                } else if yi < surface {
                    3
                } else if yi == surface {
                    4
                } else if yi <= 30 {
                    5
                } else {
                    0
                };
                blocks[idx] = b;
            }
        }
    }

    let mut total_score: i64 = 0;
    for z in 1..(sz - 1) {
        for y in 1..(sy - 1) {
            for x in 1..(sx - 1) {
                let idx = (z * sy + y) * sx + x;
                let b = blocks[idx];
                if b != 0 && b != 5 {
                    let mut vis: i64 = 0;
                    if blocks[idx - 1] == 0 || blocks[idx - 1] == 5 { vis += 1; }
                    if blocks[idx + 1] == 0 || blocks[idx + 1] == 5 { vis += 1; }
                    if blocks[idx - sx] == 0 || blocks[idx - sx] == 5 { vis += 1; }
                    if blocks[idx + sx] == 0 || blocks[idx + sx] == 5 { vis += 1; }
                    if blocks[idx - sx * sy] == 0 || blocks[idx - sx * sy] == 5 { vis += 1; }
                    if blocks[idx + sx * sy] == 0 || blocks[idx + sx * sy] == 5 { vis += 1; }
                    if vis > 0 {
                        total_score += vis * ((b as i64) + 1);
                    }
                }
            }
        }
    }
    println!("{}", total_score);
}
