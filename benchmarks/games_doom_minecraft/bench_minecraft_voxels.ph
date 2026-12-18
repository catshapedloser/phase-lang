// Minecraft-style Voxel World: 256x64x256 (16x16 chunks = 4,194,304 blocks)
// Pass 0: Parallel 2D procedural heightmap (65,536 columns)
// Pass 1: Parallel 3D terrain + caves + strata (4,194,304 voxels)
// Pass 2: Parallel 6-neighbor face culling + weighted visibility score

fn main() -> i32 {
    let sx: usize = 256;
    let sy: usize = 64;
    let sz: usize = 256;
    let total: usize = sx * sy * sz;

    region r {
        let mut hmap: &mut [i64] = alloc<i64>(sx * sz) in r;
        let mut blocks: &mut [u8] = alloc<u8>(total) in r;
        let mut faces_out: &mut [i64] = alloc<i64>(sz) in r;

        // Pass 0: Parallel 2D heightmap
        par for xz in 0..(sx * sz) {
            let z: i64 = (xz >> 8) as i64;
            let x: i64 = (xz & 255) as i64;
            let h1: i64 = ((x * 7 + z * 13) % 19) - 9;
            let h2: i64 = (((x ^ z) * 3) % 11) - 5;
            hmap[xz] = 32 + (h1 + h2) / 2;
        }

        // Pass 1: Parallel 3D terrain + cave generation
        par for idx in 0..total {
            let z: usize = idx >> 14;
            let rem: usize = idx & 16383;
            let yi: i64 = (rem >> 8) as i64;
            let x: usize = rem & 255;
            let surface: i64 = hmap[(z << 8) | x];

            let mut b: u8 = 0 as u8;
            if yi == 0 {
                b = 1 as u8; // bedrock
            } else if yi < surface - 3 {
                let cave: i64 = ((x as i64) * 31 + yi * 17 + (z as i64) * 43) % 29;
                if cave < 4 && yi > 4 {
                    b = 0 as u8; // cave air
                } else {
                    b = 2 as u8; // stone
                }
            } else if yi < surface {
                b = 3 as u8; // dirt
            } else if yi == surface {
                b = 4 as u8; // grass
            } else if yi <= 30 {
                b = 5 as u8; // water
            }
            blocks[idx] = b;
        }

        // Pass 2: Full 6-neighbor face culling + weighted visibility score
        par for z in 0..sz {
            let mut slice_score: i64 = 0;
            if z > 0 && z + 1 < sz {
                let mut y: usize = 1;
                while y + 1 < sy {
                    let mut x: usize = 1;
                    while x + 1 < sx {
                        let idx: usize = (z * sy + y) * sx + x;
                        let b: u8 = blocks[idx];
                        if b != (0 as u8) && b != (5 as u8) {
                            let mut vis: i64 = 0;
                            if blocks[idx - 1] == (0 as u8) || blocks[idx - 1] == (5 as u8) { vis = vis + 1; }
                            if blocks[idx + 1] == (0 as u8) || blocks[idx + 1] == (5 as u8) { vis = vis + 1; }
                            if blocks[idx - sx] == (0 as u8) || blocks[idx - sx] == (5 as u8) { vis = vis + 1; }
                            if blocks[idx + sx] == (0 as u8) || blocks[idx + sx] == (5 as u8) { vis = vis + 1; }
                            if blocks[idx - sx * sy] == (0 as u8) || blocks[idx - sx * sy] == (5 as u8) { vis = vis + 1; }
                            if blocks[idx + sx * sy] == (0 as u8) || blocks[idx + sx * sy] == (5 as u8) { vis = vis + 1; }
                            if vis > 0 {
                                slice_score = slice_score + vis * ((b as i64) + 1);
                            }
                        }
                        x = x + 1;
                    }
                    y = y + 1;
                }
            }
            faces_out[z] = slice_score;
        }

        let mut total_score: i64 = 0;
        let mut z: usize = 0;
        while z < sz {
            total_score = total_score + faces_out[z];
            z = z + 1;
        }
        print_i64(total_score);
    }
    return 0;
}
