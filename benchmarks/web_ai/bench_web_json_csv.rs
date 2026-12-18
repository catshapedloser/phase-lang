fn scan_json_csv_structural(buf: &[u8]) -> i64 {
    let mut in_str: i64 = 0;
    let mut escaped: i64 = 0;
    let mut structural_count: i64 = 0;
    let mut line_count: i64 = 0;
    let mut quote_count: i64 = 0;
    let mut hash: u64 = 14695981039346656037;
    for (i, &b) in buf.iter().enumerate() {
        if in_str != 0 {
            if escaped != 0 {
                escaped = 0;
            } else if b == 92 {
                escaped = 1;
            } else if b == 34 {
                in_str = 0;
                quote_count += 1;
                hash = (hash ^ ((i as u64) & 0xFF)).wrapping_mul(1099511628211);
            }
        } else {
            if b == 34 {
                in_str = 1;
                quote_count += 1;
            } else if b == 123 || b == 125 || b == 91 || b == 93 || b == 58 || b == 44 {
                structural_count += 1;
                hash = (hash ^ (b as u64)).wrapping_mul(1099511628211);
            } else if b == 10 {
                line_count += 1;
                structural_count += 1;
                hash = (hash ^ 10).wrapping_mul(1099511628211);
            }
        }
    }
    ((hash & 0x3FFFFFFF) as i64) + structural_count + quote_count + line_count
}

fn main() {
    let n: usize = 33554432;
    let mut buf = vec![0u8; n];
    for i in 0..n {
        let m = i & 63;
        buf[i] = match m {
            0 => 123,
            1 => 34,
            2 => 105,
            3 => 100,
            4 => 34,
            5 => 58,
            10 => 44,
            11 => 34,
            12 => 107,
            13 => 34,
            14 => 58,
            15 => 34,
            19 => 92,
            20 => 34,
            23 => 34,
            24 => 44,
            25 => 34,
            29 => 34,
            30 => 58,
            31 => 34,
            33 => 44,
            35 => 44,
            37 => 34,
            38 => 44,
            45 => 91,
            47 => 44,
            49 => 44,
            51 => 93,
            52 => 44,
            56 => 58,
            62 => 125,
            63 => 10,
            _ => (97 + (m % 26)) as u8,
        };
    }
    let out = scan_json_csv_structural(&buf);
    println!("{}", out);
}
