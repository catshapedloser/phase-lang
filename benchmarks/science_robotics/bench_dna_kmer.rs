fn main() {
    let chunks: usize = 64;
    let chunk_len: usize = 524288;
    let mut total_chk: i64 = 0;

    for c in 0..chunks {
        let mut state: u64 = ((c as u64) + 1)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mut kmer: u64 = 0;
        let mut prev: u64 = 0;
        let mut prev2: u64 = 0;
        let mut gc_cnt: i64 = 0;
        let mut cpg_cnt: i64 = 0;
        let mut atg_cnt: i64 = 0;
        let mut kmer_sig: i64 = 0;

        for i in 0..chunk_len {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let base: u64 = (state >> 62) & 3;

            kmer = ((kmer << 2) | base) & 16777215;
            if base == 1 || base == 2 { gc_cnt += 1; }
            if prev == 1 && base == 2 { cpg_cnt += 1; }
            if prev2 == 0 && prev == 3 && base == 2 { atg_cnt += 1; }
            if i >= 11 && (kmer & 63) == 0 {
                kmer_sig += (kmer & 4095) as i64;
            }
            prev2 = prev;
            prev = base;
        }
        total_chk += gc_cnt + cpg_cnt * 3 + atg_cnt * 7 + (kmer_sig & 65535);
    }
    println!("{}", total_chk);
}
