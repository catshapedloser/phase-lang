// Medical & Bioinformatics: 33.5M bp Genomic DNA 12-mer + GC/CpG/Start-Codon Pipeline
// Processes 64 genomic chunks x 524,288 bp = 33,554,432 base pairs in parallel via
// Phase `region` + `par for` with rolling 2-bit k-mer encoding and zero lock contention.

fn main() -> i32 {
    let chunks: usize = 64;
    let chunk_len: usize = 524288;

    region r {
        let mut out_scores: &mut [i64] = alloc<i64>(chunks) in r;

        par for c in 0..chunks {
            let mut state: u64 = ((c as u64) + 1) * 6364136223846793005 + 1442695040888963407;
            let mut kmer: u64 = 0;
            let mut prev: u64 = 0;
            let mut prev2: u64 = 0;
            let mut gc_cnt: i64 = 0;
            let mut cpg_cnt: i64 = 0;
            let mut atg_cnt: i64 = 0;
            let mut kmer_sig: i64 = 0;

            for i in 0..chunk_len {
                // Deterministic xorshift64* synthetic DNA nucleotide stream (0=A, 1=C, 2=G, 3=T)
                state = state ^ (state >> 12);
                state = state ^ (state << 25);
                state = state ^ (state >> 27);
                let base: u64 = (state >> 62) & 3;

                // Rolling 2-bit 12-mer window (24 bits)
                kmer = ((kmer << 2) | base) & 16777215;

                // GC content (C=1, G=2)
                if base == 1 || base == 2 {
                    gc_cnt = gc_cnt + 1;
                }
                // CpG dinucleotide (prev=C=1, base=G=2)
                if prev == 1 && base == 2 {
                    cpg_cnt = cpg_cnt + 1;
                }
                // Start codon ATG (prev2=A=0, prev=T=3, base=G=2)
                if prev2 == 0 && prev == 3 && base == 2 {
                    atg_cnt = atg_cnt + 1;
                }
                // Accumulate periodic 12-mer minimizer-like signature
                if i >= 11 && (kmer & 63) == 0 {
                    kmer_sig = kmer_sig + ((kmer & 4095) as i64);
                }

                prev2 = prev;
                prev = base;
            }
            out_scores[c] = gc_cnt + cpg_cnt * 3 + atg_cnt * 7 + (kmer_sig & 65535);
        }

        let mut total_chk: i64 = 0;
        for c in 0..chunks {
            total_chk = total_chk + out_scores[c];
        }
        print_i64(total_chk);
    }
    return 0;
}
