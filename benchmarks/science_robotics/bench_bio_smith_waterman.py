N_PAIRS = 2048
SEQ_LEN = 128
ROW_LEN = 129
DP_STRIDE = 258


def align_pair(q, r, prev_row, curr_row):
    for j in range(ROW_LEN):
        prev_row[j] = 0
        curr_row[j] = 0

    best = 0
    for i in range(SEQ_LEN):
        qb = q[i]
        if (i & 1) == 0:
            p_row = prev_row
            c_row = curr_row
        else:
            p_row = curr_row
            c_row = prev_row
        c_row[0] = 0
        left = 0

        for j in range(SEQ_LEN):
            sub = 2 if qb == r[j] else -1
            diag = p_row[j] + sub
            up = p_row[j + 1] - 2
            lf = left - 2

            val = 0
            if diag > val:
                val = diag
            if up > val:
                val = up
            if lf > val:
                val = lf

            c_row[j + 1] = val
            left = val
            if val > best:
                best = val

    return best


def main():
    total_bases = N_PAIRS * SEQ_LEN
    queries = bytearray(total_bases)
    refs = bytearray(total_bases)
    best_scores = [0] * N_PAIRS

    s = 305419896
    for i in range(total_bases):
        s = (s * 1664525 + 1013904223) % 4294967296
        queries[i] = (s >> 24) & 3
    for i in range(total_bases):
        s = (s * 1664525 + 1013904223) % 4294967296
        refs[i] = (s >> 24) & 3

    prev_row = [0] * ROW_LEN
    curr_row = [0] * ROW_LEN

    for p in range(N_PAIRS):
        seq_base = p * SEQ_LEN
        best_scores[p] = align_pair(
            queries[seq_base : seq_base + SEQ_LEN],
            refs[seq_base : seq_base + SEQ_LEN],
            prev_row,
            curr_row,
        )

    checksum = 0
    for p in range(N_PAIRS):
        checksum += best_scores[p] * (p + 1)

    print(checksum)


if __name__ == "__main__":
    main()
