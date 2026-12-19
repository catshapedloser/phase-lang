V = 65536
D = 12
E = V * D
ITERS = 30


def build_csr():
    row_ptr = [0] * (V + 1)
    col_idx = [0] * E
    for v in range(V):
        base = v * D
        row_ptr[v] = base
        for k in range(D):
            col_idx[base + k] = (v * 2654435761 + k * 40503) & 65535
    row_ptr[V] = E
    return row_ptr, col_idx


def pagerank_step(rank, next_rank, row_ptr, col_idx):
    damp = 0.85
    base = 0.15 / 65536.0
    inv_deg = 1.0 / 12.0

    for v in range(V):
        start = row_ptr[v]
        end = row_ptr[v + 1]
        s = 0.0
        for e in range(start, end):
            u = col_idx[e]
            s = s + rank[u] * inv_deg
        next_rank[v] = base + damp * s


def main():
    row_ptr, col_idx = build_csr()
    rank = [(1.0 + (v % 31) * 0.125) / 65536.0 for v in range(V)]
    next_rank = list(rank)

    for it in range(ITERS):
        if (it & 1) == 0:
            pagerank_step(rank, next_rank, row_ptr, col_idx)
        else:
            pagerank_step(next_rank, rank, row_ptr, col_idx)

    checksum = 0.0
    for v in range(V):
        w = float((v % 97) + 1)
        checksum = checksum + rank[v] * w * 1000000.0
    print(int(checksum))


if __name__ == "__main__":
    main()
