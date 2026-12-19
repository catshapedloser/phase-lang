import math

N_DOCS = 32768
DIM = 64
N_QUERIES = 16


def build_corpus():
    docs = [0.0] * (N_DOCS * DIM)
    doc_norms = [0.0] * N_DOCS
    queries = [0.0] * (N_QUERIES * DIM)

    for i in range(N_DOCS):
        base = i * DIM
        ss = 0.0
        im97 = i % 97
        for d in range(DIM):
            dm13 = d % 13
            h = (i * 131 + d * 17 + im97 * dm13 + 7) % 251
            val = (float(h) - 125.0) * 0.008
            docs[base + d] = val
            ss += val * val
        doc_norms[i] = math.sqrt(ss)

    for q in range(N_QUERIES):
        q_base = q * DIM
        qm7 = q % 7
        for d in range(DIM):
            dm19 = d % 19
            hq = (q * 193 + d * 29 + qm7 * dm19 + 11) % 251
            queries[q_base + d] = (float(hq) - 125.0) * 0.008

    return docs, doc_norms, queries


def rag_cosine_score(docs, doc_norms, queries, scores, q, q_norm):
    q_base = q * DIM
    q_slice = queries[q_base : q_base + DIM]
    for i in range(N_DOCS):
        doc_base = i * DIM
        dot = 0.0
        for d in range(DIM):
            dot += docs[doc_base + d] * q_slice[d]
        scores[i] = dot / (doc_norms[i] * q_norm)


def main():
    docs, doc_norms, queries = build_corpus()
    scores = [0.0] * N_DOCS

    checksum = 0
    for q in range(N_QUERIES):
        q_base = q * DIM
        q_ss = 0.0
        for d in range(DIM):
            qv = queries[q_base + d]
            q_ss += qv * qv
        q_norm = math.sqrt(q_ss)

        rag_cosine_score(docs, doc_norms, queries, scores, q, q_norm)

        best_idx = 0
        best_score = scores[0]
        sum_scores = 0.0
        for i in range(N_DOCS):
            sc = scores[i]
            sum_scores += sc
            if sc > best_score:
                best_score = sc
                best_idx = i
        q_best = int(best_score * 1000000.0)
        mean_score = sum_scores / 32768.0
        q_mean = int(mean_score * 1000000.0)
        checksum += best_idx * 1000003 + q_best + q_mean

    print(checksum)


if __name__ == "__main__":
    main()
