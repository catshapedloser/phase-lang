import Foundation

let nDocs = 32768
let dim = 64
let nQueries = 16

func buildCorpus(
    _ docs: inout [Double],
    _ docNorms: inout [Double],
    _ queries: inout [Double]
) {
    for i in 0..<nDocs {
        let base = i * dim
        var ss = 0.0
        let im97 = i % 97
        for d in 0..<dim {
            let dm13 = d % 13
            let h = (i * 131 + d * 17 + im97 * dm13 + 7) % 251
            let val = (Double(h) - 125.0) * 0.008
            docs[base + d] = val
            ss += val * val
        }
        docNorms[i] = ss.squareRoot()
    }

    for q in 0..<nQueries {
        let qBase = q * dim
        let qm7 = q % 7
        for d in 0..<dim {
            let dm19 = d % 19
            let hq = (q * 193 + d * 29 + qm7 * dm19 + 11) % 251
            queries[qBase + d] = (Double(hq) - 125.0) * 0.008
        }
    }
}

func ragCosineScore(
    _ docs: [Double],
    _ docNorms: [Double],
    _ queries: [Double],
    _ scores: inout [Double],
    _ q: Int,
    _ qNorm: Double
) {
    let qBase = q * dim
    for i in 0..<nDocs {
        let docBase = i * dim
        var dot = 0.0
        for d in 0..<dim {
            dot += docs[docBase + d] * queries[qBase + d]
        }
        scores[i] = dot / (docNorms[i] * qNorm)
    }
}

var docs = [Double](repeating: 0.0, count: nDocs * dim)
var docNorms = [Double](repeating: 0.0, count: nDocs)
var queries = [Double](repeating: 0.0, count: nQueries * dim)
var scores = [Double](repeating: 0.0, count: nDocs)

buildCorpus(&docs, &docNorms, &queries)

var checksum: Int64 = 0
for q in 0..<nQueries {
    let qBase = q * dim
    var qSS = 0.0
    for d in 0..<dim {
        let qv = queries[qBase + d]
        qSS += qv * qv
    }
    let qNorm = qSS.squareRoot()

    ragCosineScore(docs, docNorms, queries, &scores, q, qNorm)

    var bestIdx = 0
    var bestScore = scores[0]
    var sumScores = 0.0
    for i in 0..<nDocs {
        let sc = scores[i]
        sumScores += sc
        if sc > bestScore {
            bestScore = sc
            bestIdx = i
        }
    }
    let qBest = Int64(bestScore * 1_000_000.0)
    let meanScore = sumScores / 32768.0
    let qMean = Int64(meanScore * 1_000_000.0)
    checksum += Int64(bestIdx) * 1_000_003 + qBest + qMean
}

print(checksum)
