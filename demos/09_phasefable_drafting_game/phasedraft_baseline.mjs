// Bit-exact Node.js baseline for PhaseDraft 10,000-Tournament Benchmark.
import { performance } from "perf_hooks";

function splitmix64(x) {
  x = (x + 0x9e3779b97f4a7c15n) & 0xffffffffffffffffn;
  let z = x;
  z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & 0xffffffffffffffffn;
  z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & 0xffffffffffffffffn;
  return z ^ (z >> 31n);
}

function prngF64(seed, it) {
  let s = splitmix64(BigInt(seed));
  s = (s + BigInt(it) * 0xbf58476d1ce4e5b9n + 0x9e3779b97f4a7c15n) & 0xffffffffffffffffn;
  const r = splitmix64(s);
  return Number(r >> 11n) * Math.pow(2, -53);
}

const cardCost = (c) => (c % 4) + 1;
const cardAtk = (c) => ((c * 3 + 2) % 5) + 2;
const cardHp = (c) => ((c * 5 + 1) % 5) + 3;

const nFac = 4, packN = 4, rounds = 8;
const synBonus = 4, synOp = 1, manaCap = 6, startMana = 4;
const aiCtr = 2, bossHp = 42, bossMech = 1, abMask = 3;
const nTournaments = 10000;

const t0 = performance.now();
let synWins = 0, bossKills = 0;
for (let tour = 0; tour < nTournaments; tour++) {
  const pFac = [0, 0, 0, 0], aFac = [0, 0, 0, 0];
  let pAtk = 0, pHp = 24, aAtk = 0, aHp = 24, rAtk = 0, mana = startMana;
  for (let r = 0; r < rounds; r++) {
    if (mana < manaCap) mana++;
    let bestSc = -999, bestC = 0, rndC = 0;
    for (let p = 0; p < packN; p++) {
      const h = Math.floor(prngF64(777, tour * 131 + r * 17 + p + 1) * 65536.0);
      const cid = h % 16, f = cid % nFac;
      const cost = cardCost(cid), atk = cardAtk(cid), hp = cardHp(cid);
      if (p === 0) rndC = cid;
      const synSc = synOp === 0 ? Math.floor(pFac[f] / 2) * synBonus : synOp === 1 ? pFac[f] * synBonus : (cost <= mana ? synBonus : 0);
      const abVal = ((cid + abMask) % 3) === 0 ? 2 : 1;
      const sc = atk + hp + synSc + abVal - (cost > mana ? 3 : 0);
      if (sc > bestSc) { bestSc = sc; bestC = cid; }
    }
    const pf = bestC % nFac;
    pFac[pf]++;
    pAtk += cardAtk(bestC) + (pFac[pf] - 1) * Math.floor(synBonus / 2);
    pHp += Math.floor(cardHp(bestC) / 2);
    rAtk += cardAtk(rndC);
    let aiBest = -999, aiC = 0;
    for (let p = 0; p < packN; p++) {
      const h = Math.floor(prngF64(999, tour * 131 + r * 17 + p + 99) * 65536.0);
      const cid = h % 16, f = cid % nFac;
      const deny = pFac[f] > 0 ? aiCtr * 2 : 0;
      const sc = cardAtk(cid) + cardHp(cid) + aFac[f] * 2 + deny;
      if (sc > aiBest) { aiBest = sc; aiC = cid; }
    }
    const af = aiC % nFac;
    aFac[af]++;
    aAtk += cardAtk(aiC) + aFac[af];
    aHp += Math.floor(cardHp(aiC) / 2);
  }
  const pScore = pAtk * 2 + pHp - aAtk;
  const rScore = rAtk * 2 + 24 - aAtk;
  if (pScore >= rScore) synWins++;
  const effBoss = bossMech === 1 ? bossHp + 6 : bossHp;
  if (pAtk + pHp >= effBoss) bossKills++;
}
const elapsedMs = performance.now() - t0;
console.log("[Node.js Baseline 10,000-Tournament]");
console.log("  elapsed_ms:", elapsedMs.toFixed(3));
console.log("  tournaments_per_sec:", (nTournaments / (elapsedMs / 1000.0)).toFixed(1));
console.log("  synergy_win_pct:", (synWins * 100.0 / nTournaments).toFixed(2));
console.log("  boss_kill_pct:", (bossKills * 100.0 / nTournaments).toFixed(2));
