#!/usr/bin/env python3
"""Bit-exact Python 3 baseline for PhaseDraft 10,000-Tournament Benchmark."""
import time

def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return z ^ (z >> 31)

def prng_f64(seed: int, it: int) -> float:
    s = splitmix64(seed)
    s = (s + it * 0xBF58476D1CE4E5B9 + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    r = splitmix64(s)
    return (r >> 11) * (1.0 / (1 << 53))

def card_cost(cid: int) -> int:
    return (cid % 4) + 1

def card_atk(cid: int) -> int:
    return ((cid * 3 + 2) % 5) + 2

def card_hp(cid: int) -> int:
    return ((cid * 5 + 1) % 5) + 3

def main() -> None:
    n_fac, pack_n, rounds = 4, 4, 8
    syn_bonus, syn_op, mana_cap, start_mana = 4, 1, 6, 4
    ai_ctr, boss_hp, boss_mech, ab_mask = 2, 42, 1, 3
    n_tournaments = 10000
    t0 = time.perf_counter()
    syn_wins = 0
    boss_kills = 0
    for tour in range(n_tournaments):
        p_fac = [0] * n_fac
        a_fac = [0] * n_fac
        p_atk, p_hp = 0, 24
        a_atk, a_hp = 0, 24
        r_atk = 0
        mana = start_mana
        for r in range(rounds):
            if mana < mana_cap:
                mana += 1
            best_sc, best_c, rnd_c = -999, 0, 0
            for p in range(pack_n):
                h = int(prng_f64(777, tour * 131 + r * 17 + p + 1) * 65536.0)
                cid = h % 16
                f = cid % n_fac
                cost, atk, hp = card_cost(cid), card_atk(cid), card_hp(cid)
                if p == 0:
                    rnd_c = cid
                if syn_op == 0:
                    syn_sc = (p_fac[f] // 2) * syn_bonus
                elif syn_op == 1:
                    syn_sc = p_fac[f] * syn_bonus
                else:
                    syn_sc = syn_bonus if cost <= mana else 0
                ab_val = 2 if ((cid + ab_mask) % 3) == 0 else 1
                sc = atk + hp + syn_sc + ab_val - (3 if cost > mana else 0)
                if sc > best_sc:
                    best_sc, best_c = sc, cid
            pf = best_c % n_fac
            p_fac[pf] += 1
            p_atk += card_atk(best_c) + (p_fac[pf] - 1) * (syn_bonus // 2)
            p_hp += card_hp(best_c) // 2
            r_atk += card_atk(rnd_c)
            ai_best, ai_c = -999, 0
            for p in range(pack_n):
                h = int(prng_f64(999, tour * 131 + r * 17 + p + 99) * 65536.0)
                cid = h % 16
                f = cid % n_fac
                deny = ai_ctr * 2 if p_fac[f] > 0 else 0
                sc = card_atk(cid) + card_hp(cid) + a_fac[f] * 2 + deny
                if sc > ai_best:
                    ai_best, ai_c = sc, cid
            af = ai_c % n_fac
            a_fac[af] += 1
            a_atk += card_atk(ai_c) + a_fac[af]
            a_hp += card_hp(ai_c) // 2
        p_score = p_atk * 2 + p_hp - a_atk
        r_score = r_atk * 2 + 24 - a_atk
        if p_score >= r_score:
            syn_wins += 1
        eff_boss = boss_hp + 6 if boss_mech == 1 else boss_hp
        if p_atk + p_hp >= eff_boss:
            boss_kills += 1
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[Python Baseline 10,000-Tournament]")
    print(f"  elapsed_ms: {elapsed_ms:.3f}")
    print(f"  tournaments_per_sec: {n_tournaments / (elapsed_ms / 1000.0):.1f}")
    print(f"  synergy_win_pct: {syn_wins * 100.0 / n_tournaments:.2f}")
    print(f"  boss_kill_pct: {boss_kills * 100.0 / n_tournaments:.2f}")

if __name__ == "__main__":
    main()
