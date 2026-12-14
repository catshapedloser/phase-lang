// AI-Synthesized by PhaseFable-5.2-Coder (100% Pure Native Phase, ZERO extern "C")
fn card_cost(cid: usize) -> i64 {
  (cid % 4usize) as i64 + 1i64
}

fn card_atk(cid: usize) -> i64 {
  ((cid * 3usize + 2usize) % 5usize) as i64 + 2i64
}

fn card_hp(cid: usize) -> i64 {
  ((cid * 5usize + 1usize) % 5usize) as i64 + 3i64
}

pub fn main() -> i32 {
  let n_fac: usize = 3usize
  let pack_n: usize = 3usize
  let rounds: usize = 6usize
  let syn_bonus: i64 = 5i64
  let syn_op: usize = 2usize
  let mana_cap: i64 = 7i64
  let start_mana: i64 = 4i64
  let ai_ctr: i64 = 2i64
  let boss_hp: i64 = 36i64
  let boss_mech: usize = 0usize
  let ab_mask: usize = 3usize
  let n_tournaments: usize = 10000usize
  let t0: u64 = now_ns()
  region game {
    let mut p_fac = alloc<i64>(n_fac) in game
    let mut a_fac = alloc<i64>(n_fac) in game
    let mut fac_wins = alloc<i64>(n_fac) in game
    let mut card_picks = alloc<i64>(16usize) in game
    for i in 0usize..n_fac {
      fac_wins[i] = 0i64
    }
    for i in 0usize..16usize {
      card_picks[i] = 0i64
    }
    let mut syn_wins: i64 = 0i64
    let mut rnd_wins: i64 = 0i64
    let mut boss_kills: i64 = 0i64
    for tour in 0usize..n_tournaments {
      for i in 0usize..n_fac {
        p_fac[i] = 0i64
        a_fac[i] = 0i64
      }
      let mut p_atk: i64 = 0i64
      let mut p_hp: i64 = 24i64
      let mut a_atk: i64 = 0i64
      let mut a_hp: i64 = 24i64
      let mut r_atk: i64 = 0i64
      let mut mana: i64 = start_mana
      for r in 0usize..rounds {
        if mana < mana_cap {
          mana = mana + 1i64
        }
        let mut best_sc: i64 = -999i64
        let mut best_c: usize = 0usize
        let mut rnd_c: usize = 0usize
        for p in 0usize..pack_n {
          let h: u64 = (prng_f64(777u64, (tour * 131usize + r * 17usize + p + 1usize) as u64) * 65536.0f64) as u64
          let cid: usize = h as usize % 16usize
          let f: usize = cid % n_fac
          let cost: i64 = card_cost(cid)
          let atk: i64 = card_atk(cid)
          let hp: i64 = card_hp(cid)
          if p == 0usize {
            rnd_c = cid
          }
          let syn_sc: i64 = if syn_op == 0usize {
            p_fac[f] / 2i64 * syn_bonus
          } else if syn_op == 1usize {
            p_fac[f] * syn_bonus
          } else {
            if cost <= mana {
              syn_bonus
            } else {
              0i64
            }
          }
          let ab: usize = (cid + ab_mask) % 3usize
          let ab_val: i64 = if ab == 0usize {
            2i64
          } else {
            1i64
          }
          let sc: i64 = atk + hp + syn_sc + ab_val - (if cost > mana {
            3i64
          } else {
            0i64
          })
          if sc > best_sc {
            best_sc = sc
            best_c = cid
          }
        }
        let pf: usize = best_c % n_fac
        p_fac[pf] = p_fac[pf] + 1i64
        if tour == 0usize {
          card_picks[best_c] = card_picks[best_c] + 1i64
        } else {
          card_picks[best_c] = card_picks[best_c] + 1i64
        }
        p_atk = p_atk + card_atk(best_c) + (p_fac[pf] - 1i64) * (syn_bonus / 2i64)
        p_hp = p_hp + card_hp(best_c) / 2i64
        r_atk = r_atk + card_atk(rnd_c)
        // Counter-Drafting AI Opponent
        let mut ai_best: i64 = -999i64
        let mut ai_c: usize = 0usize
        for p in 0usize..pack_n {
          let h: u64 = (prng_f64(999u64, (tour * 131usize + r * 17usize + p + 99usize) as u64) * 65536.0f64) as u64
          let cid: usize = h as usize % 16usize
          let f: usize = cid % n_fac
          let deny: i64 = if p_fac[f] > 0i64 {
            ai_ctr * 2i64
          } else {
            0i64
          }
          let sc: i64 = card_atk(cid) + card_hp(cid) + a_fac[f] * 2i64 + deny
          if sc > ai_best {
            ai_best = sc
            ai_c = cid
          }
        }
        let af: usize = ai_c % n_fac
        a_fac[af] = a_fac[af] + 1i64
        a_atk = a_atk + card_atk(ai_c) + a_fac[af]
        a_hp = a_hp + card_hp(ai_c) / 2i64
      }
      // Combat + Boss Finale
      let p_score: i64 = p_atk * 2i64 + p_hp - a_atk
      let a_score: i64 = a_atk * 2i64 + a_hp - p_atk
      let r_score: i64 = r_atk * 2i64 + 24i64 - a_atk
      if p_score >= r_score {
        syn_wins = syn_wins + 1i64
      } else {
        rnd_wins = rnd_wins + 1i64
      }
      let mut best_f: usize = 0usize
      for f in 1usize..n_fac {
        if p_fac[f] > p_fac[best_f] {
          best_f = f
        }
      }
      if p_score >= a_score {
        fac_wins[best_f] = fac_wins[best_f] + 1i64
      }
      let eff_boss: i64 = if boss_mech == 1usize {
        boss_hp + 6i64
      } else {
        boss_hp
      }
      if p_atk + p_hp >= eff_boss {
        boss_kills = boss_kills + 1i64
      }
    }
    let t1: u64 = now_ns()
    let elapsed_ms: f64 = (t1 - t0) as f64 / 1000000.0f64
    let syn_lift_pct: f64 = (syn_wins as f64 / n_tournaments as f64 - 0.5f64) * 100.0f64
    print_str("[PhaseDraft 10,000-Tournament Native Benchmark]")
    print_str("  elapsed_ms:")
    print_f64(elapsed_ms)
    print_str("  tournaments_per_sec:")
    print_f64(n_tournaments as f64 / (elapsed_ms / 1000.0f64))
    print_str("  synergy_win_pct:")
    print_f64(syn_wins as f64 * 100.0f64 / n_tournaments as f64)
    print_str("  synergy_lift_pct:")
    print_f64(syn_lift_pct)
    print_str("  boss_kill_pct:")
    print_f64(boss_kills as f64 * 100.0f64 / n_tournaments as f64)
    for f in 0usize..n_fac {
      print_str("  faction_wins:")
      print_i64(fac_wins[f])
    }
  }
  0i32
}
