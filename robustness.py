"""再現性と頑健性の検証。結果を output/robustness.json に書き出す。

A. 参加者を固定し、組合せ探索の乱数だけを変える → 何が変わり、何が変わらないか
B. 参加者の抽選を変えて100回分の開催を1,000組くり返す → 均等率などのばらつき
   (10試合の理論上の最良値で計算し、一部は実際の選び方と一致することを確かめる)
"""
import json
import random
from functools import lru_cache
from multiprocessing import Pool

import simulate as sim
from benchmark import Outlook as KnownOutlook, best_possible
from matching import DayMatcher, Outlook, add, courts_for, evaluate, optimum, rank_counts, unpack

SEARCH_SEEDS = 4
RESAMPLES = 1000
CHECKS = 30  # 実際の選び方との一致を確かめる組の数


def run_day(job):
    seed, day, players = job
    m = DayMatcher(players, random.Random(f"search{seed}-{day}"))
    score, courts = (0, 0, 0), []
    for _ in range(sim.ROUNDS):
        for a, b in m.next_round():
            score = add(score, evaluate([p.rank for p in a], [p.rank for p in b]))
            courts.append(frozenset((frozenset(p.name for p in a), frozenset(p.name for p in b))))
    actual = (*score, m.triple_plays + m.triple_rests, m.double_plays)
    return (seed, actual == best_possible(rank_counts(players), sim.ROUNDS), sum(n - 1 for n in m.partner.values()),
            sum(n - 1 for n in m.opponent.values()), set(courts), day)


@lru_cache(maxsize=None)
def best_value(counts):
    return unpack(KnownOutlook(counts, sim.ROUNDS).value(0, counts))


def follow(counts, rng):
    """実際の選び方(試合数を知らない)で10試合進めたときの、上位3項目の値。"""
    outlook, low, score = Outlook(counts), counts, (0, 0, 0)
    for _ in range(sim.ROUNDS):
        play = rng.choice(outlook.best_plays(low))
        low = next(nxt for option, nxt in outlook.options(low) if option == play)
        score = add(score, optimum(play))
    return score


def resample(k):
    """100回分を抽選し直し、(全コート数, 均等でない数, 対象外の数, 一致した回数) を返す。"""
    courts = v = u = same = 0
    rng = random.Random(f"follow{k}")
    for _, players in sim.draw_attendance(sim.make_members(), random.Random(f"resample{k}")):
        a, _, b = best_value(rank_counts(players))
        courts += courts_for(len(players)) * sim.ROUNDS
        v, u = v + a, u + b
        if k < CHECKS:
            same += follow(rank_counts(players), rng) == best_value(rank_counts(players))
    return courts, v, u, same


def main():
    members = sim.make_members()
    rng = random.Random(sim.SEED)
    attendance = sim.draw_attendance(members, rng)
    with Pool(sim.WORKERS) as pool:
        res = pool.map(run_day, [(s, d, p) for s in range(1, SEARCH_SEEDS + 1) for d, p in attendance],
                       chunksize=5)
        draws = pool.map(resample, range(RESAMPLES), chunksize=5)
    by_seed = {s: [r for r in res if r[0] == s] for s in range(1, SEARCH_SEEDS + 1)}
    first = {r[5]: r[4] for r in by_seed[1]}
    same = sum(len(r[4] & first[r[5]]) for s in by_seed if s > 1 for r in by_seed[s])
    total = (SEARCH_SEEDS - 1) * sum(len(c) for c in first.values())

    balanced = [1 - v / c for c, v, _, _ in draws]
    counted = [1 - u / c for c, _, u, _ in draws]

    def stats(xs):
        xs = sorted(xs)
        return {"mean": sum(xs) / len(xs), "lo": xs[int(len(xs) * .025)], "hi": xs[int(len(xs) * .975) - 1]}
    out = {"search_seeds": SEARCH_SEEDS, "days_at_best": [sum(r[1] for r in v) for v in by_seed.values()],
           "partner_repeats": [sum(r[2] for r in v) for v in by_seed.values()],
           "opponent_repeats": [sum(r[3] for r in v) for v in by_seed.values()],
           "same_court_share": same / total, "resamples": RESAMPLES,
           "checked": CHECKS * sim.DAYS, "checked_same": sum(d[3] for d in draws),
           "balanced": stats(balanced), "counted": stats(counted)}
    (sim.OUT / "robustness.json").write_text(json.dumps(out, indent=1), "utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
