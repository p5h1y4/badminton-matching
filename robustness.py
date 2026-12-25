"""再現性と頑健性の検証。結果を output/robustness.json に書き出す。

A. 参加者を固定し、組合せ探索の乱数だけを変える → 何が変わり、何が変わらないか
B. 参加者の抽選を変えて100日分を1,000回くり返す → 均等率などのばらつき
   (各日の値は必ず理論上の最良値になるため、動的計画法の値だけで計算できる)
"""
import json
import random
from multiprocessing import Pool

import simulate as sim
from matching import STRENGTH, DayMatcher, add, evaluate, optimum, rank_counts

SEARCH_SEEDS = 4
RESAMPLES = 1000


def run_day(job):
    seed, day, players = job
    m = DayMatcher(players, random.Random(f"search{seed}-{day}"))
    score, courts = (0, 0, 0), []
    for _ in range(sim.ROUNDS):
        for a, b in m.next_round():
            score = add(score, evaluate([p.rank for p in a], [p.rank for p in b]))
            courts.append(frozenset((frozenset(p.name for p in a), frozenset(p.name for p in b))))
    bound = tuple(x * sim.ROUNDS // 2 for x in optimum(rank_counts(players)))
    return (seed, score == bound, sum(n - 1 for n in m.partner.values()),
            sum(n - 1 for n in m.opponent.values()), set(courts), day)


def main():
    members = sim.make_members()
    rng = random.Random(sim.SEED)
    attendance = [(d, rng.sample(members, sim.ATTENDANCE)) for d in range(1, sim.DAYS + 1)]
    with Pool(sim.WORKERS) as pool:
        res = pool.map(run_day, [(s, d, p) for s in range(1, SEARCH_SEEDS + 1) for d, p in attendance],
                       chunksize=5)
    by_seed = {s: [r for r in res if r[0] == s] for s in range(1, SEARCH_SEEDS + 1)}
    first = {r[5]: r[4] for r in by_seed[1]}
    same = sum(len(r[4] & first[r[5]]) for s in by_seed if s > 1 for r in by_seed[s])
    total = (SEARCH_SEEDS - 1) * sim.DAYS * sim.ROUNDS * 3

    rng = random.Random("resample")
    balanced, counted, odd, composition = [], [], 0, 0
    per_day = sim.ROUNDS * 3
    for _ in range(RESAMPLES):
        b = c = 0
        for _ in range(sim.DAYS):
            p = rng.sample(members, sim.ATTENDANCE)
            v, _, u = optimum(rank_counts(p))
            parity = sum(STRENGTH[x.rank] for x in p) % 2
            odd += parity
            composition += v > parity
            b += per_day - v * sim.ROUNDS // 2
            c += per_day - u * sim.ROUNDS // 2
        balanced.append(b / (per_day * sim.DAYS))
        counted.append(c / (per_day * sim.DAYS))

    def stats(xs):
        xs = sorted(xs)
        return {"mean": sum(xs) / len(xs), "lo": xs[int(len(xs) * .025)], "hi": xs[int(len(xs) * .975) - 1]}
    n = RESAMPLES * sim.DAYS
    out = {"search_seeds": SEARCH_SEEDS, "all_at_bound": all(r[1] for r in res),
           "partner_repeats": [sum(r[2] for r in v) for v in by_seed.values()],
           "opponent_repeats": [sum(r[3] for r in v) for v in by_seed.values()],
           "same_court_share": same / total, "resamples": RESAMPLES,
           "balanced": stats(balanced), "counted": stats(counted),
           "odd_share": odd / n, "composition_share": composition / n}
    (sim.OUT / "robustness.json").write_text(json.dumps(out, indent=1), "utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
