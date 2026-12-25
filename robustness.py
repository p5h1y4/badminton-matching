"""再現性と頑健性の検証。結果を output/robustness.json に書き出す。

A. 参加者を固定し、組合せ探索の乱数だけを変える → 何が変わり、何が変わらないか
B. 参加者の抽選を変えて100回分の開催を1,000組くり返す → 均等率などのばらつき
   (各回の値は必ず理論上の最良値になるため、動的計画法の値だけで計算できる)
"""
import json
import random
from functools import lru_cache
from multiprocessing import Pool

import simulate as sim
from matching import DayMatcher, Outlook, add, courts_for, evaluate, rank_counts, unpack

SEARCH_SEEDS = 4
RESAMPLES = 1000


def run_day(job):
    seed, day, players = job
    m = DayMatcher(players, random.Random(f"search{seed}-{day}"), sim.ROUNDS)
    score, courts = (0, 0, 0), []
    for _ in range(sim.ROUNDS):
        for a, b in m.next_round():
            score = add(score, evaluate([p.rank for p in a], [p.rank for p in b]))
            courts.append(frozenset((frozenset(p.name for p in a), frozenset(p.name for p in b))))
    bound = unpack(m.outlook.value(0, rank_counts(players)))
    return (seed, score == bound and m.exact and m.budget == 0, sum(n - 1 for n in m.partner.values()),
            sum(n - 1 for n in m.opponent.values()), set(courts), day)


@lru_cache(maxsize=None)
def best_value(counts):
    return unpack(Outlook(counts, sim.ROUNDS).value(0, counts))


def resample(k):
    """100回分を抽選し直し、(全コート数, 均等でない数, 対象外の数) を返す。"""
    courts = v = u = 0
    for _, players in sim.draw_attendance(sim.make_members(), random.Random(f"resample{k}")):
        a, _, b = best_value(rank_counts(players))
        courts += courts_for(len(players)) * sim.ROUNDS
        v, u = v + a, u + b
    return courts, v, u


def main():
    members = sim.make_members()
    rng = random.Random(sim.SEED)
    attendance = sim.draw_attendance(members, rng)
    with Pool(sim.WORKERS) as pool:
        res = pool.map(run_day, [(s, d, p) for s in range(1, SEARCH_SEEDS + 1) for d, p in attendance],
                       chunksize=5)
        draws = pool.map(resample, range(RESAMPLES), chunksize=25)
    by_seed = {s: [r for r in res if r[0] == s] for s in range(1, SEARCH_SEEDS + 1)}
    first = {r[5]: r[4] for r in by_seed[1]}
    same = sum(len(r[4] & first[r[5]]) for s in by_seed if s > 1 for r in by_seed[s])
    total = (SEARCH_SEEDS - 1) * sum(len(c) for c in first.values())

    balanced = [1 - v / c for c, v, _ in draws]
    counted = [1 - u / c for c, _, u in draws]

    def stats(xs):
        xs = sorted(xs)
        return {"mean": sum(xs) / len(xs), "lo": xs[int(len(xs) * .025)], "hi": xs[int(len(xs) * .975) - 1]}
    out = {"search_seeds": SEARCH_SEEDS, "all_at_bound": all(r[1] for r in res),
           "partner_repeats": [sum(r[2] for r in v) for v in by_seed.values()],
           "opponent_repeats": [sum(r[3] for r in v) for v in by_seed.values()],
           "same_court_share": same / total, "resamples": RESAMPLES,
           "balanced": stats(balanced), "counted": stats(counted)}
    (sim.OUT / "robustness.json").write_text(json.dumps(out, indent=1), "utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
