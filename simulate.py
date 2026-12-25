"""100回の開催をシミュレーションし、output/ に結果を書き出す。"""
import csv
import json
import random
from collections import Counter
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

from benchmark import best_possible
from matching import STRENGTH, DayMatcher, Player, evaluate, rank_counts

SEED = 2026
DAYS = 100  # 開催回数
WORKERS = 4
ROUNDS = 10
# 2026年12月の実際の開催: {参加人数: 回数}
# 定員24人の回に限り、同じ日時に複数の回があれば参加者の多い回を採り、5人未満の回を除いた18回
ACTUAL = {8: 1, 11: 1, 12: 2, 13: 1, 14: 1, 15: 1, 17: 1, 18: 2, 21: 3, 22: 2, 24: 3}
MEMBERS = {"A1": 80, "A2": 80, "B1": 50, "B2": 50, "C1": 40, "C2": 40, "D1": 10, "D2": 10, "E": 5}
OUT = Path(__file__).parent / "output"


def make_members():
    return [Player(f"{d}_{i}", d) for d, n in MEMBERS.items() for i in range(1, n + 1)]


def allocate(actual, total):
    """実際の回数の比で total 回を割り当てる(最大剰余法)。

    まず total × 回数 ÷ 総回数 の整数部分を割り当て、残りを小数部分の大きい順に1回ずつ配る。
    小数部分が同じ人数どうしでは、平均参加人数が実際に最も近くなる選び方をする。
    """
    n = sum(actual.values())
    result = {k: total * c // n for k, c in actual.items()}
    remainder = {k: total * c % n for k, c in actual.items()}
    left = total - sum(result.values())
    for level in sorted(set(remainder.values()), reverse=True):
        tied = [k for k in actual if remainder[k] == level]
        if len(tied) > left:
            now = sum(k * c for k, c in result.items())
            target = total * sum(k * c for k, c in actual.items()) / n
            tied = min(combinations(tied, left), key=lambda ks: abs(now + sum(ks) - target))
        for k in tied:
            result[k] += 1
        left -= len(tied)
        if left == 0:
            return result


def draw_attendance(members, rng):
    """100回分の参加人数を並べ、各回の参加者を無作為に抽選する。"""
    sizes = [k for k, c in allocate(ACTUAL, DAYS).items() for _ in range(c)]
    rng.shuffle(sizes)
    return [(day, rng.sample(members, size)) for day, size in enumerate(sizes, 1)]


def assign_causes(rows):
    """1試合分の、均等でないコートに原因を付ける。

    出場者全員の合計が奇数なら、少なくとも1コートは均等にできない。残りはランク構成による。
    """
    odd = sum(r["sum1"] + r["sum2"] for r in rows) % 2
    for r in sorted((r for r in rows if r["diff"]), key=lambda r: r["diff"] % 2 == 0):
        r["cause"] = "合計が奇数" if odd else "ランク構成"
        odd = 0


def simulate_day(job):
    day, players = job
    rng = random.Random(f"{SEED}-{day}")  # 日ごとに独立。並列でも結果は変わらない
    matcher = DayMatcher(players, rng)  # 何試合行うかは伝えない
    counts = rank_counts(players)
    total = sum(STRENGTH[p.rank] for p in players)
    rows, max_gap, stops = [], 0, []
    for rnd in range(1, ROUNDS + 1):
        for court, (p1, p2) in enumerate(matcher.next_round(), 1):
            r1, r2 = [p.rank for p in p1], [p.rank for p in p2]
            v, d, u = evaluate(r1, r2)
            rows.append({
                "day": day, "round": rnd, "court": court,
                "p1": p1[0].name, "p2": p1[1].name, "p3": p2[0].name, "p4": p2[1].name,
                "pattern": "-".join(sorted("".join(sorted(r)) for r in (r1, r2))),
                "sum1": sum(STRENGTH[r] for r in r1), "sum2": sum(STRENGTH[r] for r in r2),
                "diff": d, "balanced": 1 - v, "counted": 1 - u, "cause": ""})
        played = matcher.played.values()
        max_gap = max(max_gap, max(played) - min(played))
        # この試合で終わった場合の値と、その試合数を最初から知っていた場合の最良値
        stops.append({"actual": [sum(1 - r["balanced"] for r in rows), sum(r["diff"] for r in rows),
                                 sum(1 - r["counted"] for r in rows),
                                 matcher.triple_plays + matcher.triple_rests, matcher.double_plays],
                      "best": best_possible(counts, rnd)})
    for rnd in range(1, ROUNDS + 1):
        assign_causes([r for r in rows if r["round"] == rnd])
    actual = stops[-1]["actual"]
    info = {
        "day": day, "size": len(players), "courts": len(rows), "counts": dict(zip("ABCDE", counts)), "total": total,
        "violations": actual[0], "diff_sum": actual[1], "uncounted": actual[2],
        "stops": stops, "stops_at_best": [s["actual"] == list(s["best"]) for s in stops],
        "balanced": len(rows) - actual[0], "counted": len(rows) - actual[2],
        "triple_plays": matcher.triple_plays, "triple_rests": matcher.triple_rests,
        "double_plays": matcher.double_plays,
        "max_gap": max_gap, "games": [min(matcher.played.values()), max(matcher.played.values())],
        "partner_max": max(matcher.partner.values()),
        "partner_repeats": sum(n - 1 for n in matcher.partner.values()),
        "opponent_max": max(matcher.opponent.values()),
        "opponent_repeats": sum(n - 1 for n in matcher.opponent.values()),
        "e_opponent_repeats": sum(n - 1 for pair, n in matcher.opponent.items()
                                  if all(p.rank == "E" for p in pair)),
    }
    return rows, info


def summarize(rows, days):
    def group(ds):
        return {"days": len(ds), "courts": sum(d["courts"] for d in ds),
                "balanced": sum(d["balanced"] for d in ds), "counted": sum(d["counted"] for d in ds),
                "violations": sum(d["violations"] for d in ds)}
    return {
        "seed": SEED, "members": MEMBERS, "all": group(days),
        "actual": ACTUAL, "allocated": allocate(ACTUAL, DAYS),
        "by_size": {k: {**group([d for d in days if d["size"] == k]),
                        "partner_repeats": sum(d["partner_repeats"] for d in days if d["size"] == k),
                        "opponent_repeats": sum(d["opponent_repeats"] for d in days if d["size"] == k),
                        **{key: sum(d[key] for d in days if d["size"] == k)
                           for key in ("triple_plays", "triple_rests", "double_plays")},
                        "games": [min(d["games"][0] for d in days if d["size"] == k),
                                  max(d["games"][1] for d in days if d["size"] == k)]}
                    for k in ACTUAL},
        "e_days": group([d for d in days if d["counts"]["E"]]),
        "by_stop": [{"rounds": k + 1, "courts": sum(d["courts"] for d in days) * (k + 1) // ROUNDS,
                     "violations": sum(d["stops"][k]["actual"][0] for d in days),
                     "best_violations": sum(d["stops"][k]["best"][0] for d in days),
                     "triples": sum(d["stops"][k]["actual"][3] for d in days),
                     "days_at_best": sum(d["stops_at_best"][k] for d in days)} for k in range(ROUNDS)],
        "triple_plays": sum(d["triple_plays"] for d in days),
        "triple_rests": sum(d["triple_rests"] for d in days),
        "double_plays": sum(d["double_plays"] for d in days),
        "max_gap": max(d["max_gap"] for d in days),
        "all_balanced_days": sum(d["violations"] == 0 for d in days),
        "rule1_violations": sum(d["max_gap"] > 1 for d in days),
        "causes": dict(Counter(r["cause"] for r in rows if r["diff"])),
        "diffs": dict(Counter(str(r["diff"]) for r in rows)),
        "patterns_counted": dict(Counter(r["pattern"] for r in rows if r["counted"]).most_common()),
        "balanced_with_e": sum(r["balanced"] and not r["counted"] for r in rows),
        "partner_slots": len(rows) * 2, "opponent_slots": len(rows) * 4,
        "partner_repeats": sum(d["partner_repeats"] for d in days),
        "opponent_repeats": sum(d["opponent_repeats"] for d in days),
        "e_opponent_repeats": sum(d["e_opponent_repeats"] for d in days),
        "partner_max": max(d["partner_max"] for d in days),
        "opponent_max": max(d["opponent_max"] for d in days),
        "daily": days,
    }


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


FIELDS = ["day", "round", "court", "p1", "p2", "p3", "p4", "pattern",
          "sum1", "sum2", "diff", "balanced", "counted", "cause"]


def main():
    rng = random.Random(SEED)
    members = make_members()
    jobs = draw_attendance(members, rng)
    with Pool(WORKERS) as pool:
        results = pool.map(simulate_day, jobs, chunksize=1)
    rows = [r for day_rows, _ in results for r in day_rows]
    days = [info for _, info in results]
    OUT.mkdir(exist_ok=True)
    write_csv(OUT / "matches.csv", rows)
    write_csv(OUT / "violations.csv", [r for r in rows if r["diff"]])
    summary = summarize(rows, days)
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "daily"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
