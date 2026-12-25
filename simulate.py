"""100日程のシミュレーションを実行し、output/ に結果を書き出す。"""
import csv
import json
import random
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from matching import STRENGTH, DayMatcher, Player, evaluate, optimum, rank_counts

SEED = 2026
DAYS = 100
WORKERS = 4
ROUNDS = 10
ATTENDANCE = 24
MEMBERS = {"A1": 80, "A2": 80, "B1": 50, "B2": 50, "C1": 40, "C2": 40, "D1": 10, "D2": 10, "E": 5}
OUT = Path(__file__).parent / "output"


def make_members():
    return [Player(f"{d}_{i}", d) for d, n in MEMBERS.items() for i in range(1, n + 1)]


def assign_causes(violations, total_is_odd, lower_bound):
    """2試合分の違反それぞれに原因を付ける。lower_bound はその2試合の最少違反数。"""
    ordered = sorted(violations, key=lambda v: v["diff"] % 2 == 0)  # 奇数差を先に
    for i, v in enumerate(ordered):
        if i >= lower_bound:
            v["cause"] = "アルゴリズム起因"
        elif i == 0 and total_is_odd:
            v["cause"] = "合計が奇数"
        else:
            v["cause"] = "ランク構成"


def simulate_day(job):
    day, players = job
    rng = random.Random(f"{SEED}-{day}")  # 日ごとに独立。並列でも結果は変わらない
    matcher = DayMatcher(players, rng)
    counts = rank_counts(players)
    total = sum(STRENGTH[p.rank] for p in players)
    bound = optimum(counts)
    rows, max_gap = [], 0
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
    for start in range(1, ROUNDS + 1, 2):
        assign_causes([r for r in rows if r["round"] in (start, start + 1) and r["diff"]],
                      total % 2 == 1, bound[0])
    actual = [sum(1 - r["balanced"] for r in rows), sum(r["diff"] for r in rows),
              sum(1 - r["counted"] for r in rows)]
    blocks = ROUNDS // 2
    info = {
        "day": day, "counts": dict(zip("ABCDE", counts)), "total": total,
        "violations": actual[0], "diff_sum": actual[1], "uncounted": actual[2],
        "bound": [x * blocks for x in bound], "at_bound": actual == [x * blocks for x in bound],
        "balanced": len(rows) - actual[0], "counted": len(rows) - actual[2],
        "max_gap": max_gap,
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
        n = len(ds) * len(rows) // len(days)
        return {"days": len(ds), "courts": n,
                "balanced": sum(d["balanced"] for d in ds), "counted": sum(d["counted"] for d in ds),
                "violations": sum(d["violations"] for d in ds)}
    return {
        "seed": SEED, "members": MEMBERS, "all": group(days),
        "even_days": group([d for d in days if d["total"] % 2 == 0]),
        "odd_days": group([d for d in days if d["total"] % 2]),
        "e_days": group([d for d in days if d["counts"]["E"]]),
        "bound_violations": sum(d["bound"][0] for d in days),
        "bound_uncounted": sum(d["bound"][2] for d in days),
        "days_at_bound": sum(d["at_bound"] for d in days),
        "max_gap": max(d["max_gap"] for d in days),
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
    jobs = [(day, rng.sample(members, ATTENDANCE)) for day in range(1, DAYS + 1)]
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
