"""output/ の集計結果を report_template.html に差し込み、output/report.html と docs/index.html を作る。"""
import csv
import json
import random
import re
from pathlib import Path

from matching import DayMatcher, Player

ROOT = Path(__file__).parent
OUT = ROOT / "output"
s = json.loads((OUT / "summary.json").read_text("utf-8"))
rows = list(csv.DictReader(open(OUT / "matches.csv", encoding="utf-8-sig")))
daily, a = s["daily"], s["all"]
rob = json.loads((OUT / "robustness.json").read_text("utf-8"))
pct = lambda x: f"{x:.1%}"[:-1]

# テンプレートの文章が前提とする事実。シードや条件を変えて崩れたら、文章の見直しが必要
assert s["days_at_bound"] == 100 and set(s["causes"]) == {"合計が奇数", "ランク構成"}
assert rob["all_at_bound"] and rob["same_court_share"] < 0.05 and rob["resamples"] == 1000
assert s["max_gap"] == 1 and all(d["violations"] in (0, 5) for d in daily)
odd = [d for d in daily if d["total"] % 2]
assert all(d["violations"] == d["diff_sum"] == 5 for d in odd)
composition = [d for d in daily if d["total"] % 2 == 0 and d["violations"]]
assert len(composition) == 1 and composition[0]["diff_sum"] == 10
assert [composition[0]["counts"][r] for r in "CDE"] == [1, 0, 1]
assert all(any(r[k].startswith("E_") for k in ("p1", "p2", "p3", "p4"))
           for r in rows if r["cause"] == "ランク構成")
with_e = [d for d in daily if d["counts"]["E"]]
two_e = [d for d in daily if d["counts"]["E"] == 2]
assert max(d["counts"]["E"] for d in daily) == 2
assert all(d["e_opponent_repeats"] == 4 for d in two_e)

matches = [[] for _ in daily]
for r in rows:
    matches[int(r["day"]) - 1].append([r["p1"], r["p2"], r["p3"], r["p4"]])


def replay(day):
    """同じ乱数でその日の1・2試合目を組み直し、下書き6コートと確定コートを返す。"""
    names = {n for court in matches[day - 1] for n in court}
    m = DayMatcher([Player(n, n.split("_")[0]) for n in names], random.Random(f"{s['seed']}-{day}"))
    flat = lambda courts: [[p.name for pair in c for p in pair] for c in courts]
    first = flat(m.next_round())
    draft = flat(m._court(q)[1] for q in m.draft)
    second = flat(m.next_round())
    assert first == draft[:3] and first + second == matches[day - 1][:6], "記録と一致しません"
    return {"day": day, "draft": draft, "second": second}


def is_clear_example(ex):
    """1試合目にAD対BCがあり、2試合目が下書きと違う日は、説明の例に向く。"""
    pairs = [{"".join(sorted(n[0] for n in c[:2])), "".join(sorted(n[0] for n in c[2:]))}
             for c in ex["draft"][:3]]
    as_sets = lambda courts: {frozenset(c) for c in courts}
    return {"AD", "BC"} in pairs and as_sets(ex["draft"][3:]) != as_sets(ex["second"])


example = next(ex for d in daily if d["total"] % 2 == 0 and not d["counts"]["E"]
               for ex in [replay(d["day"])] if is_clear_example(ex))
assert s["partner_repeats"] == 0
small = {
    "members": s["members"],
    "daily": [{"c": d["counts"], "t": d["total"], "v": d["violations"], "k": d["counted"],
               "o": d["opponent_repeats"]} for d in daily],
    "patterns": s["patterns_counted"], "even": s["even_days"], "odd": s["odd_days"], "e": s["e_days"]}
compact = lambda x: json.dumps(x, ensure_ascii=False, separators=(",", ":"))
values = {
    "V": a["violations"], "B": f"{a['balanced']:,}", "C": f"{a['counted']:,}",
    "BP": f"{a['balanced'] / a['courts']:.1%}"[:-1], "CP": f"{a['counted'] / a['courts']:.1%}"[:-1],
    "GAP": s["max_gap"], "OD": s["odd_days"]["days"], "PR": s["partner_repeats"],
    "OR": s["opponent_repeats"], "RP": f"{s['opponent_repeats'] / s['opponent_slots']:.1%}"[:-1],
    "RS": rob["search_seeds"], "RO1": min(rob["opponent_repeats"]), "RO2": max(rob["opponent_repeats"]),
    "RB": pct(rob["balanced"]["mean"]), "RBL": pct(rob["balanced"]["lo"]), "RBH": pct(rob["balanced"]["hi"]),
    "RC": pct(rob["counted"]["mean"]), "RCL": pct(rob["counted"]["lo"]), "RCH": pct(rob["counted"]["hi"]),
    "N": sum(s["members"].values()), "ODV": s["odd_days"]["violations"],
    "CD": composition[0]["day"], "CV": composition[0]["violations"],
    "ED": len(with_e), "EDR": sum(d["opponent_repeats"] for d in with_e),
    **{f"AV{r}": f"{sum(d['counts'][r] for d in daily) / len(daily):.1f}" for r in "ABCDE"},
    "E2": len(two_e), "SEED": s["seed"],
    "START": next(i for i, d in enumerate(daily) if d["total"] % 2 and d["counts"]["E"]),
    "EXAMPLE": compact(example), "EXDAY": example["day"],
    "SUMMARY": compact(small), "MATCHES": compact(matches)}
html = (ROOT / "report_template.html").read_text("utf-8")
html = re.sub(r"@([A-Z0-9]+)@", lambda m: str(values[m[1]]), html)
(OUT / "report.html").write_text(html, "utf-8")
(ROOT / "docs").mkdir(exist_ok=True)
(ROOT / "docs" / "index.html").write_text(html, "utf-8")  # GitHub Pagesで公開するページ
print("OK", len(html), "文字")
