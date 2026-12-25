"""output/ の集計結果を report_template.html に差し込み、output/report.html と docs/index.html を作る。"""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / "output"
s = json.loads((OUT / "summary.json").read_text("utf-8"))
rows = list(csv.DictReader(open(OUT / "matches.csv", encoding="utf-8-sig")))
daily, a = s["daily"], s["all"]
rob = json.loads((OUT / "robustness.json").read_text("utf-8"))
pct = lambda x: f"{x:.1%}"[:-1]

PATTERNS = ["AA-AA", "AB-AB", "AC-AC", "AC-BB", "AD-BC", "AD-AD", "BB-BB", "BC-BC", "BD-CC", "BD-BD",
            "CC-CC", "CD-CD", "DD-DD"]
matches = [[] for _ in daily]
for r in rows:
    matches[int(r["day"]) - 1].append([r["p1"], r["p2"], r["p3"], r["p4"]])
sizes = {int(k): v for k, v in s["by_size"].items()}

# テンプレートの文章が前提とする事実。シードや条件を変えて崩れたら、文章の見直しが必要
assert all(x["days_at_best"] == 100 for x in s["by_stop"]) and len(s["by_stop"]) == 10
assert set(s["causes"]) == {"合計が奇数", "ランク構成"}
assert rob["checked"] == 3000 and rob["checked_same"] >= 2990 and min(rob["days_at_best"]) >= 95
assert rob["same_court_share"] < 0.25 and rob["resamples"] == 1000
assert s["max_gap"] == 1 and len(daily) == 100
assert all(sizes[k]["violations"] == 0 for k in (18, 21, 22))
assert s["triple_rests"] == 0
assert all((z["triple_plays"] == 0) == (k >= 18) for k, z in sizes.items()) and sizes[24]["double_plays"] == 0
assert all(sizes[k]["triple_plays"] == 80 * sizes[k]["days"] * k / 10 for k in (8, 12))
composition = {int(r["day"]) for r in rows if r["cause"] == "ランク構成"}
assert len(composition) == 1
comp = daily[composition.pop() - 1]
assert comp["size"] == 8 and comp["violations"] == 10 and comp["diff_sum"] == 20
# 均等でないコートの原因は、差が奇数なら「合計が奇数」、偶数なら「ランク構成」と一致する
assert all((int(r["diff"]) % 2 == 1) == (r["cause"] == "合計が奇数") for r in rows if r["cause"])


def is_clear_example(d):
    """Eがおらず全コート均等で、1試合目にAD対BCがあり、休む人が次に全員出る回は、説明の例に向く。"""
    pairs = [{"".join(sorted(n[0] for n in c[:2])), "".join(sorted(n[0] for n in c[2:]))}
             for c in matches[d["day"] - 1][:3]]
    return (15 <= d["size"] <= 18 and not d["counts"]["E"] and not d["violations"]
            and {"AD", "BC"} in pairs)


example = next(d for d in daily if is_clear_example(d))
actual = {int(k): c for k, c in s["actual"].items()}
allocated = {int(k): c for k, c in s["allocated"].items()}
mean = lambda dist: sum(k * c for k, c in dist.items()) / sum(dist.values())
floors = sum(100 * c // sum(actual.values()) for c in actual.values())
small = {
    "members": s["members"],
    "daily": [{"n": d["size"], "c": d["counts"], "v": d["violations"], "k": d["counted"],
               "h": d["triple_plays"], "w": d["double_plays"], "p": d["partner_repeats"], "o": d["opponent_repeats"]} for d in daily],
    "sizes": [{"k": k, "c": actual[k], "N": allocated[k], "t": z["courts"], "b": z["balanced"],
               "h": z["triple_plays"], "r": z["triple_rests"], "w": z["double_plays"],
               "p": z["partner_repeats"], "g": z["games"]} for k, z in sorted(sizes.items())],
    "stops": [{"k": x["rounds"], "t": x["courts"], "v": x["violations"], "b": x["best_violations"]}
              for x in s["by_stop"]],
    "patterns": {**s["patterns_counted"], **{k: 0 for k in PATTERNS if k not in s["patterns_counted"]}}}
compact = lambda x: json.dumps(x, ensure_ascii=False, separators=(",", ":"))
values = {
    "T": f"{a['courts']:,}", "B": f"{a['balanced']:,}", "C": f"{a['counted']:,}", "V": a["violations"],
    "BP": pct(a["balanced"] / a["courts"]), "CP": pct(a["counted"] / a["courts"]),
    "AB": s["all_balanced_days"], "VO": s["causes"]["合計が奇数"], "VC": s["causes"]["ランク構成"],
    "CD": comp["day"], "CC": "、".join(f"{r} {n}人" for r, n in comp["counts"].items() if n),
    "PR": s["partner_repeats"], "PRS": sizes[8]["partner_repeats"] + sizes[12]["partner_repeats"],
    "PR24": f"{sizes[24]['partner_repeats'] / sizes[24]['days']:.1f}",
    "RSM": ("100回の開催すべてで最良値と一致しました" if min(rob["days_at_best"]) == 100 else
            f"100回の開催のうち{min(rob['days_at_best'])}回以上で最良値と一致しました"),
    "RK": f"{rob['checked']:,}", "RKS": f"{rob['checked_same']:,}",
    "RS": rob["search_seeds"], "RP1": min(rob["partner_repeats"]), "RP2": max(rob["partner_repeats"]),
    "RB": pct(rob["balanced"]["mean"]), "RBL": pct(rob["balanced"]["lo"]), "RBH": pct(rob["balanced"]["hi"]),
    "RC": pct(rob["counted"]["mean"]), "RCL": pct(rob["counted"]["lo"]), "RCH": pct(rob["counted"]["hi"]),
    "N": sum(s["members"].values()), "AN": sum(actual.values()),
    "AM": f"{mean(actual):.2f}", "SM": f"{mean(allocated):.2f}", "FL": floors, "LF": 100 - floors,
    "SEED": s["seed"], "EXDAY": example["day"], "EXN": example["size"], "EXR": example["size"] - 12,
    "EXAMPLE": example["day"] - 1, "START": example["day"] - 1,
    "SUMMARY": compact(small), "MATCHES": compact(matches)}
html = (ROOT / "report_template.html").read_text("utf-8")
html = re.sub(r"@([A-Z0-9]+)@", lambda m: str(values[m[1]]), html)
(OUT / "report.html").write_text(html, "utf-8")
(ROOT / "docs").mkdir(exist_ok=True)
(ROOT / "docs" / "index.html").write_text(html, "utf-8")  # GitHub Pagesで公開するページ
print("OK", len(html), "文字")
