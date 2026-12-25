"""matches.csv だけを読み、matching.py を使わずに全ルールを再計算する独立検査。"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).parent / "output"
S = dict(A=4, B=3, C=2, D=1, E=0)
COUNTED = {frozenset(x) if x[0] != x[1] else frozenset(x[:1]) for x in [
    ("AA", "AA"), ("AB", "AB"), ("AC", "AC"), ("AC", "BB"), ("AD", "BC"), ("AD", "AD"), ("BB", "BB"),
    ("BC", "BC"), ("BD", "CC"), ("BD", "BD"), ("CC", "CC"), ("CD", "CD"), ("DD", "DD")]}

rows = list(csv.DictReader(open(OUT / "matches.csv", encoding="utf-8-sig")))
summary = json.loads((OUT / "summary.json").read_text("utf-8"))
ACTUAL = {8: 1, 11: 1, 12: 2, 13: 1, 14: 1, 15: 1, 17: 1, 18: 2, 21: 3, 22: 2, 24: 3}
days = defaultdict(lambda: defaultdict(list))
balanced = counted = 0
for r in rows:
    names = [r[k] for k in ("p1", "p2", "p3", "p4")]
    days[int(r["day"])][int(r["round"])] += names
    a, b = ["".join(sorted(n[0] for n in p)) for p in (names[:2], names[2:])]
    diff = abs(sum(S[c] for c in a) - sum(S[c] for c in b))
    is_counted = frozenset((a, b)) in COUNTED
    assert diff == int(r["diff"]) and (diff == 0) == (r["balanced"] == "1")
    assert is_counted == (r["counted"] == "1")
    assert (diff > 0) == bool(r["cause"])
    balanced += diff == 0
    counted += is_counted
sizes = Counter()
runs = defaultdict(Counter)  # 参加人数ごとの連続の数
for day, rounds in days.items():
    everyone = {n for names in rounds.values() for n in names}
    slots = 4 * min(3, len(everyone) // 4)
    sizes[len(everyone)] += 1
    assert sorted(rounds) == list(range(1, 11))
    played = Counter({n: 0 for n in everyone})
    for k in range(1, 11):
        assert len(rounds[k]) == len(set(rounds[k])) == slots
        played.update(rounds[k])
        assert max(played.values()) - min(played.values()) <= 1
    for n in everyone:
        line = "".join("o" if n in rounds[k] else "-" for k in range(1, 11))
        for name, pattern in (("triple_plays", "ooo"), ("triple_rests", "---"), ("double_plays", "oo")):
            runs[len(everyone)][name] += sum(line.startswith(pattern, i) for i in range(10))
assert len(days) == 100 and set(sizes) == set(ACTUAL)
assert all(abs(sizes[k] - 100 * c / 18) < 1 for k, c in ACTUAL.items())
assert (len(rows), balanced, counted) == tuple(summary["all"][k] for k in ("courts", "balanced", "counted"))
for k, found in runs.items():
    for name in ("triple_plays", "triple_rests", "double_plays"):
        assert found[name] == summary["by_size"][str(k)][name], (k, name)
print(f"OK: 全 {len(rows)}コート, 均等 {balanced}, カウント対象 {counted}, 均等でない {len(rows) - balanced}")
print("参加人数ごとの回数", dict(sorted(sizes.items())))
total = sum(runs.values(), Counter())
print(f"3連続試合 {total['triple_plays']}回, 3連続休み {total['triple_rests']}回, 2連続試合 {total['double_plays']}回")
