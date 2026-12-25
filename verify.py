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
assert len(rows) == 3000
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
unavoidable = 0
for day, rounds in days.items():
    everyone = {n for names in rounds.values() for n in names}
    assert len(everyone) == 24 and sorted(rounds) == list(range(1, 11))
    played = Counter({n: 0 for n in everyone})
    for k in range(1, 11):
        assert len(rounds[k]) == len(set(rounds[k])) == 12
        played.update(rounds[k])
        assert max(played.values()) - min(played.values()) <= 1
    assert set(played.values()) == {5}
    unavoidable += 5 * (sum(S[n[0]] for n in everyone) % 2)
assert len(days) == 100
assert (balanced, counted) == (summary["all"]["balanced"], summary["all"]["counted"])
print(f"OK: 均等 {balanced}, カウント対象 {counted}, 違反 {3000 - balanced}, 奇数による下限 {unavoidable}")
