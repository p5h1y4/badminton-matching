import random
import unittest
from itertools import combinations_with_replacement

from matching import RANKS, SPLITS, DayMatcher, Player, add, evaluate, optimum, rank_counts

COUNTED = {"AA-AA", "AB-AB", "AC-AC", "AC-BB", "AD-BC", "AD-AD", "BB-BB", "BC-BC", "BD-CC", "BD-BD",
           "CC-CC", "CD-CD", "DD-DD"}


def brute(ranks):
    """人の全分割を総当たりして (違反, 差, 対象外) の最小値を求める。"""
    if not ranks:
        return (0, 0, 0)
    best = None
    n = len(ranks)
    for i in range(1, n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                q = (ranks[0], ranks[i], ranks[j], ranks[k])
                rest = tuple(r for x, r in enumerate(ranks) if x not in (0, i, j, k))
                here = min(evaluate([q[a] for a in p1], [q[b] for b in p2]) for p1, p2 in SPLITS)
                s = add(here, brute(rest))
                if best is None or s < best:
                    best = s
    return best


def squad(**counts):
    return [Player(f"{r}_{i}", r) for r, n in counts.items() for i in range(n)]


class Tests(unittest.TestCase):
    def test_13_patterns(self):
        pairs = ["".join(p) for p in combinations_with_replacement(RANKS, 2)]
        found = {f"{a}-{b}" for a, b in combinations_with_replacement(pairs, 2)
                 if evaluate(a, b)[2] == 0}
        self.assertEqual(found, COUNTED)

    def test_dp_matches_brute_force(self):
        rng = random.Random(1)
        for n in (4, 8, 12):
            for _ in range(15):
                ranks = tuple(rng.choice(RANKS) for _ in range(n))
                self.assertEqual(optimum(tuple(ranks.count(r) for r in RANKS)), brute(ranks), ranks)

    def check_day(self, players):
        m = DayMatcher(players, random.Random(3))
        bound = optimum(rank_counts(players))
        for _ in range(5):
            score = (0, 0, 0)
            for _ in range(2):
                courts = m.next_round()
                on_court = [p for c in courts for pair in c for p in pair]
                self.assertEqual(len(set(on_court)), 12)
                self.assertLessEqual(max(m.played.values()) - min(m.played.values()), 1)
                for a, b in courts:
                    score = add(score, evaluate([p.rank for p in a], [p.rank for p in b]))
            self.assertEqual(score, bound)
        self.assertEqual(set(m.played.values()), {5})
        return bound

    def test_even_total(self):
        self.assertEqual(self.check_day(squad(A=6, B=6, C=6, D=6)), (0, 0, 0))

    def test_odd_total(self):
        self.assertEqual(self.check_day(squad(A=6, B=7, C=5, D=6))[0], 1)

    def test_many_e(self):
        self.check_day(squad(A=5, B=5, C=5, D=4, E=5))

    def test_extreme(self):
        self.assertGreaterEqual(self.check_day(squad(A=23, D=1))[0], 1)
        self.check_day(squad(A=22, E=2))
        self.check_day(squad(A=12, E=5, D=7))

    def test_requires_24(self):
        with self.assertRaises(ValueError):
            DayMatcher(squad(A=20), random.Random(1))


if __name__ == "__main__":
    unittest.main()
