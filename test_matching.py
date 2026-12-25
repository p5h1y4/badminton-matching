import random
import unittest
from functools import lru_cache
from itertools import combinations, combinations_with_replacement

from matching import (RANKS, SPLITS, DayMatcher, Outlook, Player, add, evaluate, optimum,
                      rank_counts, unpack)
from simulate import ACTUAL, allocate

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

    def check_day(self, players, rounds=10):
        m = DayMatcher(players, random.Random(3), rounds)
        bound = unpack(m.outlook.value(0, rank_counts(players)))
        score, slots = (0, 0, 0), 4 * min(3, len(players) // 4)
        for _ in range(rounds):
            courts = m.next_round()
            on_court = [p for c in courts for pair in c for p in pair]
            self.assertEqual((len(on_court), len(set(on_court))), (slots, slots))
            self.assertLessEqual(max(m.played.values()) - min(m.played.values()), 1)
            for a, b in courts:
                score = add(score, evaluate([p.rank for p in a], [p.rank for p in b]))
        self.assertEqual(score, bound)
        return bound

    def test_every_size_from_4_to_24(self):
        rng = random.Random(5)
        for n in range(4, 25):
            ranks = [rng.choice("AAAABBBCCCDE") for _ in range(n)]
            self.check_day([Player(f"{r}_{i}", r) for i, r in enumerate(ranks)])

    def test_outlook_matches_brute_force(self):
        """試合回数の差1以内を満たす全出場パターンを人単位で総当たりし、最小値を比べる。"""
        rng = random.Random(2)
        for n, rounds in ((5, 5), (6, 4), (7, 4), (9, 4), (10, 3), (13, 2)):
            for _ in range(4):
                ranks = tuple(rng.choice(RANKS) for _ in range(n))
                slots = 4 * min(3, n // 4)

                @lru_cache(maxsize=None)
                def best(t, played):
                    if t == rounds:
                        return (0, 0, 0)
                    results = []
                    for on in combinations(range(n), slots):
                        after = tuple(c + (i in on) for i, c in enumerate(played))
                        if max(after) - min(after) <= 1:
                            team = tuple(ranks[i] for i in on)
                            here = optimum(tuple(team.count(r) for r in RANKS))
                            results.append(add(here, best(t + 1, after)))
                    return min(results)

                counts = tuple(ranks.count(r) for r in RANKS)
                self.assertEqual(unpack(Outlook(counts, rounds).value(0, counts)),
                                 best(0, (0,) * n), (n, ranks))

    def test_even_and_odd_total(self):
        self.assertEqual(self.check_day(squad(A=6, B=6, C=6, D=6)), (0, 0, 0))
        self.assertEqual(self.check_day(squad(A=6, B=7, C=5, D=6))[0], 5)

    def test_extreme(self):
        self.check_day(squad(A=5, B=5, C=5, D=4, E=5))
        self.check_day(squad(A=23, D=1))
        self.check_day(squad(A=12, E=5))

    def test_allocation(self):
        got = allocate(ACTUAL, 100)
        self.assertEqual(sum(got.values()), 100)
        for k, c in ACTUAL.items():
            self.assertLess(abs(got[k] - 100 * c / 18), 1)

    def test_requires_4(self):
        with self.assertRaises(ValueError):
            DayMatcher(squad(A=3), random.Random(1))


if __name__ == "__main__":
    unittest.main()
