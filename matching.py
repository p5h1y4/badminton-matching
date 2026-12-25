"""バドミントン・ダブルスの組合せアルゴリズム。

ルール(上が優先)
  1. 試合回数の差を常に1以内にする
  2. 両ペアの実力値の合計を一致させる(違反コート数 → 差の大きさ、の順に最小化)
  3. カウント対象(均等かつEがいない)のコートを増やす
  4. 同じ日に同じ人と組む・対戦する重複を減らす

ルール1〜3は2試合単位で厳密に最適。ルール4は奇数番目の試合が局所探索(近似)。
"""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations, combinations_with_replacement
from typing import NamedTuple

RANKS = "ABCDE"
STRENGTH = {"A": 4, "B": 3, "C": 2, "D": 1, "E": 0}
COURTS = 3
PLAYERS_PER_COURT = 4
PARTNER_WEIGHT = 2   # 同じ人と再び組むことの重み(仮の値)
OPPONENT_WEIGHT = 1  # 同じ人と再び対戦することの重み(仮の値)
RESTARTS = 60        # 局所探索のやり直し回数

SPLITS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))


class Player(NamedTuple):
    name: str
    detail: str  # 詳細ランク(A1など)。現在は組合せに使わない

    @property
    def rank(self):
        return self.detail[0]


def evaluate(pair1, pair2):
    """ランク文字のペア2つを評価し、(違反, 差, カウント対象外) を返す。"""
    diff = abs(sum(STRENGTH[r] for r in pair1) - sum(STRENGTH[r] for r in pair2))
    violated = int(diff > 0)
    uncounted = int(violated or "E" in (*pair1, *pair2))
    return violated, diff, uncounted


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


# ---------- 手順1: ランク別人数の動的計画法(厳密解) ----------

def _best_split_score(ranks):
    return min(evaluate([ranks[i] for i in p], [ranks[i] for i in q]) for p, q in SPLITS)


COURT_TYPES = []  # (ランク別人数, 4人のランク, 最良の評価)
for _ranks in combinations_with_replacement(RANKS, PLAYERS_PER_COURT):
    COURT_TYPES.append((tuple(_ranks.count(r) for r in RANKS), _ranks, _best_split_score(_ranks)))


def _court_options(counts):
    """残っている最上位ランクの人を必ず含むコートだけを列挙する(順序の重複を省く)。"""
    top = next(i for i, n in enumerate(counts) if n)
    for need, ranks, score in COURT_TYPES:
        if need[top] and all(n <= c for n, c in zip(need, counts)):
            yield tuple(c - n for c, n in zip(counts, need)), ranks, score


@lru_cache(maxsize=None)
def optimum(counts):
    """ランク別人数から、(違反数, 差の合計, 対象外数) の辞書式最小値を求める。"""
    if not any(counts):
        return (0, 0, 0)
    return min(add(score, optimum(rest)) for rest, _, score in _court_options(counts))


def rank_counts(players):
    ranks = [p.rank for p in players]
    return tuple(ranks.count(r) for r in RANKS)


def sample_optimal_template(counts, rng):
    """最適値を達成するランク配置を1つ、乱数で選ぶ。"""
    courts = []
    while any(counts):
        best = optimum(counts)
        rest, ranks, _ = rng.choice(
            [o for o in _court_options(counts) if add(o[2], optimum(o[0])) == best])
        courts.append(ranks)
        counts = rest
    return courts


# ---------- 手順2・3: 選手の割り当て ----------

class DayMatcher:
    """1日分の組合せを、1試合ずつ決める。"""

    def __init__(self, players, rng):
        if len(players) != COURTS * PLAYERS_PER_COURT * 2:
            raise ValueError("現在の版は24人専用です")
        self.players = sorted(players)
        self.rng = rng
        self.played = {p: 0 for p in self.players}
        self.partner = defaultdict(int)
        self.opponent = defaultdict(int)
        self._cache = {}

    def next_round(self):
        """次の試合の3コートを [(ペア, ペア), ...] で返し、履歴に反映する。"""
        fewest = min(self.played.values())
        waiting = [p for p in self.players if self.played[p] == fewest]
        self._cache = {}
        if len(waiting) == len(self.players):
            quads = self._first_half(waiting)
        else:
            quads = self._second_half(waiting)
        courts = [self._court(q)[1] for q in quads]
        self._record(courts)
        return courts

    def _record(self, courts):
        for pair1, pair2 in courts:
            for p in (*pair1, *pair2):
                self.played[p] += 1
            self.partner[frozenset(pair1)] += 1
            self.partner[frozenset(pair2)] += 1
            for p in pair1:
                for q in pair2:
                    self.opponent[frozenset((p, q))] += 1

    def _court(self, quad):
        """4人に対する最良のペア分けと評価 (違反, 差, 対象外, 重複コスト)。"""
        key = frozenset(quad)
        if key not in self._cache:
            q = sorted(quad)
            best = None
            for (a, b), (c, d) in SPLITS:
                pair1, pair2 = (q[a], q[b]), (q[c], q[d])
                repeat = PARTNER_WEIGHT * (self.partner.get(frozenset(pair1), 0)
                                           + self.partner.get(frozenset(pair2), 0))
                repeat += OPPONENT_WEIGHT * sum(
                    self.opponent.get(frozenset((x, y)), 0) for x in pair1 for y in pair2)
                score = evaluate([p.rank for p in pair1], [p.rank for p in pair2]) + (repeat,)
                if best is None or score < best[0]:
                    best = (score, (pair1, pair2))
            self._cache[key] = best
        return self._cache[key]

    def _first_half(self, players):
        """24人を6コートに分け、3コートを確定する。残り12人も最適に組めることが保証される。"""
        counts = rank_counts(players)
        best_score, best_quads = None, None
        for _ in range(RESTARTS):
            pools = {r: [p for p in players if p.rank == r] for r in RANKS}
            for pool in pools.values():
                self.rng.shuffle(pool)
            quads = [[pools[r].pop() for r in ranks]
                     for ranks in sample_optimal_template(counts, self.rng)]
            score = self._improve(quads)
            if best_score is None or score < best_score:
                best_score, best_quads = score, quads
            if best_score[3] == 0:
                break
        self.rng.shuffle(best_quads)
        self.draft = list(best_quads)  # 説明用に6コートの下書きを残す(先頭の3コートを確定)
        return best_quads[:COURTS]

    def _improve(self, quads):
        """コート間で2人を入れ替え、評価が良くなる限り続ける。"""
        scores = [self._court(q)[0] for q in quads]
        improved = True
        while improved:
            improved = False
            for i, j in combinations(range(len(quads)), 2):
                for a in range(PLAYERS_PER_COURT):
                    for b in range(PLAYERS_PER_COURT):
                        qi, qj = quads[i], quads[j]
                        qi[a], qj[b] = qj[b], qi[a]
                        si, sj = self._court(qi)[0], self._court(qj)[0]
                        if add(si, sj) < add(scores[i], scores[j]):
                            scores[i], scores[j] = si, sj
                            improved = True
                        else:
                            qi[a], qj[b] = qj[b], qi[a]
        total = (0, 0, 0, 0)
        for s in scores:
            total = add(total, s)
        return total

    def _second_half(self, players):
        """残り12人の全分け方(5,775通り)から最良を選ぶ。"""
        best_score, best_quads = None, None
        first, others = players[0], players[1:]
        for trio in combinations(others, 3):
            q1 = (first, *trio)
            s1 = self._court(q1)[0]
            rest = [p for p in others if p not in trio]
            second, remaining = rest[0], rest[1:]
            for trio2 in combinations(remaining, 3):
                q2 = (second, *trio2)
                q3 = tuple(p for p in remaining if p not in trio2)
                score = add(add(s1, self._court(q2)[0]), self._court(q3)[0])
                if best_score is None or score < best_score:
                    best_score, best_quads = score, [q1, q2, q3]
        return best_quads
