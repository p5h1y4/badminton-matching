"""バドミントン・ダブルスの組合せアルゴリズム。

ルール(上が優先)
  1. 試合回数の差を常に1以内にする
  2. 両ペアの実力値の合計を一致させる(違反コート数 → 差の大きさ、の順に最小化)
  3. カウント対象(均等かつEがいない)のコートを増やす
  4. 同じ日に同じ人と組む・対戦する重複を減らす

ルール1〜3は1回の開催(10試合)全体で厳密に最適。ルール4は近似。
参加者は4人以上なら何人でもよい。コート数は min(3, 参加者数 ÷ 4 の切り捨て)。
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


# ---------- 1試合分の最良値(ランク別人数の動的計画法) ----------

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


# ---------- 手順1: その回の最後まで見通す動的計画法(厳密解) ----------
#
# 試合回数の差を1以内に保つと、出場できる人は「出場回数が少ない人」からに限られる。
# 少ない人(low)のランク別人数だけを状態として、残り全試合の最小値を求める。

SCALE = (10 ** 6, 10 ** 3, 1)  # (違反数, 差の合計, 対象外数) を1つの整数で辞書式に比べる


def pack(score):
    return sum(x * w for x, w in zip(score, SCALE))


def unpack(value):
    return value // SCALE[0], value % SCALE[0] // SCALE[1], value % SCALE[1]


def courts_for(attendance):
    return min(COURTS, attendance // PLAYERS_PER_COURT)


@lru_cache(maxsize=None)
def vectors(limit, size):
    """ランク別人数 limit の範囲で、合計 size 人になる選び方をすべて返す。"""
    if len(limit) == 1:
        return ((size,),) if size <= limit[0] else ()
    return tuple((i, *rest) for i in range(min(limit[0], size) + 1)
                 for rest in vectors(limit[1:], size - i))


def minus(a, b):
    return tuple(x - y for x, y in zip(a, b))


class Outlook:
    """ランク別人数だけを使い、t試合目以降の最小値を求める。"""

    def __init__(self, counts, rounds):
        self.counts, self.rounds = counts, rounds
        self.slots = courts_for(sum(counts)) * PLAYERS_PER_COURT
        self._memo = {}

    def options(self, low):
        """(今回出場するランク別人数, 次に出場回数が少ない側になるランク別人数) の候補。"""
        waiting = sum(low)
        if waiting >= self.slots:  # 少ない人の中から選ぶ
            for play in vectors(low, self.slots):
                rest = minus(low, play)
                yield play, rest if any(rest) else self.counts
        else:  # 少ない人は全員出場し、不足分を残りの人から選ぶ
            for extra in vectors(minus(self.counts, low), self.slots - waiting):
                yield add(low, extra), minus(self.counts, extra)

    def value(self, t, low):
        """t試合を終えた時点から最後までの最小値(整数に変換したもの)。"""
        if t == self.rounds:
            return 0
        key = (t, low)
        if key not in self._memo:
            self._memo[key] = min(pack(optimum(play)) + self.value(t + 1, nxt)
                                  for play, nxt in self.options(low))
        return self._memo[key]

    def best_plays(self, t, low):
        goal = self.value(t, low)
        return [play for play, nxt in self.options(low)
                if pack(optimum(play)) + self.value(t + 1, nxt) == goal]


# ---------- 手順2: 選手の割り当て ----------

class DayMatcher:
    """1回分の組合せを、1試合ずつ決める。参加者は4人以上。"""

    def __init__(self, players, rng, rounds=10):
        if len(players) < PLAYERS_PER_COURT:
            raise ValueError("参加者は4人以上必要です")
        self.players = sorted(players)
        self.rng = rng
        self.courts = courts_for(len(players))
        self.outlook = Outlook(rank_counts(self.players), rounds)
        self.done = 0
        self.played = {p: 0 for p in self.players}
        self.partner = defaultdict(int)
        self.opponent = defaultdict(int)
        self._cache = {}

    def next_round(self):
        """次の試合の全コートを [(ペア, ペア), ...] で返し、履歴に反映する。"""
        fewest = min(self.played.values())
        low = [p for p in self.players if self.played[p] == fewest]
        high = [p for p in self.players if self.played[p] > fewest]
        slots = self.outlook.slots
        # must: 必ず出場する人、pool: 残りの枠を争う人
        must, pool = ([], low) if len(low) >= slots else (low, high)
        self._cache = {}
        if len(must) + len(pool) == slots:
            quads = self._enumerate(must + pool)
        elif len(pool) == 2 * slots and self.outlook.rounds - self.done >= 2:
            quads = self._draft_two_rounds(pool)
        else:
            quads = self._search(must, pool, rank_counts(low))
        courts = [self._court(q)[1] for q in quads]
        self._record(courts)
        self.done += 1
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
        """4人に対する最良のペア分けと評価 (上位3項目の整数, 重複コスト)。"""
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
                score = (pack(evaluate([p.rank for p in pair1], [p.rank for p in pair2])), repeat)
                if best is None or score < best[0]:
                    best = (score, (pair1, pair2))
            self._cache[key] = best
        return self._cache[key]

    def _enumerate(self, players):
        """出場者が決まっているとき、コートへの分け方をすべて調べて最良を選ぶ。"""
        best = [None, None]

        def walk(rest, score, quads):
            if not rest:
                if best[0] is None or score < best[0]:
                    best[:] = [score, quads]
                return
            for trio in combinations(rest[1:], 3):
                quad = (rest[0], *trio)
                walk([p for p in rest[1:] if p not in trio],
                     add(score, self._court(quad)[0]), quads + [quad])

        walk(sorted(players), (0, 0), [])
        return best[1]

    def _draft_two_rounds(self, players):
        """24人のとき: 次の試合と合わせて2試合分を下書きし、前半の3コートを確定する。"""
        counts = rank_counts(players)
        best_score, best_quads = None, None
        for _ in range(RESTARTS):
            hands = {r: [p for p in players if p.rank == r] for r in RANKS}
            for hand in hands.values():
                self.rng.shuffle(hand)
            quads = [[hands[r].pop() for r in ranks]
                     for ranks in sample_optimal_template(counts, self.rng)]
            score = self._improve(quads, [], set(), counts, False)
            if best_score is None or score < best_score:
                best_score, best_quads = score, quads
            if best_score[1] == 0:
                break
        self.rng.shuffle(best_quads)
        return best_quads[:self.courts]

    def _search(self, must, pool, low):
        """出場者とコート分けを、多スタート局所探索で同時に選ぶ。"""
        plays = self.outlook.best_plays(self.done, low)
        need_from_pool = [minus(play, rank_counts(must)) for play in plays]
        best_score, best_quads = None, None
        for _ in range(RESTARTS):
            i = self.rng.randrange(len(plays))
            hands = {r: [p for p in must if p.rank == r] for r in RANKS}
            bench = []
            for r, n in zip(RANKS, need_from_pool[i]):
                group = [p for p in pool if p.rank == r]
                self.rng.shuffle(group)
                hands[r] += group[:n]
                bench += group[n:]
                self.rng.shuffle(hands[r])
            quads = [[hands[r].pop() for r in ranks]
                     for ranks in sample_optimal_template(plays[i], self.rng)]
            score = self._improve(quads, bench, set(pool), low, bool(must))
            if best_score is None or score < best_score:
                best_score, best_quads = score, quads
            if best_score[1] == 0:
                break
        return best_quads

    def _future(self, quads, low, has_must):
        """この出場者を選んだとき、次の試合以降に残る最小値。"""
        play = rank_counts([p for q in quads for p in q])
        if has_must:
            nxt = minus(self.outlook.counts, minus(play, low))
        else:
            nxt = minus(low, play)
            nxt = nxt if any(nxt) else self.outlook.counts
        return self.outlook.value(self.done + 1, nxt)

    def _improve(self, quads, bench, swappable, low, has_must):
        """2人の入替え(コート間、または控えとの間)で、良くなる限り続ける。"""
        scores = [self._court(q)[0] for q in quads]
        future = self._future(quads, low, has_must)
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
            for i, q in enumerate(quads):
                for a in range(PLAYERS_PER_COURT):
                    if q[a] not in swappable:
                        continue
                    for b in range(len(bench)):
                        same = q[a].rank == bench[b].rank
                        q[a], bench[b] = bench[b], q[a]
                        s = self._court(q)[0]
                        f = future if same else self._future(quads, low, has_must)
                        if (s[0] + f, s[1]) < (scores[i][0] + future, scores[i][1]):
                            scores[i], future = s, f
                            improved = True
                        else:
                            q[a], bench[b] = bench[b], q[a]
        return sum(s[0] for s in scores) + future, sum(s[1] for s in scores)
