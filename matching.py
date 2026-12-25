"""バドミントン・ダブルスの組合せアルゴリズム。

ルール(上が優先)
  1. 試合回数の差を常に1以内にする
  2. 両ペアの実力値の合計を一致させる(違反コート数 → 差の大きさ、の順に最小化)
  3. カウント対象(均等かつEがいない)のコートを増やす
  4. 連続を避ける(3回連続の試合と3回連続の休みの合計 → 2回連続の試合、の順に最小化)
  5. 同じ日に同じ人と組む・対戦する重複を減らす

残り試合数を使わない。先の試合は「行われる確率」GAMMA で割り引いて見込むので、何試合で終わってもよい。
ルール1〜3は割引付きの合計を厳密に最小化する。ルール4は10試合先まで調べる近似、ルール5は次の1試合だけの近似。
参加者は4人以上なら何人でもよい。コート数は min(3, 参加者数 ÷ 4 の切り捨て)。
"""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations, combinations_with_replacement
from math import comb, prod
from typing import NamedTuple

RANKS = "ABCDE"
STRENGTH = {"A": 4, "B": 3, "C": 2, "D": 1, "E": 0}
COURTS = 3
PLAYERS_PER_COURT = 4
PARTNER_WEIGHT = 2   # 同じ人と再び組むことの重み(仮の値)
OPPONENT_WEIGHT = 1  # 同じ人と再び対戦することの重み(仮の値)
RESTARTS = 60        # 局所探索のやり直し回数
GAMMA = 0.9          # 次の試合が行われる確率(平均10試合にあたる)
HORIZON = 10         # 連続の数を、ランクも含めて何試合先まで調べるか
NODE_LIMIT = 5000    # 上の探索を打ち切る回数(超えたら、それより浅い結果を使う)
EXCESS_EPS = 1e-3    # 連続の数の超過分を比べるときの誤差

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


# ---------- 残り試合数を使わない見通し(割引付きのベルマン方程式) ----------
#
# V(状態) = min { 次の1試合の値 + GAMMA × V(次の状態) }
# GAMMA は、次の試合が行われる確率。試合数を決めなくても、先の試合の影響を見込める。

EPS = 1e-5


def less(a, b):
    """誤差を無視した、組どうしの辞書式比較。"""
    for x, y in zip(a, b):
        if abs(x - y) > EPS:
            return x < y
    return False


def solve(start, options):
    """start から到達できる全状態の V を、方策反復法で求める。

    options(状態) は (値の組, 次の状態) の候補を返す。
    """
    table, todo = {}, [start]
    while todo:
        state = todo.pop()
        if state not in table:
            best = {}
            for score, nxt in options(state):
                if nxt not in best or score < best[nxt]:
                    best[nxt] = score
            table[state] = [(score, nxt) for nxt, score in best.items()]
            todo += best
    policy = {state: min(found) for state, found in table.items()}
    while True:
        # 今の選び方を続けたときの値。2倍、4倍…と先の試合まで足し込む
        value = {state: score for state, (score, _) in policy.items()}
        jump = {state: nxt for state, (_, nxt) in policy.items()}
        weight = GAMMA
        while weight > 1e-16:
            value = {s: tuple(a + weight * b for a, b in zip(v, value[jump[s]])) for s, v in value.items()}
            jump = {s: jump[n] for s, n in jump.items()}
            weight *= weight
        changed = False
        for state, found in table.items():
            now = ahead(*policy[state], value)
            for score, nxt in found:
                other = ahead(score, nxt, value)
                if less(other, now):
                    policy[state], now, changed = (score, nxt), other, True
        if not changed:
            return value


def ahead(score, nxt, value):
    return tuple(a + GAMMA * b for a, b in zip(score, value[nxt]))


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


# ---------- 手順1: 上位3項目の見通し ----------
#
# 試合回数の差を1以内に保つと、出場できる人は「出場回数が少ない人」からに限られる。
# 少ない人(low)のランク別人数だけを状態とする。

class Outlook:
    def __init__(self, counts):
        self.counts = counts
        self.slots = courts_for(sum(counts)) * PLAYERS_PER_COURT
        self.value = solve(counts, lambda low: [(optimum(play), nxt) for play, nxt in self.options(low)])
        self._best = {}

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

    def best_plays(self, low):
        """V を達成する、次の出場者のランク別人数。"""
        if low not in self._best:
            self._best[low] = [play for play, nxt in self.options(low)
                               if not less(self.value[low], ahead(optimum(play), nxt, self.value))]
        return self._best[low]


# ---------- 手順2: 連続の試合と休みの見通し ----------
#
# 「出場回数が少ない側か」と「直前の連続数」ごとの人数だけを状態とする。
# ランクを無視するので、V は実際に達成できる値の下限になる(Streaks)。
# 下限からの超過分を、ランクも含めて HORIZON 試合先まで調べ、最も少ない出場者を選ぶ(Schedule)。

NOBODY = (0,) * 5
STREAKS = (-2, -1, 0, 1, 2)  # 正: 連続試合、負: 連続休み(2回以上は2とみなす)、0: 開始前
TRIPLE = 10 ** 6  # (3連続の数, 2連続試合の数) を1つの整数で辞書式に比べる


def next_streak(streak, plays):
    return min(2, max(streak, 0) + 1) if plays else max(-2, min(streak, 0) - 1)


def streak_cost(streak, plays):
    """直前の連続数が streak の人が、次に出場する(休む)ことで増える連続の数。"""
    if plays:
        return TRIPLE * (streak == 2) + (streak >= 1)
    return TRIPLE * (streak == -2)


@lru_cache(maxsize=2 ** 18)
def move(low, high, play, contest):
    """play: 枠を争う人のうち、出場する人の連続数別人数。

    contest が真なら少ない人どうしで枠を争い、偽なら少ない人は全員出場する。
    (増える連続の数, 次の試合の前に少ない側の人, 多い側の人) を返す。
    """
    on_court = (play, NOBODY) if contest else (low, play)
    cost, after = 0, ([0] * len(STREAKS), [0] * len(STREAKS))
    for was_high, group, on in zip((False, True), (low, high), on_court):
        for i, streak in enumerate(STREAKS):
            for plays, n in ((True, on[i]), (False, group[i] - on[i])):
                if n:
                    cost += n * streak_cost(streak, plays)
                    is_high = (was_high or plays) if contest else (was_high and plays)
                    after[is_high][STREAKS.index(next_streak(streak, plays))] += n
    return cost, tuple(after[0]), tuple(after[1])


class Streaks:
    def __init__(self, attendance):
        self.slots = courts_for(attendance) * PLAYERS_PER_COURT
        self.start = ((0, 0, attendance, 0, 0), NOBODY)
        self.value = solve(self.start, lambda state: [
            ((cost,), nxt) for cost, nxt in (self.step(state, play) for play in self.choices(state))])

    def choices(self, state):
        low, high = state
        waiting = sum(low)
        return vectors(low, self.slots) if waiting >= self.slots else vectors(high, self.slots - waiting)

    def step(self, state, play):
        low, high = state
        cost, low, high = move(low, high, play, sum(low) >= self.slots)
        return cost, ((low, high) if any(low) else (high, low))

    def excess(self, state, play):
        """play を選んだとき、下限からどれだけ超過するか。"""
        cost, nxt = self.step(state, play)
        extra = cost + GAMMA * self.value[nxt][0] - self.value[state][0]
        return extra if extra > EXCESS_EPS else 0.0


class SearchLimit(Exception):
    pass


class Schedule:
    """上位3項目の V を達成する出場者の範囲で、連続の数の超過が最も少ない進め方を求める。

    状態は、ランクごとの (出場回数が少ない側の連続数別人数, 多い側の連続数別人数)。
    """

    def __init__(self, outlook, streaks):
        self.outlook, self.streaks = outlook, streaks
        self._candidates, self._known, self.choice = {}, {}, {}
        self._nodes = 0

    def candidates(self, state):
        """出場者の候補を、[(超過, [picks, ...]), ...] として超過の少ない順に返す。

        picks は、枠を争う人から出す人数をランクと連続数で分けた表。
        """
        if state in self._candidates:
            return self._candidates[state]
        total_state = tuple(tuple(map(sum, zip(*(pair[side] for pair in state)))) for side in (0, 1))
        low_ranks = tuple(sum(pair[0]) for pair in state)
        contest = sum(low_ranks) >= self.streaks.slots  # 少ない人どうしで枠を争う
        stock = [pair[0] if contest else pair[1] for pair in state]
        found = []
        for play in self.outlook.best_plays(low_ranks):
            layer = {NOBODY: [()]}
            for have, n in zip(stock, play if contest else minus(play, low_ranks)):
                grown = defaultdict(list)
                for total, heads in layer.items():
                    for pick in vectors(have, n):
                        grown[add(total, pick)] += [(*head, pick) for head in heads]
                layer = grown
            found += [(self.streaks.excess(total_state, total), group) for total, group in layer.items()]
        found.sort(key=lambda c: c[0])
        self._candidates[state] = found
        return found

    def after(self, state, picks):
        contest = sum(sum(low) for low, _ in state) >= self.streaks.slots
        result = [move(low, high, pick, contest)[1:] for (low, high), pick in zip(state, picks)]
        if not any(any(low) for low, _ in result):
            result = [(high, low) for low, high in result]
        return tuple(result)

    def least(self, depth, state, budget):
        """depth 試合先までの超過の最小値。budget を超える場合は、budget より大きい下限を返す。"""
        if depth == 0:
            return 0.0
        key = (depth, state)
        bound, exact = self._known.get(key, (0.0, False))
        if exact:
            return bound
        # 浅く調べたときの値は、深く調べたときの下限になる
        bound = max(bound, self._known.get((depth - 1, state), (0.0, False))[0])
        if bound > budget + EXCESS_EPS:
            return bound
        self._nodes += 1
        if self._nodes > NODE_LIMIT:
            raise SearchLimit
        best = float("inf")
        for extra, group in self.candidates(state):
            if extra > min(budget, best) + EXCESS_EPS:
                best = min(best, extra)
                break
            hint = self.choice.get((depth - 1, state))  # 浅く調べたときの最良の選び方から試す
            if hint in group:
                group = [hint] + [picks for picks in group if picks != hint]
            for picks in group:
                limit = max(0.0, min(budget, best) - extra)
                rest = self.least(depth - 1, self.after(state, picks), limit / GAMMA)
                if extra + GAMMA * rest < best - EXCESS_EPS:
                    best = extra + GAMMA * rest
                    self.choice[key] = picks
                if best <= max(extra, bound) + EXCESS_EPS:
                    break
        self._known[key] = (max(best, bound), best <= budget + EXCESS_EPS)
        return best

    def check(self, depth, state, budget):
        """least と同じ。計算量が多すぎて打ち切ったときは None を返す。"""
        self._nodes = 0
        try:
            return self.least(depth, state, budget)
        except SearchLimit:
            return None

    def minimum(self, state):
        """(調べた試合数, 超過の最小値) を返す。1試合先から順に深く調べ、打ち切ったら1つ前の結果を使う。"""
        result, budget = None, 0.0
        for depth in range(1, HORIZON + 1):
            while True:
                found = self.check(depth, state, budget)
                if found is None:
                    return result
                if found <= budget + EXCESS_EPS:
                    break
                budget = found
            result = depth, found
        return result


# ---------- 手順3: 選手の割り当て ----------

class DayMatcher:
    """1回分の組合せを、1試合ずつ決める。参加者は4人以上。"""

    def __init__(self, players, rng):
        if len(players) < PLAYERS_PER_COURT:
            raise ValueError("参加者は4人以上必要です")
        self.players = sorted(players)
        self.rng = rng
        self.courts = courts_for(len(players))
        self.outlook = Outlook(rank_counts(self.players))
        self.streaks = Streaks(len(players))
        self.schedule = Schedule(self.outlook, self.streaks)
        self.shortest_look = HORIZON  # 連続の数を調べた試合数の最小値
        self.streak = {p: 0 for p in self.players}
        self.triple_plays = self.triple_rests = self.double_plays = 0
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
        else:
            self._choose_lineups(pool, low, high)
            if self._ways == 1:
                quads = self._enumerate(must + self._draw(pool))
            else:
                quads = self._search(must, pool)
        courts = [self._court(q)[1] for q in quads]
        self._record(courts)
        return courts

    def _streak_counts(self, players):
        streaks = [self.streak[p] for p in players]
        return tuple(streaks.count(x) for x in STREAKS)

    def _state(self, low, high):
        return tuple(tuple(self._streak_counts([p for p in side if p.rank == r])
                           for side in (low, high)) for r in RANKS)

    def _picks(self, players):
        return tuple(self._streak_counts([p for p in players if p.rank == r]) for r in RANKS)

    def _choose_lineups(self, pool, low, high):
        """上位3項目が最良で、連続の数も最少になる見込みのある出場者を並べる。"""
        self._now = self._state(low, high)
        self._depth, self._budget = self.schedule.minimum(self._now)
        self.shortest_look = min(self.shortest_look, self._depth)
        stock = self._picks(pool)
        self._lineups = {picks: extra for extra, group in self.schedule.candidates(self._now)
                         if extra <= self._budget + EXCESS_EPS for picks in group}
        self._weights = {picks: prod(comb(n, k) for have, pick in zip(stock, picks)
                                     for n, k in zip(have, pick)) for picks in self._lineups}
        self._ways = sum(self._weights.values())

    def _allowed(self, picks):
        """この出場者を選んでも、連続の数を最少にできる見込みがあるか。"""
        if picks not in self._lineups:
            return False
        extra = self._lineups[picks]
        rest = self.schedule.check(self._depth - 1, self.schedule.after(self._now, picks),
                                   max(0.0, self._budget - extra) / GAMMA)
        ok = rest is not None and extra + GAMMA * rest <= self._budget + 2 * EXCESS_EPS
        if not ok:
            del self._lineups[picks], self._weights[picks]
        return ok

    def _draw(self, pool):
        """条件を満たす出場者から、1組を無作為に選ぶ。"""
        while self._lineups:
            picks = self.rng.choices(list(self._weights), list(self._weights.values()))[0]
            if self._allowed(picks):
                break
        else:  # すべて打ち切られた場合は、最小値を求めたときに見つけた進め方に従う
            picks = self.schedule.choice[self._depth, self._now]
        return [p for r, pick in zip(RANKS, picks) for streak, n in zip(STREAKS, pick)
                for p in self.rng.sample([p for p in pool if p.rank == r
                                          and self.streak[p] == streak], n)]

    def _record(self, courts):
        on_court = {p for court in courts for pair in court for p in pair}
        for p in self.players:
            plays, streak = p in on_court, self.streak[p]
            self.triple_plays += plays and streak == 2
            self.triple_rests += not plays and streak == -2
            self.double_plays += plays and streak >= 1
            self.streak[p] = next_streak(streak, plays)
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

    def _search(self, must, pool):
        """出場者とコート分けを、多スタート局所探索で同時に選ぶ。"""
        best_score, best_quads = None, None
        for _ in range(RESTARTS):
            chosen = self._draw(pool)
            bench = [p for p in pool if p not in chosen]
            self.rng.shuffle(bench)
            hands = {r: [p for p in must + chosen if p.rank == r] for r in RANKS}
            for hand in hands.values():
                self.rng.shuffle(hand)
            quads = [[hands[r].pop() for r in ranks]
                     for ranks in sample_optimal_template(rank_counts(must + chosen), self.rng)]
            score = self._improve(quads, bench, set(pool))
            if best_score is None or score < best_score:
                best_score, best_quads = score, quads
            if best_score[1] == 0:
                break
        return best_quads

    @staticmethod
    def _ideal(quads):
        """この出場者で達成できる、上位3項目の最小値。"""
        return pack(optimum(rank_counts([p for q in quads for p in q])))

    def _improve(self, quads, bench, swappable):
        """2人の入替え(コート間、または控えとの間)で、良くなる限り続ける。

        控えとの入替えは、連続の数の見込みが最少の出場者のまま変わらない場合に限る。
        """
        scores = [self._court(q)[0] for q in quads]
        ideal = self._ideal(quads)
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
                        level = same and self.streak[q[a]] == self.streak[bench[b]]
                        q[a], bench[b] = bench[b], q[a]
                        if not level and not self._allowed(
                                self._picks([p for q in quads for p in q if p in swappable])):
                            q[a], bench[b] = bench[b], q[a]
                            continue
                        s = self._court(q)[0]
                        after = ideal if same else self._ideal(quads)
                        if (s[0] - after, s[1]) < (scores[i][0] - ideal, scores[i][1]):
                            scores[i], ideal = s, after
                            improved = True
                        else:
                            q[a], bench[b] = bench[b], q[a]
        return sum(s[0] for s in scores) - ideal, sum(s[1] for s in scores)
