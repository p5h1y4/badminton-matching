"""試合数が最初から分かっている場合の最良値。組合せには使わず、結果を評価する基準にだけ使う。

最後の試合から逆向きに計算する。上位3項目は Outlook、連続の数は Schedule で厳密に求める。
"""
from collections import defaultdict

from matching import (NOBODY, PLAYERS_PER_COURT, STREAKS, TRIPLE, SearchLimit, add, courts_for, minus,
                      move, optimum, pack, unpack, vectors)

NODE_LIMIT = 20000   # 連続の数の厳密計算を打ち切る探索回数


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


class Streaks:
    def __init__(self, attendance, rounds):
        self.rounds = rounds
        self.slots = courts_for(attendance) * PLAYERS_PER_COURT
        self.start = ((0, 0, attendance, 0, 0), NOBODY)
        self._memo = {}

    def step(self, low, high, play):
        cost, low, high = move(low, high, play, sum(low) >= self.slots)
        return (cost, low, high) if any(low) else (cost, high, low)

    def value(self, t, low, high):
        if t == self.rounds:
            return 0
        key = (t, low, high)
        if key not in self._memo:
            waiting = sum(low)
            choices = (vectors(low, self.slots) if waiting >= self.slots
                       else vectors(high, self.slots - waiting))
            self._memo[key] = min(self.total(t, low, high, play) for play in choices)
        return self._memo[key]

    def total(self, t, low, high, play):
        """play を選んだとき、次の試合から最後までに増える連続の数の下限。"""
        cost, low, high = self.step(low, high, play)
        return cost + self.value(t + 1, low, high)


class Schedule:
    """上位3項目が最良になる出場者の範囲で、連続の数が最少になる進め方を求める。

    状態は、ランクごとの (出場回数が少ない側の連続数別人数, 多い側の連続数別人数)。
    """

    def __init__(self, outlook, streaks):
        self.outlook, self.streaks = outlook, streaks
        self.start = tuple(((0, 0, n, 0, 0), NOBODY) for n in outlook.counts)
        self._failed, self._next = {}, {}
        self._nodes = 0

    def candidates(self, t, state, budget):
        """残りの連続の数が budget 以下になりうる出場者を、見込みの少ない順に返す。

        出場者は、枠を争う人から出す人数をランクと連続数で分けた表 picks で表す。
        """
        low, high = (tuple(map(sum, zip(*(pair[side] for pair in state)))) for side in (0, 1))
        low_ranks = tuple(sum(pair[0]) for pair in state)
        contest = sum(low) >= self.streaks.slots  # 少ない人どうしで枠を争う
        stock = [pair[0] if contest else pair[1] for pair in state]
        found = []
        for play in self.outlook.best_plays(t, low_ranks):
            need = play if contest else minus(play, low_ranks)
            layer = {NOBODY: [()]}
            for have, n in zip(stock, need):
                grown = defaultdict(list)
                for total, heads in layer.items():
                    for pick in vectors(have, n):
                        grown[add(total, pick)] += [(*head, pick) for head in heads]
                layer = grown
            for total, group in layer.items():
                expected = self.streaks.total(t, low, high, total)
                if budget is None or expected <= budget:
                    cost = self.streaks.step(low, high, total)[0]
                    found += [(expected, cost, picks) for picks in group]
        found.sort(key=lambda c: c[0])
        return found

    def after(self, state, picks):
        contest = sum(sum(low) for low, _ in state) >= self.streaks.slots
        result = [move(low, high, pick, contest)[1:]
                  for (low, high), pick in zip(state, picks)]
        if not any(any(low) for low, _ in result):
            result = [(high, low) for low, high in result]
        return tuple(result)

    def reachable(self, t, state, budget):
        """残りの試合の連続の数を budget 以下にできるか。できる場合は進め方を覚えておく。"""
        if t == self.streaks.rounds:
            return True
        key = (t, state, budget)
        if key in self._next:
            return True
        if self._failed.get((t, state), -1) >= budget:
            return False
        self._nodes += 1
        if self._nodes > NODE_LIMIT:
            raise SearchLimit
        for _, cost, picks in self.candidates(t, state, budget):
            if self.reachable(t + 1, self.after(state, picks), budget - cost):
                self._next[key] = picks
                return True
        self._failed[t, state] = budget
        return False

    def check(self, t, state, budget):
        """reachable と同じ。打ち切ったときは None を返す。"""
        self._nodes = 0
        try:
            return self.reachable(t, state, budget)
        except SearchLimit:
            return None

    def minimum(self):
        """1回の開催全体での、連続の数の最小値。打ち切ったときは None。"""
        budget = self.streaks.value(0, *self.streaks.start)
        most = self.streaks.slots * self.streaks.rounds  # 2連続試合の数の上限
        while True:
            found = self.check(0, self.start, budget)
            if found is None:
                return None
            if found:
                return budget
            budget += 1
            if budget % TRIPLE > most:
                budget = (budget // TRIPLE + 1) * TRIPLE


def best_possible(counts, rounds):
    """rounds 試合の最良値 (均等でないコート数, 差の合計, 対象外数, 3連続の数, 2連続試合の数)。"""
    outlook = Outlook(counts, rounds)
    runs = Schedule(outlook, Streaks(sum(counts), rounds)).minimum()
    top = unpack(outlook.value(0, counts))
    return (*top, *divmod(runs, TRIPLE)) if runs is not None else (*top, None, None)
