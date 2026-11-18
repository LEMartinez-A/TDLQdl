"""
search.py

Searches from a knot diagram down to a diagram with the crossing number c*,
over every Reidemeister move that keeps the diagram within a crossing cap:

    bfs          breadth-first, the fewest moves
    astar        A* with h(c) = ceil((c - c*) / 2), since a move removes at
                 most two crossings; h changes by at most one per move, so it
                 is consistent and A* finds the fewest moves too
    random_walk  a legal move within the cap, uniformly at random, each step

bench.py (step 7b) runs them as baselines, and step 8 will reuse them with a
network's scores.

With monotone=True, bfs and astar use only the moves that don't add
crossings (R1-, R2- and R3), so they never go above the start and the cap
doesn't bind. Then they find the fewest moves of a way down that never adds
a crossing, which is the atlas's dm, and `exhausted` proves that no such
way exists: the diagram has to climb first, at whatever size. At 20
crossings a diagram has a few such moves against hundreds that add.

An expansion lists the legal moves of one diagram (moves.legal_moves, those
that stay within the cap). It is the unit of every budget, for every method:
a search stops before expanding more than `budget` diagrams.

The searches expand lazily. A child is kept as (parent, index of the move),
and its priority comes from the kind of the move, which says how many
crossings it will have, without applying it. Only when a child is taken out
is the move applied (moves._result, with the parent's region graph, kept for
the last few parents) and the result compared up to relabeling and
orientation (moves.canonical) with the diagrams seen. So a search costs one
apply, one canonical and one listing per diagram taken out, not per move
listed; at 20 crossings that is ~4 ms per expansion.

A* breaks ties by the larger g (deeper first), then fewer crossings, then the
order of generation. Breadth-first tests for the goal when it generates a
move, since the kind of the move gives the child's crossings.

Found.status is
    solved     moves holds a way down, applied in order to the start
    budget     the budget ran out first
    exhausted  bfs and astar: no diagram within the cap was left, so no way
               down stays within it, which is a proof. random_walk: the
               diagram it reached has no legal move within the cap

Run from TDLQdl/ (numpy only), for the self-test against exact atlases:
    python -B search.py
"""

from __future__ import annotations
from array import array
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Callable, List, Optional
import heapq
import random
import time

from quandle import Diagram
from regions import region_graph
# successors applies every move at once; the searches need the same pieces one move at a time
from moves import PD, Move, CROSSING_CHANGE, apply, canonical, _legal, _result, _where


@dataclass
class Found:
    status: str                  # "solved", "budget" or "exhausted"
    moves: List[Move]            # when solved: from the start to a diagram with c* crossings
    expansions: int              # diagrams whose legal moves were listed
    generated: int               # moves listed, all together
    peak: Optional[int]          # most crossings on the returned path, the start included
    seconds: float


def lower_bound(c: int, c_star: int) -> int:
    """At least this many moves from c to c* crossings: a move removes at most two."""
    return -(-(c - c_star) // 2)


def _context(pd: PD, cap: int, monotone: bool = False):
    """(pd, what _result needs, the legal moves within the cap, only those
    that don't add crossings when monotone)."""
    if not pd:
        if monotone:
            return pd, None, []
        return pd, None, [m for m in (Move("R1+", sign=1), Move("R1+", sign=-1)) if cap >= 1]
    D = Diagram.from_pd(pd)
    G = region_graph(D)
    if monotone:
        moves = [m for m in _legal(G) if CROSSING_CHANGE[m.kind] <= 0]
    else:
        moves = [m for m in _legal(G) if len(pd) + CROSSING_CHANGE[m.kind] <= cap]
    return pd, (D, G, [x[3] for x in D.crossings], _where(pd)), moves


def _child(ctx, x: int):
    """The x-th move of a context and the PD code it gives."""
    pd, aux, moves = ctx
    m = moves[x]
    if aux is None:
        return m, apply(pd, m)[0]
    return m, _result(pd, *aux, m)[0]


class _Tree:
    """The diagrams a search has taken out: their PD codes, parents and the
    moves that reached them, and the contexts of the last few, so that the
    children of a parent can be applied without rebuilding its region graph."""

    def __init__(self, start: PD, cap: int, monotone: bool = False, keep: int = 256):
        self.pds, self.parent, self.via, self.g = [start], [-1], [None], [0]
        self.cap, self.monotone, self.keep, self.cache = cap, monotone, keep, OrderedDict()

    def context(self, i: int):
        ctx = self.cache.get(i)
        if ctx is None:
            ctx = self.cache[i] = _context(self.pds[i], self.cap, self.monotone)
            if len(self.cache) > self.keep:
                self.cache.popitem(last=False)
        else:
            self.cache.move_to_end(i)
        return ctx

    def add(self, pd: PD, parent: int, move: Move) -> int:
        self.pds.append(pd)
        self.parent.append(parent)
        self.via.append(move)
        self.g.append(self.g[parent] + 1)
        return len(self.pds) - 1

    def path(self, i: int):
        moves, sizes = [], [len(self.pds[i])]
        while self.parent[i] >= 0:
            moves.append(self.via[i])
            i = self.parent[i]
            sizes.append(len(self.pds[i]))
        return moves[::-1], max(sizes)


def _start(pd: PD) -> PD:
    return [tuple(int(e) for e in x) for x in pd]


def astar(pd: PD, c_star: int, cap: int, budget: int,
          h: Callable[[int, int], int] = lower_bound, monotone: bool = False) -> Found:
    """A* over the moves within cap, or only those that don't add crossings
    when monotone, expanding at most budget diagrams."""
    t0 = time.perf_counter()
    start = _start(pd)
    if len(start) == c_star:
        return Found("solved", [], 0, 0, len(start), time.perf_counter() - t0)
    tree = _Tree(start, cap, monotone)
    closed = {canonical(start)}
    heap: List[int] = []
    payload = array("q")             # per child generated: parent << 16 | index of the move
    expansions = generated = 0

    def expand(i):
        nonlocal expansions, generated
        moves = tree.context(i)[2]
        expansions += 1
        generated += len(moves)
        g, c0 = tree.g[i] + 1, len(tree.pds[i])
        for x, m in enumerate(moves):
            c = c0 + CROSSING_CHANGE[m.kind]
            # one int per child: f, then deeper first, then fewer crossings, then order
            heapq.heappush(heap, ((((g + h(c, c_star)) << 8 | (255 - min(g, 255))) << 8 | c) << 32)
                           | len(payload))
            payload.append(i << 16 | x)

    expand(0)
    while heap:
        p = payload[heapq.heappop(heap) & 0xFFFFFFFF]
        i, x = p >> 16, p & 0xFFFF
        m, Q = _child(tree.context(i), x)
        key = canonical(Q)
        if key in closed:
            continue
        closed.add(key)
        j = tree.add(Q, i, m)
        if len(Q) == c_star:
            moves, peak = tree.path(j)
            return Found("solved", moves, expansions, generated, peak, time.perf_counter() - t0)
        if expansions >= budget:
            return Found("budget", [], expansions, generated, None, time.perf_counter() - t0)
        expand(j)
    return Found("exhausted", [], expansions, generated, None, time.perf_counter() - t0)


def bfs(pd: PD, c_star: int, cap: int, budget: int, monotone: bool = False) -> Found:
    """Breadth-first search over the moves within cap, or only those that
    don't add crossings when monotone, expanding at most budget diagrams.
    The goal is tested when a move is generated."""
    t0 = time.perf_counter()
    start = _start(pd)
    if len(start) == c_star:
        return Found("solved", [], 0, 0, len(start), time.perf_counter() - t0)
    tree = _Tree(start, cap, monotone)
    closed = {canonical(start)}
    queue: deque = deque()
    expansions = generated = 0

    def expand(i):
        """The node of a goal among the children, or None."""
        nonlocal expansions, generated
        ctx = tree.context(i)
        expansions += 1
        generated += len(ctx[2])
        c0 = len(tree.pds[i])
        for x, m in enumerate(ctx[2]):
            if c0 + CROSSING_CHANGE[m.kind] == c_star:
                _, Q = _child(ctx, x)
                return tree.add(Q, i, m)
            queue.append(i << 16 | x)
        return None

    goal = expand(0)
    while goal is None and queue:
        p = queue.popleft()
        i, x = p >> 16, p & 0xFFFF
        m, Q = _child(tree.context(i), x)
        key = canonical(Q)
        if key in closed:
            continue
        closed.add(key)
        j = tree.add(Q, i, m)
        if expansions >= budget:
            return Found("budget", [], expansions, generated, None, time.perf_counter() - t0)
        goal = expand(j)
    if goal is None:
        return Found("exhausted", [], expansions, generated, None, time.perf_counter() - t0)
    moves, peak = tree.path(goal)
    return Found("solved", moves, expansions, generated, peak, time.perf_counter() - t0)


def random_walk(pd: PD, c_star: int, cap: int, budget: int, rng: random.Random) -> Found:
    """A legal move within cap, uniformly at random, at most budget times."""
    t0 = time.perf_counter()
    P = _start(pd)
    moves, peak, expansions, generated = [], len(P), 0, 0
    while len(P) != c_star:
        if expansions >= budget:
            return Found("budget", [], expansions, generated, None, time.perf_counter() - t0)
        ctx = _context(P, cap)
        expansions += 1
        generated += len(ctx[2])
        if not ctx[2]:
            return Found("exhausted", [], expansions, generated, None, time.perf_counter() - t0)
        m, P = _child(ctx, rng.randrange(len(ctx[2])))
        moves.append(m)
        peak = max(peak, len(P))
    return Found("solved", moves, expansions, generated, peak, time.perf_counter() - t0)


# --------------------------------------------------------------------------
# self-test
# --------------------------------------------------------------------------

if __name__ == "__main__":
    from collections import Counter
    import exact_bfs as X
    from untangle import replay

    t_all = time.time()
    MINIMAL = {"0_1": [], "3_1": [(1, 5, 2, 4), (3, 1, 4, 6), (5, 3, 6, 2)],
               "6_2": [(1, 8, 2, 9), (3, 11, 4, 10), (5, 1, 6, 12), (7, 2, 8, 3), (9, 7, 10, 6),
                       (11, 5, 12, 4)]}                     # KnotInfo's pd_notation
    CAPS = {"0_1": 4, "3_1": 6, "6_2": 8}
    B = [(26, 8, 2, 9), (4, 12, 5, 10), (6, 25, 7, 1), (7, 2, 8, 3), (27, 4, 10, 3),
         (12, 6, 1, 5), (9, 25, 27, 26)]                    # example B of untangle.py, 6_2

    def profile(pd, moves):
        sizes = [len(pd)]
        for m in moves:
            pd = apply(pd, m)[0]
            sizes.append(len(pd))
        return sizes

    DOWN = {"R1-", "R2-", "R3"}
    A = [(7, 4, 8, 3), (4, 7, 5, 1), (5, 3, 6, 2), (8, 1, 2, 6)]  # example A: 3_1, an R3 before any removal

    # first, cheaply: B has no R1, R2 or R3 site, so within its own 7 crossings nothing moves,
    # and without adding crossings nothing does at any cap
    for F in (astar(B, 6, 7, 1000), bfs(B, 6, 7, 1000), random_walk(B, 6, 7, 1000, random.Random(0)),
              astar(B, 6, 20, 1000, monotone=True), bfs(B, 6, 20, 1000, monotone=True)):
        assert F.status == "exhausted" and F.expansions == 1, F.status
    for F in (astar(A, 3, 4, 1000, monotone=True), bfs(A, 3, 4, 1000, monotone=True)):
        assert F.status == "solved" and [m.kind for m in F.moves][0] == "R3" and len(F.moves) == 2, F
        assert F.peak == 4 and len(replay(A, F.moves)[0]) == 3, F

    for name, start in MINIMAL.items():
        cap, t = CAPS[name], time.time()
        g = X.explore(start, cap)
        lab = X.labels(g)
        c = lab.c_star
        states = [i for i in range(g.n) if lab.d[i] > 0]
        states = sorted(random.Random(name).sample(states, min(150, len(states))))
        stats = {"A*": [0, 0], "BFS": [0, 0]}
        goals = set(lab.goals)
        mono = Counter()
        for i in states:
            pd = g.pd(i)
            # within the cap a search can't expand more diagrams than the atlas holds
            for what, F in (("A*", astar(pd, c, cap, g.n)), ("BFS", bfs(pd, c, cap, g.n))):
                where = (name, i, what)
                assert F.status == "solved", where
                assert len(F.moves) == lab.d[i], (where, len(F.moves), lab.d[i])
                sizes = profile(pd, F.moves)
                assert max(sizes) <= cap and F.peak == max(sizes) >= lab.b[i], where
                end = replay(pd, F.moves)[0]
                assert len(end) == c and g.index.get(X.key_of(end)) in set(lab.goals), where
                assert F.expansions >= len(F.moves), where
                stats[what][0] += F.expansions
                stats[what][1] += F.generated
            # without adding crossings: exactly dm moves, or exhausted where dm is None
            for what, F in (("A* mono", astar(pd, c, cap, g.n, monotone=True)),
                            ("BFS mono", bfs(pd, c, cap, g.n, monotone=True))):
                where = (name, i, what)
                if lab.dm[i] is None:
                    assert F.status == "exhausted", (where, F.status)
                    mono["exhausted"] += 1
                    continue
                assert F.status == "solved" and len(F.moves) == lab.dm[i], \
                    (where, F.status, len(F.moves), lab.dm[i])
                assert all(m.kind in DOWN for m in F.moves), where
                sizes = profile(pd, F.moves)
                assert F.peak == max(sizes) == len(pd), where
                end = replay(pd, F.moves)[0]
                assert len(end) == c and g.index.get(X.key_of(end)) in goals, where
                mono["solved"] += 1
                mono["with R3"] += any(m.kind == "R3" for m in F.moves)
            # the random walk replays, and the same seed gives the same walk
            W = random_walk(pd, c, cap, 50, random.Random(f"{name}:{i}"))
            V = random_walk(pd, c, cap, 50, random.Random(f"{name}:{i}"))
            assert (W.status, W.moves) == (V.status, V.moves), (name, i)
            if W.status == "solved":
                assert len(replay(pd, W.moves)[0]) == c and W.expansions == len(W.moves), (name, i)
                assert max(profile(pd, W.moves)) == W.peak <= cap, (name, i)
            else:
                assert W.status == "budget" and W.expansions == 50, (name, i, W.status)
        far = next(i for i in states if lab.d[i] >= 2)
        for F in (astar(g.pd(far), c, cap, 1), bfs(g.pd(far), c, cap, 1)):
            assert F.status == "budget" and F.expansions == 1, (name, far, F.status)
        print(f"{name} cap {cap}: {g.n} diagrams; on {len(states)} of them A* and BFS find "
              f"exactly d moves, peak >= b; mean expansions A* {stats['A*'][0] / len(states):.1f}, "
              f"BFS {stats['BFS'][0] / len(states):.1f}; {time.time() - t:.1f}s")
        print(f"  without adding crossings (A* and BFS): exactly dm moves {mono['solved']} times "
              f"({mono['with R3']} through an R3), exhausted where dm is None {mono['exhausted']} times")
        if name == "6_2":
            i = g.index[X.key_of(B)]
            assert lab.d[i] == 4 and lab.b[i] == 8
            for F in (astar(B, 6, 8, 1000), bfs(B, 6, 8, 1000)):
                assert F.status == "solved" and len(F.moves) == 4 and F.peak == 8, F
                assert len(replay(B, F.moves)[0]) == 6
            print(f"example B: exhausted with cap 7, solved in 4 moves with peak 8 with cap 8 "
                  f"(A*: {' '.join(map(str, F.moves))})")

    # the crossingless unknot and the kink
    assert astar([], 0, 3, 10).status == "solved" and bfs([], 0, 3, 10).moves == []
    for F in (astar([(1, 1, 2, 2)], 0, 1, 10), bfs([(1, 1, 2, 2)], 0, 1, 10),
              random_walk([(1, 1, 2, 2)], 0, 1, 10, random.Random(0))):
        assert F.status == "solved" and len(F.moves) == 1 and replay([(1, 1, 2, 2)], F.moves)[0] == []
    assert lower_bound(7, 3) == 2 and lower_bound(8, 3) == 3 and lower_bound(3, 3) == 0
    print(f"\nall self-test checks passed ({time.time() - t_all:.1f}s)")
