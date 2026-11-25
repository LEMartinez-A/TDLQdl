"""
search.py

Searches from a knot diagram down to a diagram with the crossing number c*,
over every Reidemeister move that keeps the diagram within a crossing cap:

    bfs          breadth-first, the fewest moves
    astar        A* with h(c) = ceil((c - c*) / 2), since a move removes at
                 most two crossings; h changes by at most one per move, so it
                 is consistent and A* finds the fewest moves too
    random_walk  a legal move within the cap, uniformly at random, each step

and, guided by a policy (step 8), one score per legal move, read as logits:

    levin        Levin tree search: best first by log g - log pi(path), so
                 it expands about g / pi(path) diagrams at most before a way
                 down of g moves; after every q of its expansions it makes
                 one of its own breadth-first search, exactly `bfs`'s, so it
                 never takes more than (q + 1) times bfs's expansions; with a
                 value (an estimate h of the moves left), PHS*'s
                 log(g + h) - log pi(path) instead, with the same bound
    beam         beam search: per level the `width` diagrams with the best
                 log pi(path), optionally re-ranked by a value (an estimate of
                 the moves left) among 4 * width
    astar(tie=)  A* as above, with the policy breaking ties of f, before the
                 deeper-first rule: still the fewest moves

bench.py (step 7b) runs the first ones as baselines, and learn.py (step 8)
the guided ones, with a network's scores.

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
    exhausted  bfs, astar and levin: no diagram within the cap was left, so
               no way down stays within it, which is a proof. random_walk:
               the diagram it reached has no legal move within the cap
    stuck      beam: no new diagram was left for the beam (not a proof)

levin and beam test for the goal when they generate a move, like bfs.

Run from TDLQdl/ (numpy only), for the self-test against exact atlases:
    python -B search.py
"""

from __future__ import annotations
from array import array
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence
import heapq
import math
import random
import time

import numpy as np

from quandle import Diagram
from regions import region_graph
# successors applies every move at once; the searches need the same pieces one move at a time
from moves import PD, Move, CROSSING_CHANGE, apply, canonical, carry, _legal, _result, _where

# a policy scores the legal moves of a diagram, higher is better, read as logits:
# policy(pd, its region graph (None for []), the moves within the cap, depth) -> scores;
# when the search carries a coloring, also colors= the diagram's coloring per PD edge
Policy = Callable[..., Sequence[float]]
# a value estimates the moves left from each diagram: value(pds) -> estimates, and
# value(pds, colorings) when the search carries a coloring
Value = Callable[..., Sequence[float]]


@dataclass
class Found:
    status: str                  # "solved", "budget" or "exhausted"
    moves: List[Move]            # when solved: from the start to a diagram with c* crossings
    expansions: int              # diagrams whose legal moves were listed
    generated: int               # moves listed, all together
    peak: Optional[int]          # most crossings on the returned path, the start included
    seconds: float
    evaluations: int = 0         # levin with a value: diagrams whose moves left were estimated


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

    def __init__(self, start: PD, cap: int, monotone: bool = False, keep: int = 256,
                 colors: Optional[dict] = None, quandle=None):
        self.pds, self.parent, self.via, self.g = [start], [-1], [None], [0]
        self.cap, self.monotone, self.keep, self.cache = cap, monotone, keep, OrderedDict()
        # with a coloring of the start, each node carries its own, moved along by moves.carry
        self.quandle = quandle
        self.colors = None if colors is None else [dict(colors)]

    def colored(self, parent: int, move: Move):
        """(the child's PD code, its coloring): the parent's coloring carried by the move."""
        P, ctx = self.pds[parent], self.context(parent)
        if ctx[1] is None:
            return apply(P, move, self.colors[parent], self.quandle)
        return carry(P, *ctx[1], move, self.colors[parent], self.quandle)

    def context(self, i: int):
        ctx = self.cache.get(i)
        if ctx is None:
            ctx = self.cache[i] = _context(self.pds[i], self.cap, self.monotone)
            if len(self.cache) > self.keep:
                self.cache.popitem(last=False)
        else:
            self.cache.move_to_end(i)
        return ctx

    def add(self, pd: PD, parent: int, move: Move, colors: Optional[dict] = None) -> int:
        if self.colors is not None:
            if colors is None:
                new, colors = self.colored(parent, move)
                assert new == pd, "the carried coloring belongs to the child"
            self.colors.append(colors)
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


def log_softmax(scores) -> np.ndarray:
    z = np.asarray(scores, dtype=np.float64)
    if not len(z):
        return z
    z = z - z.max()
    return z - math.log(np.exp(z).sum())


def _scores(policy: Policy, tree: "_Tree", i: int, ctx) -> np.ndarray:
    """The policy's log-probabilities of the moves of node i (given its
    coloring too when the tree carries one)."""
    pd, aux, moves = ctx
    if not moves:
        return np.zeros(0)
    G = None if aux is None else aux[1]
    if tree.colors is None:
        lp = log_softmax(policy(pd, G, moves, tree.g[i]))
    else:
        lp = log_softmax(policy(pd, G, moves, tree.g[i], colors=tree.colors[i]))
    assert len(lp) == len(moves), "a policy gives one score per move"
    return lp


def astar(pd: PD, c_star: int, cap: int, budget: int,
          h: Callable[[int, int], int] = lower_bound, monotone: bool = False,
          tie: Optional[Policy] = None, colors: Optional[dict] = None, quandle=None) -> Found:
    """A* over the moves within cap, or only those that don't add crossings
    when monotone, expanding at most budget diagrams. With tie, the policy
    breaks ties of f (-log pi in steps of 1/16), before deeper first. With a
    coloring of the start (and its quandle), each diagram carries its own,
    and the policy sees it."""
    t0 = time.perf_counter()
    start = _start(pd)
    if len(start) == c_star:
        return Found("solved", [], 0, 0, len(start), time.perf_counter() - t0)
    tree = _Tree(start, cap, monotone, colors=colors, quandle=quandle)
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
        if tie is None:
            rank = [0] * len(moves)
        else:
            rank = np.minimum(255, np.floor(-_scores(tie, tree, i, tree.context(i)) * 16)).astype(int).tolist()
        for x, m in enumerate(moves):
            c = c0 + CROSSING_CHANGE[m.kind]
            # one int per child: f, then the policy's tie, deeper first, fewer crossings, then order
            heapq.heappush(heap, (((((g + h(c, c_star)) << 8 | rank[x]) << 8 | (255 - min(g, 255))) << 8 | c)
                                  << 32) | len(payload))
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


class _BFS:
    """Breadth-first search one expansion at a time, for bfs and levin. The
    goal is tested when a move is generated."""

    def __init__(self, start: PD, c_star: int, cap: int, monotone: bool = False):
        self.tree = _Tree(start, cap, monotone)
        self.closed = {canonical(start)}
        self.queue: deque = deque()
        self.c_star = c_star
        self.expansions = self.generated = 0
        self.ready: Optional[int] = 0        # the node to expand next

    def advance(self) -> bool:
        """Find the next new diagram to expand; False when none is left."""
        while self.ready is None and self.queue:
            p = self.queue.popleft()
            i, x = p >> 16, p & 0xFFFF
            m, Q = _child(self.tree.context(i), x)
            key = canonical(Q)
            if key in self.closed:
                continue
            self.closed.add(key)
            self.ready = self.tree.add(Q, i, m)
        return self.ready is not None

    def expand(self) -> Optional[int]:
        """Expand the ready node: the node of a goal among its children, or None."""
        i, self.ready = self.ready, None
        ctx = self.tree.context(i)
        self.expansions += 1
        self.generated += len(ctx[2])
        c0 = len(self.tree.pds[i])
        for x, m in enumerate(ctx[2]):
            if c0 + CROSSING_CHANGE[m.kind] == self.c_star:
                _, Q = _child(ctx, x)
                return self.tree.add(Q, i, m)
            self.queue.append(i << 16 | x)
        return None


def bfs(pd: PD, c_star: int, cap: int, budget: int, monotone: bool = False) -> Found:
    """Breadth-first search over the moves within cap, or only those that
    don't add crossings when monotone, expanding at most budget diagrams.
    The goal is tested when a move is generated."""
    t0 = time.perf_counter()
    start = _start(pd)
    if len(start) == c_star:
        return Found("solved", [], 0, 0, len(start), time.perf_counter() - t0)
    S = _BFS(start, c_star, cap, monotone)
    goal = S.expand()
    while goal is None:
        if not S.advance():
            return Found("exhausted", [], S.expansions, S.generated, None, time.perf_counter() - t0)
        if S.expansions >= budget:
            return Found("budget", [], S.expansions, S.generated, None, time.perf_counter() - t0)
        goal = S.expand()
    moves, peak = S.tree.path(goal)
    return Found("solved", moves, S.expansions, S.generated, peak, time.perf_counter() - t0)


def levin(pd: PD, c_star: int, cap: int, budget: int, policy: Policy, q: Optional[int] = 4,
          monotone: bool = False, value: Optional[Value] = None, colors: Optional[dict] = None,
          quandle=None) -> Found:
    """
    Levin tree search over the moves within cap: first the diagram with the
    least log g - log pi(path), where pi(path) is the product of the policy's
    probabilities of the moves that reached it; the goal is tested when a
    move is generated. After every q of its expansions it makes one
    expansion of its own breadth-first search, exactly bfs's, so if bfs
    needs B expansions, levin needs at most (q + 1) B (q None: never).
    Exhausted, when either search has no diagram left, is a proof.

    With value, the cost is PHS*'s (Orseau and Lelis, 2021), log(g + h) -
    log pi(path), where h is the value's estimate of the moves left. A child
    is first queued with the cost without h, which is lower since h >= 0;
    when it is taken out it is applied, h is computed (once per diagram, up
    to relabeling) and it is queued again with its full cost. So the order is
    exactly best first by PHS*'s cost, and the breadth-first turns and their
    bound don't change. Found.evaluations counts the diagrams valued.

    With a coloring of the start (and its quandle), each diagram of the
    guided search carries its own, and the policy and the value see it.
    """
    t0 = time.perf_counter()
    start = _start(pd)
    if len(start) == c_star:
        return Found("solved", [], 0, 0, len(start), time.perf_counter() - t0)
    tree = _Tree(start, cap, monotone, colors=colors, quandle=quandle)
    closed = {canonical(start)}
    lp = [0.0]                          # log pi of the path to each node
    # (cost, order, parent, index of the move, log pi, None or (move, child, key) once valued)
    heap: list = []
    S = _BFS(start, c_star, cap, monotone) if q is not None else None
    expansions = generated = pushed = evaluations = 0
    estimates: dict = {}                # canonical key -> the value's estimate
    ready: Optional[int] = 0            # the guided node to expand next

    def done(status, moves=(), peak=None):
        n = expansions + (S.expansions if S else 0)
        gen = generated + (S.generated if S else 0)
        return Found(status, list(moves), n, gen, peak, time.perf_counter() - t0, evaluations)

    def expand(i):
        """The node of a goal among the children of i, or None."""
        nonlocal expansions, generated, pushed
        ctx = tree.context(i)
        expansions += 1
        generated += len(ctx[2])
        c0, log_g = len(tree.pds[i]), math.log(tree.g[i] + 1)
        for x, m in enumerate(ctx[2]):
            if c0 + CROSSING_CHANGE[m.kind] == c_star:
                _, Q = _child(ctx, x)
                return tree.add(Q, i, m)
        scores = _scores(policy, tree, i, ctx)
        for x in range(len(ctx[2])):
            v = lp[i] + scores[x]
            heapq.heappush(heap, (log_g - v, pushed, i, x, v, None))
            pushed += 1
        return None

    def advance():
        """The next new diagram of the guided search, or None."""
        nonlocal evaluations
        while heap:
            cost, order, i, x, v, known = heapq.heappop(heap)
            C = None
            if known is None:
                m, Q = _child(tree.context(i), x)
                key = canonical(Q)
                if key in closed:
                    continue
                if value is not None:
                    h = estimates.get(key)
                    if h is None:
                        if tree.colors is None:
                            h = value([Q])[0]
                        else:
                            C = tree.colored(i, m)[1]
                            h = value([Q], [C])[0]
                        h = estimates[key] = max(0.0, float(h))
                        evaluations += 1
                    full = math.log(tree.g[i] + 1 + h) - v
                    if full > cost:
                        heapq.heappush(heap, (full, order, i, x, v, (m, Q, key, C)))
                        continue
            else:
                m, Q, key, C = known
                if key in closed:
                    continue
            closed.add(key)
            lp.append(v)
            return tree.add(Q, i, m, colors=C)
        return None

    while True:
        n = expansions + (S.expansions if S else 0)
        if S is not None and n % (q + 1) == q:
            # the breadth-first search's turn
            if not S.advance():
                return done("exhausted")
            if n >= budget:
                return done("budget")
            goal = S.expand()
            if goal is not None:
                moves, peak = S.tree.path(goal)
                return done("solved", moves, peak)
            continue
        if ready is None:
            ready = advance()
            if ready is None:
                return done("exhausted")
        if n >= budget:
            return done("budget")
        i, ready = ready, None
        goal = expand(i)
        if goal is not None:
            moves, peak = tree.path(goal)
            return done("solved", moves, peak)


def beam(pd: PD, c_star: int, cap: int, budget: int, policy: Policy, width: int = 16,
         value: Optional[Value] = None, monotone: bool = False, colors: Optional[dict] = None,
         quandle=None) -> Found:
    """
    Beam search over the moves within cap. Each level expands its diagrams;
    their children are ranked by log pi(path), and the best `width` new ones
    (compared up to relabeling with every diagram seen) make the next level.
    With value, the best 4 * width are applied and the `width` with the least
    estimate are kept, log pi breaking ties. The goal is tested when a move is
    generated. When no new diagram is left the status is stuck, which proves
    nothing.
    """
    t0 = time.perf_counter()
    start = _start(pd)
    if len(start) == c_star:
        return Found("solved", [], 0, 0, len(start), time.perf_counter() - t0)
    tree = _Tree(start, cap, monotone, keep=max(256, 8 * width), colors=colors, quandle=quandle)
    seen = {canonical(start)}
    lp = {0: 0.0}
    level = [0]
    expansions = generated = 0
    while level:
        cands = []
        for i in level:
            if expansions >= budget:
                return Found("budget", [], expansions, generated, None, time.perf_counter() - t0)
            ctx = tree.context(i)
            expansions += 1
            generated += len(ctx[2])
            c0 = len(tree.pds[i])
            for x, m in enumerate(ctx[2]):
                if c0 + CROSSING_CHANGE[m.kind] == c_star:
                    _, Q = _child(ctx, x)
                    moves, peak = tree.path(tree.add(Q, i, m))
                    return Found("solved", moves, expansions, generated, peak, time.perf_counter() - t0)
            scores = _scores(policy, tree, i, ctx)
            cands += [(-(lp[i] + scores[x]), len(cands), i, x) for x in range(len(ctx[2]))]
        cands.sort()
        take = width * (4 if value is not None else 1)
        nxt = []
        for neg, _, i, x in cands:
            m, Q = _child(tree.context(i), x)
            key = canonical(Q)
            if key in seen:
                continue
            seen.add(key)
            j = tree.add(Q, i, m)
            lp[j] = -neg
            nxt.append(j)
            if len(nxt) >= take:
                break
        if value is not None and len(nxt) > width:
            if tree.colors is None:
                v = value([tree.pds[j] for j in nxt])
            else:
                v = value([tree.pds[j] for j in nxt], [tree.colors[j] for j in nxt])
            order = sorted(range(len(nxt)), key=lambda y: (v[y], -lp[nxt[y]], y))
            nxt = [nxt[y] for y in order[:width]]
        level = nxt
    return Found("stuck", [], expansions, generated, None, time.perf_counter() - t0)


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

    def carried_colorings(g, states, cap, c):
        """With a coloring of the start, every node of a search carries the
        coloring apply gives along its path, the policy and the value see
        valid colorings, and a policy that ignores them searches the same."""
        from quandle import Quandle, find_colorings
        from moves import segment_coloring, is_coloring
        Q = Quandle.alexander(3, -1)
        seen = Counter()

        score = lambda moves: [0.5 * CROSSING_CHANGE[m.kind] + (x % 3) for x, m in enumerate(moves)]
        estimate = lambda pds: [float(len(P) - c) for P in pds]

        def checking(P, G, moves, depth, colors=None):
            assert colors is not None and is_coloring(P, colors, Q)
            seen["policy"] += 1
            return score(moves)

        def checking_value(pds, colorings=None):
            assert colorings is not None and all(is_coloring(P, C, Q) for P, C in zip(pds, colorings))
            seen["value"] += len(pds)
            return estimate(pds)

        plain = lambda P, G, moves, depth: score(moves)
        rng = random.Random("carried")
        for i in states[:40]:
            pd = g.pd(i)
            D = Diagram.from_pd(pd)
            col = max((segment_coloring(D, x) for x in find_colorings(D, Q)), key=lambda x: len(set(x.values())))
            assert len(set(col.values())) > 1
            # a walk through the tree: each node's coloring is apply's along the path
            T = _Tree(_start(pd), cap, colors=col, quandle=Q)
            j, P, C = 0, _start(pd), col
            for _ in range(6):
                ctx = T.context(j)
                if not ctx[2]:
                    break
                x = rng.randrange(len(ctx[2]))
                m, N = _child(ctx, x)
                j = T.add(N, j, m)
                P, C = apply(P, m, C, Q)
                assert P == N and T.colors[j] == C and is_coloring(N, C, Q)
                seen["walk"] += 1
            # the searches with the coloring: valid colorings seen, the same searches as without
            pairs = ((levin(pd, c, cap, 3000, checking, q=4, value=checking_value, colors=col, quandle=Q),
                      levin(pd, c, cap, 3000, plain, q=4, value=estimate)),
                     (beam(pd, c, cap, 300, checking, width=4, value=checking_value, colors=col, quandle=Q),
                      beam(pd, c, cap, 300, plain, width=4, value=estimate)),
                     (astar(pd, c, cap, 3000, tie=checking, colors=col, quandle=Q),
                      astar(pd, c, cap, 3000, tie=plain)))
            for F, E in pairs:
                assert (F.status, F.moves, F.expansions) == (E.status, E.moves, E.expansions), (i, F, E)
                seen["searches"] += 1
        assert all(seen[k] for k in ("policy", "value", "walk", "searches")), seen
        print(f"  carried colorings: {seen['walk']} steps of tree walks equal apply's coloring; "
              f"{seen['searches']} searches showed {seen['policy']} valid colorings to the policy and "
              f"{seen['value']} to the value")
    A = [(7, 4, 8, 3), (4, 7, 5, 1), (5, 3, 6, 2), (8, 1, 2, 6)]  # example A: 3_1, an R3 before any removal

    # first, cheaply: B has no R1, R2 or R3 site, so within its own 7 crossings nothing moves,
    # and without adding crossings nothing does at any cap
    flat = lambda P, G, moves, depth: [0.0] * len(moves)
    for F in (astar(B, 6, 7, 1000), bfs(B, 6, 7, 1000), random_walk(B, 6, 7, 1000, random.Random(0)),
              astar(B, 6, 20, 1000, monotone=True), bfs(B, 6, 20, 1000, monotone=True),
              levin(B, 6, 7, 1000, flat), levin(B, 6, 7, 1000, flat, q=None), astar(B, 6, 7, 1000, tie=flat),
              levin(B, 6, 7, 1000, flat, value=lambda pds: [1.0] * len(pds))):
        assert F.status == "exhausted" and F.expansions == 1, F.status
    F = beam(B, 6, 7, 1000, flat)
    assert F.status == "stuck" and F.expansions == 1, F.status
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
        guided = Counter()
        dist = lambda P: lab.d[g.index[X.key_of(P)]]

        def oracle(P, G, moves, depth):
            """The first optimal move on top, every other far below."""
            want = dist(P) - 1
            first = next(x for x, m in enumerate(moves) if dist(apply(P, m)[0]) == want)
            return [0.0 if x == first else -30.0 for x in range(len(moves))]

        noise = random.Random(name)
        policies = {"oracle": oracle,
                    "random": lambda P, G, moves, depth: [noise.random() for _ in moves],
                    "adversary": lambda P, G, moves, depth: [3.0 * CROSSING_CHANGE[m.kind] for m in moves]}
        exact = lambda pds: [float(dist(P)) for P in pds]
        values = {"noisy": lambda pds: [dist(P) + 2 * noise.random() for P in pds],
                  "adversary": lambda pds: [max(0.0, 3.0 * (cap - len(P))) for P in pds]}
        evaluated = Counter()
        for i in states:
            pd = g.pd(i)
            # within the cap a search can't expand more diagrams than the atlas holds
            for what, F in (("A*", astar(pd, c, cap, g.n)), ("BFS", bfs(pd, c, cap, g.n))):
                if what == "BFS":
                    bfs_expansions = F.expansions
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
            # guided (step 8): with the oracle, levin and a beam of one take exactly d moves in d expansions
            for what, F in (("levin", levin(pd, c, cap, g.n, oracle, q=None)),
                            ("levin+v", levin(pd, c, cap, g.n, oracle, q=None, value=exact)),
                            ("beam", beam(pd, c, cap, g.n, oracle, width=1))):
                assert F.status == "solved" and len(F.moves) == lab.d[i] == F.expansions, \
                    (name, i, what, F.status, len(F.moves), F.expansions, lab.d[i])
                assert len(replay(pd, F.moves)[0]) == c and max(profile(pd, F.moves)) == F.peak <= cap
            for pname, pol in policies.items():
                # A* with any policy breaking ties still takes exactly d moves
                F = astar(pd, c, cap, g.n, tie=pol)
                assert F.status == "solved" and len(F.moves) == lab.d[i], (name, i, pname, "A* tie")
                guided["A* tie " + pname] += F.expansions
                if pname == "oracle":
                    continue
                # levin with any policy: never more than (q + 1) times bfs's expansions
                F = levin(pd, c, cap, 5 * g.n, pol, q=4)
                assert F.status == "solved" and F.expansions <= 5 * bfs_expansions, \
                    (name, i, pname, F.status, F.expansions, bfs_expansions)
                assert len(replay(pd, F.moves)[0]) == c and max(profile(pd, F.moves)) == F.peak <= cap
                assert len(F.moves) >= lab.d[i] and F.peak >= lab.b[i]
                guided["levin " + pname] += F.expansions
                # with a value too, however good or bad: the same bound
                if pname == "random":
                    # the exact value helps a fixed uninformative policy (it can't be ignored)
                    fixed = lambda P, G, moves, depth: [(hash((len(P), x, depth)) % 997) / 997.0
                                                        for x in range(len(moves))]
                    for vname, val in (("none", None), ("exact", exact)):
                        F = levin(pd, c, cap, 5 * g.n, fixed, q=4, value=val)
                        assert F.status == "solved"
                        guided[f"levin+v fixed {vname}"] += F.expansions
                for vname, val in values.items():
                    F = levin(pd, c, cap, 5 * g.n, pol, q=4, value=val)
                    assert F.status == "solved" and F.expansions <= 5 * bfs_expansions, \
                        (name, i, pname, vname, F.status, F.expansions, bfs_expansions)
                    assert len(replay(pd, F.moves)[0]) == c and max(profile(pd, F.moves)) == F.peak <= cap
                    assert len(F.moves) >= lab.d[i] and F.peak >= lab.b[i]
                    guided[f"levin+v {pname} {vname}"] += F.expansions
                    evaluated[vname] += F.evaluations
                # a beam ends solved or stuck within the budget
                F = beam(pd, c, cap, 200, pol, width=4)
                assert F.status in ("solved", "stuck", "budget") and F.expansions <= 200
                if F.status == "solved":
                    assert len(replay(pd, F.moves)[0]) == c and len(F.moves) >= lab.d[i]
                guided["beam solved " + pname] += F.status == "solved"
        if name == "3_1":
            carried_colorings(g, states, cap, c)
        far = next(i for i in states if lab.d[i] >= 2)
        for F in (astar(g.pd(far), c, cap, 1), bfs(g.pd(far), c, cap, 1)):
            assert F.status == "budget" and F.expansions == 1, (name, far, F.status)
        print(f"{name} cap {cap}: {g.n} diagrams; on {len(states)} of them A* and BFS find "
              f"exactly d moves, peak >= b; mean expansions A* {stats['A*'][0] / len(states):.1f}, "
              f"BFS {stats['BFS'][0] / len(states):.1f}; {time.time() - t:.1f}s")
        print(f"  without adding crossings (A* and BFS): exactly dm moves {mono['solved']} times "
              f"({mono['with R3']} through an R3), exhausted where dm is None {mono['exhausted']} times")
        assert all(evaluated.values()), evaluated
        # (ignoring the value would give exactly the same expansions: the policy is deterministic)
        assert guided["levin+v fixed exact"] <= 0.95 * guided["levin+v fixed none"], \
            (name, guided["levin+v fixed exact"], guided["levin+v fixed none"])
        print(f"  guided: with the oracle, levin (with and without the exact value) and a beam of one take "
              f"exactly d moves in d expansions; A* with any tie-breaking policy takes exactly d; levin within "
              f"(q + 1) x bfs, with a noisy or adversarial value too ({dict(evaluated)} diagrams valued); "
              f"mean expansions "
              + ", ".join(f"{k} {v / len(states):.1f}" for k, v in sorted(guided.items()) if "solved" not in k)
              + f"; beams of 4 solve {guided['beam solved random']} (random) and "
                f"{guided['beam solved adversary']} (adversary) of {len(states)}")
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
    for F in (levin([(1, 1, 2, 2)], 0, 1, 10, flat), beam([(1, 1, 2, 2)], 0, 1, 10, flat),
              astar([(1, 1, 2, 2)], 0, 1, 10, tie=flat)):
        assert F.status == "solved" and len(F.moves) == 1 and replay([(1, 1, 2, 2)], F.moves)[0] == []
    assert levin([], 0, 3, 10, flat).moves == [] and beam([], 0, 3, 10, flat).status == "solved"
    assert lower_bound(7, 3) == 2 and lower_bound(8, 3) == 3 and lower_bound(3, 3) == 0
    print(f"\nall self-test checks passed ({time.time() - t_all:.1f}s)")
