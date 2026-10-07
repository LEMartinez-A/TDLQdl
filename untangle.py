"""
untangle.py

Tangling knot diagrams with a recorded way back, and baseline strategies that
untangle them without ever adding crossings.

tangle(pd, steps, rng) makes random moves with the distribution of
spherogram's backtrack: at each step an R1+ with probability p1 (uniform over
the 8n), an R2+ with probability p2 (a region with at least 2 sides, uniform,
then an ordered pair of its sides), and otherwise an R3 on a triangle, uniform,
or nothing when there is none. Every move it makes is R1+, R2+ or R3, so their
undo moves (moves.undo), in reverse order, take the tangled diagram back to the
start exactly, PD code, labels and coloring included, using only R1-, R2- and
R3. So every diagram tangled this way has a monotone way down.

The baseline strategies:

    S1  simplify_r12  the first R1- site, else the first R2- site, until none
    S2  simplify_r3   S1; when stuck, a breadth-first search over R3 moves, up
                      to relabeling, for the nearest diagram with an R1 or R2
                      site; then S1 again

Result.status says why a strategy stopped. S1 stops at "no-r12". S2 stops at
"certified" when its search runs out of diagrams: then no sequence of R1-, R2-
and R3 removes a crossing, so simplifying further must add crossings first. It
stops at "budget" when the search reaches its budget of diagrams first.

A greedy strategy can end certified above the crossing number even though the
tangled diagram had a monotone way down: an earlier choice of which crossings
to remove lost it.

baseline.py runs all of this on KnotInfo and checks it against spherogram.
"""

from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple
import random

from quandle import Diagram, Quandle
from regions import region_graph, r1_sites, r2_sites, r3_sites
from moves import PD, Coloring, Move, apply, undo, canonical


@dataclass
class Tangle:
    start: PD
    start_colors: Optional[Coloring]
    moves: List[Move]        # the moves made, in order
    untangle: List[Move]     # applied in order to end, they give back start exactly
    end: PD
    end_colors: Optional[Coloring]


@dataclass
class Result:
    pd: PD
    colors: Optional[Coloring]
    moves: List[Move]        # applied in order to the input, they give pd
    status: str              # "no-r12" (S1), "certified" or "budget" (S2)
    r3_states: int = 0       # diagrams S2's searches visited, all together
    largest_search: int = 0  # diagrams the largest single search visited


def replay(pd: PD, moves: List[Move], colors: Optional[Coloring] = None,
           quandle: Optional[Quandle] = None) -> Tuple[PD, Optional[Coloring]]:
    """Apply the moves in order, carrying the coloring along."""
    pd = [tuple(int(e) for e in x) for x in pd]
    for m in moves:
        pd, colors = apply(pd, m, colors, quandle)
    return pd, colors


def random_move(pd: PD, rng: random.Random, p1: float = .3, p2: float = .3) -> Optional[Move]:
    """A move drawn like a step of spherogram's backtrack, or None for an R3
    step on a diagram without triangles."""
    if not pd:
        return Move("R1+", sign=rng.choice((1, -1)))
    G = region_graph(Diagram.from_pd(pd))
    x = rng.random()
    if x < p1:
        r, i = rng.choice([(r, i) for r, b in enumerate(G.boundary) for i in range(len(b))])
        return Move("R1+", r, i, sign=rng.choice((1, -1)))
    if x < p1 + p2:
        r = rng.choice([r for r, b in enumerate(G.boundary) if len(b) > 1])
        i, j = rng.sample(range(len(G.boundary[r])), 2)
        return Move("R2+", r, i, j)
    sites = r3_sites(G)
    return Move("R3", rng.choice(sites)) if sites else None


def tangle(pd: PD, steps: int, rng: random.Random, colors: Optional[Coloring] = None,
           quandle: Optional[Quandle] = None, p1: float = .3, p2: float = .3) -> Tangle:
    """steps random moves (see random_move), recording how to undo them. The
    coloring doesn't affect which moves are drawn."""
    start = [tuple(int(e) for e in x) for x in pd]
    pd, start_colors = start, colors
    moves, undos = [], []
    for _ in range(steps):
        m = random_move(pd, rng, p1, p2)
        if m is None:
            continue
        new, colors = apply(pd, m, colors, quandle)
        undos.append(undo(pd, m, new))
        moves.append(m)
        pd = new
    return Tangle(start, start_colors, moves, undos[::-1], pd, colors)


# --------------------------------------------------------------------------
# baseline strategies
# --------------------------------------------------------------------------

def removal(pd: PD) -> Optional[Move]:
    """The first R1- site, else the first R2- site, else None."""
    if not pd:
        return None
    G = region_graph(Diagram.from_pd(pd))
    for kind, sites in (("R1-", r1_sites(G)), ("R2-", r2_sites(G))):
        if sites:
            return Move(kind, sites[0])
    return None


def simplify_r12(pd: PD, colors: Optional[Coloring] = None,
                 quandle: Optional[Quandle] = None) -> Result:
    """S1: remove the first R1 or R2 site until there is none."""
    pd = [tuple(int(e) for e in x) for x in pd]
    moves = []
    while (m := removal(pd)) is not None:
        pd, colors = apply(pd, m, colors, quandle)
        moves.append(m)
    return Result(pd, colors, moves, "no-r12")


def r3_search(pd: PD, budget: int) -> Tuple[Optional[List[Move]], int, bool]:
    """
    Breadth-first search over the diagrams R3 moves reach from pd, compared up
    to relabeling (moves.canonical), for the nearest one with an R1 or R2 site.
    Returns the R3 moves that reach it (None if none was found), the number of
    diagrams visited, and whether every diagram R3 reaches was visited, which
    is the case unless the search stopped at its budget.
    """
    seen = {canonical(pd)}
    queue = deque([(pd, [])])
    while queue:
        P, path = queue.popleft()
        G = region_graph(Diagram.from_pd(P))
        if r1_sites(G) or r2_sites(G):
            return path, len(seen), False
        for r in r3_sites(G):
            m = Move("R3", r)
            Q = apply(P, m)[0]
            key = canonical(Q)
            if key in seen:
                continue
            if len(seen) >= budget:
                return None, len(seen), False
            seen.add(key)
            queue.append((Q, path + [m]))
    return None, len(seen), True


def simplify_r3(pd: PD, colors: Optional[Coloring] = None, quandle: Optional[Quandle] = None,
                budget: int = 5000) -> Result:
    """S2: S1, and when it's stuck, the R3 moves to the nearest diagram with an
    R1 or R2 site (r3_search), then S1 again; until no R3 moves lead to one
    ("certified") or a search reaches its budget ("budget")."""
    s1 = simplify_r12(pd, colors, quandle)
    pd, colors, moves = s1.pd, s1.colors, s1.moves
    visited = largest = 0
    while pd:
        path, n, exhausted = r3_search(pd, budget)
        visited, largest = visited + n, max(largest, n)
        if path is None:
            return Result(pd, colors, moves, "certified" if exhausted else "budget", visited, largest)
        pd, colors = replay(pd, path, colors, quandle)
        s1 = simplify_r12(pd, colors, quandle)
        pd, colors, moves = s1.pd, s1.colors, moves + path + s1.moves
    return Result(pd, colors, moves, "certified", visited, largest)


# --------------------------------------------------------------------------
# self-test
# --------------------------------------------------------------------------

if __name__ == "__main__":
    from quandle import find_colorings
    from moves import CROSSING_CHANGE, segment_coloring, is_coloring

    minimal = {
        "3_1":  [(1, 5, 2, 4), (3, 1, 4, 6), (5, 3, 6, 2)],
        "4_1":  [(4, 2, 5, 1), (8, 6, 1, 5), (6, 3, 7, 4), (2, 7, 3, 8)],
        "8_19": [(2, 14, 3, 13), (5, 11, 6, 10), (7, 15, 8, 14), (9, 5, 10, 4),
                 (11, 7, 12, 6), (12, 2, 13, 1), (15, 9, 16, 8), (16, 4, 1, 3)],
    }
    quandles = {"Z/3": Quandle.dihedral(3), "(Z/7, t=3)": Quandle.alexander(7, 3)}

    def profile(pd, moves):
        sizes = [len(pd)]
        for m in moves:
            pd = apply(pd, m)[0]
            sizes.append(len(pd))
        return sizes

    kinds_made = {}
    for name, pd in minimal.items():
        D = Diagram.from_pd(pd)
        colorings = {q: [segment_coloring(D, c) for c in find_colorings(D, Q)]
                     for q, Q in quandles.items() if Q.n ** D.n_arcs <= 200_000}
        reached, carried = 0, 0
        for seed in range(10):
            T = tangle(pd, 10, random.Random(f"{name}:{seed}"))
            for m in T.moves:
                kinds_made[m.kind] = kinds_made.get(m.kind, 0) + 1
            assert {m.kind for m in T.moves} <= {"R1+", "R2+", "R3"}, (name, seed)
            assert len(T.end) == len(pd) + sum(CROSSING_CHANGE[m.kind] for m in T.moves)
            assert replay(pd, T.moves)[0] == T.end, (name, seed)
            # the way back only removes crossings or slides, and is exact
            assert {m.kind for m in T.untangle} <= {"R1-", "R2-", "R3"}, (name, seed)
            sizes = profile(T.end, T.untangle)
            assert all(a >= b for a, b in zip(sizes, sizes[1:])), (name, seed)
            assert replay(T.end, T.untangle)[0] == pd, (name, seed)
            S1, S2 = simplify_r12(T.end), simplify_r3(T.end)
            assert removal(S1.pd) is None and removal(S2.pd) is None, (name, seed)
            assert len(pd) <= len(S2.pd) <= len(S1.pd), (name, seed)
            assert replay(T.end, S1.moves)[0] == S1.pd and replay(T.end, S2.moves)[0] == S2.pd
            assert S1.status == "no-r12" and S2.status == "certified", (name, seed)
            reached += len(S2.pd) == len(pd)
            # every coloring rides along both ways, and through S1 and S2
            for q, cs in colorings.items():
                Q = quandles[q]
                for c in cs[::max(1, len(cs) // 8)]:
                    Tc = tangle(pd, 10, random.Random(f"{name}:{seed}"), c, Q)
                    assert Tc.moves == T.moves and Tc.end == T.end, (name, seed, q)
                    assert is_coloring(T.end, Tc.end_colors, Q), (name, seed, q)
                    assert replay(T.end, T.untangle, Tc.end_colors, Q) == (pd, c), (name, seed, q)
                    for S in (simplify_r12(T.end, Tc.end_colors, Q), simplify_r3(T.end, Tc.end_colors, Q)):
                        assert is_coloring(S.pd, S.colors, Q), (name, seed, q)
                    carried += 1
        print(f"{name:5s} 10 tangles of 10 steps: {len(pd)} -> "
              f"{len(T.end)} crossings (last one), S2 back to {len(pd)} in {reached}/10; "
              f"{carried} colorings carried there and back")
    assert set(kinds_made) == {"R1+", "R2+", "R3"}, kinds_made
    print(f"moves made: {kinds_made}")

    # S1 takes the tangled trefoils of the region and move self-tests back to the trefoil
    for pd in ([(1, 7, 2, 6), (7, 3, 8, 2), (3, 1, 4, 10), (9, 5, 10, 4), (8, 5, 9, 6)],
               [(1, 9, 2, 8), (9, 3, 10, 2), (7, 1, 8, 10), (6, 4, 7, 3), (5, 5, 6, 4)]):
        assert canonical(simplify_r12(pd).pd) == canonical(minimal["3_1"])

    # Found by tangling KnotInfo's knots, and cross-checked against spherogram
    # when written. A and C are diagrams of 3_1 without R1 or R2 sites, which
    # spherogram's simplify('basic') leaves as they are; one R3 move leads to a
    # kink (A) or to a bigon (C), and simplify('level') gets both to 3. B is a
    # diagram of 6_2 with no R1, R2 or R3 site at all, so S2 certifies it:
    # simplify('level') leaves it at 7, and only simplify('global') gets to 6.
    stuck = {
        # name: (PD, S2's moves, crossings S2 ends at)
        "A": ([(7, 4, 8, 3), (4, 7, 5, 1), (5, 3, 6, 2), (8, 1, 2, 6)], "R3(1) R1-(5)", 3),
        "C": ([(8, 5, 2, 10), (2, 12, 14, 7), (20, 8, 10, 7), (5, 11, 16, 12), (16, 4, 1, 14),
               (4, 11, 20, 1)], "R3(1) R2-(6) R1-(4)", 3),
        "B": ([(26, 8, 2, 9), (4, 12, 5, 10), (6, 25, 7, 1), (7, 2, 8, 3), (27, 4, 10, 3),
               (12, 6, 1, 5), (9, 25, 27, 26)], "", 7),
    }
    Q = quandles["Z/3"]
    for name, (pd, moves, n) in stuck.items():
        S1 = simplify_r12(pd)
        assert S1.pd == pd and S1.moves == [], name
        for c in [segment_coloring(Diagram.from_pd(pd), c) for c in find_colorings(Diagram.from_pd(pd), Q)]:
            S2 = simplify_r3(pd, c, Q)
            assert " ".join(map(str, S2.moves)) == moves and len(S2.pd) == n, (name, S2.moves)
            assert S2.status == "certified" and is_coloring(S2.pd, S2.colors, Q), name
        if n == 3:
            assert canonical(S2.pd) == canonical(minimal["3_1"]), name
        print(f"{name}: {len(pd)} crossings, S1 removes nothing, S2 ends at {n} "
              f"by '{moves}' and certifies it")
    # a search that stops at its budget doesn't certify anything
    assert simplify_r3(stuck["A"][0], budget=1).status == "budget"

    # the crossingless unknot: nothing to remove, and tangling it works
    assert simplify_r3([]).pd == [] and removal([]) is None
    T = tangle([], 6, random.Random(0))
    assert replay(T.end, T.untangle)[0] == []

    print("\nall self-test checks passed")
