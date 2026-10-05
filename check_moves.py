"""
check_moves.py

Validate moves.py on KnotInfo's diagrams and on tangled ones (spherogram's
backtrack, seeded by knot name as in check_knotinfo.py). For each diagram and
each move tried it checks:

  1. the result: a one-component PD code with crossings + 2 regions, the
     label parity rule in every region, and the expected change in crossings;
     the new R1+ crossing has the sign asked, and R2+ puts side i over side j;
  2. invariants: the determinant and the number of colorings p^nullity for
     (Z/3, t=-1), (Z/5, t=2) and (Z/7, t=3) don't change, and neither does
     the Alexander polynomial (one move of each kind per diagram, up to
     --alex-max crossings, since sympy is slow);
  3. colorings: a random coloring for each of those quandles, taken from the
     null space of the Alexander matrix mod p, carries over to a coloring;
  4. round trips: undo(R1+), undo(R2+) and undo(R3) give back the same PD
     code and coloring, labels included;
  5. spherogram (knots up to --sph-max crossings): each R1+ and R2+ equals
     spherogram's reverse_type_I or reverse_type_II at the same place, which
     catches a kink or finger put in the wrong region; and, with every move
     tried, the distinct results of each kind, compared up to relabeling, are
     those of spherogram's reverse_type_I (R1+), reverse_type_II (R2+),
     reidemeister_III (R3) and reidemeister_I (R1-). For R2- spherogram's
     are among ours: reidemeister_I_and_II removes one bigon per crossing.

Knots up to --all-moves-max crossings get every legal move; larger ones a
random sample of --sample moves of each kind.

Needs the venv (see requirements.txt). Run from TDLQdl/:
    .venv/Scripts/python check_moves.py
"""

from __future__ import annotations
import argparse
import ast
import random
import sys
import time
from collections import Counter

import spherogram
from spherogram.links.simplify import (possible_type_III_moves, reidemeister_I,
                                       reidemeister_I_and_II, reidemeister_III,
                                       reverse_type_I, reverse_type_II)
from database_knotinfo import link_list

from quandle import Diagram, Quandle
from regions import region_graph
from moves import (CROSSING_CHANGE, ADDING, Move, canonical, legal_moves, apply, undo,
                   segment_coloring, is_coloring)
from check_knotinfo import (alexander_matrix, reduced, bareiss_det, nullity_mod_p,
                            alexander_from_diagram, normalized_coeffs)

KINDS = ("R1-", "R2-", "R3", "R1+", "R2+")
ALEXANDER_QUANDLES = ((3, -1), (5, 2), (7, 3))     # (p, t): Z/p with x*y = t x + (1-t) y


def null_space_mod_p(M, p: int):
    """A basis of {x : M x = 0 mod p}, by row reduction."""
    M = [[x % p for x in row] for row in M]
    ncols, pivots = len(M[0]), []
    for col in range(ncols):
        rank = len(pivots)
        piv = next((r for r in range(rank, len(M)) if M[r][col]), None)
        if piv is None:
            continue
        M[rank], M[piv] = M[piv], M[rank]
        inv = pow(M[rank][col], -1, p)
        M[rank] = [(x * inv) % p for x in M[rank]]
        for r in range(len(M)):
            if r != rank and M[r][col]:
                f = M[r][col]
                M[r] = [(x - f * y) % p for x, y in zip(M[r], M[rank])]
        pivots.append(col)
    basis = []
    for free in (c for c in range(ncols) if c not in pivots):
        v = [0] * ncols
        v[free] = 1
        for r, c in enumerate(pivots):
            v[c] = -M[r][free] % p
        basis.append(v)
    return basis


def random_coloring(D: Diagram, p: int, t: int, rng: random.Random):
    """A random coloring of the arcs by (Z/p, t), non-constant when there is one."""
    basis = null_space_mod_p(alexander_matrix(D, t), p)
    for _ in range(20):
        coeffs = [rng.randrange(p) for _ in basis]
        x = [sum(a * v[i] for a, v in zip(coeffs, basis)) % p for i in range(D.n_arcs)]
        if len(set(x)) > 1:
            break
    return x


def invariants(D: Diagram):
    return (abs(bareiss_det(reduced(alexander_matrix(D, -1)))),
            tuple(p ** nullity_mod_p(alexander_matrix(D, t), p) for p, t in ALEXANDER_QUANDLES))


def spherogram_results(pd):
    """
    The results of spherogram's moves, up to relabeling: the distinct ones of
    each kind, and, to compare move by move,
        kinks[(X, s, hand)] = reverse_type_I at crossing strand (X, s)
        fingers[(face, e, f)] = reverse_type_II pushing edge e over edge f
    where a face is the set of its PD edges, and a face corner (c, j) is the
    edge pd[c][j]. Spherogram's Link(pd) keeps crossing i and PD slot j as
    crossing label i and strand index j.
    """
    def after(change):
        L = spherogram.Link(pd)
        change(L)
        return canonical([tuple(x) for x in L.PD_code()])

    L0 = spherogram.Link(pd)
    kinks = [i for i, C in enumerate(L0.crossings) if C in [B for B, _ in C.adjacent]]
    kink_at = {(cs.crossing.label, cs.strand_index, hand):
               after(lambda L: reverse_type_I(L, L.crossing_strands()[k], "n", hand, rebuild=True))
               for k, cs in enumerate(L0.crossing_strands()) for hand in ("left", "right")}
    finger = {}
    for f, F in enumerate(L0.faces()):
        edges = [pd[c.crossing.label][c.strand_index] for c in F]
        for a in range(len(F)):
            for b in range(len(F)):
                if a != b:
                    finger[frozenset(edges), edges[a], edges[b]] = after(
                        lambda L: reverse_type_II(L, L.faces()[f][a], L.faces()[f][b], "n1", "n2",
                                                  rebuild=True))

    def r1_minus(i):
        def change(L):
            reidemeister_I(L, L.crossings[i])
            L._rebuild(True)
        return change

    def r2_minus(i):
        def change(L):
            reidemeister_I_and_II(L, L.crossings[i])
            L._rebuild(True)
        return change

    def r3(k):
        def change(L):
            reidemeister_III(L, possible_type_III_moves(L)[k])
            L._rebuild(True)
        return change

    r2 = {after(r2_minus(i)) for i in range(len(pd)) if i not in kinks}
    return {
        "R1-": {after(r1_minus(i)) for i in kinks},
        # a crossing next to a kink loses the kink instead; keep the bigons
        "R2-": {c for c in r2 if len(c) == len(pd) - 2},
        "R3": {after(r3(k)) for k in range(len(possible_type_III_moves(L0)))},
        "R1+": set(kink_at.values()),
        "R2+": set(finger.values()),
    }, kink_at, finger


def placed_by_spherogram(P, G, m: Move, ours, kink_at, finger) -> bool:
    """
    The move matches spherogram's move at the same place. For R2+, side i
    pushed over side j across the region is reverse_type_II on the face with
    the same edges. For R1+, reverse_type_I puts the kink, under first, on the
    left of the edge seen from crossing strand (X, s) with hand 'right' and on
    its right with 'left'. The kinks inside the region are 'right' from the
    dart's start (X, s) and 'left' from the edge's other end; they have
    opposite signs, and the sign is checked separately.
    """
    sides = G.segments[G.boundary[m.region]].tolist()
    if m.kind == "R2+":
        return ours == finger[frozenset(sides), sides[m.i], sides[m.j]]
    X, s = (int(v) for v in G.darts[m.region][m.i])
    a, b = [(Y, t) for Y, row in enumerate(P) for t, e in enumerate(row) if e == P[X][s]]
    Y, t = b if a == (X, s) else a
    return ours in (kink_at[X, s, "right"], kink_at[Y, t, "left"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--min-crossings", type=int, default=3)
    ap.add_argument("--max-crossings", type=int, default=10)
    ap.add_argument("--all-moves-max", type=int, default=6,
                    help="try every legal move on knots up to this many crossings")
    ap.add_argument("--sample", type=int, default=2,
                    help="moves of each kind tried on larger knots")
    ap.add_argument("--sph-max", type=int, default=6,
                    help="compare with spherogram's moves up to this many crossings")
    ap.add_argument("--alex-max", type=int, default=8,
                    help="check the Alexander polynomial up to this many crossings")
    ap.add_argument("--tangle-steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    knots = [k for k in link_list()[1:] if k["pd_notation"]
             and args.min_crossings <= int(k["crossing_number"]) <= args.max_crossings]
    quandles = {(p, t): Quandle.alexander(p, t) for p, t in ALEXANDER_QUANDLES}

    failures = []
    checked, moves_tried, nonconstant, sizes = Counter(), Counter(), Counter(), []
    start = time.time()

    def record(where, results):
        for what, ok in results.items():
            checked[what] += 1
            if not ok:
                failures.append((*where, what))

    for k in knots:
        name, c = k["name"], int(k["crossing_number"])
        pd = [tuple(x) for x in ast.literal_eval(k["pd_notation"])]
        random.seed(f"{args.seed}:{name}")
        K = spherogram.Link(pd)
        K.backtrack(args.tangle_steps)
        rng = random.Random(f"{args.seed}:{name}:moves")

        for which, P in (("minimal", pd), ("tangled", [tuple(x) for x in K.PD_code()])):
            D = Diagram.from_pd(P)
            sizes.append(len(P))
            base = invariants(D)
            alex = normalized_coeffs(alexander_from_diagram(D)) if c <= args.alex_max else None
            colorings = {q: segment_coloring(D, random_coloring(D, *q, rng)) for q in quandles}
            record((name, which), {f"random coloring is a coloring (Z/{q[0]}, t={q[1]})":
                                   is_coloring(P, colorings[q], Q) for q, Q in quandles.items()})
            nonconstant.update(q for q in quandles if len(set(colorings[q].values())) > 1)
            moves = legal_moves(P)
            if c > args.all_moves_max:
                moves = [m for kind in KINDS
                         for m in rng.sample([m for m in moves if m.kind == kind],
                                             min(args.sample, sum(m.kind == kind for m in moves)))]
            alex_done = set()
            ours = {kind: set() for kind in KINDS}
            G, top = region_graph(D), max(max(x) for x in P)
            if c <= args.sph_max:
                theirs, kink_at, finger = spherogram_results(P)
            for m in moves:
                where = (name, which, str(m))
                moves_tried[m.kind] += 1
                try:
                    new, _ = apply(P, m)
                    ours[m.kind].add(canonical(new))
                    N = Diagram.from_pd(new)
                    H = region_graph(N)
                    results = {
                        "result: crossings change as expected": len(new) == len(P) + CROSSING_CHANGE[m.kind],
                        "result: regions = crossings + 2": H.n_regions == len(new) + 2,
                        "result: label parity per region": all(H.label[b].sum() % 2 == len(b) % 2
                                                               for b in H.boundary),
                        "invariants: determinant and coloring counts": invariants(N) == base,
                    }
                    if m.kind == "R1+":
                        results["result: R1+ crossing has the sign asked"] = N.crossings[-1][3] == m.sign
                    if m.kind == "R2+":
                        sides = G.segments[G.boundary[m.region]]
                        over, under = {int(sides[m.i]), top + 1, top + 2}, {int(sides[m.j]), top + 3, top + 4}
                        results["result: R2+ side i over side j"] = all(
                            {x[1], x[3]} <= over and {x[0], x[2]} <= under for x in new[-2:])
                    if m.kind in ADDING and c <= args.sph_max:
                        results[f"spherogram: {m.kind} in the same place"] = placed_by_spherogram(
                            P, G, m, canonical(new), kink_at, finger)
                    if alex is not None and m.kind not in alex_done:
                        alex_done.add(m.kind)
                        results["invariants: Alexander polynomial"] = \
                            normalized_coeffs(alexander_from_diagram(N)) == alex
                    for q, Q in quandles.items():
                        results[f"coloring carried over (Z/{q[0]}, t={q[1]})"] = \
                            is_coloring(new, apply(P, m, colorings[q], Q)[1], Q)
                    if m.kind in ADDING + ("R3",):
                        Q = quandles[3, -1]
                        new, carried = apply(P, m, colorings[3, -1], Q)
                        results["round trip: undo gives back PD and coloring"] = \
                            apply(new, undo(P, m, new), carried, Q) == (P, colorings[3, -1])
                except Exception as exc:
                    results = {"move raised": False}
                    where = (*where, repr(exc))
                record(where, results)

            if c <= min(args.sph_max, args.all_moves_max):
                record((name, which), {f"spherogram: {kind} results equal": ours[kind] == theirs[kind]
                                       for kind in ("R1-", "R3", "R1+", "R2+")})
                record((name, which), {"spherogram: R2- results among ours": theirs["R2-"] <= ours["R2-"]})

    print(f"{len(knots)} KnotInfo knots, crossings {args.min_crossings}..{args.max_crossings}, "
          f"minimal and tangled ({args.tangle_steps} steps): diagrams of {min(sizes)}..{max(sizes)} "
          f"crossings, {time.time() - start:.1f}s")
    print(f"  moves tried: {dict(moves_tried)} (every move up to {args.all_moves_max} crossings, "
          f"else {args.sample} of each kind)")
    print(f"  non-constant random colorings, of {len(sizes)} diagrams: "
          + ", ".join(f"{nonconstant[q]} for (Z/{q[0]}, t={q[1]})" for q in quandles))
    for what, n in checked.items():
        print(f"  {what:50s} checked {n:6d} times")

    if failures:
        print(f"\n{len(failures)} FAILURES, first 10:")
        for f in failures[:10]:
            print("  ", f)
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
