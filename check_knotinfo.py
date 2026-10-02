"""
check_knotinfo.py

Validate Diagram.from_pd against KnotInfo and spherogram on every KnotInfo knot
(up to 13 crossings). For each PD code it checks:

  1. arcs: the diagram has one arc per crossing (true for any knot diagram
     with at least one crossing);
  2. determinant: |det| of the reduced Fox matrix equals KnotInfo's determinant;
  3. signs: every crossing sign equals spherogram's Crossing.sign on the same
     PD code, and KnotInfo's positive_pd_notation has all signs equal: +1 up
     to 11 crossings, and -1 for the 12-crossing entries, which KnotInfo
     writes clockwise (i.e. mirrored);
  4. Alexander polynomial (up to --alex-max crossings): the reduced matrix of
     the linearized Wirtinger relations, built with our signs, has determinant
     +-t^k times KnotInfo's Delta(t). The determinant check alone can't see
     signs or in/out mix-ups, since at t = -1 the relation is symmetric;
  5. colorings (up to --enum-max crossings): brute-force find_colorings counts
     for the dihedral quandle Z/3 and the Alexander quandle (Z/5, t=2) equal
     p^nullity of the same linear system mod p.

and for regions.region_graph on the same PD code:

  6. regions: crossings + 2 regions; boundaries equal to spherogram's
     Link.faces() read as cyclic sequences of PD edges (spherogram's run
     clockwise, ours counterclockwise); in every region #labels 1 has the
     parity of the number of sides; every label is 1 exactly when the diagram
     is alternating, per spherogram and per KnotInfo's alternating column;
  7. mirrors: switching every crossing negates every sign and keeps every
     region and label, and reflecting (a,b,c,d) -> (a,d,c,b) keeps the labels
     and reverses the boundaries; both flip ref_sign;
  8. Reidemeister sites: the minimal KnotInfo diagrams have no R1 or R2 site,
     and the R1, R1-or-R2 and R3 sites match spherogram's detectors.

Checks 6 and 8 run again on tangled diagrams: each knot up to --tangle-max
crossings gets --tangle-steps random crossing-increasing moves (spherogram's
backtrack), and then spherogram's R1/R2 simplification, after which no R1 or R2
site may remain.

Needs sympy, snappy and database_knotinfo (see requirements.txt). Run from TDLQdl/:
    .venv/Scripts/python check_knotinfo.py
"""

from __future__ import annotations
import argparse
import ast
import random
import sys
import time
from collections import Counter

import sympy as sp
from sympy.polys.matrices import DomainMatrix
import spherogram
from spherogram.links.simplify import has_reidemeister_I_or_II, possible_type_III_moves
from database_knotinfo import link_list

from quandle import Diagram, Quandle, find_colorings
from regions import (RegionGraph, region_graph, r1_sites, r2_sites, r3_sites,
                     switch_crossings, least_rotation, boundary_cycles)


def alexander_matrix(D: Diagram, t):
    """Rows = crossings, columns = arcs: the linearized Wirtinger relations
    out = t*in + (1-t)*over (sign +1) and in = t*out + (1-t)*over (sign -1).
    t may be an int or a sympy symbol; t = -1 gives the Fox matrix."""
    M = [[0] * D.n_arcs for _ in D.crossings]
    for r, (a_in, a_over, a_out, sign) in enumerate(D.crossings):
        src, dst = (a_in, a_out) if sign == 1 else (a_out, a_in)
        M[r][src] += t
        M[r][a_over] += 1 - t
        M[r][dst] -= 1
    return M


def reduced(M):
    return [row[:-1] for row in M[:-1]]


def bareiss_det(M) -> int:
    """Exact integer determinant (fraction-free Gaussian elimination)."""
    M = [row[:] for row in M]
    n = len(M)
    if n == 0:
        return 1
    sign, prev = 1, 1
    for k in range(n - 1):
        if M[k][k] == 0:
            swap = next((i for i in range(k + 1, n) if M[i][k] != 0), None)
            if swap is None:
                return 0
            M[k], M[swap] = M[swap], M[k]
            sign = -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * M[k][k] - M[i][k] * M[k][j]) // prev
        prev = M[k][k]
    return sign * M[-1][-1]


def nullity_mod_p(M, p: int) -> int:
    M = [[x % p for x in row] for row in M]
    rank, ncols = 0, len(M[0])
    for col in range(ncols):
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
        rank += 1
    return ncols - rank


T = sp.symbols("t")


def normalized_coeffs(expr):
    """Coefficients of a polynomial in t after dividing out the lowest power of
    t and fixing the overall sign, so +-t^k * Delta compares equal to Delta."""
    coeffs = sp.Poly(sp.expand(expr), T).all_coeffs()[::-1]    # constant term first
    while coeffs and coeffs[0] == 0:
        coeffs.pop(0)
    if coeffs and coeffs[0] < 0:
        coeffs = [-c for c in coeffs]
    return coeffs


def alexander_from_diagram(D: Diagram):
    dm = DomainMatrix.from_list_sympy(D.n_arcs - 1, D.n_arcs - 1,
                                      reduced(alexander_matrix(D, T)))
    return dm.domain.to_sympy(dm.det())


def spherogram_cycles(pd, faces) -> Counter:
    """spherogram faces as cyclic sequences of PD edge labels, clockwise. Corner
    (c, j) is the head of the face's edge at strand j of c, and spherogram keeps
    the PD's slots as strand indices."""
    return Counter(least_rotation(pd[cs.crossing.label][cs.strand_index] for cs in face)
                   for face in faces)


def region_checks(pd, D: Diagram, L) -> tuple[RegionGraph, list, dict]:
    """Checks 6 and 8 on one diagram, against spherogram's Link L of the same PD.
    Returns the region graph, its (R1, R2, R3) sites and {check: passed}."""
    G = region_graph(D)
    n, deg = len(pd), G.degree()
    sites = (r1_sites(G), r2_sites(G), r3_sites(G))
    sph_r1 = any(A in [B for B, _ in A.adjacent] for A in L.crossings)
    return G, sites, {
        "regions = crossings + 2": G.n_regions == n + 2 and deg.sum() == 4 * n,
        "regions vs spherogram": boundary_cycles(G, clockwise=True) == spherogram_cycles(pd, L.faces()),
        "label parity per region": all(G.label[b].sum() % 2 == len(b) % 2 for b in G.boundary),
        "all labels 1 iff alternating": bool(G.label.all()) == L.is_alternating(),
        "R1 sites vs spherogram": bool(sites[0]) == sph_r1,
        "R1/R2 sites vs spherogram": bool(sites[0] or sites[1]) == has_reidemeister_I_or_II(L),
        "R3 sites vs spherogram": (boundary_cycles(G, sites[2], clockwise=True)
                                   == spherogram_cycles(pd, possible_type_III_moves(L))),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--min-crossings", type=int, default=3)
    ap.add_argument("--max-crossings", type=int, default=13)
    ap.add_argument("--alex-max", type=int, default=10,
                    help="check the Alexander polynomial up to this many crossings")
    ap.add_argument("--enum-max", type=int, default=8,
                    help="brute-force coloring counts up to this many crossings")
    ap.add_argument("--tangle-max", type=int, default=11,
                    help="tangle the knots up to this many crossings")
    ap.add_argument("--tangle-steps", type=int, default=10,
                    help="random crossing-increasing moves per tangled knot")
    ap.add_argument("--seed", type=int, default=0,
                    help="each knot is tangled with random.seed(f'{seed}:{name}')")
    args = ap.parse_args()

    knots = [k for k in link_list()[1:] if k["pd_notation"]]
    knots = [k for k in knots
             if args.min_crossings <= int(k["crossing_number"]) <= args.max_crossings]
    Q3, Q5 = Quandle.dihedral(3), Quandle.alexander(5, 2)

    failures = []
    mirrored_positive = []
    checked = Counter()
    three_colorings = {}
    with_r3 = []
    tangled_sizes, stuck, stuck_with_r3 = [], 0, 0
    start = time.time()

    def record(name, results, prefix=""):
        for what, ok in results.items():
            checked[prefix + what] += 1
            if not ok:
                failures.append((name, prefix + what))

    def labels_by_edge(G):
        return dict(zip(G.segments.tolist(), G.label.tolist()))

    for k in knots:
        name, c = k["name"], int(k["crossing_number"])
        pd = ast.literal_eval(k["pd_notation"])
        D = Diagram.from_pd(pd)

        # 1. arcs
        if not (len(pd) == c == D.n_arcs):
            failures.append((name, "arcs", len(pd), D.n_arcs))
        checked["arcs"] += 1

        # 2. determinant
        det = abs(bareiss_det(reduced(alexander_matrix(D, -1))))
        if det != int(k["determinant"]):
            failures.append((name, "determinant", det, k["determinant"]))
        checked["determinant"] += 1

        # 3. signs, against spherogram and against KnotInfo's positive diagrams
        L = spherogram.Link(pd)
        sph = {x.label: x.sign for x in L.crossings}
        ours = {i: x[3] for i, x in enumerate(D.crossings)}
        if sph != ours:
            failures.append((name, "signs vs spherogram", ours, sph))
        checked["signs vs spherogram"] += 1
        if k["positive"] == "Y" and k["positive_pd_notation"]:
            P = Diagram.from_pd(ast.literal_eval(k["positive_pd_notation"]))
            signs = {x[3] for x in P.crossings}
            if signs == {1}:
                checked["positive_pd all +1"] += 1
            elif signs == {-1}:
                # KnotInfo writes its 12-crossing positive_pd_notation clockwise
                # (all 137 come out all -1; reversing (a,b,c,d) -> (a,d,c,b)
                # makes them all +1). A mirror is fine; mixed signs are not.
                checked["positive_pd all -1 (mirrored)"] += 1
                mirrored_positive.append(c)
            else:
                failures.append((name, "positive_pd has mixed signs", P.crossings))

        # 4. Alexander polynomial
        if c <= args.alex_max:
            ours_alex = normalized_coeffs(alexander_from_diagram(D))
            ki_alex = normalized_coeffs(sp.sympify(k["alexander_polynomial"].replace("^", "**"),
                                                   locals={"t": T}))
            if ours_alex != ki_alex:
                failures.append((name, "alexander", ours_alex, ki_alex))
            checked["alexander"] += 1

        # 5. brute-force coloring counts vs linear algebra mod p
        if c <= args.enum_max:
            for Q, p, t in ((Q3, 3, -1), (Q5, 5, 2)):
                if p ** c > 200_000:
                    continue
                count = len(find_colorings(D, Q))
                predicted = p ** nullity_mod_p(alexander_matrix(D, t), p)
                if count != predicted:
                    failures.append((name, f"colorings (Z/{p}, t={t})", count, predicted))
                checked[f"colorings (Z/{p}, t={t})"] += 1
                if p == 3:
                    three_colorings[name] = count
        elif name == "9_35":
            three_colorings[name] = 3 ** nullity_mod_p(alexander_matrix(D, -1), 3)

        # 6, 8. region graph, and Reidemeister sites, against spherogram
        G, (r1, r2, r3), results = region_checks(pd, D, L)
        results["minimal: no R1 or R2 site"] = not (r1 or r2)
        results["all labels 1 iff KnotInfo alternating"] = bool(G.label.all()) == (k["alternating"] == "Y")
        record(name, results)
        if r3:
            with_r3.append(c)

        # 7. mirrors: switched in the same projection, and reflected in the plane
        S = switch_crossings(D)
        R = Diagram.from_pd([(x[0], x[3], x[2], x[1]) for x in pd])
        GS, GR = region_graph(S), region_graph(R)
        record(name, {
            "mirrors: signs negated": all([x[3] for x in M.crossings] == [-x[3] for x in D.crossings]
                                          for M in (S, R)),
            "mirrors: labels unchanged": labels_by_edge(GS) == labels_by_edge(GR) == labels_by_edge(G),
            "mirror (switch): same regions": boundary_cycles(GS) == boundary_cycles(G),
            "mirror (reflect): regions reversed": boundary_cycles(GR) == boundary_cycles(G, clockwise=True),
            "mirrors: ref_sign flips": GS.ref_sign == GR.ref_sign == -G.ref_sign,
        })

        # 6, 8 again on a tangled diagram, before and after R1/R2 simplification
        if c <= args.tangle_max:
            random.seed(f"{args.seed}:{name}")
            K = spherogram.Link(pd)
            K.backtrack(args.tangle_steps)
            tpd = K.PD_code()
            tangled_sizes.append(len(tpd))
            _, _, results = region_checks(tpd, Diagram.from_pd(tpd), spherogram.Link(tpd))
            record(name, results, "tangled: ")
            K.simplify("basic")
            tpd = K.PD_code()
            _, (t1, t2, t3), results = region_checks(tpd, Diagram.from_pd(tpd), spherogram.Link(tpd))
            results["no R1 or R2 site left"] = not (t1 or t2)
            record(name, results, "R1/R2-simplified: ")
            if len(tpd) > c:
                stuck += 1
                stuck_with_r3 += bool(t3)

    by_crossings = Counter(int(k["crossing_number"]) for k in knots)
    print(f"{len(knots)} KnotInfo knots, crossings {min(by_crossings)}..{max(by_crossings)}, "
          f"{time.time() - start:.1f}s")
    for what, n in checked.items():
        print(f"  {what:50s} checked on {n:5d} knots")
    if mirrored_positive:
        print(f"  note: KnotInfo positive_pd_notation is mirrored for "
              f"{dict(Counter(mirrored_positive))} (crossings: count)")
    print(f"  KnotInfo diagrams with an R3 triangle, by crossings: {dict(sorted(Counter(with_r3).items()))}")
    if tangled_sizes:
        print(f"  tangled {len(tangled_sizes)} knots with {args.tangle_steps} moves each "
              f"({min(tangled_sizes)}..{max(tangled_sizes)} crossings); after R1/R2 "
              f"simplification {stuck} are still above their crossing number "
              f"({stuck_with_r3} of them with an R3 triangle)")
    if "9_35" in three_colorings:
        print(f"  9_35 = P(3,3,3): {three_colorings['9_35']} three-colorings (expected 27)")
        if three_colorings["9_35"] != 27:
            failures.append(("9_35", "three-colorings", three_colorings["9_35"], 27))

    if failures:
        print(f"\n{len(failures)} FAILURES, first 10:")
        for f in failures[:10]:
            print("  ", f)
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
