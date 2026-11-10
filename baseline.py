"""
baseline.py

Tangle KnotInfo's minimal diagrams with untangle.tangle, simplify them with
the baseline strategies S1 (R1/R2 only) and S2 (R1/R2, and R3 searches when
stuck), and, for reference, with spherogram's simplify('level') and
simplify('global') on the same tangled diagram. Writes one JSON line per
tangle (to data/, git-ignored) and prints how many reach the crossing number.

Each tangle carries a random coloring by --quandle, non-constant when there is
one. For each tangle it checks:

  1. the record: the tangle moves take the minimal diagram to the tangled one,
     and the untangle moves, all R1-, R2- or R3, take it back exactly, PD code
     and coloring included;
  2. S1 and S2: never below the crossing number, S2 at most S1, no R1 or R2
     site left, their moves replay to their result, the colorings carried are
     colorings, and the determinant and the coloring counts of three Alexander
     quandles (check_moves.invariants) are those of the minimal diagram, for
     the tangled diagram too;
  3. the certificate: wherever S2 ends "certified", spherogram finds no R1 or
     R2 site, and its simplify('level'), random R3 moves with R1/R2 whenever
     possible, removes nothing.

--show NAME prints the tangles of one knot in the data files in detail, and
--summary prints the summary of several data files together, such as the
--shard runs of a long job.

Needs the venv (see requirements.txt). Run from TDLQdl/:
    .venv/Scripts/python baseline.py
"""

from __future__ import annotations
import argparse
import ast
import glob
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict

import spherogram
from spherogram.links.simplify import has_reidemeister_I_or_II
from database_knotinfo import link_list

from quandle import Diagram, Quandle
from regions import region_graph, r1_sites, r2_sites, r3_sites
from moves import Move, apply, segment_coloring, is_coloring
from untangle import tangle, replay, removal, simplify_r12, simplify_r3
from check_moves import random_coloring, invariants


def move_row(m: Move) -> list:
    return [m.kind, m.region, m.i, m.j, m.sign]


def color_rows(colors) -> list:
    return sorted(colors.items())


def profile(pd, moves) -> list:
    """The number of crossings after each move."""
    sizes = [len(pd)]
    for m in moves:
        pd = apply(pd, m)[0]
        sizes.append(len(pd))
    return sizes


def sph_crossings(pd, mode: str) -> int:
    L = spherogram.Link(pd)
    L.simplify(mode)
    return len(L.crossings)


def one_tangle(name, c, pd, D, base, tag, args, p, t, Q):
    """Tangle one knot, simplify the tangle, and check it all; returns the
    JSON record and {check: passed}."""
    rng = random.Random(tag)
    colors = segment_coloring(D, random_coloring(D, p, t, rng))
    T = tangle(pd, args.steps, rng, colors, Q, args.p1, args.p2)
    S1 = simplify_r12(T.end, T.end_colors, Q)
    S2 = simplify_r3(T.end, T.end_colors, Q, args.r3_budget)
    random.seed(tag)
    sph = {mode: sph_crossings(T.end, mode) for mode in ("level", "global")}
    # from where S2 stopped above the minimum, does spherogram's global get further?
    if len(S2.pd) > c:
        sph["global from S2"] = sph_crossings(S2.pd, "global")

    results = {
        "record: tangle moves give the tangled diagram":
            replay(pd, T.moves, colors, Q) == (T.end, T.end_colors),
        "record: untangle is R1-, R2-, R3 only":
            all(m.kind in ("R1-", "R2-", "R3") for m in T.untangle),
        "record: untangle gives back the minimal diagram and coloring":
            replay(T.end, T.untangle, T.end_colors, Q) == (pd, colors),
        **simplify_checks(T.end, T.end_colors, c, base, S1, S2, Q),
    }
    rec = {
        "name": name, "crossing_number": c, "seed": tag, "steps": args.steps,
        "p1": args.p1, "p2": args.p2, "quandle": [p, t],
        "minimal": {"pd": pd, "colors": color_rows(colors)},
        "tangled": {"pd": T.end, "colors": color_rows(T.end_colors)},
        "tangle": [move_row(m) for m in T.moves],
        "untangle": [move_row(m) for m in T.untangle],
        **simplified_rows(S1, S2, sph),
    }
    return rec, results


def simplify_checks(end, end_colors, c, base, S1, S2, Q) -> dict:
    """{check: passed} for S1 and S2 run on the tangled diagram end of a knot
    with crossing number c and check_moves.invariants base. The crossingless
    unknot [] has no Diagram, so it counts with the invariants of a kink."""
    inv = lambda P: invariants(Diagram.from_pd(P or [(1, 1, 2, 2)]))
    results = {
        "S1/S2: never below the crossing number": min(len(S1.pd), len(S2.pd)) >= c,
        "S1/S2: S2 at most S1": len(S2.pd) <= len(S1.pd),
        "S1/S2: no R1 or R2 site left": removal(S1.pd) is None and removal(S2.pd) is None,
        "S1/S2: moves replay to the result":
            all(replay(end, S.moves, end_colors, Q) == (S.pd, S.colors) for S in (S1, S2)),
        "S1/S2: colorings carried over": all(is_coloring(S.pd, S.colors, Q) for S in (S1, S2)),
        "invariants: tangled, S1 and S2 same as minimal":
            all(inv(P) == base for P in (end, S1.pd, S2.pd)),
    }
    if S2.status == "certified" and S2.pd:
        L = spherogram.Link(S2.pd)
        results["certificate: spherogram finds no R1 or R2 site"] = not has_reidemeister_I_or_II(L)
        results["certificate: spherogram level removes nothing"] = \
            sph_crossings(S2.pd, "level") == len(S2.pd)
    return results


def simplified_rows(S1, S2, sph) -> dict:
    """The S1, S2 and spherogram fields of a JSON record."""
    return {
        "S1": {"pd": S1.pd, "colors": color_rows(S1.colors),
               "moves": [move_row(m) for m in S1.moves], "status": S1.status},
        "S2": {"pd": S2.pd, "colors": color_rows(S2.colors),
               "moves": [move_row(m) for m in S2.moves], "status": S2.status,
               "r3_states": S2.r3_states, "largest_search": S2.largest_search},
        "spherogram": sph,
    }


def run(args) -> int:
    p, t = (int(v) for v in args.quandle.split(","))
    Q = Quandle.alexander(p, t)
    knots = [k for k in link_list()[1:] if k["pd_notation"]
             and args.min_crossings <= int(k["crossing_number"]) <= args.max_crossings]
    shard, shards = (int(v) for v in args.shard.split("/"))
    knots = knots[shard::shards]
    out = args.out or (f"data/baseline_seed{args.seed}_steps{args.steps}"
                       f"_c{args.min_crossings}-{args.max_crossings}"
                       + (f"_shard{shard}of{shards}" if shards > 1 else "") + ".jsonl")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    failures, checked = [], Counter()
    rows = []
    start = time.time()

    def record(where, results):
        for what, ok in results.items():
            checked[what] += 1
            if not ok:
                failures.append((*where, what))

    with open(out, "w") as f:
        for k in knots:
            name, c = k["name"], int(k["crossing_number"])
            pd = [tuple(x) for x in ast.literal_eval(k["pd_notation"])]
            D = Diagram.from_pd(pd)
            base = invariants(D)
            for n in range(args.per_knot):
                tag = f"{args.seed}:{name}:{n}"
                try:
                    rec, results = one_tangle(name, c, pd, D, base, tag, args, p, t, Q)
                except Exception as exc:
                    record((tag, repr(exc)), {"raised": False})
                    continue
                record((tag,), results)
                f.write(json.dumps(rec) + "\n")
                rows.append(rec)

    if rows:
        summarize(rows, args.examples)
    print(f"\n  wrote {len(rows)} tangles to {out}, {time.time() - start:.1f}s")
    for what, n in checked.items():
        print(f"  {what:62s} checked {n:6d} times")
    if failures:
        print(f"\n{len(failures)} FAILURES, first 10:")
        for x in failures[:10]:
            print("  ", x)
        return 1
    print("\nall checks passed")
    return 0


def summarize(rows, examples: int) -> None:
    by_c = defaultdict(list)
    for r in rows:
        by_c[r["crossing_number"]].append(r)
    values = lambda key: "/".join(sorted({str(key(r)) for r in rows}))
    print(f"{len(rows)} tangles of KnotInfo knots, {values(lambda r: r['steps'])} steps "
          f"(p1 = {values(lambda r: r['p1'])}, p2 = {values(lambda r: r['p2'])}), "
          f"seed {values(lambda r: r['seed'].split(':')[0])}")
    print("  tangled: mean/max crossings. S1, S2, level, global: % reaching the crossing number "
          "(level, global: spherogram's).\n  certified, budget: S2's tangles stuck above it, by status.\n")
    print(f"  {'crossings':>9}  {'tangles':>7}  {'tangled':>9}  {'S1':>6}  {'S2':>6}  {'level':>6}  "
          f"{'global':>6}  {'certified':>9}  {'budget':>6}")

    def line(label, rs):
        c = lambda r: r["crossing_number"]
        pct = lambda ok: f"{100 * sum(map(ok, rs)) / len(rs):5.1f}%"
        sizes = [len(r["tangled"]["pd"]) for r in rs]
        stuck = [r for r in rs if len(r["S2"]["pd"]) > c(r)]
        print(f"  {label:>9}  {len(rs):7d}  {f'{sum(sizes) / len(rs):.1f}/{max(sizes)}':>9}  "
              f"{pct(lambda r: len(r['S1']['pd']) == c(r))}  "
              f"{pct(lambda r: len(r['S2']['pd']) == c(r))}  "
              f"{pct(lambda r: r['spherogram']['level'] == c(r))}  "
              f"{pct(lambda r: r['spherogram']['global'] == c(r))}  "
              f"{sum(r['S2']['status'] == 'certified' for r in stuck):9d}  "
              f"{sum(r['S2']['status'] == 'budget' for r in stuck):6d}")

    for c in sorted(by_c):
        line(str(c), by_c[c])
    line("all", rows)

    c = lambda r: r["crossing_number"]
    s1_stuck = [r for r in rows if len(r["S1"]["pd"]) > c(r)]
    s2_stuck = [r for r in rows if len(r["S2"]["pd"]) > c(r)]
    print(f"\n  S1 stuck above the crossing number: {len(s1_stuck)}, by excess "
          f"{dict(sorted(Counter(len(r['S1']['pd']) - c(r) for r in s1_stuck).items()))}; "
          f"with an R3 triangle: "
          f"{sum(bool(r3_sites(region_graph(Diagram.from_pd(r['S1']['pd'])))) for r in s1_stuck)}")
    print(f"  S2 stuck above the crossing number: {len(s2_stuck)}, by excess "
          f"{dict(sorted(Counter(len(r['S2']['pd']) - c(r) for r in s2_stuck).items()))}; "
          f"spherogram's global from there reaches the crossing number in "
          f"{sum(r['spherogram']['global from S2'] == c(r) for r in s2_stuck)}, "
          f"gets lower in {sum(r['spherogram']['global from S2'] < len(r['S2']['pd']) for r in s2_stuck)}")
    done = [r for r in rows if len(r["S2"]["pd"]) == c(r)]
    if done:
        print(f"  moves, where S2 reaches the crossing number: tangle {mean(done, 'tangle'):.1f}, "
              f"its untangle {mean(done, 'untangle'):.1f}, S2 {sum(len(r['S2']['moves']) for r in done) / len(done):.1f} "
              f"(of them R3: {sum(sum(m[0] == 'R3' for m in r['S2']['moves']) for r in done) / len(done):.1f})")
    print(f"  R3 searches: largest {max(r['S2']['largest_search'] for r in rows)} diagrams, "
          f"total {sum(r['S2']['r3_states'] for r in rows)}")
    if s2_stuck:
        print(f"\n  the {min(examples, len(s2_stuck))} smallest S2-stuck diagrams "
              f"(name: crossing number, tangled, S1, S2 status, spherogram level/global/global from S2):")
        for r in sorted(s2_stuck, key=lambda r: (len(r["S2"]["pd"]), c(r), r["name"]))[:examples]:
            s = r["spherogram"]
            print(f"    {r['seed']:>18s}: {c(r)}, {len(r['tangled']['pd'])}, {len(r['S1']['pd'])}, "
                  f"{len(r['S2']['pd'])} {r['S2']['status']}, {s['level']}/{s['global']}/{s['global from S2']}")


def mean(rows, key) -> float:
    return sum(len(r[key]) for r in rows) / len(rows)


def load(files) -> list:
    rows = []
    for path in files:
        with open(path) as f:
            rows += [json.loads(line) for line in f]
    return rows


def show(args) -> int:
    files = args.data or sorted(glob.glob("data/*.jsonl"))
    found = 0
    for path in files:
        for r in load([path]):
            if r["name"] == args.show:
                found += 1
                describe(r, path)
    if not found:
        print(f"no tangles of {args.show} in {files}")
        return 1
    return 0


def describe(r, path) -> None:
    moves = lambda rows: [Move(*row) for row in rows]
    c, end = r["crossing_number"], [tuple(x) for x in r["tangled"]["pd"]]
    # records loaded by advisor_data.py come without the moves that tangled them
    recorded = r["tangle"] is not None
    how = f"{r['steps']} steps" if recorded else f"{len(end)} crossings, no recorded tangle"
    print(f"{r['name']} ({c} crossings), tangle {r['seed']}, {how}, from {path}")
    if recorded:
        print(f"  tangle:   {' '.join(str(m) for m in moves(r['tangle']))}")
        print(f"            crossings {' '.join(map(str, profile(r['minimal']['pd'], moves(r['tangle']))))}")
        print(f"  untangle: {' '.join(str(m) for m in moves(r['untangle']))}")
        print(f"            crossings {' '.join(map(str, profile(end, moves(r['untangle']))))}")
    for s in ("S1", "S2"):
        S = r[s]
        extra = (f", R3 searches visited {S['r3_states']} diagrams, largest {S['largest_search']}"
                 if s == "S2" else "")
        print(f"  {s}: {' '.join(str(m) for m in moves(S['moves']))}")
        print(f"      crossings {' '.join(map(str, profile(end, moves(S['moves']))))}, "
              f"status {S['status']}{extra}")
    print(f"  spherogram simplify: {r['spherogram']}")
    stop = [tuple(x) for x in r["S2"]["pd"]]
    if stop:
        G = region_graph(Diagram.from_pd(stop))
        print(f"  where S2 stopped, {len(stop)} crossings: regions as their labels, counterclockwise: "
              f"{sorted((''.join(map(str, G.label[b])) for b in G.boundary), key=lambda s: (len(s), s))}")
        print(f"    sites R1/R2/R3: {len(r1_sites(G))}/{len(r2_sites(G))}/{len(r3_sites(G))}, "
              f"ref_sign {G.ref_sign:+d}")
        print(f"    PD (in SnapPy: spherogram.Link(PD).view()): {stop}")
    print()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--min-crossings", type=int, default=3)
    ap.add_argument("--max-crossings", type=int, default=11)
    ap.add_argument("--steps", type=int, default=10, help="tangle moves per knot")
    ap.add_argument("--per-knot", type=int, default=1, help="tangles per knot")
    ap.add_argument("--seed", type=int, default=0,
                    help="tangle k of a knot uses random.Random(f'{seed}:{name}:{k}')")
    ap.add_argument("--p1", type=float, default=.3, help="probability of an R1+ step")
    ap.add_argument("--p2", type=float, default=.3, help="probability of an R2+ step")
    ap.add_argument("--quandle", default="3,-1",
                    help="p,t: the Alexander quandle Z/p, x*y = t x + (1-t) y, of the coloring")
    ap.add_argument("--r3-budget", type=int, default=5000,
                    help="most diagrams one R3 search of S2 visits")
    ap.add_argument("--shard", default="0/1", metavar="K/N",
                    help="only every N-th knot, starting from the K-th, to split long runs")
    ap.add_argument("--examples", type=int, default=10, help="smallest stuck tangles listed")
    ap.add_argument("--out", help="JSONL file to write (default: data/baseline_<args>.jsonl)")
    ap.add_argument("--show", metavar="NAME", help="print the tangles of this knot in the data files")
    ap.add_argument("--summary", action="store_true",
                    help="print the summary of the tangles in the data files, together")
    ap.add_argument("--data", nargs="*",
                    help="JSONL files for --show and --summary (default: data/*.jsonl)")
    args = ap.parse_args()
    if args.summary:
        summarize(load(args.data or sorted(glob.glob("data/*.jsonl"))), args.examples)
        return 0
    return show(args) if args.show else run(args)


if __name__ == "__main__":
    sys.exit(main())
