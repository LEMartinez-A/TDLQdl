"""
atlas.py

Exact atlases of small diagrams (exact_bfs.py) of KnotInfo knots: every
diagram that Reidemeister moves reach from the knot's minimal diagram without
going over a crossing cap, with its distance d to a minimal diagram, its
distance dm without ever adding crossings, the least maximum b along a path,
its class (monotone, plateau or climb) and its optimal first moves. Writes
data/atlas/<knot>_cap<N>.jsonl.gz, one line per diagram, and
<knot>_cap<N>.summary.json.

Default knots and caps: 0_1 5, 3_1 7, 4_1 7, 5_1 8, 5_2 8, and 6_2 9, which
must hold example B of untangle.py (7 crossings, no R1, R2 or R3 site) as a
diagram that has to climb. Each also runs at cap - 1, to see what the cap
limits.

A search stops after --time-limit seconds of exploring, saves its graph to
data/atlas/<knot>_cap<N>.graph.pkl and exits with code 3; the same command
continues it. So every run fits in the foreground.

Checks, on every state or on --sample of them (exit code 1 on any failure):
  1. exact_bfs: check_labels on every state and move; check_paths and
     check_keys; check_tangles with --tangles tangles; compare_caps against
     cap - 1;
  2. invariants: check_moves.invariants (the determinant and the coloring
     counts of three Alexander quandles) of each state are the minimal
     diagram's;
  3. S1 and S2 (untangle.py), on every state under the cap (or --sample of
     them) and on --top-sample at it: never below the crossing number, S2 at most S1,
     their moves never add crossings so they take at least dm, the diagram
     where S2 ends with a plateau certificate above the crossing number has
     dm None, and dm None means S2 ends above the crossing number;
  4. spherogram: where dm is None, simplify('level'), which never adds
     crossings, doesn't reach the crossing number either;
  5. for 6_2 with a cap of 8 or more, example B is in the atlas, in class
     climb.

--summary prints the tables of every summary file, checks that atlases of
different knots share no diagram, and runs the aliasing test of exact_bfs
on the default atlases pooled (data/atlas/aliasing.json). --show NAME prints
the smallest diagrams of each class of one atlas, with their PD codes for
SnapPy and a shortest path.

Needs the venv (see requirements.txt). Run from TDLQdl/:
    .venv/Scripts/python -B atlas.py --knots 3_1
"""

from __future__ import annotations
import argparse
import glob
import gzip
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict

from quandle import Diagram
from moves import CROSSING_CHANGE
from untangle import simplify_r12, simplify_r3
from check_moves import invariants
from baseline import move_row, sph_crossings
from advisor_data import KnotInfo
import exact_bfs as X

DEFAULT_CAPS = {"0_1": 5, "3_1": 7, "4_1": 7, "5_1": 8, "5_2": 8, "6_2": 9}
EXAMPLE_B = [(26, 8, 2, 9), (4, 12, 5, 10), (6, 25, 7, 1), (7, 2, 8, 3), (27, 4, 10, 3),
             (12, 6, 1, 5), (9, 25, 27, 26)]        # 6_2, from untangle.py
INCOMPLETE = 3


def paths(out, name, cap):
    base = os.path.join(out, f"{name}_cap{cap}")
    return base + ".graph.pkl", base + ".jsonl.gz", base + ".summary.json"


def start_of(name, ki):
    return [] if name == "0_1" else ki.pd(name)


def build(name, cap, start, out, time_limit):
    """The finished graph, or None after saving a search that ran out of time."""
    gpath = paths(out, name, cap)[0]
    g = X.load(gpath) if os.path.exists(gpath) else None
    if g is not None and g.done:
        return g
    t = time.time()
    before = 0 if g is None else len(g.adj)
    g = X.explore(start, cap, g, time_limit=time_limit)
    X.save(g, gpath)
    print(f"  {name} cap {cap}: expanded {len(g.adj) - before} states in {time.time() - t:.0f}s, "
          f"{len(g.adj)}/{g.n} so far" + ("" if g.done else ", not finished"))
    return g if g.done else None


def analyze(name, cap, g, out, args, lower=None):
    """Label, check and write one atlas; returns its summary."""
    t0 = time.time()
    lab = X.labels(g)
    rng = random.Random(f"{args.seed}:{name}:{cap}")
    everyone = range(g.n)
    sample = sorted(rng.sample(everyone, args.sample)) if g.n > args.sample else list(everyone)
    checked, failures = Counter(), []

    def record(results, where=""):
        for what, ok in results.items():
            checked[what] += 1
            if not ok:
                failures.append((name, cap, where, what))

    record(X.check_labels(g, lab))
    record(X.check_paths(g, lab, sample))
    record(X.check_keys(g, sample, rng))
    tangled, kept = X.check_tangles(g, lab, args.tangles, f"{args.seed}:{name}")
    record(tangled)
    record({"tangles: at least a fifth of them stay under the cap": kept >= args.tangles // 5})
    caps = None
    if lower is not None:
        checks, caps = X.compare_caps(lower[0], lower[1], g, lab)
        record(checks)

    base = invariants(Diagram.from_pd(g.start or [(1, 1, 2, 2)]))
    record({"invariants: those of the minimal diagram":
            all(invariants(Diagram.from_pd(g.pd(i))) == base for i in sample if g.level[i] > 0)})

    # S1 and S2 on every state under the cap (up to --sample of them), and on
    # --top-sample at it
    top = [i for i in everyone if g.level[i] == cap and lab.d[i] > 0]
    under = [i for i in everyone if g.level[i] < cap and lab.d[i] > 0]
    pick = lambda xs, k: sorted(rng.sample(xs, k)) if len(xs) > k else xs
    tried = pick(under, args.sample) + pick(top, args.top_sample)
    s12 = {}
    c = lab.c_star
    for i in tried:
        pd = g.pd(i)
        S1, S2 = simplify_r12(pd), simplify_r3(pd)
        s12[i] = ([len(S1.pd), len(S1.moves)], [len(S2.pd), S2.status, len(S2.moves)])
        dm = lab.dm[i]
        end = g.index.get(X.key_of(S2.pd))      # S2 never adds crossings, so its end is in the atlas
        record({
            "S1/S2: never below the crossing number": min(len(S1.pd), len(S2.pd)) >= c,
            "S1/S2: S2 at most S1": len(S2.pd) <= len(S1.pd),
            "S1/S2: reaching the crossing number takes at least dm moves":
                all(len(S.pd) > c or (dm is not None and len(S.moves) >= dm) for S in (S1, S2)),
            "S1/S2: where S2 ends with a plateau certificate, dm is None":
                end is not None and (S2.status != "certified" or len(S2.pd) == c or lab.dm[end] is None),
            "S1/S2: dm None means S2 ends above the crossing number": dm is not None or len(S2.pd) > c,
        }, str(i))

    # spherogram's level never adds crossings either; global may
    stuck = [i for i in everyone if lab.dm[i] is None]
    sph_global = 0
    for i in stuck:
        pd = g.pd(i)
        random.seed(f"{args.seed}:{name}:{i}")
        record({"spherogram: where dm is None, level doesn't reach the crossing number":
                sph_crossings(pd, "level") > c}, str(i))
        random.seed(f"{args.seed}:{name}:{i}")
        sph_global += sph_crossings(pd, "global") == c

    if name == "6_2" and cap >= 8:      # B has no R1, R2 or R3 site, so it must reach 8 first
        i = g.index.get(X.key_of(EXAMPLE_B))
        record({"example B: in the atlas, and it has to climb":
                i is not None and X.classify(g.level[i], lab.dm[i], lab.b[i]) == "climb"})

    nbrs = [set(a) for a in g.adj]
    no_reverse = sum(u not in nbrs[v] for u in everyone for v in g.adj[u])

    _, jpath, spath = paths(args.out, name, cap)
    with gzip.open(jpath, "wt", encoding="utf-8") as f:
        for i in everyone:
            S = s12.get(i)
            f.write(json.dumps({
                "id": i, "pd": [list(x) for x in g.pd(i)], "c": g.level[i], "d": lab.d[i],
                "dm": lab.dm[i], "b": lab.b[i], "class": X.classify(g.level[i], lab.dm[i], lab.b[i]),
                "opt": [move_row(m) for m in X.optimal_moves(g, lab, i)],
                "S1": S[0] if S else None, "S2": S[1] if S else None}) + "\n")

    by_level = defaultdict(lambda: Counter())
    for i, (a, b) in s12.items():
        row = by_level[g.level[i]]
        row["tried"] += 1
        row["S1_reaches"] += a[0] == c
        row["S2_reaches"] += b[0] == c
        row["S2_certified_above"] += b[1] == "certified" and b[0] > c
        row["monotone_but_S2_stuck"] += lab.dm[i] is not None and b[0] > c
        if b[0] == c:
            row["S2_moves"] += b[2]
            row["S2_optimal_moves"] += lab.d[i]
            row["S2_monotone_optimal_moves"] += lab.dm[i]
    summary = {
        "knot": name, "cap": cap, "c_star": c, "states": g.n, "minimal_diagrams": len(lab.goals),
        "moves": sum(len(a) for a in g.adj), "moves_without_reverse": no_reverse,
        "levels": X.level_table(g, lab), "s12": {k: dict(v) for k, v in sorted(by_level.items())},
        "spherogram_global_solves_stuck": [sph_global, len(stuck)], "caps": caps,
        "tangles_kept": kept, "checked": dict(checked), "failures": failures[:20],
        "passed": not failures, "seconds": round(time.time() - t0, 1)}
    with open(spath, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    return summary, lab


def print_summary(s) -> None:
    print(f"\n{s['knot']} up to {s['cap']} crossings: {s['states']} diagrams, {s['moves']} moves "
          f"({s['moves_without_reverse']} without a reverse), {s['minimal_diagrams']} minimal; "
          f"{s['seconds']}s")
    print("  crossings  diagrams  monotone  plateau  climb (most)   mean d  max d")
    for r in s["levels"]:
        print(f"  {r['crossings']:9d} {r['states']:9d} {r['monotone']:9d} {r['plateau']:8d} "
              f"{r['climb']:6d} ({r['most_climb']})  {r['d_sum'] / r['states']:7.2f} {r['d_max']:6d}")
    print("  crossings  tried  S1 reaches  S2 reaches  S2 moves / d  / dm  monotone but S2 stuck")
    for c, r in s["s12"].items():
        ratio = lambda k: (r["S2_moves"] / r[k]) if r.get(k) else float("nan")
        print(f"  {c:>9} {r['tried']:6d} {r.get('S1_reaches', 0):11d} {r.get('S2_reaches', 0):11d} "
              f"{ratio('S2_optimal_moves'):13.2f} {ratio('S2_monotone_optimal_moves'):5.2f} "
              f"{r.get('monotone_but_S2_stuck', 0):8d}")
    g, n = s["spherogram_global_solves_stuck"]
    if n:
        print(f"  spherogram global solves {g} of the {n} diagrams with no way down without climbing")
    if s["caps"]:
        k = s["caps"]
        print(f"  against cap {s['cap'] - 1}: {k['common']} diagrams in both, {k['only_with_larger_cap']} "
              f"under it only with the larger cap, d smaller for {k['d_shrinks']}")


def run(args) -> int:
    os.makedirs(args.out, exist_ok=True)
    ki = KnotInfo()
    caps = dict(DEFAULT_CAPS)
    caps.update({k: int(v) for k, v in (x.split("=") for x in args.cap)})
    code = 0
    for name in args.knots.split(","):
        start, cap = start_of(name, ki), caps[name]
        lower = None
        for N in ([cap - 1] if args.lower else []) + [cap]:
            spath = paths(args.out, name, N)[2]
            if os.path.exists(spath) and not args.redo:
                s = json.load(open(spath, encoding="utf-8"))
                print_summary(s)
                code |= 0 if s["passed"] else 1
                if N < cap:
                    g = X.load(paths(args.out, name, N)[0])
                    lower = (g, X.labels(g))
                continue
            g = build(name, N, start, args.out, args.time_limit)
            if g is None:
                print(f"\n{name} cap {N} not finished: run the same command again to continue")
                return INCOMPLETE
            s, lab = analyze(name, N, g, args.out, args, lower)
            print_summary(s)
            for what, n in s["checked"].items():
                print(f"    {what:84s} checked {n:7d} times")
            if s["failures"]:
                print(f"  FAILURES: {s['failures']}")
                code = 1
            lower = (g, lab)
    print("\nall checks passed" if code == 0 else "\nSOME CHECKS FAILED")
    return code


def summary(args) -> int:
    files = sorted(glob.glob(os.path.join(args.out, "*.summary.json")))
    code = 0
    for f in files:
        s = json.load(open(f, encoding="utf-8"))
        print_summary(s)
        code |= 0 if s["passed"] else 1
    # the default atlases: no diagram in two of them, and the aliasing test
    caps = dict(DEFAULT_CAPS)
    caps.update({k: int(v) for k, v in (x.split("=") for x in args.cap)})
    atlases = {}
    for name in args.knots.split(","):
        gpath = paths(args.out, name, caps[name])[0]
        if os.path.exists(gpath):
            g = X.load(gpath)
            atlases[name] = (g, X.labels(g))
    names = list(atlases)
    shared = [(a, b) for k, a in enumerate(names) for b in names[k + 1:]
              if set(atlases[a][0].keys) & set(atlases[b][0].keys)]
    print(f"\natlases of different knots sharing a diagram: {shared or 'none'}")
    code |= 1 if shared else 0
    t = time.time()
    inp = X.aliasing_input(atlases)
    result = {"pooled": X.aliasing(inp)}
    for name in names:
        keep = [x for x, (n, _) in enumerate(inp.states) if n == name]
        sub = X.AliasingInput([inp.states[x] for x in keep], {s: [inp.classes[s][x] for x in keep] for s in X.SCHEMES},
                              {s: {} for s in inp.value_groups})
        result[name] = {s: {k: v for k, v in r.items() if not k.startswith("value")}
                        for s, r in X.aliasing(sub).items()}
    with open(os.path.join(args.out, "aliasing.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"\naliasing on {len(inp.states)} states of {', '.join(f'{n} (cap {caps[n]})' for n in names)}, "
          f"{time.time() - t:.0f}s")
    print("  scheme       classes  pooled                       " + "  ".join(f"{n:>5s}" for n in names))
    for s in X.SCHEMES:
        r = result["pooled"][s]
        verdict = "a ranking works" if r["feasible"] else f"none works, {r['pending']} pending"
        extra = (f"  value: {r['value_groups_mixed']}/{r['value_groups']} readouts with several d"
                 if "value_groups" in r else "")
        print(f"  {s:11s} {r['classes']:8d}  {verdict:28s} "
              + "  ".join(f"{'yes' if result[n][s]['feasible'] else 'no':>5s}" for n in names) + extra)
    print("\nall checks passed" if code == 0 else "\nSOME CHECKS FAILED")
    return code


def show(args) -> int:
    name = args.show
    caps = dict(DEFAULT_CAPS)
    caps.update({k: int(v) for k, v in (x.split("=") for x in args.cap)})
    cap = caps[name]
    gpath, jpath, spath = paths(args.out, name, cap)
    g = X.load(gpath)
    lab = X.labels(g)
    print_summary(json.load(open(spath, encoding="utf-8")))
    rows = [json.loads(line) for line in gzip.open(jpath, "rt", encoding="utf-8")]

    def detail(r):
        moves, states = X.shortest_path(g, lab, r["id"])
        profile = [r["c"]] + [g.level[j] for j in states]
        print(f"    {r['c']} crossings, d = {r['d']}, dm = {r['dm']}, b = {r['b']}, S1 {r['S1']}, S2 {r['S2']}")
        print(f"    PD {r['pd']}")
        print(f"    shortest path: {' '.join(map(str, moves))}  (crossings {' '.join(map(str, profile))})")

    for cls in ("climb", "plateau"):
        xs = sorted((r for r in rows if r["class"] == cls), key=lambda r: (r["c"], -r["b"], r["id"]))
        print(f"\n  {cls}: {len(xs)} diagrams" + (", the smallest:" if xs else ""))
        for r in xs[:args.examples]:
            detail(r)
    xs = sorted((r for r in rows if r["dm"] is not None and r["S2"] and r["S2"][0] > lab.c_star),
                key=lambda r: (r["c"], r["id"]))
    print(f"\n  monotone, but S2 gets stuck: {len(xs)} diagrams" + (", the smallest:" if xs else ""))
    for r in xs[:args.examples]:
        detail(r)
    apath = os.path.join(args.out, "aliasing.json")
    if os.path.exists(apath):
        al = json.load(open(apath, encoding="utf-8"))["pooled"]
        print("\n  aliasing witnesses in this atlas (run --summary first):")
        for s in X.SCHEMES:
            w = al[s]["witness"]
            if w and all(n == name for n, _ in w):
                print(f"    {s}: " + "  ".join(f"state {i} {g.pd(i)}" for _, i in w))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--knots", default=",".join(DEFAULT_CAPS))
    ap.add_argument("--cap", action="append", default=[], help="NAME=N, overriding the default cap")
    ap.add_argument("--lower", action=argparse.BooleanOptionalAction, default=True,
                    help="also run cap - 1 and compare (default on)")
    ap.add_argument("--time-limit", type=float, default=540, help="seconds of exploring per run")
    ap.add_argument("--out", default="data/atlas")
    ap.add_argument("--sample", type=int, default=20000)
    ap.add_argument("--top-sample", type=int, default=5000)
    ap.add_argument("--tangles", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--redo", action="store_true", help="analyze again even if a summary exists")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--show")
    ap.add_argument("--examples", type=int, default=3)
    args = ap.parse_args()
    if args.summary:
        return summary(args)
    if args.show:
        return show(args)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
