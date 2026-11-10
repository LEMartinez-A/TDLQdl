"""
advisor_data.py

Load the advisor's knot diagrams into this repo's formats, identify each knot,
simplify it with S1, S2 and spherogram, and check it all, as baseline.py does
for its own tangles.

The data so far is datasets/practice_ucan/cleaned_dataset.json: the file
cleaned_dataset.json of the branch PracticeUcan (commit ff5b55e, 2026-10-06),
unchanged. It is a JSON list of records with two fields:

  final_pd  a PD code in KnotInfo's convention, edges numbered from 0;
  graph     networkx's node_link_data of the crossing graph: one node per
            crossing with x = [its sign], and a link between two crossings
            that share a PD edge. It is a simple graph, so the two edges of a
            bigon make one link, and a kink makes a self-loop. edge_attr is
            [the sign of the source], the crossing with the smaller index.

The records have no names, colorings, minimal diagrams or move traces, and
the graph holds nothing the PD code doesn't, so only the PD code is kept,
once the checks below confirm the graph is the one described. For each
record it:

  1. checks the PD code: every edge label twice, one component, and
     crossings + 2 regions; and checks the graph against the PD code;
  2. adds a random coloring by --quandle, non-constant when there is one
     (check_moves.random_coloring), seeded by f"{seed}:{source}:{index}";
  3. runs S1, S2 and spherogram's level and global, as baseline.py does;
  4. identifies the knot. It is the KnotInfo knot whose minimal diagram, or
     a mirror of it (reflected, or with every crossing switched), is S2's or
     global's result up to relabeling
     (moves.canonical). Failing that, it is the only KnotInfo knot with as
     many crossings as the smaller result and the same
     check_moves.invariants, with unknown chirality;
  5. checks S1 and S2 as baseline.py does (baseline.simplify_checks).

It writes one JSON line per record in baseline.py's format, where tangle,
untangle, steps, p1, p2 and the minimal colors are null, and adds two fields:
source {file, index}, and mirror (whether the knot is the mirror of
KnotInfo's diagram; null when identified by invariants). The default output,
data/advisor/<source>.jsonl, is in a subfolder so that baseline.py --summary
doesn't pool it with the KnotInfo tangles. --show NAME_OR_INDEX prints
records in detail with baseline.describe. The unknot isn't handled yet.

Needs the venv (see requirements.txt). Run from TDLQdl/:
    .venv/Scripts/python advisor_data.py
"""

from __future__ import annotations
import argparse
import ast
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict

import spherogram
from database_knotinfo import link_list

from quandle import Diagram, Quandle
from regions import region_graph, switch_crossings
from moves import canonical, segment_coloring
from untangle import simplify_r12, simplify_r3
from check_moves import random_coloring, invariants
from baseline import simplify_checks, simplified_rows, sph_crossings, load, describe

DATA = "datasets/practice_ucan/cleaned_dataset.json"


def mirror(pd):
    """The reflected mirror, (a, b, c, d) -> (a, d, c, b)."""
    return [(a, d, c, b) for a, b, c, d in pd]


def switched(pd):
    """The mirror in the same projection, every crossing switched
    (regions.switch_crossings). It is a different diagram from the reflected
    mirror unless the projection is symmetric."""
    return switch_crossings(Diagram.from_pd(pd)).pd


class KnotInfo:
    """KnotInfo's minimal diagrams, looked up by diagram or by invariants,
    indexed one crossing number at a time as needed."""

    def __init__(self):
        self.knots = {k["name"]: k for k in link_list()[1:] if k["pd_notation"]}
        self.diagrams = {}      # crossings -> {canonical(pd): (name, mirrored)}
        self.invariants = {}    # crossings -> [(invariants, name)]

    def pd(self, name):
        return [tuple(x) for x in ast.literal_eval(self.knots[name]["pd_notation"])]

    def crossing_number(self, name) -> int:
        return int(self.knots[name]["crossing_number"])

    def determinant(self, name) -> int:
        return int(self.knots[name]["determinant"])

    def alternating(self, name) -> bool:
        return self.knots[name]["alternating"] == "Y"

    def amphichiral(self, name) -> bool:
        """KnotInfo's symmetry_type is fully, positive or negative amphicheiral."""
        return "amphicheiral" in self.knots[name]["symmetry_type"]

    def of_size(self, n):
        return [name for name in self.knots if self.crossing_number(name) == n]

    def variants(self, name) -> dict:
        """{canonical diagram: mirrored} for KnotInfo's diagram of the knot and
        its two mirrors, reflected and switched. An amphichiral diagram that is
        its own mirror stays unmirrored."""
        K = self.pd(name)
        table = {}
        for P, mirrored in ((K, False), (mirror(K), True), (switched(K), True)):
            table.setdefault(canonical(P), mirrored)
        return table

    def by_diagram(self, P):
        """(name, mirrored) when P is KnotInfo's diagram of a knot or a mirror."""
        n = len(P)
        if n not in self.diagrams:
            table = {}
            for name in self.of_size(n):
                for key, mirrored in self.variants(name).items():
                    table.setdefault(key, (name, mirrored))
            self.diagrams[n] = table
        return self.diagrams[n].get(canonical(P))

    def by_invariants(self, P):
        """The only knot with len(P) crossings and P's invariants, else None."""
        n = len(P)
        if n not in self.invariants:
            self.invariants[n] = [(invariants(Diagram.from_pd(self.pd(name))), name)
                                  for name in self.of_size(n)]
        inv = invariants(Diagram.from_pd(P))
        names = [name for other, name in self.invariants[n] if other == inv]
        return names[0] if len(names) == 1 else None


def identify(candidates, ki: KnotInfo):
    """(name, mirrored, how) for diagrams of one knot, or (None, None, None)."""
    for P in candidates:
        hit = ki.by_diagram(P)
        if hit:
            return (*hit, "diagram")
    name = ki.by_invariants(min(candidates, key=len))
    return (name, None, "invariants") if name else (None, None, None)


def pd_checks(pd, D) -> dict:
    counts = Counter(e for x in pd for e in x)
    return {
        "PD: every edge label twice": set(counts.values()) == {2},
        "PD: crossings + 2 regions": region_graph(D).n_regions == len(pd) + 2,
    }


def graph_checks(graph, pd, D) -> dict:
    signs = [x[3] for x in D.crossings]
    ends = defaultdict(list)
    for i, x in enumerate(pd):
        for e in x:
            ends[e].append(i)
    shared = {tuple(sorted(cs)) for cs in ends.values()}
    links = [tuple(sorted((l["source"], l["target"]))) for l in graph["links"]]
    return {
        "graph: one node per crossing, x = [its sign]":
            sorted((v["id"], v["x"]) for v in graph["nodes"]) == [(i, [s]) for i, s in enumerate(signs)],
        "graph: one link per pair of crossings sharing a PD edge":
            len(links) == len(set(links)) and set(links) == shared,
        "graph: edge_attr = [sign of the source], the smaller crossing":
            all(l["source"] <= l["target"] and l["edge_attr"] == [signs[l["source"]]]
                for l in graph["links"]),
    }


def one_record(index, raw, source, path, ki, args, p, t, Q):
    """Check, color, simplify and identify one record; returns the JSON
    record (None if the knot isn't identified) and {check: passed}."""
    tag = f"{args.seed}:{source}:{index}"
    pd = [tuple(int(e) for e in x) for x in raw["final_pd"]]
    D = Diagram.from_pd(pd)
    results = {**pd_checks(pd, D), **graph_checks(raw["graph"], pd, D)}

    colors = segment_coloring(D, random_coloring(D, p, t, random.Random(tag)))
    S1 = simplify_r12(pd, colors, Q)
    S2 = simplify_r3(pd, colors, Q, args.r3_budget)
    random.seed(tag)
    simplified = {}
    for mode in ("level", "global"):
        L = spherogram.Link(pd)
        L.simplify(mode)
        simplified[mode] = [tuple(x) for x in L.PD_code()]
    sph = {mode: len(P) for mode, P in simplified.items()}

    name, mirrored, how = identify([S2.pd, simplified["global"]], ki)
    results["identified: a KnotInfo knot"] = name is not None
    if name is None:
        return None, results
    c, minimal = ki.crossing_number(name), ki.pd(name)
    if mirrored:
        minimal = mirror(minimal)
    if len(S2.pd) > c:
        sph["global from S2"] = sph_crossings(S2.pd, "global")
    results.update(simplify_checks(pd, colors, c, invariants(Diagram.from_pd(minimal)), S1, S2, Q))

    rec = {
        "name": name, "crossing_number": c, "seed": tag, "steps": None,
        "p1": None, "p2": None, "quandle": [p, t],
        "source": {"file": path, "index": index}, "mirror": mirrored, "identified_by": how,
        "minimal": {"pd": minimal, "colors": None},
        "tangled": {"pd": pd, "colors": sorted(colors.items())},
        "tangle": None, "untangle": None,
        **simplified_rows(S1, S2, sph),
    }
    return rec, results


def source_of(path: str) -> str:
    """The data's name: its folder, or the file's stem if it has none."""
    return os.path.basename(os.path.dirname(path)) or os.path.splitext(os.path.basename(path))[0]


def run(args) -> int:
    p, t = (int(v) for v in args.quandle.split(","))
    Q = Quandle.alexander(p, t)
    path = args.data.replace(os.sep, "/")
    source = source_of(path)
    out = args.out or f"data/advisor/{source}.jsonl"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(args.data) as f:
        data = json.load(f)
    ki = KnotInfo()

    failures, checked = [], Counter()
    rows = []
    start = time.time()

    def record(where, results):
        for what, ok in results.items():
            checked[what] += 1
            if not ok:
                failures.append((*where, what))

    with open(out, "w") as f:
        for index, raw in enumerate(data):
            try:
                rec, results = one_record(index, raw, source, path, ki, args, p, t, Q)
            except Exception as exc:
                record((index, repr(exc)), {"raised": False})
                continue
            record((index,), results)
            if rec is not None:
                f.write(json.dumps(rec) + "\n")
                rows.append(rec)

    if rows:
        report(rows, source)
    print(f"\n  wrote {len(rows)} of {len(data)} records to {out}, {time.time() - start:.1f}s")
    for what, n in checked.items():
        print(f"  {what:62s} checked {n:6d} times")
    if failures:
        print(f"\n{len(failures)} FAILURES, first 10:")
        for x in failures[:10]:
            print("  ", x)
        return 1
    print("\nall checks passed")
    return 0


def report(rows, source) -> None:
    c = lambda r: r["crossing_number"]
    print(f"{len(rows)} diagrams from {source}, by knot (mirror: of KnotInfo's diagram, "
          f"? when identified by invariants).")
    print("  tangled: mean/max crossings. S1, S2, level, global: % reaching the crossing number "
          "(level, global: spherogram's).\n  certified, budget: S2's diagrams stuck above it, by status.\n")
    print(f"  {'knot':>12}  {'diagrams':>8}  {'tangled':>9}  {'S1':>6}  {'S2':>6}  {'level':>6}  "
          f"{'global':>6}  {'certified':>9}  {'budget':>6}")

    def line(label, rs):
        pct = lambda ok: f"{100 * sum(map(ok, rs)) / len(rs):5.1f}%"
        sizes = [len(r["tangled"]["pd"]) for r in rs]
        stuck = [r for r in rs if len(r["S2"]["pd"]) > c(r)]
        print(f"  {label:>12}  {len(rs):8d}  {f'{sum(sizes) / len(rs):.1f}/{max(sizes)}':>9}  "
              f"{pct(lambda r: len(r['S1']['pd']) == c(r))}  "
              f"{pct(lambda r: len(r['S2']['pd']) == c(r))}  "
              f"{pct(lambda r: r['spherogram']['level'] == c(r))}  "
              f"{pct(lambda r: r['spherogram']['global'] == c(r))}  "
              f"{sum(r['S2']['status'] == 'certified' for r in stuck):9d}  "
              f"{sum(r['S2']['status'] == 'budget' for r in stuck):6d}")

    by_knot = defaultdict(list)
    for r in rows:
        by_knot[(c(r), r["name"], r["mirror"])].append(r)
    for (_, name, mirrored), rs in sorted(by_knot.items(), key=lambda kv: kv[0][:2]):
        line(name + {True: " mirror", False: "", None: " ?"}[mirrored], rs)
    line("all", rows)

    nonconstant = sum(len({col for _, col in r["tangled"]["colors"]}) > 1 for r in rows)
    print(f"\n  non-constant colorings by (Z/{rows[0]['quandle'][0]}, t={rows[0]['quandle'][1]}): "
          f"{nonconstant} of {len(rows)}")
    above = [r for r in rows if len(r["S1"]["pd"]) > c(r) or len(r["S2"]["pd"]) > c(r)]
    if above:
        print(f"  the {len(above)} diagrams where S1 or S2 stays above the crossing number "
              f"(index name: crossing number, tangled, S1, S2 status):")
        for r in above:
            print(f"    {r['source']['index']:>5} {r['name']}: {c(r)}, {len(r['tangled']['pd'])}, "
                  f"{len(r['S1']['pd'])}, {len(r['S2']['pd'])} {r['S2']['status']}")


def show(args) -> int:
    path = args.out or f"data/advisor/{source_of(args.data.replace(os.sep, '/'))}.jsonl"
    found = [r for r in load([path]) if args.show in (r["name"], str(r["source"]["index"]))]
    for r in found:
        describe(r, path)
    if not found:
        print(f"no record named or numbered {args.show} in {path}; run advisor_data.py first")
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--data", default=DATA, help="the advisor's JSON file")
    ap.add_argument("--seed", type=int, default=0,
                    help="record k uses random.Random(f'{seed}:{source}:{k}') for its coloring")
    ap.add_argument("--quandle", default="3,-1",
                    help="p,t: the Alexander quandle Z/p, x*y = t x + (1-t) y, of the coloring")
    ap.add_argument("--r3-budget", type=int, default=5000,
                    help="most diagrams one R3 search of S2 visits")
    ap.add_argument("--out", help="JSONL file to write, or to read with --show "
                                  "(default: data/advisor/<source>.jsonl)")
    ap.add_argument("--show", metavar="NAME_OR_INDEX",
                    help="print the records of this knot, or this record, from the output file")
    args = ap.parse_args()
    return show(args) if args.show else run(args)


if __name__ == "__main__":
    sys.exit(main())
