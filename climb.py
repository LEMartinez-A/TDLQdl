"""
climb.py

Step 7d: knot diagrams that have to climb, each with a proof, a way down and
what is known of b, the least over the ways down of the most crossings on
the way.

A root is a record in baseline.py's format whose S2 ends "certified" above
the crossing number c*: from where S2 stops, X0, no sequence of R1-, R2- and
R3 removes a crossing. Step 5 left 321 of them (data/*.jsonl, data/steps30/),
and the 20-step tangles more (data/steps20/). From X0 a walk goes up and
down: cycle k tangles X_{k-1} with up_k moves (untangle.tangle: R1+, R2+ and
R3) to Y_k, and S2 takes Y_k down to X_k. The walk goes on while X_k is
certified above c*; when S2 reaches c* it has escaped.

Every X_k and Y_k that is new up to relabeling is kept when it is proved to
climb:

  certificate  S2 removes nothing from it and ends certified, so every way
               down adds a crossing first: b >= c + 1, class climb
  A*mono       search.astar with monotone=True is exhausted within
               --mono-budget, so no way down avoids adding a crossing: dm is
               None and b >= c, class plateau or climb

The others are dropped and counted: those A*mono takes down ("monotone"),
and those it can't finish ("unknown").

The way down:
  certificate  A* within c + 1 crossings, then c + 2 when that is exhausted,
               up to c + --slack. Where it solves at the proved lower bound,
               b is exact, and the path has the fewest moves within that cap
               (d_within)
  A*mono       the exact undo of the up moves back to X_{k-1}, then the way
               down of X_{k-1}; when that peaks at c, b = c exactly, class
               plateau
  otherwise    the walk reversed, back to the root's minimal diagram
               (trace_data.translate, which also undoes R1- and R2-), cut at
               the first diagram with c* crossings; none when the root has no
               recorded tangle

Checks on every kept diagram, recomputed from what is written (exit code 1
on any failure):
  walk         the walk from X0 replays to it exactly, with a coloring by
               the knot's quandle that stays a coloring, and it has the
               knot's invariants
  certificate  A*mono (search.py, not the R3 search of S2) is exhausted, so
               is A* within its own crossings, spherogram finds no R1 or R2
               site, and spherogram's level removes nothing
  A*mono       S1, S2 and spherogram's level stay above c*
  path         it replays with the coloring to c* crossings, with the knot's
               invariants, takes `upper` moves and peaks at `peak`, which is
               at least b_min, and is b where b is exact
  atlas        where the knot has an exact atlas (bench.atlas_files) and the
               diagram fits its cap: when it is a state there, its dm is
               None, its class climb for a certificate and plateau where b
               is c, and its b at least b_min and the same where b is exact;
               when it isn't, b is unknown or above the cap

One line per root in data/climbs/climbs_seed<S>_shard<K>of<N>.jsonl. --run
stops after --time-limit seconds and exits 3; the same command continues
it. Diagrams are deduplicated within a shard. bench.py --build reads the
kept diagrams as the source "climbs".

Needs the venv (see requirements.txt). Run from TDLQdl/:
    .venv/Scripts/python -B climb.py --self-test
"""

from __future__ import annotations
import argparse
import glob
import gzip
import json
import os
import random
import sys
import tempfile
import time
from collections import Counter
from types import SimpleNamespace
from typing import Dict, List, Optional

import spherogram
from spherogram.links.simplify import has_reidemeister_I_or_II

from quandle import Diagram, Quandle
from moves import Move, apply, is_coloring, segment_coloring
from untangle import tangle, replay, simplify_r12, simplify_r3
from check_moves import random_coloring, invariants
from baseline import move_row, sph_crossings
from trace_data import translate, coloring_quandle, INVERSE, KINK
import exact_bfs as X
import search

DEFAULT_ROOTS = ["data/*.jsonl", "data/steps20/*.jsonl", "data/steps30/*.jsonl"]
INCOMPLETE = 3

W_REPLAY = "walk: replays from X0 to the diagram, and the coloring stays a coloring"
W_INV = "walk: the diagram has the knot's invariants"
K_MONO = "certificate: A*mono is exhausted"
K_CAP = "certificate: A* within its own crossings is exhausted"
K_SPH = "certificate: spherogram finds no R1 or R2 site, and its level removes nothing"
M_FAIL = "A*mono: S1, S2 and spherogram's level stay above c*"
L_REPLAY = "path: replays with the coloring to c*, in `upper` moves, peaking at `peak`"
L_INV = "path: its end has the knot's invariants"
L_BOUND = "path: its peak is at least b_min, and is b where b is exact"
A_EXACT = "atlas: agrees with the exact labels"


def to_pd(rows):
    return [tuple(int(e) for e in x) for x in rows]


def rows_of(moves) -> list:
    return [move_row(m) for m in moves]


def moves_of(rows) -> List[Move]:
    return [Move(*row) for row in rows]


def sizes_along(pd, moves) -> List[int]:
    sizes = [len(pd)]
    for m in moves:
        pd = apply(pd, m)[0]
        sizes.append(len(pd))
    return sizes


def stem_of(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


# --------------------------------------------------------------------------
# roots
# --------------------------------------------------------------------------

def root_id(path: str, r: dict) -> str:
    """The id of the root's tangle among bench.py's problems, which is the
    group, and so the split, of every diagram of its walk."""
    kind = "tangles" if r.get("tangle") is not None else "roots"
    return f"{kind}/{stem_of(path)}/{r['seed']}"


def read_roots(patterns) -> list:
    """(id, file, record) of every record whose S2 ends certified above c*."""
    out = []
    for path in sorted({f for g in patterns for f in glob.glob(g)}):
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                S2 = r.get("S2")
                if S2 and S2["status"] == "certified" and len(S2["pd"]) > r["crossing_number"]:
                    out.append((root_id(path, r), path.replace(os.sep, "/"), r))
    return out


def example_b_root(ki) -> dict:
    """A root made of example B (atlas.EXAMPLE_B), the diagram of 6_2 that S2
    certifies at 7 crossings, without a recorded tangle, for the self-tests."""
    from atlas import EXAMPLE_B
    B = [list(x) for x in EXAMPLE_B]
    none = {"pd": B, "colors": [], "moves": [], "status": "certified", "r3_states": 1, "largest_search": 1}
    return {"name": "6_2", "crossing_number": 6, "seed": "B", "steps": None, "quandle": [3, -1],
            "minimal": {"pd": ki.pd("6_2"), "colors": []}, "tangled": {"pd": B, "colors": []},
            "tangle": None, "untangle": None, "S1": {**none, "status": "no-r12"}, "S2": none}


_QUANDLES: Dict[str, Optional[tuple]] = {}


def context(rid: str, root: dict, seed: int) -> dict:
    """X0, its coloring by the knot's quandle (seeded by the root's id), and
    the knot's invariants."""
    name = root["name"]
    minimal = to_pd(root["minimal"]["pd"])
    if name not in _QUANDLES:
        _QUANDLES[name] = coloring_quandle(Diagram.from_pd(minimal))
    p, t = _QUANDLES[name] or (3, -1)
    X0 = to_pd(root["S2"]["pd"])
    D0 = Diagram.from_pd(X0)
    colors = segment_coloring(D0, random_coloring(D0, p, t, random.Random(f"{seed}:{rid}")))
    return {"X0": X0, "colors": colors, "Q": Quandle.alexander(p, t),
            "quandle": list(_QUANDLES[name]) if _QUANDLES[name] else None,
            "base": invariants(Diagram.from_pd(minimal))}


# --------------------------------------------------------------------------
# proofs and ways down
# --------------------------------------------------------------------------

def prove(P, c_star: int, S2, mono_budget: int):
    """("certificate" or "A*mono", expansions), or (None, why not): S2 is
    untangle.simplify_r3 run on P."""
    if len(P) == c_star:
        return None, "minimal"
    if not S2.moves and S2.status == "certified":
        return "certificate", S2.r3_states
    F = search.astar(P, c_star, len(P), mono_budget, monotone=True)
    if F.status == "exhausted":
        return "A*mono", F.expansions
    return None, "monotone" if F.status == "solved" else "unknown"


def refine(P, c_star: int, slack: int, budget: int):
    """A* within c + 1, c + 2, ... c + slack crossings from a certified
    diagram, until one solves. Returns (path or None, b or None, b_min,
    d_within or None, expansions): b_min starts at c + 1, from the
    certificate, and goes past each cap A* exhausts; b is exact when A*
    solves within b_min."""
    lo, spent = len(P) + 1, 0
    for cap in range(len(P) + 1, len(P) + slack + 1):
        F = search.astar(P, c_star, cap, budget)
        spent += F.expansions
        if F.status == "solved":
            return F.moves, cap if cap == lo else None, lo, {"cap": cap, "moves": len(F.moves)}, spent
        if F.status == "exhausted":
            lo = cap + 1
    return None, None, lo, None, spent


def walk_back(root: dict, walk_rows: list, P, c_star: int) -> Optional[List[Move]]:
    """The walk reversed, from P back to the first diagram on it with c*
    crossings, as moves on P (trace_data.translate); None when the root has
    no recorded tangle and the walk never had c* crossings."""
    if root.get("tangle") is not None:
        Q, rows = to_pd(root["minimal"]["pd"]), root["tangle"] + root["S2"]["moves"] + walk_rows
    else:
        Q, rows = to_pd(root["tangled"]["pd"]), root["S2"]["moves"] + walk_rows
    seq = []
    for row in rows:
        m = Move(*row)
        seq.append((m.kind, Q))
        Q = apply(Q, m)[0]
    if Q != P:
        raise ValueError("the walk doesn't replay to the diagram")
    steps = []
    for kind, before in reversed(seq):
        steps.append((INVERSE[kind], before))
        if len(before) == c_star:
            break
    if not steps or len(steps[-1][1]) != c_star:
        return None
    moves, _, _, end, _, failed = translate(P, None, None, steps)
    return moves if failed is None and len(end) == c_star else None


# --------------------------------------------------------------------------
# one root
# --------------------------------------------------------------------------

def generate(rid: str, root: dict, ctx: dict, args, seen: set):
    """The kept diagrams of one root's walk, and the counts of the others."""
    c_star, Q = root["crossing_number"], ctx["Q"]
    ups = [int(u) for u in args.up.split(",")][: args.cycles]
    kept, dropped = [], Counter()

    def keep(cid, step, cycle, up, P, walk, proof, spent, path, how, b, b_min, d_within):
        key = X.key_of(P)
        if key in seen:
            dropped["duplicate"] += 1
            return
        seen.add(key)
        c = len(P)
        if path is None:
            label = {"kind": "none"}
        else:
            label = {"kind": "upper", "upper": len(path), "peak": max(sizes_along(P, path)),
                     "path": rows_of(path), "from": how, "d_within": d_within}
        cls = "climb" if proof == "certificate" or b_min > c else "plateau" if b == c else "plateau-or-climb"
        kept.append({"id": f"climbs/{rid.split('/', 1)[1]}/{cid}", "step": step, "cycle": cycle, "up": up,
                     "pd": [list(x) for x in P], "crossings": c, "proof": proof,
                     "proof_expansions": spent, "class": cls, "b": b, "b_min": b_min,
                     "label": label, "walk": rows_of(walk)})

    def certified_way(P, walk):
        """(path, how, b, b_min, d_within) of a certified diagram."""
        path, b, b_min, d_within, _ = refine(P, c_star, args.slack, args.astar_budget)
        if path is not None:
            return path, "A*", b, b_min, d_within
        return walk_back(root, rows_of(walk), P, c_star), "walk", None, b_min, None

    # X0, the end of the root's S2
    P, C, walk = ctx["X0"], ctx["colors"], []
    S2 = simplify_r3(P, budget=args.r3_budget)
    proof, spent = prove(P, c_star, S2, args.mono_budget)
    if proof != "certificate":
        dropped[f"X0 {spent}"] += 1
        return kept, dropped
    path_X, how, b, b_min, d_within = certified_way(P, walk)
    keep("0X", "X", 0, None, P, walk, proof, spent, path_X, how, b, b_min, d_within)

    for k, up in enumerate(ups, 1):
        T = tangle(P, up, random.Random(f"{args.seed}:{rid}:{k}"), C, Q)
        Y, CY, walk_Y = T.end, T.end_colors, walk + T.moves
        S2 = simplify_r3(Y, CY, Q, args.r3_budget)
        proof, spent = prove(Y, c_star, S2, args.mono_budget)
        if proof == "certificate":
            path, how, b, b_min, d_within = certified_way(Y, walk_Y)
            keep(f"{k}Y", "Y", k, up, Y, walk_Y, proof, spent, path, how, b, b_min, d_within)
        elif proof == "A*mono":
            if path_X is not None:
                path, how = T.untangle + path_X, "composite"
            else:
                path, how = walk_back(root, rows_of(walk_Y), Y, c_star), "walk"
            peak = max(sizes_along(Y, path)) if path is not None else None
            keep(f"{k}Y", "Y", k, up, Y, walk_Y, proof, spent, path, how,
                 len(Y) if peak == len(Y) else None, len(Y), None)
        else:
            dropped[spent] += 1
        # down again with S2
        if len(S2.pd) == c_star or S2.status != "certified":
            dropped["escaped" if len(S2.pd) == c_star else "S2 budget"] += 1
            break
        P, C, walk = S2.pd, S2.colors, walk_Y + S2.moves
        S2x = simplify_r3(P, budget=args.r3_budget)
        proof, spent = prove(P, c_star, S2x, args.mono_budget)
        if proof != "certificate":
            dropped[f"X {spent}"] += 1
            break
        path_X, how, b, b_min, d_within = certified_way(P, walk)
        keep(f"{k}X", "X", k, up, P, walk, proof, spent, path_X, how, b, b_min, d_within)
    return kept, dropped


class Atlas:
    """The exact labels {key: (dm, b, class)} of the largest passed atlas of
    each knot (bench.atlas_files), read only when a diagram fits its cap."""

    def __init__(self, root: Optional[str] = None, tables: Optional[dict] = None):
        self.files = {}
        if root:
            import bench
            self.files = {k: (cap, rows) for k, cap, _, rows in bench.atlas_files(root)}
        self.tables = dict(tables or {})      # knot -> (cap, {key: (dm, b, class)})

    def cap(self, knot: str) -> Optional[int]:
        if knot in self.tables:
            return self.tables[knot][0]
        return self.files[knot][0] if knot in self.files else None

    def table(self, knot: str) -> dict:
        if knot not in self.tables:
            cap, rows = self.files[knot]
            t = {}
            with gzip.open(rows, "rt", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    t[X.encode(to_pd(r["pd"]))] = (r["dm"], r["b"], r["class"])
            self.tables[knot] = (cap, t)
        return self.tables[knot][1]


def check_candidate(cand: dict, root: dict, ctx: dict, args, atlas: Optional[Atlas]):
    """({check: passed}, the S1, S2 and spherogram ends) of one kept diagram,
    recomputed from its record."""
    out: Dict[str, bool] = {}
    info: dict = {}

    def record(name, ok):
        out[name] = out.get(name, True) and bool(ok)

    c_star, Q, base = root["crossing_number"], ctx["Q"], ctx["base"]
    try:
        P = to_pd(cand["pd"])
        c = len(P)
        R, C = replay(ctx["X0"], moves_of(cand["walk"]), ctx["colors"], Q)
        record(W_REPLAY, R == P and is_coloring(R, C, Q))
        record(W_INV, invariants(Diagram.from_pd(P)) == base)
        S1, S2 = simplify_r12(P), simplify_r3(P, budget=args.r3_budget)
        random.seed(f"{args.seed}:{cand['id']}")
        level = sph_crossings(P, "level")
        random.seed(f"{args.seed}:{cand['id']}")
        info = {"S1": len(S1.pd), "S2": [len(S2.pd), S2.status],
                "spherogram": {"level": level, "global": sph_crossings(P, "global")}}
        if cand["proof"] == "certificate":
            record(K_MONO, search.astar(P, c_star, c, args.r3_budget + 1, monotone=True).status == "exhausted")
            record(K_CAP, search.astar(P, c_star, c, args.r3_budget + 1).status == "exhausted")
            record(K_SPH, not has_reidemeister_I_or_II(spherogram.Link(P)) and level == c)
        else:
            record(M_FAIL, min(len(S1.pd), len(S2.pd), level) > c_star)
        lab, b, b_min = cand["label"], cand["b"], cand["b_min"]
        record(L_BOUND, b is None or b >= b_min)
        if lab["kind"] == "upper":
            E, CE, sizes = P, C, [c]
            for m in moves_of(lab["path"]):
                E, CE = apply(E, m, CE, Q)
                sizes.append(len(E))
            record(L_REPLAY, len(E) == c_star and is_coloring(E, CE, Q) and len(sizes) - 1 == lab["upper"]
                   and max(sizes) == lab["peak"])
            record(L_INV, invariants(Diagram.from_pd(E or KINK)) == base)    # [] counts as a kink
            record(L_BOUND, lab["peak"] >= b_min and (b is None or lab["peak"] == b))
        cap = atlas.cap(root["name"]) if atlas is not None else None
        if cap is not None and c <= cap:
            hit = atlas.table(root["name"]).get(X.key_of(P))
            if hit is None:
                record(A_EXACT, b is None or b > cap)
            else:
                dm, b_atlas, cls = hit
                record(A_EXACT, dm is None and b_atlas >= b_min and (b is None or b == b_atlas)
                       and (cand["proof"] != "certificate" or cls == "climb")
                       and (cand["class"] != "plateau" or cls == "plateau"))
    except Exception as exc:
        record("raised: " + repr(exc)[:200], False)
    return out, info


def process(rid: str, path: str, root: dict, args, atlas, seen: set) -> dict:
    """One line of the output: the root, its kept diagrams with their checks,
    and the counts of the others."""
    t = time.time()
    failed, checked = Counter(), Counter()
    try:
        ctx = context(rid, root, args.seed)
        kept, dropped = generate(rid, root, ctx, args, seen)
        for cand in kept:
            results, info = check_candidate(cand, root, ctx, args, atlas)
            cand.update(info)
            cand["failed"] = [name for name, ok in results.items() if not ok]
            failed.update(cand["failed"])
            checked.update(results)
        quandle = ctx["quandle"]
    except Exception as exc:
        kept, dropped, quandle = [], Counter(), None
        failed["raised: " + repr(exc)[:200]] += 1
    return {"root": {"id": rid, "file": path, "seed": root["seed"], "name": root["name"],
                     "crossing_number": root["crossing_number"], "steps": root.get("steps"),
                     "tangled": len(root["tangled"]["pd"]), "X0": len(root["S2"]["pd"])},
            "params": {"cycles": args.cycles, "up": args.up, "mono_budget": args.mono_budget,
                       "astar_budget": args.astar_budget, "slack": args.slack, "seed": args.seed},
            "quandle": quandle, "candidates": kept, "dropped": dict(dropped),
            "checked": dict(checked), "failed": dict(failed), "seconds": round(time.time() - t, 2)}


# --------------------------------------------------------------------------
# --run, --summary, --show
# --------------------------------------------------------------------------

def out_path(args) -> str:
    k, n = args.shard.split("/")
    return os.path.join(args.out, f"climbs_seed{args.seed}_shard{k}of{n}.jsonl")


def load_lines(args) -> list:
    files = args.data or sorted(glob.glob(os.path.join(args.out, "climbs_*.jsonl")))
    rows = []
    for f in files:
        with open(f, encoding="utf-8") as g:
            rows += [json.loads(line) for line in g]
    return rows


def run(args, atlas: Optional[Atlas] = None) -> int:
    t0 = time.time()
    atlas = atlas if atlas is not None else Atlas(args.atlas)
    k, n = (int(v) for v in args.shard.split("/"))
    roots = read_roots(args.roots)
    mine = [x for i, x in enumerate(roots) if i % n == k]
    out = out_path(args)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    done, seen = set(), set()
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                done.add(r["root"]["id"])
                seen.update(X.key_of(to_pd(c["pd"])) for c in r["candidates"])
    todo = [x for x in mine if x[0] not in done]
    print(f"shard {k}/{n}: {len(mine)} of {len(roots)} roots, {len(done)} done before, {len(todo)} to go")
    failed, kept, ran = Counter(), 0, 0
    with open(out, "a", encoding="utf-8") as f:
        for rid, path, root in todo:
            if time.time() - t0 > args.time_limit:
                break
            line = process(rid, path, root, args, atlas, seen)
            f.write(json.dumps(line) + "\n")
            f.flush()
            failed.update(line["failed"])
            kept += len(line["candidates"])
            ran += 1
    left = len(todo) - ran
    print(f"  ran {ran} roots, kept {kept} diagrams, {time.time() - t0:.0f}s"
          + (f", {left} left: run it again" if left else ""))
    for name, x in failed.items():
        print(f"  FAILED {x} times: {name}")
    if failed:
        return 1
    return INCOMPLETE if left else 0


def summary(args) -> int:
    lines = load_lines(args)
    if not lines:
        print("no climbs yet")
        return 1
    cands = [(l, c) for l in lines for c in l["candidates"]]
    dropped, checked, failed = Counter(), Counter(), Counter()
    for l in lines:
        dropped.update(l["dropped"])
        checked.update(l["checked"])
        failed.update(l["failed"])
    print(f"{len(lines)} roots, {len(cands)} diagrams that have to climb, "
          f"{sum(l['seconds'] for l in lines) / 60:.0f} min")
    print(f"  dropped: {dict(sorted(dropped.items()))}")
    by_steps = Counter(l["root"]["steps"] for l in lines)
    print(f"  roots by tangle steps: {dict(sorted(by_steps.items(), key=lambda x: str(x[0])))}")
    print(f"\n  {'class':17s}{'n':>6s}{'crossings':>14s}{'c*':>8s}{'b exact':>9s}{'b - c':>16s}"
          f"{'path from':>28s}{'moves':>7s}{'level':>7s}{'global':>8s}")
    for cls in ("climb", "plateau", "plateau-or-climb", "all"):
        xs = [c for _, c in cands if cls in ("all", c["class"])]
        if not xs:
            continue
        cr = [c["crossings"] for c in xs]
        cs = [l["root"]["crossing_number"] for l, c in cands if cls in ("all", c["class"])]
        exact = [c for c in xs if c["b"] is not None]
        climb = Counter(c["b"] - c["crossings"] for c in exact)
        how = Counter(c["label"].get("from") or "none" for c in xs)
        ups = [c["label"]["upper"] for c in xs if c["label"]["kind"] == "upper"]
        c_of = {id(c): l["root"]["crossing_number"] for l, c in cands}
        lev = sum(c["spherogram"]["level"] == c_of[id(c)] for c in xs if "spherogram" in c)
        glo = sum(c["spherogram"]["global"] == c_of[id(c)] for c in xs if "spherogram" in c)
        print(f"  {cls:17s}{len(xs):6d}{f'{sum(cr) / len(cr):.1f} ({min(cr)}-{max(cr)})':>14s}"
              f"{f'{min(cs)}-{max(cs)}':>8s}{100 * len(exact) / len(xs):8.0f}%"
              f"{str(dict(sorted(climb.items()))):>16s}{str(dict(how)):>28s}"
              f"{sum(ups) / max(1, len(ups)):7.1f}{100 * lev / len(xs):6.0f}%{100 * glo / len(xs):7.0f}%")
    print("  (b exact: share with b known; b - c: among those; moves: of the recorded way down; "
          "level, global: spherogram's, share reaching c*)")
    high = [(l, c) for l, c in cands if c["b_min"] >= c["crossings"] + 2]
    print(f"\n  b at least c + 2: {len(high)}" + "".join(
        f"\n    {c['id']}: {c['crossings']} crossings, c* {l['root']['crossing_number']}, "
        f"b {'= ' + str(c['b']) if c['b'] else '>= ' + str(c['b_min'])}" for l, c in high[:args.examples]))
    proofs = Counter(c["proof"] for _, c in cands)
    secs = sorted(l["seconds"] for l in lines)
    print(f"  proofs: {dict(proofs)}; seconds per root: median {secs[len(secs) // 2]:.1f}, max {secs[-1]:.0f}")
    print()
    for what, n in sorted(checked.items()):
        print(f"  {what:82s} checked {n:6d} times" + (f", FAILED {failed[what]}" if failed[what] else ""))
    for what, n in failed.items():
        if what not in checked:
            print(f"  FAILED {n} times: {what}")
    print("\nall checks passed" if not failed else "\nSOME CHECKS FAILED")
    return 1 if failed else 0


def show(args) -> int:
    for l in load_lines(args):
        for c in l["candidates"]:
            if c["id"] == args.show:
                print(json.dumps({"root": l["root"], "quandle": l["quandle"], **c}, indent=1))
                return 0
    print(f"no diagram {args.show}")
    return 1


# --------------------------------------------------------------------------
# self-test
# --------------------------------------------------------------------------

def self_test(args) -> int:
    import baseline as BL
    from advisor_data import KnotInfo

    t0 = time.time()
    failures = []

    def expect(ok, what):
        print(f"  {'ok' if ok else 'FAILED'}: {what}")
        if not ok:
            failures.append(what)

    ki = KnotInfo()
    with tempfile.TemporaryDirectory() as tmp:
        d = lambda *xs: os.path.join(tmp, *xs)
        os.makedirs(d("roots"))
        # a root from step 5, and one made of example B, without a recorded tangle
        targs = SimpleNamespace(steps=10, p1=.3, p2=.3, r3_budget=5000)
        pd = ki.pd("9_21")
        D = Diagram.from_pd(pd)
        rec, ok = BL.one_tangle("9_21", 9, pd, D, invariants(D), "0:9_21:0", targs, 3, -1,
                                Quandle.alexander(3, -1))
        expect(all(ok.values()) and rec["S2"]["status"] == "certified" and len(rec["S2"]["pd"]) == 10,
               "root: step 5's 10-step tangle of 9_21 ends certified at 10 crossings")
        b_root = example_b_root(ki)
        with open(d("roots", "mini.jsonl"), "w") as f:
            f.write(json.dumps(rec) + "\n" + json.dumps(b_root) + "\n")
        # the exact atlas of 6_2 within 8 crossings
        g = X.explore(ki.pd("6_2"), 8)
        lab = X.labels(g)
        table = {g.keys[i]: (lab.dm[i], lab.b[i], X.classify(g.level[i], lab.dm[i], lab.b[i]))
                 for i in range(g.n)}
        atlas = Atlas(tables={"6_2": (8, table)})

        cargs = SimpleNamespace(**{**vars(args), "roots": [d("roots", "*.jsonl")], "out": d("climbs"),
                                   "cycles": 3, "up": "1,1,2", "shard": "0/1", "time_limit": 10 ** 6})
        print("\n--run")
        expect(run(cargs, atlas) == 0, "run: exit 0, every check passed")
        expect(summary(SimpleNamespace(**{**vars(cargs), "data": None})) == 0, "summary: exit 0")
        lines = load_lines(SimpleNamespace(**{**vars(cargs), "data": None}))
        cands = {c["id"]: (l, c) for l in lines for c in l["candidates"]}
        proofs = Counter(c["proof"] for _, c in cands.values())
        expect(proofs["certificate"] > 0 and proofs["A*mono"] > 0, f"run: both proofs appear, {dict(proofs)}")
        b0 = cands.get("climbs/mini/B/0X", (None, None))[1]
        expect(b0 is not None and b0["b"] == 8 and b0["class"] == "climb" and b0["label"]["from"] == "A*"
               and b0["label"]["upper"] == 4, "run: example B has b = 8, class climb, 4 moves down by A*")
        small = [c for l, c in cands.values() if l["root"]["name"] == "6_2" and c["crossings"] <= 8]
        expect(len(small) >= 2 and all(A_EXACT in l["checked"] for l, c in cands.values()
                                       if l["root"]["name"] == "6_2"),
               f"run: {len(small)} diagrams of 6_2 within 8 crossings checked against the atlas")
        expect(any(c["class"] == "plateau" and c["crossings"] == 8 for c in small),
               "run: B with a kink is a plateau, as in the atlas")
        r0 = cands.get("climbs/mini/0:9_21:0/0X", (None, None))[1]
        expect(r0 is not None and r0["b"] == 11 and r0["label"]["from"] == "A*"
               and r0["label"]["d_within"] == {"cap": 11, "moves": r0["label"]["upper"]},
               "run: 9_21's X0 has b = 11, one above it, and the fewest moves within 11 by A*")
        expect(any(c["label"].get("from") == "composite" and c["b"] == c["crossings"]
                   for _, c in cands.values()), "run: a decorated diagram goes down by undo + X's way, a plateau")

        # the walk reversed, when A* can't
        fargs = SimpleNamespace(**{**vars(cargs), "out": d("fallback"), "astar_budget": 1, "cycles": 1})
        print("\n--run with --astar-budget 1")
        expect(run(fargs, atlas) == 0, "run: exit 0 with the walk reversed")
        flines = load_lines(SimpleNamespace(**{**vars(fargs), "data": None}))
        f0 = next((c for l in flines for c in l["candidates"] if c["id"].endswith("9_21:0/0X")), None)
        expect(f0 is not None and f0["label"]["from"] == "walk" and f0["label"]["peak"] == 20 and f0["b"] is None,
               "run: 9_21's X0 goes back up its walk, to the 20 crossings of its tangle")
        fb = next((c for l in flines for c in l["candidates"] if c["id"] == "climbs/mini/B/0X"), None)
        expect(fb is not None and fb["label"]["kind"] == "none",
               "run: B, without a recorded tangle, then has no way down")

        # one of the 7 tangles global can't solve: where S2 stops, A* within c + 1 is exhausted
        pd = ki.pd("12n_287")
        D = Diagram.from_pd(pd)
        rec, ok = BL.one_tangle("12n_287", 12, pd, D, invariants(D), "0:12n_287:0", targs, 3, -1,
                                Quandle.alexander(3, -1))
        os.makedirs(d("roots2"))
        with open(d("roots2", "hard.jsonl"), "w") as f:
            f.write(json.dumps(rec) + "\n")
        hargs = SimpleNamespace(**{**vars(cargs), "roots": [d("roots2", "*.jsonl")], "out": d("hard"),
                                   "cycles": 0, "astar_budget": 1000})
        print("\n--run on 12n_287, no cycles")
        expect(all(ok.values()) and run(hargs, atlas) == 0, "run: exit 0")
        h = [c for l in load_lines(SimpleNamespace(**{**vars(hargs), "data": None})) for c in l["candidates"]]
        expect(len(h) == 1 and h[0]["crossings"] == 13 and h[0]["b_min"] == 15 and h[0]["b"] is None
               and h[0]["class"] == "climb" and h[0]["label"]["from"] == "walk",
               "run: S2's end of 12n_287, at 13 crossings, has to climb to 15 at least; its way down is its walk")

        # corruptions, each caught
        print("\ncorruptions")
        T = tangle(ki.pd("3_1"), 10, random.Random("climb:3_1"))
        S2 = simplify_r3(T.end)
        expect(prove(T.end, 3, S2, 5000) == (None, "monotone") and prove(T.end, 3, S2, 2)[0] is None,
               "prove: a tangle goes down without climbing, so it gets no proof, whatever the budget")
        roots = {rid: (rid, path, r) for rid, path, r in read_roots(cargs.roots)}
        ctxs = {rid: context(rid, r, cargs.seed) for rid, (_, _, r) in roots.items()}

        def caught(cid, change, name, what):
            l, c = cands[cid]
            c2 = json.loads(json.dumps(c))
            change(c2)
            rid = l["root"]["id"]
            res, _ = check_candidate(c2, roots[rid][2], ctxs[rid], cargs, atlas)
            expect(res.get(name) is False, f"check catches {what}")

        caught("climbs/mini/B/0X", lambda c: c["label"]["path"].pop(), L_REPLAY, "a path missing its last move")
        caught("climbs/mini/B/0X", lambda c: c.update(b=9, b_min=9), A_EXACT, "a b above the atlas's")
        caught("climbs/mini/B/0X", lambda c: c["walk"].append(["R1+", 0, 0, 0, 1]), W_REPLAY,
               "a walk that doesn't end at the diagram")
        y = next(cid for cid, (_, c) in cands.items() if c["proof"] == "A*mono")
        caught(y, lambda c: c.update(proof="certificate"), K_SPH, "a certificate on a diagram with an R1 or R2 site")
        caught(y, lambda c: c.update(b=c["crossings"] + 1), L_BOUND, "a b above the peak of its way down")

    print(f"\n{'all self-test checks passed' if not failures else f'{len(failures)} SELF-TEST CHECKS FAILED'}"
          f" ({time.time() - t0:.0f}s)")
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--run", action="store_true", help="walk from the roots of one --shard")
    ap.add_argument("--summary", action="store_true", help="the tables of every output file")
    ap.add_argument("--show", metavar="ID", help="print one kept diagram")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--roots", nargs="*", default=DEFAULT_ROOTS, help="baseline.py records")
    ap.add_argument("--out", default="data/climbs")
    ap.add_argument("--data", nargs="*", help="output files for --summary and --show (default: all in --out)")
    ap.add_argument("--atlas", default="data/atlas")
    ap.add_argument("--cycles", type=int, default=3, help="up-and-down cycles per root")
    ap.add_argument("--up", default="2,4,8", help="tangle moves up in each cycle")
    ap.add_argument("--mono-budget", type=int, default=5000, help="expansions of the A*mono proof")
    ap.add_argument("--astar-budget", type=int, default=2000, help="expansions of A* per cap, for the way down")
    ap.add_argument("--slack", type=int, default=2, help="A* for the way down goes up to c + slack crossings")
    ap.add_argument("--r3-budget", type=int, default=5000, help="most diagrams one R3 search of S2 visits")
    ap.add_argument("--shard", default="0/1", metavar="K/N")
    ap.add_argument("--time-limit", type=float, default=540, help="seconds per --run, then exit 3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--examples", type=int, default=10)
    args = ap.parse_args()
    if args.self_test:
        return self_test(args)
    if args.summary:
        return summary(args)
    if args.show:
        return show(args)
    if args.run:
        return run(args)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
