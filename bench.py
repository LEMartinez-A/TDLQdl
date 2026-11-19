"""
bench.py

Step 7b: one format for every knot diagram we have with a known or bounded
way down, splits for training, and an evaluation harness that runs the
baselines with equal budgets of expansions.

  --build     data/bench/problems.jsonl.gz, one problem per diagram, and
              data/bench/build.json
  --eval      data/bench/eval.jsonl, a stratified sample of the problems
              held out from training
  --run       the methods on the sample, one result file per --shard K/N in
              data/bench/results/; it stops after --time-limit seconds and
              the same command continues it (exit code 3 until it finishes)
  --summary   the tables, from every result file
  --show ID   one problem and its results

A problem is a diagram to simplify, with its knot and crossing number c*, a
crossing cap, and a label of one of three kinds:

  source    files                                    label   cap
  atlas     data/atlas/<knot>_cap<N>.jsonl.gz, the   exact   the atlas's N
            largest N with a passed summary
  tangles   data/*.jsonl, data/steps20/*.jsonl,      upper   crossings + slack
            data/steps30/*.jsonl (baseline.py)
  climbs    data/climbs/climbs_*.jsonl (climb.py)    upper   crossings + slack
                                                     or none
  unknots   data/unknots/unknots_*.jsonl             none    crossings + slack
            (unknots.py)                             or upper
  advisor   data/advisor/*.jsonl (advisor_data.py)   none    crossings + slack
  traces    data/traces/**/*.jsonl (trace_data.py)   upper   crossings + slack
                                                     if complete, else none

An exact label holds d, dm, b, the class and the optimal first moves of the
atlas (exact_bfs.py), all of the capped problem; an upper one holds the
recorded path, its length and the most crossings on it. A climb's label
also holds its proof that dm is None (climb.py), its class, b where it is
exact, b_min, and d_within, the fewest moves within a smaller cap where A*
found them. A hard unknot of Applebaum et al. (unknots.py) holds its proof
the same way, with no way down; one that A*mono takes down holds that path. The slack (default 2) is a declared limit on climbing: every
method that may add crossings stays within the cap. States already at c* are
left out.

Each knot gets the quandle trace_data.coloring_quandle picks, one that colors
it non-constantly (none for the unknot and knots with Alexander polynomial 1).
The coloring isn't stored: coloring(problem) draws it, seeded by the id.

There is one problem per diagram, compared up to relabeling and orientation
(moves.canonical). When several sources give the same diagram, the exact
label wins, then the upper one, then a climb's; the ids it absorbs are in
`also`. A climb that is also a tangle, which goes down without climbing, or
an atlas state with dm, or with another class or b, contradicts its proof.

Splits (`split`):
  novel   whole knots that are never trained on: 5_2, an atlas knot whose
          size twin 5_1 is trained on, and about 10 % of the other KnotInfo
          knots, by a fixed hash of the name; 0_1, 3_1, 4_1, 5_1 and 6_2
          never are
  train, val, test  the other knots, 80/10/10 by a fixed hash of the
          problem's group: its tangle, trace or advisor record, the root
          tangle of a climb, or, in the atlas, which has no trajectories, the
          diagram itself
  forced into test: example B, the 7 tangles global can't solve (step 5)
          and the climbs from them, the advisor's 30, which have no label,
          and the 385 very hard unknots, the benchmark of Dranowski et al.
          (--eval samples these by stratum, and takes every other forced
          problem)
--build checks that each knot is novel as a whole or not at all, that each
group is in one split, that each diagram is one problem, that the forced
ones are in test, and that no climb contradicts another label; and reports how many states along the recorded paths of
training problems are problems of another split (heldout_keys gives step 8
the set to skip).

The methods, and what an expansion is for each (search.py: an expansion
lists the legal moves of one diagram):
  S1, S2         untangle.simplify_r12 / simplify_r3; the diagrams they
                 examine: one per removal plus one, and S2's R3 searches
  level, global  spherogram's simplify, after random.seed of the id; they
                 report only where they end
  random         search.random_walk, one expansion per step
  BFS, A*        search.bfs / search.astar, h = ceil((c - c*) / 2)
  A*mono         search.astar with monotone=True: only R1-, R2- and R3, so
                 it never goes above the start; it takes exactly dm moves,
                 and when it is exhausted no way down avoids climbing
Each runs once with --budget (default 1000) expansions; solved within a
smaller budget B means solved with at most B expansions, which is the same
thing since none of them orders its work by the budget.

Checks on every result (exit code 1 on any failure):
  path     it replays from the start with the coloring (moves.apply) to the
           end it reports, the coloring is still a coloring, the peak it
           reports is the most crossings on it, random, BFS and A* stay
           within the cap and S1, S2 and A*mono never above the start;
  end      never below c*, with the knot's invariants (check_moves), solved
           exactly when it is at c*;
  exact    a solved path takes at least d moves and goes at least as high as
           b; A* and BFS take exactly d, and A*mono exactly dm; A*mono is
           exhausted only where dm is None, and there S1, S2, level and
           A*mono don't reach c*; A* and BFS are never exhausted;
  upper    A* and BFS take at most the recorded moves and are never
           exhausted, when the recorded path fits the cap (a tangle's untangle
           never adds crossings); where the recorded path never adds
           crossings, A*mono is never exhausted and takes at most its moves;
  climb    where dm is proved None, S1, S2, level and A*mono don't reach c*,
           a solved path goes at least as high as b_min, and one within the
           cap of d_within takes at least its moves;
  search   A* and BFS solve with the same number of moves; they and A*mono
           expand at least one diagram per move, and the random walk exactly
           one.

Needs the venv (see requirements.txt). Run from TDLQdl/:
    .venv/Scripts/python -B bench.py --build
"""

from __future__ import annotations
import argparse
import glob
import gzip
import hashlib
import heapq
import json
import os
import random
import sys
import tempfile
import time
from collections import Counter, defaultdict
from types import SimpleNamespace
from typing import Dict, List, Optional

import spherogram

from quandle import Diagram, Quandle
from moves import Move, apply, segment_coloring, is_coloring
from untangle import simplify_r12, simplify_r3
from check_moves import random_coloring, invariants
from baseline import move_row
from advisor_data import KnotInfo
from trace_data import coloring_quandle, UNKNOT, KINK
from atlas import DEFAULT_CAPS, EXAMPLE_B
import exact_bfs as X
import search

ATLAS_KNOTS = tuple(DEFAULT_CAPS)
NOVEL_FIXED = {"5_2"}
NOVEL_SHARE = 0.10
SHARES = (("train", .8), ("val", .9), ("test", 1.0))
RESISTANT = ("12a_192", "12a_282", "12n_287", "13a_3037", "13n_3590", "13a_942", "13n_2379")
FORCED_SEEDS = {f"0:{k}:0" for k in RESISTANT}        # seed 0, 10 steps, as in step 5
RANK = {"exact": 0, "upper": 1, "none": 2}
CLIMB_CLASSES = ("climb", "plateau", "plateau-or-climb")
MONO = "A*mono"
METHODS = ("S1", "S2", "level", "global", "random", "BFS", "A*", MONO)
WITH_PATH = ("S1", "S2", "random", "BFS", "A*", MONO)
SEARCHES = ("BFS", "A*")                              # the searches that may climb, exactly d
BUDGETS = (10, 100, 1000)
INCOMPLETE = 3
DOWN = {"R1-", "R2-", "R3"}

# the checks of --build
P_KNOT = "splits: each knot is novel as a whole or not at all"
P_GROUP = "splits: each group is in one split"
P_UNIQUE = "splits: each diagram is one problem"
P_FORCED = "splits: the forced problems are in test"
P_ATLAS = "atlas: a stored PD code is its own canonical key"
P_CLIMB = "climbs: no climb is a tangle, or an atlas state of another class or b"
# the checks of a result
R_REPLAY = "path: replays with its coloring to the end it reports"
R_COLOR = "path: the coloring carried along is a coloring"
R_PEAK = "path: the peak it reports is the most crossings on it"
R_CAP = "path: random, BFS and A* stay within the cap"
R_MONO = "path: S1, S2 and A*mono never go above the start"
R_FLOOR = "end: never below the crossing number"
R_INV = "end: the knot's invariants"
R_SOLVED = "end: solved exactly when at the crossing number"
X_LEN = "exact: a solved path takes at least d moves"
X_PEAK = "exact: a solved path goes at least as high as b"
X_OPT = "exact: A* and BFS take exactly d moves"
X_DM = "exact: where dm is None, S1, S2, level and A*mono don't reach c*"
X_EXH = "exact: A* and BFS are never exhausted"
X_MONO = "exact: A*mono takes exactly dm moves, and is exhausted only where dm is None"
U_OPT = "upper: A* and BFS take at most the recorded moves, when they fit the cap"
U_EXH = "upper: A* and BFS are never exhausted when the recorded path fits the cap"
U_MONO = "upper: where the recorded path never adds crossings, A*mono is never exhausted and takes at most its moves"
C_DM = "climb: where dm is proved None, S1, S2, level and A*mono don't reach c*"
C_PEAK = "climb: a solved path goes at least as high as b_min"
C_DCAP = "climb: a solved path within the cap of d_within takes at least its moves"
S_SAME = "search: A* and BFS solve with the same number of moves"
S_EXP = "search: at least one expansion per move, exactly one for random"


def to_pd(rows):
    return [tuple(int(e) for e in x) for x in rows]


def unit(text: str) -> float:
    """A fixed number in [0, 1) for a text."""
    return int(hashlib.sha256(text.encode()).hexdigest()[:13], 16) / 16 ** 13


def novel(knot: str) -> bool:
    return knot in NOVEL_FIXED or (knot not in ATLAS_KNOTS and unit("novel:" + knot) < NOVEL_SHARE)


def split_of(knot: str, group: str, forced: bool) -> str:
    if novel(knot):
        return "novel"
    if forced:
        return "test"
    u = unit("split:" + group)
    return next(s for s, top in SHARES if u < top)


def diagram_key(pd) -> bytes:
    """The key problems are deduplicated by: the diagram up to relabeling and orientation."""
    return X.key_of(to_pd(pd))


def coloring(problem: dict, seed: int = 0):
    """(quandle (p, t), its Quandle, the problem's coloring per PD edge)."""
    p, t = problem["quandle"] or (3, -1)
    D = Diagram.from_pd(to_pd(problem["pd"]))
    colors = segment_coloring(D, random_coloring(D, p, t, random.Random(f"{seed}:{problem['id']}")))
    return (p, t), Quandle.alexander(p, t), colors


def heldout_keys(problems) -> set:
    """The keys of the problems outside train: step 8 skips these diagrams
    along the recorded paths of training problems."""
    return {diagram_key(p["pd"]) for p in problems if p["split"] != "train"}


# --------------------------------------------------------------------------
# the sources
# --------------------------------------------------------------------------

def stem_of(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def problem(pid, source, file, knot, mirror, c_star, pd, cap, label, info, forced=False) -> dict:
    return {"id": pid, "source": source, "file": file.replace(os.sep, "/"), "knot": knot,
            "mirror": mirror, "c_star": c_star, "crossings": len(pd), "cap": cap,
            "pd": [list(x) for x in pd], "quandle": None, "label": label, "group": pid,
            "split": None, "also": [], "forced": forced, "info": info}


def upper_label(rows, pd) -> dict:
    """An upper label from recorded moves, with the most crossings on them."""
    P, peak = pd, len(pd)
    for row in rows:
        P = apply(P, Move(*row))[0]
        peak = max(peak, len(P))
    return {"kind": "upper", "upper": len(rows), "peak": peak, "path": rows}


def atlas_files(root: str):
    """(knot, cap, c*, rows file) of the largest passed atlas of each knot."""
    out = []
    for knot in ATLAS_KNOTS:
        best = None
        for f in glob.glob(os.path.join(root, f"{knot}_cap*.summary.json")):
            s = json.load(open(f, encoding="utf-8"))
            rows = f.replace(".summary.json", ".jsonl.gz")
            if s["passed"] and os.path.exists(rows) and (best is None or s["cap"] > best[1]):
                best = (knot, s["cap"], s["c_star"], rows)
        if best:
            out.append(best)
    return out


def tangle_problems(files, slack):
    for path in files:
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("tangle") is None:
                    continue
                pd, c = to_pd(r["tangled"]["pd"]), r["crossing_number"]
                if len(pd) == c:
                    continue
                assert all(row[0] in DOWN for row in r["untangle"]), r["seed"]
                pid = f"tangles/{stem_of(path)}/{r['seed']}"
                forced = r["steps"] == 10 and r["seed"] in FORCED_SEEDS
                # an untangle never adds crossings, so its peak is the start
                label = {"kind": "upper", "upper": len(r["untangle"]), "peak": len(pd), "path": r["untangle"]}
                yield problem(pid, "tangles", path, r["name"], None, c, pd, len(pd) + slack, label,
                              {"steps": r["steps"], "S2_end": len(r["S2"]["pd"])}, forced)


def advisor_problems(files, slack):
    for path in files:
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                pd, c = to_pd(r["tangled"]["pd"]), r["crossing_number"]
                if len(pd) == c:
                    continue
                pid = f"advisor/{stem_of(path)}/{r['source']['index']}"
                yield problem(pid, "advisor", path, r["name"], r.get("mirror"), c, pd, len(pd) + slack,
                              {"kind": "none"}, {"S2_end": len(r["S2"]["pd"])}, True)


def trace_problems(files, slack):
    for path in files:
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                pd, c = to_pd(r["tangled"]["pd"]), r["crossing_number"]
                if len(pd) == c:
                    continue
                folder = os.path.basename(os.path.dirname(path))
                pid = f"traces/{folder}/{stem_of(path)}/{r['source']['id']}"
                label = upper_label(r["untangle"], pd) if r["untangle"] is not None else {"kind": "none"}
                yield problem(pid, "traces", path, r["name"], r.get("mirror"), c, pd, len(pd) + slack,
                              label, {"S2_end": len(r["S2"]["pd"]) if r.get("S2") else None,
                                      "method": r.get("method")})


def climb_problems(files, slack):
    """The diagrams climb.py proved to climb, grouped with their root tangle,
    so a walk is in one split, and forced into test with it."""
    for path in files:
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                root = r["root"]
                forced = root["steps"] == 10 and root["seed"] in FORCED_SEEDS
                for x in r["candidates"]:
                    pd = to_pd(x["pd"])
                    label = {**x["label"], "dm": None, "proof": x["proof"], "class": x["class"],
                             "b": x["b"], "b_min": x["b_min"]}
                    p = problem(x["id"], "climbs", path, root["name"], None, root["crossing_number"], pd,
                                len(pd) + slack, label,
                                {"S2_end": x["S2"][0], "proof": x["proof"], "class": x["class"],
                                 "step": x["step"], "cycle": x["cycle"], "root": root["id"]}, forced)
                    p["group"] = root["id"]
                    yield p


def unknot_problems(files, slack):
    """The hard unknot diagrams unknots.py loaded and checked, with its proof
    where it has one; the 385 very hard ones are forced into test."""
    for path in files:
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["data"] or r["failed"] or r["pd"] is None:
                    continue
                pd = to_pd(r["pd"])
                label = dict(r["label"])
                if r["proof"] is not None:
                    label.update(dm=None, proof=r["proof"], b=r["b"], b_min=r["b_min"], **{"class": r["class"]})
                yield problem(r["id"], "unknots", path, UNKNOT, None, 0, pd, len(pd) + slack, label,
                              {"set": r["set"], "S2_end": r["S2"][0], "proof": r["proof"], "class": r["class"]},
                              r["set"] == "very hard")


def proved_climb(p: dict) -> bool:
    return p["label"].get("proof") is not None


def goes_down(p: dict) -> bool:
    """A recorded path that never adds crossings: dm is not None."""
    return p["label"]["kind"] == "upper" and all(row[0] in DOWN for row in p["label"]["path"])


def clash(p: dict, q: dict) -> bool:
    """Two labels of one diagram that contradict each other: a proof that it
    must climb, and a recorded way down without climbing."""
    return (proved_climb(p) and goes_down(q)) or (proved_climb(q) and goes_down(p))


def climb_agrees(q: dict, row: dict) -> bool:
    """A climb q that is an atlas state agrees with the state's exact labels."""
    lab = q["label"]
    return (row["dm"] is None and row["b"] >= lab["b_min"] and (lab["b"] is None or lab["b"] == row["b"])
            and (lab["proof"] != "certificate" or row["class"] == "climb")
            and (lab["class"] != "plateau" or row["class"] == "plateau"))


# --------------------------------------------------------------------------
# --build
# --------------------------------------------------------------------------

class ProblemChecks:
    """The checks of --build, fed one problem at a time with its key computed
    independently of the deduplication."""

    def __init__(self):
        self.novel_by_knot = defaultdict(set)
        self.split_by_group = defaultdict(set)
        self.keys = set()
        self.n = 0
        self.forced_ok = True

    def add(self, p: dict, key: bytes) -> None:
        self.n += 1
        self.novel_by_knot[p["knot"]].add(p["split"] == "novel")
        self.split_by_group[p["group"]].add(p["split"])
        self.keys.add(key)
        if p["forced"] and p["split"] not in ("test", "novel"):
            self.forced_ok = False

    def results(self) -> Dict[str, bool]:
        return {P_KNOT: all(len(v) == 1 for v in self.novel_by_knot.values()),
                P_GROUP: all(len(v) == 1 for v in self.split_by_group.values()),
                P_UNIQUE: len(self.keys) == self.n,
                P_FORCED: self.forced_ok}


def build(args) -> int:
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    ki = KnotInfo()
    quandles: Dict[str, Optional[list]] = {}

    def quandle_of(knot):
        if knot not in quandles:
            q = None if knot == UNKNOT else coloring_quandle(Diagram.from_pd(ki.pd(knot)))
            quandles[knot] = list(q) if q else None
        return quandles[knot]

    # the small sources, deduplicated among themselves; the better label survives
    tangles = sorted(f for g in args.tangles for f in glob.glob(g))
    traces = sorted(f for g in args.traces for f in glob.glob(g, recursive=True))
    advisor = sorted(f for g in args.advisor for f in glob.glob(g))
    climbs = sorted(f for g in args.climbs for f in glob.glob(g))
    unknots = sorted(f for g in args.unknots for f in glob.glob(g))
    others = (list(tangle_problems(tangles, args.slack)) + list(trace_problems(traces, args.slack))
              + list(advisor_problems(advisor, args.slack)) + list(climb_problems(climbs, args.slack))
              + list(unknot_problems(unknots, args.slack)))
    survivors: Dict[bytes, dict] = {}
    clashes = 0
    rank = lambda p: (RANK[p["label"]["kind"]], not proved_climb(p))
    for p in others:
        k = diagram_key(p["pd"])
        q = survivors.get(k)
        if q is None:
            survivors[k] = p
            continue
        clashes += clash(p, q)
        keep, drop = (p, q) if rank(p) < rank(q) else (q, p)
        keep["also"] += [drop["id"]] + drop["also"]
        keep["forced"] |= drop["forced"]
        survivors[k] = keep
    print(f"read {len(others)} problems from {len(tangles)} tangle, {len(traces)} trace, "
          f"{len(advisor)} advisor, {len(climbs)} climb and {len(unknots)} unknot files ({len(survivors)} distinct diagrams, "
          f"{clashes} climbs contradicted), {time.time() - t0:.0f}s")

    checks = ProblemChecks()
    counts = Counter()
    heldout = set()
    atlas_sample_ok, absorbed_by_atlas = True, 0
    b_key = X.key_of(EXAMPLE_B)
    path = os.path.join(args.out, "problems.jsonl.gz")
    rng = random.Random(args.seed)
    atlases = atlas_files(args.atlas)
    with gzip.open(path + ".tmp", "wt", encoding="utf-8") as out:
        for knot, cap, c_star, rows in atlases:
            t = time.time()
            n_before = checks.n
            with gzip.open(rows, "rt", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    if r["d"] == 0:
                        continue
                    pd = to_pd(r["pd"])
                    key = X.encode(pd)                  # the atlas stores its canonical keys
                    if rng.random() < args.key_sample:
                        atlas_sample_ok &= X.key_of(pd) == key
                    pid = f"atlas/{knot}_cap{cap}/{r['id']}"
                    label = {"kind": "exact", "d": r["d"], "dm": r["dm"], "b": r["b"],
                             "class": r["class"], "opt": r["opt"]}
                    p = problem(pid, "atlas", rows, knot, False, c_star, pd, cap, label,
                                {"S2_end": r["S2"][0] if r["S2"] else None}, key == b_key)
                    q = survivors.pop(key, None)
                    if q is not None:
                        if proved_climb(q) and not climb_agrees(q, r):
                            clashes += 1
                        p["also"] = [q["id"]] + q["also"]
                        p["forced"] |= q["forced"]
                        absorbed_by_atlas += 1 + len(q["also"])
                    p["quandle"] = quandle_of(knot)
                    p["split"] = split_of(knot, p["group"], p["forced"])
                    out.write(json.dumps(p) + "\n")
                    checks.add(p, key)
                    counts[("atlas", p["split"])] += 1
                    if p["split"] != "train":
                        heldout.add(key)
            print(f"  atlas {knot} cap {cap}: {checks.n - n_before} problems, {time.time() - t:.0f}s")
        # a climb within an atlas's cap that isn't one of its states needs more than the cap
        caps = {knot: cap for knot, cap, _, _ in atlases}
        clashes += sum(proved_climb(p) and p["crossings"] <= caps.get(p["knot"], -1)
                       and p["label"]["b"] is not None and p["label"]["b"] <= caps[p["knot"]]
                       for p in survivors.values())
        train_paths = []
        # a group holding a forced problem goes to test whole: a climb of a walk can absorb a
        # forced one of another walk (the 10- and 20-step tangles of 12n_287 stop at the same diagram)
        forced_groups = {p["group"] for p in survivors.values() if p["forced"]}
        for key, p in survivors.items():
            p["quandle"] = quandle_of(p["knot"])
            p["split"] = split_of(p["knot"], p["group"], p["forced"] or p["group"] in forced_groups)
            out.write(json.dumps(p) + "\n")
            checks.add(p, X.key_of(to_pd(p["pd"])))
            counts[(p["source"], p["split"])] += 1
            if p["split"] != "train":
                heldout.add(key)
            elif p["label"]["kind"] == "upper":
                train_paths.append(p)
    os.replace(path + ".tmp", path)

    # leakage along the recorded paths of training problems
    t = time.time()
    leaked_states = leaked_problems = 0
    for p in train_paths:
        P, hit = to_pd(p["pd"]), 0
        for row in p["label"]["path"]:
            P = apply(P, Move(*row))[0]
            hit += X.key_of(P) in heldout
        leaked_states += hit
        leaked_problems += hit > 0
    results = {**checks.results(), P_ATLAS: atlas_sample_ok, P_CLIMB: clashes == 0}

    print(f"\nwrote {checks.n} problems to {path}, {time.time() - t0:.0f}s")
    splits = ("train", "val", "test", "novel")
    print(f"  {'source':10s}" + "".join(f"{s:>9s}" for s in splits))
    for source in ("atlas", "tangles", "climbs", "unknots", "traces", "advisor"):
        if any(counts[(source, s)] for s in splits):
            print(f"  {source:10s}" + "".join(f"{counts[(source, s)]:9d}" for s in splits))
    novel_knots = sorted({k for k, v in checks.novel_by_knot.items() if True in v})
    print(f"  {len(novel_knots)} novel knots of {len(checks.novel_by_knot)}; "
          f"{absorbed_by_atlas} diagrams of other sources were atlas states; "
          f"{len(others) - len(survivors) - absorbed_by_atlas} repeated among the other sources")
    print(f"  along the recorded paths of {len(train_paths)} training problems, {leaked_states} states "
          f"(in {leaked_problems} paths) are problems outside train; step 8 skips them "
          f"(heldout_keys), {time.time() - t:.0f}s")
    for what, ok in results.items():
        print(f"  {what:60s} {'ok' if ok else 'FAILED'}")
    summary = {"problems": checks.n, "counts": {f"{a}/{b}": n for (a, b), n in sorted(counts.items())},
               "atlases": [{"knot": k, "cap": c, "file": f.replace(os.sep, "/")} for k, c, _, f in atlases],
               "files": {"tangles": tangles, "traces": traces, "advisor": advisor, "climbs": climbs,
                         "unknots": unknots},
               "slack": args.slack, "novel_knots": len(novel_knots), "absorbed_by_atlas": absorbed_by_atlas,
               "leaked_states": leaked_states, "leaked_paths": leaked_problems,
               "checks": results, "passed": all(results.values()), "seconds": round(time.time() - t0)}
    with open(os.path.join(args.out, "build.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print("\nall checks passed" if summary["passed"] else "\nSOME CHECKS FAILED")
    return 0 if summary["passed"] else 1


def read_problems(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


# --------------------------------------------------------------------------
# --eval
# --------------------------------------------------------------------------

def bucket(c: int) -> str:
    return "3-7" if c <= 7 else "8-10" if c <= 10 else str(c)


def stratum(p: dict) -> str:
    info, s2 = p["info"], p["info"].get("S2_end")
    if p["source"] == "atlas":
        return f"atlas {p['knot']} {p['label']['class']} c={p['crossings']}"
    if p["source"] == "tangles":
        return f"tangles {info['steps']} steps c*={bucket(p['c_star'])} S2 {'ok' if s2 == p['c_star'] else 'stuck'}"
    if p["source"] == "climbs":
        return f"climbs {info['class']} c*={bucket(p['c_star'])}"
    if p["source"] == "unknots":
        lo = p["crossings"] // 5 * 5
        return f"unknots {info['set']} c={lo}-{lo + 4}"
    return f"{p['source']} {p['knot']}"


def family(p: dict) -> str:
    """The rows of the summary tables."""
    if p["source"] == "atlas":
        return f"atlas {p['knot']} {p['label']['class']}"
    if p["source"] == "tangles":
        s2 = p["info"].get("S2_end")
        return f"tangles {p['info']['steps']} steps, S2 {'ok' if s2 == p['c_star'] else 'stuck'}"
    if p["source"] == "climbs":
        return f"climbs {p['info']['class']}"
    if p["source"] == "unknots":
        return f"unknots {p['info']['set']}"
    return p["source"]


def make_eval(args) -> int:
    t0 = time.time()
    allowed = None if args.eval_splits == "all" else set(args.eval_splits.split(","))
    heaps: Dict[str, list] = defaultdict(list)
    forced = []
    for p in read_problems(os.path.join(args.out, "problems.jsonl.gz")):
        if p["forced"] and p["source"] != "unknots":   # the very hard unknots are sampled like the rest
            forced.append(p)
            continue
        if allowed is not None and p["split"] not in allowed:
            continue
        s = stratum(p)
        k = {"atlas": args.per_atlas, "tangles": args.per_tangles, "climbs": args.per_climbs,
             "unknots": args.per_unknots}.get(p["source"], 10 ** 9)
        item = (-unit(f"eval:{p['id']}"), p["id"], p)
        h = heaps[s]
        if len(h) < k:
            heapq.heappush(h, item)
        elif item > h[0]:
            heapq.heapreplace(h, item)
    chosen = [(s, p) for s, h in heaps.items() for _, _, p in h] + [(stratum(p), p) for p in forced]
    chosen.sort(key=lambda x: (x[0], x[1]["id"]))
    path = os.path.join(args.out, args.eval_name + ".jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for s, p in chosen:
            f.write(json.dumps({**p, "stratum": s, "family": family(p)}) + "\n")
    by = Counter(p["source"] for _, p in chosen)
    print(f"wrote {len(chosen)} problems in {len(heaps)} strata (+{len(forced)} forced) to {path}: "
          f"{dict(by)}, {time.time() - t0:.0f}s")
    return 0


# --------------------------------------------------------------------------
# --run
# --------------------------------------------------------------------------

def sph_end(pd, mode: str, tag: str):
    random.seed(tag)
    L = spherogram.Link(pd)
    L.simplify(mode)
    return to_pd(L.PD_code())


def invariants_of(P):
    """check_moves.invariants, with the crossingless unknot counted as a kink."""
    return invariants(Diagram.from_pd(P or KINK))


def walk(pd, moves, colors, Q):
    P, C, sizes = pd, colors, [len(pd)]
    for m in moves:
        P, C = apply(P, m, C, Q)
        sizes.append(len(P))
    return P, C, sizes


def evaluate(p: dict, args, bases: dict):
    """The methods on one problem: (results per method, context for checks)."""
    pd, c, cap = to_pd(p["pd"]), p["c_star"], p["cap"]
    qt, Q, colors = coloring(p, args.seed)
    if p["knot"] not in bases:
        bases[p["knot"]] = invariants_of([] if p["knot"] == UNKNOT else KnotInfo_pd(p["knot"]))
    tag = f"{args.seed}:{p['id']}"
    res, ends = {}, {}

    t = time.perf_counter()
    S1 = simplify_r12(pd)
    res["S1"] = {"status": S1.status, "solved": len(S1.pd) == c, "end": len(S1.pd), "length": len(S1.moves),
                 "peak": len(pd), "expansions": len(S1.moves) + 1, "seconds": time.perf_counter() - t,
                 "moves": [move_row(m) for m in S1.moves]}
    t = time.perf_counter()
    S2 = simplify_r3(pd, budget=args.r3_budget)
    removals = sum(m.kind != "R3" for m in S2.moves)
    res["S2"] = {"status": S2.status, "solved": len(S2.pd) == c, "end": len(S2.pd), "length": len(S2.moves),
                 "peak": len(pd), "expansions": removals + 1 + S2.r3_states, "seconds": time.perf_counter() - t,
                 "moves": [move_row(m) for m in S2.moves]}
    for mode in ("level", "global"):
        t = time.perf_counter()
        P = sph_end(pd, mode, tag)
        ends[mode] = P
        res[mode] = {"status": "solved" if len(P) == c else "stuck", "solved": len(P) == c, "end": len(P),
                     "length": None, "peak": None, "expansions": None, "seconds": time.perf_counter() - t,
                     "moves": None}
    runs = {"random": lambda: search.random_walk(pd, c, cap, args.budget, random.Random(tag + ":random")),
            "BFS": lambda: search.bfs(pd, c, cap, args.budget),
            "A*": lambda: search.astar(pd, c, cap, args.budget),
            MONO: lambda: search.astar(pd, c, cap, args.budget, monotone=True)}
    for m, go in runs.items():
        F = go()
        solved = F.status == "solved"
        res[m] = {"status": F.status, "solved": solved, "end": c if solved else None,
                  "length": len(F.moves) if solved else None, "peak": F.peak,
                  "expansions": F.expansions, "generated": F.generated, "seconds": F.seconds,
                  "moves": [move_row(x) for x in F.moves] if solved else None}
    return res, {"pd": pd, "colors": colors, "Q": Q, "base": bases[p["knot"]], "ends": ends,
                 "quandle": qt}


_KI = None


def KnotInfo_pd(name):
    global _KI
    if _KI is None:
        _KI = KnotInfo()
    return _KI.pd(name)


def check(p: dict, res: dict, ctx: dict) -> Dict[str, bool]:
    """{check: passed} for the results of one problem."""
    pd, colors, Q, base, c, cap = ctx["pd"], ctx["colors"], ctx["Q"], ctx["base"], p["c_star"], p["cap"]
    out: Dict[str, bool] = {}

    def record(name, ok):
        out[name] = out.get(name, True) and bool(ok)

    for m in METHODS:
        r = res[m]
        P = None
        if m in WITH_PATH and r["moves"] is not None:
            P, C, sizes = walk(pd, [Move(*row) for row in r["moves"]], colors, Q)
            record(R_REPLAY, len(P) == r["end"] and len(sizes) - 1 == r["length"])
            record(R_COLOR, is_coloring(P, C, Q))
            record(R_PEAK, max(sizes) == r["peak"])
            if m in ("S1", "S2", MONO):
                record(R_MONO, max(sizes) == len(pd))
            else:
                record(R_CAP, max(sizes) <= cap)
        elif m in ("level", "global"):
            P = ctx["ends"][m]
        if r["end"] is not None:
            record(R_FLOOR, r["end"] >= c)
            record(R_SOLVED, r["solved"] == (r["end"] == c))
        else:
            record(R_SOLVED, not r["solved"] and r["status"] in ("budget", "exhausted"))
        if P is not None:
            record(R_INV, invariants_of(P) == base)

    lab = p["label"]
    solved = [res[m] for m in WITH_PATH if res[m]["solved"]]
    if lab["kind"] == "exact":
        record(X_LEN, all(r["length"] >= lab["d"] for r in solved))
        record(X_PEAK, all(r["peak"] >= lab["b"] for r in solved))
        record(X_OPT, all(res[m]["length"] == lab["d"] for m in SEARCHES if res[m]["solved"]))
        if lab["dm"] is None:
            record(X_DM, not any(res[m]["solved"] for m in ("S1", "S2", "level", MONO)))
        record(X_EXH, all(res[m]["status"] != "exhausted" for m in SEARCHES))
        r = res[MONO]
        record(X_MONO, r["length"] == lab["dm"] if r["solved"]
               else r["status"] != "exhausted" or lab["dm"] is None)
    if lab["kind"] == "upper" and lab["peak"] <= cap:
        record(U_OPT, all(res[m]["length"] <= lab["upper"] for m in SEARCHES if res[m]["solved"]))
        record(U_EXH, all(res[m]["status"] != "exhausted" for m in SEARCHES))
    if lab.get("proof") is not None:
        record(C_DM, not any(res[m]["solved"] for m in ("S1", "S2", "level", MONO)))
        record(C_PEAK, all(r["peak"] >= lab["b_min"] for r in solved))
        if lab.get("d_within"):
            dw = lab["d_within"]
            record(C_DCAP, all(r["length"] >= dw["moves"] for r in solved if r["peak"] <= dw["cap"]))
    if lab["kind"] == "upper" and all(row[0] in DOWN for row in lab["path"]):
        r = res[MONO]
        record(U_MONO, r["status"] != "exhausted" and (not r["solved"] or r["length"] <= lab["upper"]))
    if all(res[m]["solved"] for m in SEARCHES):
        record(S_SAME, res["BFS"]["length"] == res["A*"]["length"])
    record(S_EXP, all(res[m]["expansions"] >= res[m]["length"] for m in SEARCHES + (MONO,) if res[m]["solved"])
           and (not res["random"]["solved"] or res["random"]["expansions"] == res["random"]["length"]))
    return out


def label_row(lab: dict) -> dict:
    return {k: v for k, v in lab.items() if k not in ("opt", "path")}


def shard_path(args) -> str:
    k, n = args.shard.split("/")
    return os.path.join(args.out, "results", f"{args.eval_name}_shard{k}of{n}.jsonl")


def run(args) -> int:
    t0 = time.time()
    k, n = (int(v) for v in args.shard.split("/"))
    with open(os.path.join(args.out, args.eval_name + ".jsonl"), encoding="utf-8") as f:
        mine = [json.loads(line) for x, line in enumerate(f) if x % n == k]
    out = shard_path(args)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    # done in any shard: a rebuilt sample with new problems runs only those
    done = {r["id"] for r in load_results(args)}
    todo = [p for p in mine if p["id"] not in done]
    print(f"shard {k}/{n}: {len(mine)} problems, {len(mine) - len(todo)} done before, {len(todo)} to go")
    bases, failed, ran = {}, Counter(), 0
    with open(out, "a", encoding="utf-8") as f:
        for p in todo:
            if time.time() - t0 > args.time_limit:
                break
            try:
                res, ctx = evaluate(p, args, bases)
                results = check(p, res, ctx)
            except Exception as exc:
                res, ctx, results = None, {"quandle": None}, {"raised: " + repr(exc)[:200]: False}
            bad = [name for name, ok in results.items() if not ok]
            failed.update(bad)
            f.write(json.dumps({
                "id": p["id"], "stratum": p["stratum"], "family": p["family"], "source": p["source"],
                "knot": p["knot"], "c_star": p["c_star"], "crossings": p["crossings"], "cap": p["cap"],
                "split": p["split"], "forced": p["forced"], "also": p["also"], "label": label_row(p["label"]),
                "quandle": ctx["quandle"], "budget": args.budget, "results": res,
                "checked": sorted(results), "failed": bad}) + "\n")
            f.flush()
            ran += 1
    left = len(todo) - ran
    print(f"  ran {ran} problems in {time.time() - t0:.0f}s" + (f", {left} left: run it again" if left else ""))
    for name, x in failed.items():
        print(f"  FAILED {x} times: {name}")
    if failed:
        return 1
    return INCOMPLETE if left else 0


# --------------------------------------------------------------------------
# --summary, --show
# --------------------------------------------------------------------------

def solved_within(r: dict, B: Optional[int]) -> bool:
    return r["solved"] and (B is None or r["expansions"] is None or r["expansions"] <= B)


def load_results(args) -> list:
    rows = []
    for f in sorted(glob.glob(os.path.join(args.out, "results", f"{args.eval_name}_shard*.jsonl"))):
        with open(f, encoding="utf-8") as g:
            rows += [json.loads(line) for line in g]
    return rows


def family_order(name: str):
    parts = name.split()
    rank = {"atlas": 0, "tangles": 1, "climbs": 2, "unknots": 3, "traces": 4, "advisor": 5}.get(parts[0], 6)
    cls = {"monotone": 0, "plateau": 1, "climb": 2, "plateau-or-climb": 3}
    return (rank, parts[1] if len(parts) > 1 else "", cls.get(parts[-1], 0), name)


def summary(args) -> int:
    rows = [r for r in load_results(args) if r["results"] is not None]
    if not rows:
        print("no results yet")
        return 1
    budget = max(r["budget"] for r in rows)
    budgets = [b for b in BUDGETS if b < budget] + [budget]
    fams = defaultdict(list)
    for r in rows:
        fams[r["family"]].append(r)
    names = sorted(fams, key=family_order)
    pct = lambda xs, ok: f"{100 * sum(map(ok, xs)) / len(xs):5.1f}" if xs else "    -"
    width = max(map(len, names)) + 2

    print(f"{len(rows)} problems, budget {budget} expansions, seed-fixed. Success (%): S1, S2 and "
          f"random with the full budget, level and global without one, BFS and A* by budget.")
    head = (f"{'':{width}s}{'n':>5s} {'S1':>6s}{'S2':>6s}{'level':>6s}{'global':>7s}{'random':>7s} |"
            + "".join(f"{'BFS@' + str(b):>9s}" for b in budgets) + " |"
            + "".join(f"{'A*@' + str(b):>9s}" for b in budgets) + " |"
            + "".join(f"{'mono@' + str(b):>10s}" for b in budgets))
    print(head)
    for name in names + ["all"]:
        xs = rows if name == "all" else fams[name]
        line = f"{name:{width}s}{len(xs):5d} "
        line += "".join(f"{pct(xs, lambda r, m=m: solved_within(r['results'][m], budget)):>6s}"
                        for m in ("S1", "S2", "level"))
        line += f"{pct(xs, lambda r: r['results']['global']['solved']):>7s}"
        line += f"{pct(xs, lambda r: solved_within(r['results']['random'], budget)):>7s} |"
        line += "".join(f"{pct(xs, lambda r, b=b: solved_within(r['results']['BFS'], b)):>9s}" for b in budgets)
        line += " |" + "".join(f"{pct(xs, lambda r, b=b: solved_within(r['results']['A*'], b)):>9s}"
                               for b in budgets)
        line += " |" + "".join(f"{pct(xs, lambda r, b=b: solved_within(r['results'][MONO], b)):>10s}"
                               for b in budgets)
        print(line)

    print(f"\nMoves when solved, divided by d (exact labels), by the recorded path (upper) or, without "
          f"a label, by the fewest any method found. Then mean expansions and mean climb (peak - start).")
    print(f"{'':{width}s}" + "".join(f"{m:>7s}" for m in WITH_PATH) + "   |  expansions:"
          + "".join(f"{m:>7s}" for m in WITH_PATH) + "   | climb:" + "".join(f"{m:>6s}" for m in ("random", "BFS", "A*")))

    def ratio(xs, m):
        vals = []
        for r in xs:
            x, lab = r["results"][m], r["label"]
            if not x["solved"]:
                continue
            best = min(r["results"][k]["length"] for k in WITH_PATH if r["results"][k]["solved"])
            ref = lab.get("d") if lab["kind"] == "exact" else lab.get("upper") if lab["kind"] == "upper" else best
            if ref:
                vals.append(x["length"] / ref)
        return f"{sum(vals) / len(vals):7.2f}" if vals else "      -"

    def mean(xs, m, f):
        vals = [f(r) for r in xs if r["results"][m]["solved"]]
        return sum(vals) / len(vals) if vals else None

    for name in names + ["all"]:
        xs = rows if name == "all" else fams[name]
        line = f"{name:{width}s}" + "".join(ratio(xs, m) for m in WITH_PATH) + "   |             "
        for m in WITH_PATH:
            v = mean(xs, m, lambda r, m=m: r["results"][m]["expansions"])
            line += f"{v:7.0f}" if v is not None else "      -"
        line += "   |       "
        for m in ("random", "BFS", "A*"):
            v = mean(xs, m, lambda r, m=m: r["results"][m]["peak"] - r["crossings"])
            line += f"{v:6.2f}" if v is not None else "     -"
        print(line)

    solved_by = lambda r, ms: [m for m in ms if r["results"][m]["solved"]]
    nobody = [r for r in rows if not solved_by(r, METHODS)]
    only_search = [r for r in rows if solved_by(r, SEARCHES + (MONO,)) and not solved_by(r, ("S1", "S2", "level"))]
    s2_stuck_astar = [r for r in rows if not r["results"]["S2"]["solved"] and r["results"]["A*"]["solved"]]
    s2_stuck_mono = [r for r in rows if not r["results"]["S2"]["solved"] and r["results"][MONO]["solved"]]
    mono_only = [r for r in rows if r["results"][MONO]["solved"] and not r["results"]["A*"]["solved"]]
    astar_only = [r for r in rows if r["results"]["A*"]["solved"] and not r["results"][MONO]["solved"]]
    exhausted = Counter(r["family"] for r in rows if r["results"][MONO]["status"] == "exhausted")
    shorter = [(r["label"]["upper"] - r["results"]["A*"]["length"], r) for r in rows
               if r["label"]["kind"] == "upper" and r["results"]["A*"]["solved"]
               and r["results"]["A*"]["length"] < r["label"]["upper"]]
    upper_solved = sum(r["label"]["kind"] == "upper" and r["results"]["A*"]["solved"] for r in rows)
    print(f"\n  solved by no method: {len(nobody)}"
          + "".join(f"\n    {r['id']} ({r['crossings']} crossings, c* {r['c_star']})" for r in nobody[:args.examples]))
    print(f"  solved by BFS, A* or A*mono but not by S1, S2 or level: {len(only_search)}"
          + "".join(f"\n    {r['id']} ({r['crossings']} crossings, c* {r['c_star']}, A* "
                    f"{r['results']['A*']['length']} moves, peak {r['results']['A*']['peak']}; A*mono "
                    f"{r['results'][MONO]['length']} moves)"
                    for r in only_search[:args.examples]))
    print(f"  S2 stuck but A* solves: {len(s2_stuck_astar)}; but A*mono solves: {len(s2_stuck_mono)}")
    print(f"  A*mono solves and A* doesn't: {len(mono_only)}; A* solves and A*mono doesn't: {len(astar_only)}"
          + "".join(f"\n    {r['id']} ({r['crossings']} crossings, c* {r['c_star']}, A*mono "
                    f"{r['results'][MONO]['length']} moves, {r['results'][MONO]['expansions']} expansions)"
                    for r in mono_only[:args.examples]))
    print(f"  A*mono exhausted, a proof that no way down avoids climbing: {sum(exhausted.values())}"
          + "".join(f"\n    {f}: {exhausted[f]}" for f in sorted(exhausted, key=family_order)))
    climbs = [r for r in rows if r["label"].get("proof") is not None]
    if climbs:
        exact = [r for r in climbs if r["label"]["b"] is not None]
        high = [r for r in climbs if r["label"]["b_min"] >= r["crossings"] + 2]
        within = [r for r in climbs if r["results"]["A*"]["solved"]
                  and r["results"]["A*"]["peak"] <= (r["label"]["b"] or 10 ** 9)]
        print(f"  climbs (dm proved None): {len(climbs)}; b exact in {len(exact)}, b >= c + 2 in {len(high)}; "
              f"A* solves {sum(r['results']['A*']['solved'] for r in climbs)}, {len(within)} of them no higher "
              f"than b; global solves {sum(r['results']['global']['solved'] for r in climbs)}")
    unk = [r for r in rows if r["source"] == "unknots"]
    if unk:
        proved = [r for r in unk if r["label"].get("proof") is not None]
        print(f"  hard unknots (c* = 0): {len(unk)}, {len(proved)} proved to climb; reach 0: "
              + ", ".join(f"{m} {sum(r['results'][m]['solved'] for r in unk)}" for m in METHODS)
              + f"; global ends at {sum(r['results']['global']['end'] / r['crossings'] for r in unk) / len(unk):.2f}"
              f" of the crossings on average")
    # kind (b) of step 7d: a way down without climbing is known, and A*mono doesn't find one
    kind_b = defaultdict(list)
    for r in rows:
        if r["source"] == "tangles":
            kind_b[r["family"]].append(r)
    if kind_b:
        print("  tangles (a way down without climbing is recorded) that A*mono doesn't solve within the budget:")
        for f in sorted(kind_b, key=family_order):
            xs = kind_b[f]
            miss = [r for r in xs if not r["results"][MONO]["solved"]]
            sizes = sorted(r["crossings"] for r in miss)
            print(f"    {f}: {len(miss)} of {len(xs)}"
                  + (f", {sizes[0]}-{sizes[-1]} crossings, median {sizes[len(sizes) // 2]}" if miss else ""))
    cost = {}
    for m in ("A*", MONO):
        xs = [r["results"][m] for r in rows]
        secs = sorted(x["seconds"] for x in xs)
        cost[m] = (sum(x["generated"] for x in xs) / max(1, sum(x["expansions"] for x in xs)),
                   secs[len(secs) // 2])
    # the median: a machine short of memory can stretch one search a hundredfold
    print(f"  moves listed per expansion: A* {cost['A*'][0]:.1f}, A*mono {cost[MONO][0]:.1f}; "
          f"median seconds per problem: A* {cost['A*'][1]:.2f}, A*mono {cost[MONO][1]:.2f}")
    if shorter:
        gaps = [g for g, _ in shorter]
        print(f"  A* below the recorded path (an upper bound, not a distance): {len(shorter)} of the "
              f"{upper_solved} with such a label that A* solves, by {sum(gaps) / len(gaps):.2f} moves on "
              f"average, at most {max(gaps)}")
    also = {}
    epath = os.path.join(args.out, args.eval_name + ".jsonl")
    if os.path.exists(epath):
        with open(epath, encoding="utf-8") as f:
            also = {p["id"]: p["also"] for p in map(json.loads, f)}
    forced = [r for r in rows if r["forced"] and r["source"] not in ("advisor", "climbs", "unknots")]
    if forced:
        print("\n  forced into test: example B, the tangles global can't solve, and the advisor's "
              "diagrams that are atlas states (marked *):")
        for r in forced:
            mark = "*" if any(x.startswith("advisor/") for x in also.get(r["id"], [])) else " "
            res = r["results"]
            cell = lambda m: (f"{res[m]['end']}" if res[m]["end"] is not None else "-") + \
                             (f" in {res[m]['length']}" if res[m]["solved"] and res[m]["length"] is not None else "")
            print(f"   {mark}{r['id']}: {r['crossings']} -> c* {r['c_star']}; "
                  + ", ".join(f"{m} {cell(m)}" for m in METHODS))
    all_rows = load_results(args)
    failed = Counter(x for r in all_rows for x in r["failed"])
    checked = Counter(x for r in all_rows for x in r["checked"])
    print(f"\n  checks on {len(all_rows)} problems:")
    for name in sorted(checked):
        print(f"    {name:78s} {checked[name]:6d}" + (f"  FAILED {failed[name]}" if failed[name] else ""))
    print("\nall checks passed" if not failed else "\nSOME CHECKS FAILED")
    return 1 if failed else 0


def show(args) -> int:
    rows = [r for r in load_results(args) if r["id"] == args.show]
    if not rows:
        print(f"no results for {args.show}")
        return 1
    for r in rows:
        print(f"{r['id']}: {r['knot']}, {r['crossings']} crossings, c* {r['c_star']}, cap {r['cap']}, "
              f"split {r['split']}, label {r['label']}, quandle {r['quandle']}")
        for m in METHODS:
            x = r["results"][m]
            moves = " ".join(str(Move(*row)) for row in (x["moves"] or []))
            print(f"  {m:7s} {x['status']:10s} end {x['end']}, {x['length']} moves, peak {x['peak']}, "
                  f"{x['expansions']} expansions, {x['seconds']:.2f}s  {moves[:200]}")
        print(f"  failed: {r['failed'] or 'none'}")
    return 0


# --------------------------------------------------------------------------
# self-test
# --------------------------------------------------------------------------

def self_test(args) -> int:
    import atlas as A
    import baseline as BL
    import trace_data as TD
    import climb as CL
    import unknots as UK

    t0 = time.time()
    failures = []

    def expect(ok, what):
        print(f"  {'ok' if ok else 'FAILED'}: {what}")
        if not ok:
            failures.append(what)

    ki = KnotInfo()
    with tempfile.TemporaryDirectory() as tmp:
        d = lambda *xs: os.path.join(tmp, *xs)
        for sub in ("atlas", "tangles", "advisor", "traces_in", "traces", "bench"):
            os.makedirs(d(sub))
        # atlases of 3_1 (cap 6) and 6_2 (cap 8), in atlas.py's format
        aargs = SimpleNamespace(seed=0, sample=300, top_sample=100, tangles=20, out=d("atlas"))
        for name, cap in (("3_1", 6), ("6_2", 8)):
            g = X.explore(ki.pd(name), cap)
            s, _ = A.analyze(name, cap, g, d("atlas"), aargs)
            assert s["passed"], name
        # tangles in baseline.py's format; a small one of 3_1 lands in the atlas
        targs = SimpleNamespace(steps=10, p1=.3, p2=.3, r3_budget=5000)
        recs = []
        for name, n in (("3_1", 2), ("4_1", 2), ("5_2", 2), ("6_2", 2), ("8_19", 1)):
            pd = ki.pd(name)
            D = Diagram.from_pd(pd)
            for k in range(n):
                rec, ok = BL.one_tangle(name, len(pd), pd, D, invariants(D), f"0:{name}:{k}", targs, 3, -1,
                                        Quandle.alexander(3, -1))
                assert all(ok.values()), (name, k)
                recs.append(rec)
        small = SimpleNamespace(**{**vars(targs), "steps": 2})
        pd3 = ki.pd("3_1")
        for k in range(100):
            rec, _ = BL.one_tangle("3_1", 3, pd3, Diagram.from_pd(pd3), invariants(Diagram.from_pd(pd3)),
                                   f"0:3_1:small{k}", small, 3, -1, Quandle.alexander(3, -1))
            if 3 < len(rec["tangled"]["pd"]) <= 6:
                break
        assert 3 < len(rec["tangled"]["pd"]) <= 6
        recs.append(rec)
        small_id = f"tangles/baseline_mini/{rec['seed']}"
        with open(d("tangles", "baseline_mini.jsonl"), "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in recs))
        # advisor-like records: two other tangles, of 5_1, without their recorded moves
        pd5 = ki.pd("5_1")
        D5 = Diagram.from_pd(pd5)
        others = [BL.one_tangle("5_1", 5, pd5, D5, invariants(D5), f"0:5_1:{k}", targs, 3, -1,
                                Quandle.alexander(3, -1))[0] for k in range(2)]
        with open(d("advisor", "mini.jsonl"), "w") as f:
            for x, r in enumerate(others):
                f.write(json.dumps({**r, "tangle": None, "untangle": None, "source": {"file": "mini", "index": x},
                                    "mirror": False, "identified_by": "diagram"}) + "\n")
        # two student records through trace_data: a walk of 4_1, and example B with its atlas path
        start = ki.pd("4_1")
        walk_rec = TD.walk_record("walk-4_1", "4_1", False, start, start,
                                  TD.sph_walk(start, 10, random.Random("bench:walk")))
        b_rec = {"id": "atlas-B", "nudo": "6_2", "espejo": False, "pd_minimo": ki.pd("6_2"),
                 "pd_inicial": [list(x) for x in TD.B_KEY],
                 "traza": [{"tipo": k, "pd": [list(x) for x in P]} for k, P in TD.B_TRACE],
                 "traza_completa": True, "metodo": {"nombre": "atlas"}}
        os.makedirs(d("traces_in", "mini"))
        with open(d("traces_in", "mini", "a.jsonl"), "w", encoding="utf-8") as f:
            f.write(json.dumps(walk_rec) + "\n" + json.dumps(b_rec) + "\n")
        tdargs = SimpleNamespace(out_root=d("traces"), seed=0, quandle="auto", baselines=False, r3_budget=5000)
        outs = TD.load_files([d("traces_in", "mini", "a.jsonl").replace(os.sep, "/")], tdargs)
        assert all(o.record is not None for o in outs), [o.details for o in outs]
        # climbs (climb.py) from step 5's 10-step tangle of 9_21, which S2 leaves at 10, and from B
        pd9 = ki.pd("9_21")
        D9 = Diagram.from_pd(pd9)
        root9, ok = BL.one_tangle("9_21", 9, pd9, D9, invariants(D9), "0:9_21:0", targs, 3, -1,
                                  Quandle.alexander(3, -1))
        assert all(ok.values()) and len(root9["S2"]["pd"]) == 10
        os.makedirs(d("roots"))
        with open(d("roots", "roots_mini.jsonl"), "w") as f:
            f.write(json.dumps(root9) + "\n" + json.dumps(CL.example_b_root(ki)) + "\n")
        cargs = SimpleNamespace(roots=[d("roots", "*.jsonl")], out=d("climbs"), atlas=d("atlas"), cycles=3,
                                up="1,1,2", mono_budget=5000, astar_budget=2000, slack=2, r3_budget=5000,
                                shard="0/1", time_limit=10 ** 6, seed=0)
        assert CL.run(cargs) == 0
        # hard unknots (unknots.py): a very hard one of Applebaum et al., and a tangled unknot
        os.makedirs(d("unknots_in"))
        T = UK.tangle(KINK, 8, random.Random("unknots self-test"))
        for name, pds in ((f"{UK.VERY_HARD}.csv", [UK.HARD17]), (f"{UK.HARD}_sample_seed0.csv", [T.end])):
            with open(d("unknots_in", name), "w", encoding="utf-8") as f:
                f.write("pd_code\n" + "".join(f'"{[list(x) for x in pd]}"\n' for pd in pds))
        uargs = SimpleNamespace(data=[d("unknots_in", "*.csv")], out=d("unknots"), shard="0/1",
                                time_limit=10 ** 6, seed=0, r3_budget=5000, mono_budget=5000, atlas=d("atlas"))
        assert UK.run(uargs) == 0
        hard_id, tang_id = f"unknots/{UK.VERY_HARD}/0", f"unknots/{UK.HARD}_sample_seed0/0"

        bargs = SimpleNamespace(**{**vars(args), "out": d("bench"), "atlas": d("atlas"),
                                   "tangles": [d("tangles", "*.jsonl")], "advisor": [d("advisor", "*.jsonl")],
                                   "traces": [d("traces", "**", "*.jsonl")], "key_sample": 1.0,
                                   "climbs": [d("climbs", "climbs_*.jsonl")], "per_climbs": 3,
                                   "unknots": [d("unknots", "unknots_*.jsonl")], "per_unknots": 3,
                                   "eval_splits": "all", "per_atlas": 3, "per_tangles": 3,
                                   "budget": 200, "shard": "0/1", "time_limit": 10 ** 6})
        print("\n--build")
        expect(build(bargs) == 0, "build: exit 0")
        problems = list(read_problems(d("bench", "problems.jsonl.gz")))
        by_id = {p["id"]: p for p in problems}
        holder = [p for p in problems if small_id in p["also"]]
        expect(len(holder) == 1 and holder[0]["source"] == "atlas" and holder[0]["label"]["kind"] == "exact"
               and small_id not in by_id, "build: a tangle that is an atlas state is absorbed, keeping the exact label")
        b_atlas = [p for p in problems if p["source"] == "atlas" and X.encode(to_pd(p["pd"])) == X.key_of(EXAMPLE_B)]
        expect(len(b_atlas) == 1 and b_atlas[0]["split"] == "test" and b_atlas[0]["forced"]
               and any(x.endswith("/atlas-B") for x in b_atlas[0]["also"]),
               "build: example B is one problem, in test, holding the student's record of it")
        expect(all(p["split"] == "novel" for p in problems if p["knot"] == "5_2")
               and any(p["knot"] == "5_2" for p in problems), "build: every problem of 5_2 is novel")
        expect(all(p["split"] in ("test", "novel") for p in problems if p["source"] == "advisor")
               and any(p["source"] == "advisor" for p in problems), "build: the advisor's problems are in test")
        expect(any(p["source"] == "traces" and p["label"]["kind"] == "upper" for p in problems),
               "build: the walk of 4_1 is a problem with an upper label")
        dup = dict(problems[0], split="train" if problems[0]["split"] != "train" else "test",
                   id="dup", group="dup", pd=[list(x) for x in X.relabeled(to_pd(problems[0]["pd"]),
                                                                          random.Random(0))])
        pc = ProblemChecks()
        for p in problems + [dup]:
            pc.add(p, X.key_of(to_pd(p["pd"])))
        expect(not pc.results()[P_UNIQUE], "build check: a relabeled diagram in another split is caught")
        cps = [p for p in problems if p["source"] == "climbs"]
        expect(bool(cps) and all(p["group"].startswith(("tangles/roots_mini/", "roots/roots_mini/")) for p in cps),
               f"build: {len(cps)} climbs, grouped with their root")
        expect(any(p["source"] == "atlas" and p["knot"] == "6_2" and any(x.startswith("climbs/") for x in p["also"])
                   for p in problems), "build: a climb from B within 8 crossings is an atlas state, with the exact label")
        tp = next(p for p in problems if p["source"] == "tangles")
        expect(bool(cps) and clash(cps[0], tp) and clash(tp, cps[0]) and not clash(tp, tp),
               "build check: a climb that is also a tangle is a contradiction, either way round")
        expect(hard_id in by_id and by_id[hard_id]["split"] == "test" and by_id[hard_id]["forced"]
               and by_id[hard_id]["label"].get("proof") == "certificate" and by_id[hard_id]["c_star"] == 0
               and by_id[hard_id]["label"].get("b_min") == 18,
               "build: the very hard unknot is in test, with its certificate, c* 0 and b >= 18")
        expect(tang_id in by_id and by_id[tang_id]["label"]["kind"] == "upper"
               and by_id[tang_id]["label"].get("proof") is None, "build: the tangled unknot keeps A*mono's path")
        q = {"label": {"proof": "certificate", "class": "climb", "b": 8, "b_min": 8}}
        row = {"dm": None, "b": 8, "class": "climb"}
        expect(climb_agrees(q, row) and not climb_agrees(q, {**row, "b": 9})
               and not climb_agrees(q, {**row, "class": "plateau"}) and not climb_agrees(q, {**row, "dm": 3}),
               "build check: a climb that is an atlas state must have its dm None, class and b")

        print("\n--eval, --run, --summary")
        expect(make_eval(bargs) == 0, "eval: exit 0")
        expect(run(bargs) == 0, "run: exit 0, every check passed")
        expect(summary(bargs) == 0, "summary: exit 0")
        rows = load_results(bargs)
        expect(all(r["checked"] for r in rows) and len(rows) >= 20, f"run: {len(rows)} problems checked")
        expect(any(r["results"]["A*"]["solved"] and r["results"]["A*"]["peak"] > r["crossings"] for r in rows),
               "run: some A* path climbs above its start (example B)")
        many = [r for r in rows if r["results"]["A*"]["solved"] and r["results"]["A*"]["expansions"] > 10]
        expect(bool(many) and not solved_within(many[0]["results"]["A*"], 10)
               and solved_within(many[0]["results"]["A*"], 200),
               "summary: solved within a budget counts the expansions")
        b_rows = [r for r in rows if b_atlas and r["id"] == b_atlas[0]["id"]]
        expect(len(b_rows) == 1 and b_rows[0]["results"][MONO]["status"] == "exhausted"
               and b_rows[0]["results"]["A*"]["solved"],
               "run: A*mono is exhausted on example B, which has to climb, and A* solves it")
        tangle = next((r for r in rows if r["source"] == "tangles" and r["results"][MONO]["solved"]), None)
        expect(tangle is not None, "run: A*mono solves some tangle")
        crows = [r for r in rows if r["source"] == "climbs"]
        expect(bool(crows) and all(C_DM in r["checked"] and C_PEAK in r["checked"] for r in crows)
               and not any(r["results"][m]["solved"] for r in crows for m in ("S1", "S2", "level", MONO)),
               f"run: {len(crows)} climbs, which S1, S2, level and A*mono never solve")
        urows = {r["id"]: r for r in rows if r["source"] == "unknots"}
        expect(hard_id in urows and C_DM in urows[hard_id]["checked"]
               and not any(urows[hard_id]["results"][m]["solved"] for m in ("S1", "S2", "level", MONO)),
               "run: S1, S2, level and A*mono don't take the very hard unknot down")
        expect(tang_id in urows and urows[tang_id]["results"][MONO]["solved"]
               and U_MONO in urows[tang_id]["checked"], "run: A*mono takes the tangled unknot down to 0 crossings")

        # corruptions, each caught by its check
        evals = {json.loads(line)["id"]: json.loads(line) for line in open(d("bench", "eval.jsonl"))}
        target = next(p for p in evals.values() if p["label"]["kind"] == "exact" and p["label"]["d"] >= 2
                      and p["label"]["dm"] is not None)
        res, ctx = evaluate(target, bargs, {})
        expect(all(check(target, res, ctx).values()), "check: the target passes as it is")

        def caught(change, name, what, p0=target, r0=res, c0=ctx):
            r2, p2 = json.loads(json.dumps(r0)), json.loads(json.dumps(p0))
            change(r2, p2)
            expect(check(p2, r2, c0).get(name) is False, f"check catches {what}")

        caught(lambda r, p: r["A*"]["moves"].pop(), R_REPLAY, "a path missing its last move")
        caught(lambda r, p: p["label"].update(d=p["label"]["d"] + 1), X_OPT, "a d larger than A*'s length")
        caught(lambda r, p: p.update(c_star=p["c_star"] + 1), R_FLOOR, "an end below the crossing number")
        caught(lambda r, p: r["A*"].update(peak=r["A*"]["peak"] + 1), R_PEAK, "a wrong peak")
        caught(lambda r, p: p["label"].update(dm=p["label"]["dm"] + 1), X_MONO, "a dm larger than A*mono's length")
        if tangle is not None:
            tp = evals[tangle["id"]]
            tres, tctx = evaluate(tp, bargs, {})
            expect(all(check(tp, tres, tctx).values()), "check: the tangle passes as it is")
            caught(lambda r, p: p["label"].update(upper=r[MONO]["length"] - 1), U_MONO,
                   "a recorded path shorter than A*mono's", tp, tres, tctx)
            caught(lambda r, p: r[MONO].update(status="exhausted", solved=False, end=None, length=None,
                                                moves=None),
                   U_MONO, "A*mono exhausted where the recorded path only goes down", tp, tres, tctx)
            caught(lambda r, p: p["label"].update(proof="A*mono", b_min=0), C_DM,
                   "a proof that dm is None on a tangle A*mono takes down", tp, tres, tctx)
            caught(lambda r, p: r["A*"].update(status="exhausted", solved=False, end=None, length=None, moves=None),
                   U_EXH, "A* exhausted where the recorded path fits the cap", tp, tres, tctx)
        # the smallest climb, with a larger budget, so that A* solves it
        cp = evals[min(crows, key=lambda r: (r["crossings"], r["id"]))["id"]] if crows else None
        cres, cctx = evaluate(cp, SimpleNamespace(**{**vars(bargs), "budget": 2000}), {}) if cp else (None, None)
        expect(cres is not None and cres["A*"]["solved"] and all(check(cp, cres, cctx).values()),
               "check: A* solves the smallest climb with 2000 expansions, and it passes as it is")
        if cres is not None and cres["A*"]["solved"]:
            top = max(cres[m]["peak"] for m in WITH_PATH if cres[m]["solved"])
            caught(lambda r, p: p["label"].update(b_min=top + 1), C_PEAK,
                   "a b_min above every path found", cp, cres, cctx)
            caught(lambda r, p: p["label"].update(d_within={"cap": 99, "moves": 10 ** 6}), C_DCAP,
                   "a d_within longer than a path within its cap", cp, cres, cctx)

    print(f"\n{'all self-test checks passed' if not failures else f'{len(failures)} SELF-TEST CHECKS FAILED'}"
          f" ({time.time() - t0:.0f}s)")
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true", help="write data/bench/problems.jsonl.gz")
    ap.add_argument("--eval", action="store_true", help="write the evaluation sample")
    ap.add_argument("--run", action="store_true", help="run the methods on the sample, one --shard")
    ap.add_argument("--summary", action="store_true", help="print the tables of every result file")
    ap.add_argument("--show", metavar="ID", help="print one problem's results")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out", default="data/bench")
    ap.add_argument("--atlas", default="data/atlas")
    ap.add_argument("--tangles", nargs="*", default=["data/*.jsonl", "data/steps20/*.jsonl",
                                                    "data/steps30/*.jsonl"])
    ap.add_argument("--climbs", nargs="*", default=["data/climbs/climbs_*.jsonl"])
    ap.add_argument("--unknots", nargs="*", default=["data/unknots/unknots_*.jsonl"])
    ap.add_argument("--advisor", nargs="*", default=["data/advisor/*.jsonl"])
    ap.add_argument("--traces", nargs="*", default=["data/traces/**/*.jsonl"])
    ap.add_argument("--slack", type=int, default=2, help="crossings over its start a problem may climb, "
                                                         "outside the atlas")
    ap.add_argument("--key-sample", type=float, default=.01,
                    help="share of atlas rows whose canonical key is recomputed")
    ap.add_argument("--eval-name", default="eval")
    ap.add_argument("--eval-splits", default="test,novel", help="splits to sample from, or all")
    ap.add_argument("--per-atlas", type=int, default=30, help="atlas problems per knot, crossings and class")
    ap.add_argument("--per-tangles", type=int, default=15, help="tangles per steps, c* bucket and S2 outcome")
    ap.add_argument("--per-climbs", type=int, default=15, help="climbs per class and c* bucket")
    ap.add_argument("--per-unknots", type=int, default=10, help="hard unknots per file and 5 crossings")
    ap.add_argument("--budget", type=int, default=1000, help="expansions per method and problem")
    ap.add_argument("--r3-budget", type=int, default=5000, help="most diagrams one R3 search of S2 visits")
    ap.add_argument("--shard", default="0/1", metavar="K/N")
    ap.add_argument("--time-limit", type=float, default=540, help="seconds per --run, then exit 3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--examples", type=int, default=5)
    args = ap.parse_args()
    if args.self_test:
        return self_test(args)
    if args.build:
        return build(args)
    if args.eval:
        return make_eval(args)
    if args.run:
        return run(args)
    if args.show:
        return show(args)
    return summary(args)


if __name__ == "__main__":
    sys.exit(main())
