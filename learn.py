"""
learn.py

Step 8a: the first supervised models of the ladder, and the bench with them
guiding the searches of search.py.

  --extract   data/learn/*.npz: training and validation data from the bench's
              problems (bench.py --build), with nothing held out leaking in
  --train     one model, M0, M1 or M2 (--model), into data/learn/<name>/;
              it saves a checkpoint every --save-every seconds, stops after
              --time-limit and the same command continues it (exit code 3)
  --offline   a trained model on the atlas's val, test and novel states and
              on the val tangles: the best move and the value
  --bench     the guided searches on the bench's sample (eval.jsonl) with the
              budget of the baselines, checked as bench.py checks them, into
              data/bench/results_learned/<name>/; resumes like --train
  --summary   the guided searches next to the baselines, per family
  --self-test a small world, built, extracted, trained, run and checked

The data. Every atlas problem holds its optimal first moves (`opt`) and d,
dm and b; every tangle its recorded untangle, so each diagram along it has an
upper bound on d, the moves left. --extract keeps, per stratum (knot,
crossings, class), up to --per-train atlas problems of train (all plateaus
and climbs) and --per-val of val, chosen by a fixed hash, and --per-eval of
test and novel for --offline only; and up to --per-path diagrams along the
untangle of each train and val tangle, skipping every diagram that is a
problem outside train (bench.heldout_keys). Each is stored on the darts of
its map (features.py), the atlas ones with the rows of their optimal moves.

The models (features.py gives their inputs):
  M0  Dranowski et al.'s observation, without what needs an episode's
      history, and the kind and sign of each move, through an MLP: a
      reconstruction, which can pick a kind of move but not its place
  M1  an MLP on local features of each move
  M2  a network on the darts of the map: 4 rounds of
      h <- norm(h + MLP(h, h of the next, previous and twin darts)), a mean
      and max readout, and heads for the moves of a region (R1-, R2-, R3),
      of a dart (R1+) and of a pair of darts (R2+)
  Each also has a value head, d_hat = ceil((c - c*) / 2) + softplus(...),
  never below the bound A* uses.

The loss: -log of the probability the policy puts on the optimal moves
(atlas), Huber on d (atlas), and relu(d_hat - upper)^2 on the tangles'
diagrams, whose d is at most the moves left on their recorded way down.

The guided searches (search.py), each with --budget expansions:
  levin    Levin tree search with the policy, one breadth-first expansion
           after every --q guided ones (default 4)
  beam     a beam of --width (16): children by log pi, the best 4 x width
           re-ranked by the value
  astar    A* with the policy breaking ties of f: still the fewest moves
The method of a result is "<name> <search>".

Checks on every result, as in bench.py (exit code 1 on any failure): the
path replays with the coloring to its end, keeps a coloring and the knot's
invariants, has the peak it reports and stays within the cap; nothing ends
below c*, and solved means at c*; on exact labels a path takes at least d
moves and climbs at least to b, A*tie exactly d, and levin and A*tie are
never exhausted; on upper labels within the cap A*tie takes at most the
recorded moves and neither is exhausted; on climbs a path reaches b_min and
takes at least d_within's moves within its cap; at least one expansion per
move. And two against bench.py's own results on the same problem: A*tie
takes as many moves as A* when both solve, and levin solves within (q + 1)
times the expansions of BFS when BFS solved.

Expert iteration (step 9): a round k searches with a model the train and val
problems that no earlier round solved (--collect, by default the hard unknots
and the climbs, whose recorded ways down are none or loose), with the bench's
searches, budget and cap; --extract-found --round k writes
{train,val}_paths_r<k>.npz, the recorded ways down plus the shortest path
found per problem in the rounds before k, where it is the only one or shorter
than the recorded one (whose states it then replaces), skipping every diagram
that is a problem outside train; --train --paths-round k imitates them
(--found-share of the paths batch). --found-summary reports the rounds.

Needs the venv with torch (requirements.txt). Run from TDLQdl/:
    .venv/Scripts/python -B learn.py --self-test
"""

from __future__ import annotations
import argparse
import copy
import glob
import gzip
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
from array import array
from collections import Counter, defaultdict
from types import SimpleNamespace
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import features as FE
import search
import exact_bfs as X
import bench
from bench import to_pd, unit
from quandle import Diagram, Quandle
from moves import Move, apply, legal_moves, segment_coloring, is_coloring
from baseline import move_row
from untangle import tangle, replay, simplify_r3
from trace_data import coloring_quandle

KNOTS = ("0_1", "3_1", "4_1", "5_1", "5_2", "6_2")
CLASSES = ("monotone", "plateau", "climb")
DART_FIELDS = ("nxt", "prv", "twin", "region", "side", "label", "parity")
REGION_FIELDS = ("degree", "site", "ones")
STORES = ("train_atlas", "val_atlas", "eval_atlas", "train_tangles", "val_tangles")
SEARCHES = ("levin", "levinv", "beam", "beamnov", "astar")
METHOD = {"levin": "levin", "levinv": "levin+v", "beam": "beam", "beamnov": "beam nov", "astar": "A*tie"}
OPTIMAL = {"astar"}                        # the fewest moves within the cap
COMPLETE = {"levin", "levinv", "astar"}    # exhausted is a proof
LEVIN = {"levin", "levinv"}
Q_DEFAULT, WIDTH_DEFAULT = 4, 16
INCOMPLETE = 3

E_OPT = "extract: an optimal move of a sampled atlas state leads to a state with d - 1"
E_SLOT = "extract: the rows of the optimal moves give the moves back"
E_HELD = "extract: no training diagram is a problem outside train"
E_PATH = "extract: a sampled tangle's untangle replays to c*"
E_STEP = "extract: the stored row of each recorded move is a legal move and gives the move back"
E_ALIGN = "colors: each state's darts, encoded again from its diagram, are the stored ones"
E_COLOR = "colors: a sampled state's coloring is a coloring of its diagram by its knot's quandle"
E_NONTRIV = "colors: every state of a knot whose quandle colors it non-constantly is so colored"
E_ONE = "extract: a problem's states are all recorded or all found"
F_SOLVED = "found: a path stored as found replays to c* within the cap, with its length, peak and invariants"
L_ASTAR = "learned: A*tie takes as many moves as A* when both solve"
L_LEVIN = "learned: levin solves within (q + 1) x the expansions of BFS when BFS solved"


# --------------------------------------------------------------------------
# storing encoded diagrams
# --------------------------------------------------------------------------

class Writer:
    """Encoded diagrams in flat arrays, each state holding offsets into them."""

    def __init__(self, moves: bool):
        self.moves = moves
        self.s = defaultdict(list)
        self.d = {f: array("h") for f in DART_FIELDS}
        self.r = {f: array("h") for f in REGION_FIELDS}
        self.pairs, self.opt = array("h"), array("h")
        self.nd = self.nr = self.np = self.no = 0

    def __len__(self):
        return len(self.s["n_darts"])

    def add(self, enc: FE.Encoded, opt: Optional[np.ndarray] = None, **scalars):
        s = self.s
        for k, v in scalars.items():
            s[k].append(v)
        s["dart_off"].append(self.nd)
        s["n_darts"].append(enc.n_darts)
        s["region_off"].append(self.nr)
        s["n_regions"].append(enc.n_regions)
        for f in DART_FIELDS:
            self.d[f].extend(getattr(enc, f).tolist())
        for f in REGION_FIELDS:
            self.r[f].extend(getattr(enc, f).tolist())
        self.nd += enc.n_darts
        self.nr += enc.n_regions
        if self.moves:
            s["pair_off"].append(self.np)
            s["n_pairs"].append(len(enc.pairs))
            self.pairs.extend(enc.pairs.ravel().tolist())
            self.np += len(enc.pairs)
            s["opt_off"].append(self.no)
            s["n_opt"].append(len(opt))
            self.opt.extend(np.asarray(opt).ravel().tolist())
            self.no += len(opt)

    def save(self, path: str):
        arrays = {k: np.asarray(v, dtype=np.int64) for k, v in self.s.items()}
        for f in DART_FIELDS:
            arrays[f] = np.frombuffer(self.d[f], dtype=np.int16).copy()
        for f in REGION_FIELDS:
            arrays[f] = np.frombuffer(self.r[f], dtype=np.int16).copy()
        if self.moves:
            arrays["pairs"] = np.frombuffer(self.pairs, dtype=np.int16).reshape(-1, 2).copy()
            arrays["opt"] = np.frombuffer(self.opt, dtype=np.int16).reshape(-1, 3).copy()
        with open(path + ".tmp", "wb") as f:
            np.savez(f, **arrays)
        os.replace(path + ".tmp", path)


def _ranges(starts, lens) -> np.ndarray:
    """The indices start .. start + len - 1 of every range, one after another."""
    starts, lens = np.asarray(starts, dtype=np.int64), np.asarray(lens, dtype=np.int64)
    if lens.sum() == 0:
        return np.zeros(0, dtype=np.int64)
    return np.repeat(starts - (np.cumsum(lens) - lens), lens) + np.arange(lens.sum())


def _key(k, a, b) -> np.ndarray:
    return (np.asarray(k, dtype=np.int64) << 42) | (np.asarray(a, dtype=np.int64) << 21) | np.asarray(b, dtype=np.int64)


def colors_path(path: str) -> str:
    return path[:-len(".npz")] + ".colors.npz"


class Store:
    """The arrays a Writer saved, read into memory, and batches of them; with
    a coloring per state when --extract-colors wrote one next to it."""

    def __init__(self, path: str):
        with np.load(path) as z:
            self.z = {k: z[k] for k in z.files}
        self.n = len(self.z["n_darts"])
        self.moves = "pair_off" in self.z
        self.colored = os.path.exists(colors_path(path))
        if self.colored:
            with np.load(colors_path(path)) as z:
                self.z["color"], self.z["nontrivial"] = z["color"], z["nontrivial"]
            assert len(self.z["color"]) == len(self.z["nxt"]) and len(self.z["nontrivial"]) == self.n, path

    def __len__(self):
        return self.n

    def __getitem__(self, name):
        return self.z[name]

    def batch(self, idx):
        """(features.Batch of these states with the rows of every legal move,
        whether each row is an optimal move) for stores with moves."""
        z, idx = self.z, np.asarray(idx, dtype=np.int64)
        S = len(idx)
        nd, nr = z["n_darts"][idx], z["n_regions"][idx]
        ds, rs = _ranges(z["dart_off"][idx], nd), _ranges(z["region_off"][idx], nr)
        doff, roff = np.cumsum(nd) - nd, np.cumsum(nr) - nr
        dshift = np.repeat(doff, nd)
        dart_state, region_state = np.repeat(np.arange(S), nd), np.repeat(np.arange(S), nr)
        g = lambda f: z[f][ds].astype(np.int64)
        site = z["site"][rs].astype(np.int64)
        crossings = z["crossings"][idx]
        has_site = np.stack([np.bincount(region_state[site == k], minlength=S) > 0 for k in (1, 2, 3)],
                            1).astype(np.float32)
        numbers = np.stack([crossings / 10, np.ones(S), ((has_site[:, 0] + has_site[:, 1]) > 0),
                            np.ones(S)], 1).astype(np.float32)
        target = np.zeros(0, dtype=bool)
        kind = a = b = row_state = np.zeros(0, dtype=np.int64)
        if self.moves:
            sel = np.flatnonzero(site > 0)
            D = len(ds)
            npairs = z["n_pairs"][idx]
            ps = _ranges(z["pair_off"][idx], npairs)
            pshift = np.repeat(doff, npairs)
            pairs = z["pairs"][ps].astype(np.int64)
            kind = np.concatenate([site[sel] - 1, np.full(2 * D, 3), np.full(len(ps), 4)])
            a = np.concatenate([sel, np.repeat(np.arange(D), 2), pairs[:, 0] + pshift])
            b = np.concatenate([np.zeros(len(sel), dtype=np.int64), np.tile([0, 1], D), pairs[:, 1] + pshift])
            row_state = np.concatenate([region_state[sel], np.repeat(dart_state, 2), np.repeat(np.arange(S), npairs)])
            nopt = z["n_opt"][idx]
            os_ = _ranges(z["opt_off"][idx], nopt)
            ostate = np.repeat(np.arange(S), nopt)
            ok, oa, ob = z["opt"][os_].astype(np.int64).T
            oa = oa + np.where(ok < 3, roff[ostate], doff[ostate])
            ob = ob + np.where(ok == 4, doff[ostate], 0)
            target = np.isin(_key(kind, a, b), _key(ok, oa, ob))
            assert target.sum() == len(os_), "every optimal move is a legal move"
        B = FE.Batch(
            n_states=S, crossings=crossings, c_star=z["c_star"][idx], numbers=numbers, has_site=has_site,
            degree=z["degree"][rs].astype(np.int64), site=site, ones=z["ones"][rs].astype(np.int64),
            region_state=region_state, region=g("region") + np.repeat(roff, nd), side=g("side"),
            nxt=g("nxt") + dshift, prv=g("prv") + dshift, twin=g("twin") + dshift, label=g("label"),
            parity=g("parity"), dart_state=dart_state, kind=kind, a=a, b=b, row_state=row_state,
            color=g("color") if self.colored else None)
        return B, target


# --------------------------------------------------------------------------
# --extract
# --------------------------------------------------------------------------

def problem_key(p) -> bytes:
    """The key bench.py deduplicates by; the atlas stores its own canonical keys."""
    return X.encode(to_pd(p["pd"])) if p["source"] == "atlas" else bench.diagram_key(p["pd"])


def atlas_store(split: str) -> Optional[str]:
    return {"train": "train_atlas", "val": "val_atlas", "test": "eval_atlas", "novel": "eval_atlas"}.get(split)


def extract(args) -> int:
    t0 = time.time()
    path = os.path.join(args.bench, "problems.jsonl.gz")
    os.makedirs(args.out, exist_ok=True)

    # first pass: what is held out, and how many atlas problems each stratum has
    held = set()
    hashes: Dict[tuple, array] = defaultdict(lambda: array("d"))
    n_problems = 0
    for p in bench.read_problems(path):
        n_problems += 1
        if p["split"] != "train":
            held.add(problem_key(p))
        store = atlas_store(p["split"]) if p["source"] == "atlas" else None
        if store:
            hashes[(store, p["knot"], p["crossings"], p["label"]["class"])].append(unit("learn:" + p["id"]))
    limit = {"train_atlas": args.per_train, "val_atlas": args.per_val, "eval_atlas": args.per_eval}
    cutoff = {}
    for k, us in hashes.items():
        n = limit[k[0]] if not (k[0] == "train_atlas" and k[3] != "monotone") else len(us)
        cutoff[k] = sorted(us)[n - 1] if len(us) > n else 2.0
    print(f"read {n_problems} problems, {len(held)} held out, {len(hashes)} atlas strata, "
          f"{time.time() - t0:.0f}s")

    # second pass: encode
    writers = {s: Writer(moves=s.endswith("atlas")) for s in STORES}
    checks = {E_OPT: True, E_SLOT: True, E_HELD: True, E_PATH: True}
    rng = random.Random(f"{args.seed}:learn")
    sampled: Dict[bytes, int] = {}             # key of an optimal child -> its d, to check in the third pass
    goal_ok = True
    skipped, counts, path_checks = Counter(), Counter(), 0
    t = time.time()
    for line, p in enumerate(bench.read_problems(path)):
        if p["source"] == "atlas":
            store = atlas_store(p["split"])
            k = (store, p["knot"], p["crossings"], p["label"]["class"]) if store else None
            if not store or unit("learn:" + p["id"]) > cutoff[k]:
                continue
            pd, lab = to_pd(p["pd"]), p["label"]
            enc = FE.encode(pd)
            opt = [Move(*r) for r in lab["opt"]]
            R = FE.rows(enc, opt)
            checks[E_SLOT] &= [FE.move_of(enc, r) for r in R] == opt and len(R) > 0
            if store == "train_atlas":
                checks[E_HELD] &= X.encode(pd) not in held
            if rng.random() < args.check_share:
                for m in opt:
                    Q = apply(pd, m)[0]
                    if lab["d"] == 1:
                        goal_ok &= len(Q) == p["c_star"]
                    else:
                        sampled[X.key_of(Q)] = lab["d"] - 1
            writers[store].add(enc, R, line=line, crossings=len(pd), c_star=p["c_star"], d=lab["d"],
                               dm=-1 if lab["dm"] is None else lab["dm"], b=lab["b"],
                               cls=CLASSES.index(lab["class"]), knot=KNOTS.index(p["knot"]))
            counts[store] += 1
        elif p["source"] == "tangles" and p["split"] in ("train", "val"):
            store = p["split"] + "_tangles"
            path_rows = p["label"]["path"]
            L = len(path_rows)
            chosen = sorted(range(L), key=lambda x: unit(f"learn:{p['id']}:{x}"))[:args.per_path]
            full = rng.random() < args.path_share
            last = L if full else max(chosen)
            P = to_pd(p["pd"])
            for x in range(last + 1):
                if x in chosen:
                    if store == "train_tangles" and X.key_of(P) in held:
                        skipped["held"] += 1
                    else:
                        writers[store].add(FE.encode(P), line=line, step=x, crossings=len(P), c_star=p["c_star"],
                                           upper=L - x, steps=p["info"]["steps"])
                        counts[store] += 1
                if x < L:
                    P = apply(P, Move(*path_rows[x]))[0]
            if full:
                checks[E_PATH] &= len(P) == p["c_star"]
                path_checks += 1
    print(f"encoded {dict(counts)}, skipped {dict(skipped)} held-out diagrams along train tangles, "
          f"{time.time() - t:.0f}s")

    # third pass: the sampled optimal moves lead to atlas states with d - 1
    found = {}
    for p in bench.read_problems(path):
        if p["source"] == "atlas":
            k = X.encode(to_pd(p["pd"]))
            if k in sampled:
                found[k] = p["label"]["d"]
    checks[E_OPT] = goal_ok and all(found.get(k) == d for k, d in sampled.items())
    for s, w in writers.items():
        w.save(os.path.join(args.out, s + ".npz"))
    summary = {"problems": n_problems, "held": len(held), "counts": dict(counts), "skipped": dict(skipped),
               "opt_checked": len(sampled), "paths_checked": path_checks,
               "params": {k: getattr(args, k) for k in ("per_train", "per_val", "per_eval", "per_path", "seed")},
               "checks": checks, "passed": all(checks.values()), "seconds": round(time.time() - t0)}
    with open(os.path.join(args.out, "extract.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    for name, ok in checks.items():
        print(f"  {name:75s} {'ok' if ok else 'FAILED'}")
    print(f"  ({len(sampled)} optimal children and {path_checks} whole paths checked)")
    print(f"wrote {args.out}/*.npz, {time.time() - t0:.0f}s")
    return 0 if summary["passed"] else 1


PATH_SOURCES = ("tangles", "climbs")
PATH_FROM = ("tangle", "A*", "composite", "walk")
PATH_STORES = ("train_paths", "val_paths")
SRC_FOUND = 2                                      # src of a state along a path --collect found
FOUND_SOURCES = ("tangles", "climbs", "unknots", "advisor", "traces")


def extract_paths(args, rnd: Optional[int] = None) -> int:
    """train_paths.npz and val_paths.npz: diagrams along the recorded ways
    down of the train and val tangles and climbs, each with the row of its
    recorded next move (to imitate) and the moves left (an upper bound on d).

    With rnd (--extract-found --round k): {train,val}_paths_r<k>.npz, the same
    states plus those along the paths --collect found in the rounds before k:
    the shortest per problem, used where the problem has no recorded way down
    or a longer one, whose recorded states it then replaces. Every diagram of a
    found path but its end is stored, with src SRC_FOUND, frm its round and
    source the problem's source; the train ones skip the held-out diagrams too."""
    t0 = time.time()
    path = os.path.join(args.bench, "problems.jsonl.gz")
    os.makedirs(args.out, exist_ok=True)
    held = set()
    for p in bench.read_problems(path):
        if p["split"] != "train":
            held.add(problem_key(p))
    print(f"{len(held)} held out, {time.time() - t0:.0f}s")
    found = {}
    if rnd is not None:
        found = best_found([r for r in load_found(found_dir(args)) if r["round"] < rnd])
        print(f"{len(found)} problems with a path found before round {rnd}")
    suffix = "" if rnd is None else f"_r{rnd}"
    writers = {s: Writer(moves=True) for s in ("train_paths", "val_paths")}
    checks = {E_PATH: True, E_STEP: True}       # the held-out filter is recomputed by the self-test
    rng = random.Random(f"{args.seed}:learn:paths")
    skipped, counts, path_checks = Counter(), Counter(), Counter()
    used = Counter()
    for line, p in enumerate(bench.read_problems(path)):
        if p["split"] not in ("train", "val"):
            continue
        recorded = p["source"] in PATH_SOURCES and p["label"]["kind"] == "upper"
        f = found.get(line)
        if not recorded and f is None:
            continue
        assert f is None or f["id"] == p["id"], ("a found line names another problem", line, f["id"])
        full = rng.random() < args.path_share if recorded else False   # the draws of the recorded paths alone
        store = p["split"] + "_paths"
        if f is not None and (not recorded or f["length"] < p["label"]["upper"]):
            rows_ = f["path"]
            L = len(rows_)
            chosen, full = set(range(L)), True
            src, frm, steps, what = SRC_FOUND, f["round"], 0, "found " + p["source"]
            used[(store, p["source"], "replaces" if recorded else "new")] += 1
        else:
            rows_ = p["label"]["path"]
            L = len(rows_)
            what = p["source"]
            if p["source"] == "tangles":
                # the same diagrams as 8a's tangle stores
                chosen = set(sorted(range(L), key=lambda x: unit(f"learn:{p['id']}:{x}"))[:args.per_path])
                src, frm, steps = 0, 0, p["info"]["steps"]
            else:
                chosen = set(sorted(range(L), key=lambda x: unit(f"learn:{p['id']}:{x}"))[:args.per_climb])
                src, frm, steps = 1, PATH_FROM.index(p["label"]["from"]), 0
        extra = {} if rnd is None else {"source": FOUND_SOURCES.index(p["source"])}
        last = L if full else max(chosen)
        P = to_pd(p["pd"])
        for x in range(last + 1):
            if x in chosen:
                if store == "train_paths" and X.key_of(P) in held:
                    skipped[what] += 1
                else:
                    enc = FE.encode(P)
                    m = Move(*rows_[x])
                    R = FE.rows(enc, [m])
                    checks[E_STEP] &= FE.move_of(enc, R[0]) == m and tuple(R[0]) in set(map(tuple, FE.table(enc)))
                    writers[store].add(enc, R, line=line, step=x, crossings=len(P), c_star=p["c_star"],
                                       upper=L - x, src=src, frm=frm, steps=steps, **extra)
                    counts[(store, what)] += 1
            if x < L:
                P = apply(P, Move(*rows_[x]))[0]
        if full:
            checks[E_PATH] &= len(P) == p["c_star"]
            path_checks[what] += 1
    if rnd is not None:
        # a problem's states are all recorded or all found
        checks[E_ONE] = True
        for w in writers.values():
            kinds = defaultdict(set)
            for line, src in zip(w.s["line"], w.s["src"]):
                kinds[line].add(src == SRC_FOUND)
            checks[E_ONE] &= all(len(k) == 1 for k in kinds.values())
    for s, w in writers.items():
        w.save(os.path.join(args.out, s + suffix + ".npz"))
    print(f"encoded {dict((f'{a} {b}', n) for (a, b), n in counts.items())}, skipped held-out diagrams "
          f"along train paths {dict(skipped)}, {time.time() - t0:.0f}s")
    summary = {"held": len(held), "counts": {f"{a} {b}": n for (a, b), n in counts.items()},
               "skipped": dict(skipped), "paths_checked": dict(path_checks),
               "params": {k: getattr(args, k) for k in ("per_path", "per_climb", "path_share", "seed")},
               "checks": checks, "passed": all(checks.values()), "seconds": round(time.time() - t0)}
    if rnd is not None:
        summary.update(round=rnd, found_used={" ".join(k): n for k, n in used.items()})
        print(f"found paths used: {summary['found_used']}")
    with open(os.path.join(args.out, f"extract_paths{suffix}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    for name, ok in checks.items():
        print(f"  {name:75s} {'ok' if ok else 'FAILED'}")
    print(f"  ({dict(path_checks)} whole paths checked)")
    return 0 if summary["passed"] else 1


def extract_colors(args) -> int:
    """<store>.colors.npz next to every store: a coloring of each state by its
    knot's quandle (trace_data.coloring_quandle, as the bench colors), as the
    color class of each dart. An atlas state gets a random coloring, non-constant
    when one exists; the states along a recorded path get the start's random
    coloring carried by the recorded moves, as a search carries it."""
    from check_moves import random_coloring
    t0 = time.time()
    path = os.path.join(args.bench, "problems.jsonl.gz")
    names = [s for s in STORES + PATH_STORES if os.path.exists(os.path.join(args.out, s + ".npz"))]
    need = set()
    for s in names:
        with np.load(os.path.join(args.out, s + ".npz")) as z:
            need.update(z["line"].tolist())
    problems = {}
    for line, p in enumerate(bench.read_problems(path)):
        if line in need:
            problems[line] = {"id": p["id"], "pd": p["pd"], "quandle": p["quandle"],
                              "path": p["label"].get("path")}
    print(f"{len(problems)} problems for {', '.join(names)}, {time.time() - t0:.0f}s")
    checks = {E_ALIGN: True, E_COLOR: True, E_NONTRIV: True}
    rng = random.Random(f"{args.seed}:colors")
    report = {}
    quandles = {}

    def start_coloring(p, P):
        q = p["quandle"]
        if q is None:
            return None, None
        if tuple(q) not in quandles:
            quandles[tuple(q)] = Quandle.alexander(*q)
        D = Diagram.from_pd(P)
        return quandles[tuple(q)], segment_coloring(D, random_coloring(D, q[0], q[1],
                                                                        random.Random(f"{args.seed}:color:{p['id']}")))

    for s in names:
        out = colors_path(os.path.join(args.out, s + ".npz"))
        if os.path.exists(out) and not getattr(args, "redo", False):
            with np.load(out) as z:
                report[s] = {"states": len(z["nontrivial"]), "nontrivial": int(z["nontrivial"].sum()),
                             "colorings_checked": "earlier run"}
            print(f"  {s}: done earlier ({out}), kept")
            continue
        st = Store(os.path.join(args.out, s + ".npz"))
        color = np.zeros(len(st["nxt"]), dtype=np.int16)
        nontrivial = np.zeros(len(st), dtype=bool)
        # the states of each problem, by their step along its recorded path (atlas states have none)
        steps = st["step"] if "step" in st.z else np.zeros(len(st), dtype=np.int64)
        by_line = defaultdict(list)
        for x in range(len(st)):
            by_line[int(st["line"][x])].append((int(steps[x]), x))
        checked = 0
        for line, xs in by_line.items():
            p = problems[line]
            P = to_pd(p["pd"])
            Q, C = start_coloring(p, P)
            at = 0
            for step, x in sorted(xs):
                while at < step:
                    P, C = apply(P, Move(*p["path"][at]), C, Q)
                    at += 1
                enc = FE.encode(P)
                o, n = int(st["dart_off"][x]), int(st["n_darts"][x])
                checks[E_ALIGN] &= n == enc.n_darts and all(
                    np.array_equal(st[f][o:o + n], getattr(enc, f)) for f in ("nxt", "twin", "label", "parity"))
                if C is None:
                    cls = np.zeros(n, dtype=np.int64)
                else:
                    cls = FE.color_classes(enc, C)
                    checks[E_NONTRIV] &= cls.max() > 0
                    if rng.random() < args.check_share * 10:
                        checks[E_COLOR] &= is_coloring(P, C, Q)
                        checked += 1
                color[o:o + n] = cls
                nontrivial[x] = cls.max() > 0
        with open(out + ".tmp", "wb") as f:
            np.savez(f, color=color, nontrivial=nontrivial)
        os.replace(out + ".tmp", out)
        report[s] = {"states": len(st), "nontrivial": int(nontrivial.sum()), "colorings_checked": checked}
        print(f"  {s}: {len(st)} states, {int(nontrivial.sum())} colored non-constantly, {checked} colorings "
              f"checked, {time.time() - t0:.0f}s")
        del st
    checks = {k: bool(v) for k, v in checks.items()}
    summary = {"stores": report, "checks": checks, "passed": all(checks.values()), "seed": args.seed,
               "seconds": round(time.time() - t0)}
    with open(os.path.join(args.out, "extract_colors.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    for name, ok in checks.items():
        print(f"  {name:75s} {'ok' if ok else 'FAILED'}")
    return 0 if summary["passed"] else 1


# --------------------------------------------------------------------------
# the models
# --------------------------------------------------------------------------

def state_features(B: FE.Batch) -> np.ndarray:
    """(S, 8): M1's value input, counts of the whole diagram."""
    S, n = B.n_states, B.crossings.astype(np.float32)
    sites = np.stack([np.bincount(B.region_state[B.site == k], minlength=S) for k in (1, 2, 3)], 1) / n[:, None]
    labels = np.bincount(B.dart_state, weights=B.label, minlength=S) / (4 * n)
    return np.concatenate([(n / 10)[:, None], B.has_site, sites, labels[:, None]], 1).astype(np.float32)


def tensors(B: FE.Batch, kind: str) -> dict:
    """The torch inputs of a model of this kind."""
    S = B.n_states
    lb = np.ceil((B.crossings - B.c_star) / 2)
    T = {"S": S, "row_state": torch.from_numpy(B.row_state.astype(np.int64)),
         "lb": torch.from_numpy(lb.astype(np.float32)), "M": len(B.kind)}
    if kind == "M0":
        T["x_rows"] = torch.from_numpy(FE.m0_features(B))
        T["x_state"] = torch.from_numpy(B.numbers)
        return T
    if kind == "M1":
        T["x_rows"] = torch.from_numpy(FE.move_features(B))
        T["x_state"] = torch.from_numpy(state_features(B))
        return T
    L = lambda x: torch.from_numpy(np.asarray(x, dtype=np.int64))
    x_dart = FE.dart_features(B)
    if kind == "M4":
        assert B.color is not None, "M4 needs the coloring of every state"
        x_dart = np.concatenate([x_dart, FE.color_features(B)], 1)
        T["cls"] = L(B.color)
    T.update(x_dart=torch.from_numpy(x_dart), nxt=L(B.nxt), prv=L(B.prv), twin=L(B.twin),
             region=L(B.region), dart_state=L(B.dart_state), R=len(B.degree),
             degree=torch.from_numpy(B.degree.astype(np.float32)),
             cross=torch.from_numpy((B.crossings / 10).astype(np.float32)))
    i0, i3, i4 = (np.flatnonzero(B.kind < 3), np.flatnonzero(B.kind == 3), np.flatnonzero(B.kind == 4))
    a4, b4 = B.a[i4], B.b[i4]
    k = B.degree[B.region[a4]]
    off = (B.side[b4] - B.side[a4]) % np.maximum(k, 1)
    gap = np.stack([off / np.maximum(k, 1), off == 1, off == k - 1], 1).astype(np.float32)
    T.update(i0=L(i0), a0=L(B.a[i0]), k0=F.one_hot(L(B.kind[i0]), 3).float(), s0=L(B.row_state[i0]),
             i3=L(i3), a3=L(B.a[i3]), sign3=torch.from_numpy(np.where(B.b[i3] == 0, 1.0, -1.0).astype(np.float32))[:, None],
             s3=L(B.row_state[i3]), i4=L(i4), a4=L(a4), b4=L(b4), gap4=torch.from_numpy(gap), s4=L(B.row_state[i4]))
    if kind != "M2":
        # attention: each dart's place among its diagram's darts (they are contiguous), and the padding
        count = np.bincount(B.dart_state, minlength=S)
        pos = np.arange(len(B.dart_state)) - (np.cumsum(count) - count)[B.dart_state]
        dmax = int(count.max())
        pad = np.arange(dmax)[None, :] >= count[:, None]
        T.update(pos=L(pos), dmax=dmax, pad=torch.from_numpy(pad),
                 padbias=torch.from_numpy(np.where(pad, -1e9, 0.0).astype(np.float32)))
    return T


def mlp(i: int, h: int, o: int) -> nn.Module:
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


class Flat(nn.Module):
    """M0 and M1: an MLP per move, and one per diagram for the value."""

    def __init__(self, kind: str, hidden: int = 64, **_):
        super().__init__()
        self.kind = kind
        rows, states = (FE.M0_SIZE, 4) if kind == "M0" else (FE.MOVE_SIZE, 8)
        self.pol, self.val = mlp(rows, hidden, 1), mlp(states, hidden, 1)

    def forward(self, T):
        z = self.pol(T["x_rows"]).squeeze(-1)
        v = T["lb"] + F.softplus(self.val(T["x_state"]).squeeze(-1))
        return z, v


class Attention(nn.Module):
    """M3: a pre-norm transformer block over the darts of each diagram. The
    darts of a batch are padded per diagram, and the padding is masked, so no
    dart attends to another diagram's. M4: each head also adds a learned bias
    to the pairs of darts whose segments have the same color."""

    def __init__(self, H: int, heads: int = 4, colored: bool = False):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(H), nn.LayerNorm(H)
        self.attn = nn.MultiheadAttention(H, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(H, 2 * H), nn.ReLU(), nn.Linear(2 * H, H))
        self.same = nn.Parameter(torch.zeros(heads)) if colored else None

    def forward(self, h, T, same=None):
        S, L, ds, pos = T["S"], T["dmax"], T["dart_state"], T["pos"]
        x = h.new_zeros(S, L, h.shape[1])
        x[ds, pos] = self.norm1(h)
        if self.same is None:
            a = self.attn(x, x, x, key_padding_mask=T["pad"], need_weights=False)[0]
        else:
            # (S, heads, L, L): the color bias, and the padded keys masked
            bias = same[:, None] * self.same[None, :, None, None] + T["padbias"][:, None, None, :]
            a = self.attn(x, x, x, attn_mask=bias.reshape(S * self.heads, L, L), need_weights=False)[0]
        h = h + a[ds, pos]
        return h + self.ff(self.norm2(h))


class DartNet(nn.Module):
    """M2: message passing on the darts of the map. M3: with attention over
    all the darts of the diagram after rounds 2 and 4. M4: M3 with the
    coloring, as features per dart (features.color_features) and as a bias
    of attention between darts of the same color."""

    def __init__(self, kind: str = "M2", hidden: int = 64, layers: int = 4, heads: int = 4, **_):
        super().__init__()
        self.kind, H = kind, hidden
        self.colored = kind == "M4"
        self.inp = nn.Linear(FE.DART_SIZE + (FE.COLOR_SIZE if self.colored else 0), H)
        self.steps = nn.ModuleList([nn.Sequential(nn.Linear(4 * H, H), nn.ReLU(), nn.Linear(H, H))
                                    for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(H) for _ in range(layers)])
        # after which rounds (0-based) a block of attention comes
        self.after = [x for x in (1, 3) if x < layers] if kind in ("M3", "M4") else []
        self.attention = nn.ModuleList([Attention(H, heads, self.colored) for _ in self.after])
        self.removal = mlp(3 * H + 3, H, 1)
        self.kink = mlp(3 * H + 1, H, 1)
        self.bigon = mlp(4 * H + 3, H, 1)
        self.val = mlp(2 * H + 1, H, 1)

    def forward(self, T):
        h = torch.relu(self.inp(T["x_dart"]))
        blocks = dict(zip(self.after, self.attention))
        same = None
        if self.colored:
            cls = torch.full((T["S"], T["dmax"]), -1, dtype=torch.int64)
            cls[T["dart_state"], T["pos"]] = T["cls"]
            same = (cls[:, :, None] == cls[:, None, :]).float()
        for x, (step, norm) in enumerate(zip(self.steps, self.norms)):
            h = norm(h + step(torch.cat([h, h[T["nxt"]], h[T["prv"]], h[T["twin"]]], 1)))
            if x in blocks:
                h = blocks[x](h, T, same)
        S, H, ds = T["S"], h.shape[1], T["dart_state"]
        count = torch.bincount(ds, minlength=S).clamp_min(1).float()[:, None]
        mean = torch.zeros(S, H).index_add(0, ds, h) / count
        top = torch.full((S, H), -1e9).scatter_reduce(0, ds[:, None].expand(-1, H), h, reduce="amax",
                                                      include_self=False)
        g = torch.cat([mean, top], 1)
        e = torch.zeros(T["R"], H).index_add(0, T["region"], h) / T["degree"].clamp_min(1)[:, None]
        z = torch.zeros(T["M"])
        if len(T["i0"]):
            z = z.index_copy(0, T["i0"], self.removal(torch.cat([e[T["a0"]], g[T["s0"]], T["k0"]], 1)).squeeze(-1))
        if len(T["i3"]):
            z = z.index_copy(0, T["i3"], self.kink(torch.cat([h[T["a3"]], g[T["s3"]], T["sign3"]], 1)).squeeze(-1))
        if len(T["i4"]):
            z = z.index_copy(0, T["i4"], self.bigon(torch.cat([h[T["a4"]], h[T["b4"]], g[T["s4"]], T["gap4"]],
                                                              1)).squeeze(-1))
        v = T["lb"] + F.softplus(self.val(torch.cat([g, T["cross"][:, None]], 1)).squeeze(-1))
        return z, v


DART_MODELS = ("M2", "M3", "M4")
MODELS = ("M0", "M1") + DART_MODELS


def build_model(kind: str, **hp) -> nn.Module:
    return DartNet(kind, **hp) if kind in DART_MODELS else Flat(kind, **hp)


def policy_terms(z, row_state, target, S):
    """Per state: -log of the probability on the optimal moves, and whether
    every move with the top score is optimal."""
    m = torch.full((S,), -1e30).scatter_reduce(0, row_state, z.detach(), reduce="amax", include_self=False)
    e = torch.exp(z - m[row_state])
    tot = torch.zeros(S).index_add(0, row_state, e)
    good = torch.zeros(S).index_add(0, row_state, e * target.float())
    nll = torch.log(tot) - torch.log(good.clamp_min(1e-30))
    top = z.detach() >= m[row_state]
    bad = torch.zeros(S).index_add(0, row_state, (top & ~target).float())
    return nll, bad == 0


# --------------------------------------------------------------------------
# --train
# --------------------------------------------------------------------------

EPOCHS = {"M0": 6, "M1": 10, "M2": 30, "M3": 12, "M4": 12}


def model_dir(args) -> str:
    return os.path.join(args.out, args.name or args.model)


def load_stores(folder: str, names) -> Dict[str, Store]:
    return {n: Store(os.path.join(folder, n + ".npz")) for n in names}


def evaluate_atlas(model, store: Store, idx=None, chunk: int = 512):
    """Per state: (nll, top move optimal, d_hat)."""
    idx = np.arange(len(store)) if idx is None else np.asarray(idx)
    out = [], [], []
    with torch.inference_mode():
        for x in range(0, len(idx), chunk):
            B, target = store.batch(idx[x:x + chunk])
            T = tensors(B, model.kind)
            z, v = model(T)
            nll, ok = policy_terms(z, T["row_state"], torch.from_numpy(target), T["S"])
            out[0].append(nll.numpy()), out[1].append(ok.numpy()), out[2].append(v.numpy())
    return tuple(np.concatenate(o) if o else np.zeros(0) for o in out)


def evaluate_values(model, store: Store, chunk: int = 512) -> np.ndarray:
    out = []
    with torch.inference_mode():
        for x in range(0, len(store), chunk):
            B, _ = store.batch(np.arange(x, min(len(store), x + chunk)))
            out.append(model(tensors(B, model.kind))[1].numpy())
    return np.concatenate(out) if out else np.zeros(0)


def evaluate_paths(model, store: Store, idx=None, chunk: int = 256):
    """Per state of a paths store: (-log p(recorded move), the moves scored
    above it, d_hat)."""
    idx = np.arange(len(store)) if idx is None else np.asarray(idx)
    out = [], [], []
    with torch.inference_mode():
        for x in range(0, len(idx), chunk):
            B, target = store.batch(idx[x:x + chunk])
            T = tensors(B, model.kind)
            z, v = model(T)
            nll, _ = policy_terms(z, T["row_state"], torch.from_numpy(target), T["S"])
            rs = T["row_state"]
            t = torch.zeros(T["S"]).index_copy(0, rs[torch.from_numpy(target)], z[torch.from_numpy(target)])
            above = torch.zeros(T["S"]).index_add(0, rs, (z > t[rs]).float())
            out[0].append(nll.numpy()), out[1].append(above.numpy()), out[2].append(v.numpy())
    return tuple(np.concatenate(o) if o else np.zeros(0) for o in out)


def path_pools(store: Store, source: str) -> Dict[str, np.ndarray]:
    """The states of a paths store to imitate, per source; a round's store
    (--extract-found) also has those along the paths found, last."""
    src = store["src"]
    pools = {"tangles": np.flatnonzero(src == 0)}
    if source == "all":
        pools["climbs"] = np.flatnonzero(src == 1)
    if (src == SRC_FOUND).any():
        pools["found"] = np.flatnonzero(src == SRC_FOUND)
    return pools


def paths_suffix(args) -> str:
    r = getattr(args, "paths_round", None)
    return "" if r is None else f"_r{r}"


def validate(model, stores, args) -> dict:
    va = stores["val_atlas"]
    nll, ok, v = evaluate_atlas(model, va)
    d = va["d"].astype(np.float32)
    huber = float(F.smooth_l1_loss(torch.from_numpy(v), torch.from_numpy(d)))
    out = {"nll": float(nll.mean()), "top1": float(ok.mean()), "value_mae": float(np.abs(v - d).mean()),
           "huber": huber}
    if args.paths_source == "none":
        vt = evaluate_values(model, stores["val_tangles"])
        up = stores["val_tangles"]["upper"].astype(np.float32)
        imit = 0.0
    else:
        vp = stores["val_paths"]
        pools = path_pools(vp, args.paths_source)
        idx = np.concatenate(list(pools.values()))
        pn, above, vt = evaluate_paths(model, vp, idx)
        up = vp["upper"][idx].astype(np.float32)
        imit = float(pn.mean())
        out.update(imit_nll=imit, imit_top1=float((above == 0).mean()), imit_top5=float((above < 5).mean()))
        if "found" in pools:
            nf = len(pools["found"])          # the last pool
            out.update(imit_nll_found=float(pn[-nf:].mean()), imit_top1_found=float((above[-nf:] == 0).mean()))
    onesided = float((np.maximum(vt - up, 0) ** 2).mean()) if len(vt) else 0.0
    out.update(over_upper=float((vt > up).mean()) if len(vt) else 0.0, onesided=onesided,
               loss=out["nll"] + args.w_value * huber + args.w_upper * onesided + args.w_imit * imit)
    return out


def save_atomic(obj, path: str):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def train(args) -> int:
    t0 = time.time()
    torch.set_num_threads(args.threads)
    folder = model_dir(args)
    os.makedirs(folder, exist_ok=True)
    paths = args.paths_source != "none"
    stores = load_stores(args.out, ("train_atlas", "val_atlas") + (() if paths else ("train_tangles", "val_tangles")))
    if paths:
        for s in ("train_paths", "val_paths"):     # a round's stores with --paths-round (step 9)
            stores[s] = Store(os.path.join(args.out, s + paths_suffix(args) + ".npz"))
    ta, tt = stores["train_atlas"], stores["train_paths" if paths else "train_tangles"]
    pools = path_pools(tt, args.paths_source) if paths else None
    found_share = getattr(args, "found_share", 0.0) if paths else 0.0
    if args.model == "M4":
        assert all(s.colored for s in stores.values()), "M4 needs --extract-colors first"
    n = len(ta) if args.limit_states is None else min(len(ta), args.limit_states)
    epochs = args.epochs or EPOCHS[args.model]
    hp = {"hidden": args.hidden or (32 if args.model == "M0" else 64), "layers": args.layers}
    torch.manual_seed(args.seed)
    model = build_model(args.model, **hp)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    ckpt_path = os.path.join(folder, "ckpt.pt")
    state = {"epoch": 0, "step": 0, "history": [], "best": None, "best_loss": None, "seconds": 0.0}
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
        print(f"resuming {folder} at epoch {state['epoch']}, step {state['step']}")
    steps = math.ceil(n / args.batch)
    params = sum(p.numel() for p in model.parameters())
    print(f"{args.model}: {params} parameters, {n} atlas and {len(tt)} tangle states for training, "
          f"{epochs} epochs of {steps} steps")

    def save():
        state["seconds"] += time.time() - mark[0]
        mark[0] = time.time()
        save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "state": state,
                     "kind": args.model, "hp": hp}, ckpt_path)

    mark, last_save, ran = [time.time()], time.time(), 0
    sums = Counter()
    while state["epoch"] < epochs:
        e = state["epoch"]
        perm = np.random.default_rng([args.seed, e]).permutation(n)
        while state["step"] < steps:
            if time.time() - t0 > args.time_limit or (args.max_steps is not None and ran >= args.max_steps):
                save()
                print(f"  stopped at epoch {e}, step {state['step']}: run it again to continue")
                return INCOMPLETE
            s = state["step"]
            model.train()
            B, target = ta.batch(perm[s * args.batch:(s + 1) * args.batch])
            T = tensors(B, args.model)
            z, v = model(T)
            nll, ok = policy_terms(z, T["row_state"], torch.from_numpy(target), T["S"])
            d = torch.from_numpy(ta["d"][perm[s * args.batch:(s + 1) * args.batch]].astype(np.float32))
            loss = nll.mean() + args.w_value * F.smooth_l1_loss(v, d)
            if len(tt) and args.tangle_batch:
                r = np.random.default_rng([args.seed, e, s])
                if not paths:
                    tidx = r.integers(0, len(tt), args.tangle_batch)
                else:
                    n_climbs = round(args.climb_share * args.tangle_batch) if "climbs" in pools else 0
                    n_found = round(found_share * args.tangle_batch) if "found" in pools else 0
                    tidx = np.concatenate([pools["tangles"][r.integers(0, len(pools["tangles"]),
                                                                       args.tangle_batch - n_climbs - n_found)]] +
                                          ([pools["climbs"][r.integers(0, len(pools["climbs"]), n_climbs)]]
                                           if n_climbs else []) +
                                          ([pools["found"][r.integers(0, len(pools["found"]), n_found)]]
                                           if n_found else []))
                Bt, tt_target = tt.batch(tidx)
                Tt = tensors(Bt, args.model)
                zt, vt = model(Tt)
                up = torch.from_numpy(tt["upper"][tidx].astype(np.float32))
                onesided = (F.relu(vt - up) ** 2).mean()
                loss = loss + args.w_upper * onesided
                sums["onesided"] += onesided.item()
                if paths:
                    imit, _ = policy_terms(zt, Tt["row_state"], torch.from_numpy(tt_target), Tt["S"])
                    loss = loss + args.w_imit * imit.mean()
                    sums["imit"] += imit.mean().item()
                    if n_found:
                        sums["imit_found"] += imit[-n_found:].mean().item()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sums["loss"] += loss.item()
            sums["top1"] += float(ok.float().mean())
            sums["n"] += 1
            state["step"] += 1
            ran += 1
            if time.time() - last_save > args.save_every:
                save()
                last_save = time.time()
        model.eval()
        val = validate(model, stores, args)
        row = {"epoch": e, "train_loss": sums["loss"] / max(1, sums["n"]), "train_top1": sums["top1"] / max(1, sums["n"]),
               **({"train_imit": sums["imit"] / max(1, sums["n"])} if paths else {}),
               **({"train_imit_found": sums["imit_found"] / max(1, sums["n"])} if paths and found_share else {}),
               **{"val_" + k: v for k, v in val.items()}, "seconds": round(state["seconds"] + time.time() - mark[0])}
        sums = Counter()
        state["history"].append(row)
        if state["best_loss"] is None or val["loss"] < state["best_loss"]:
            state["best_loss"], state["best"] = val["loss"], copy.deepcopy(model.state_dict())
        imit = (f"; recorded moves: val nll {val['imit_nll']:.3f}, top1 {val['imit_top1']:.3f}, "
                f"top5 {val['imit_top5']:.3f}") if paths else ""
        if "imit_nll_found" in val:
            imit += f"; found: val nll {val['imit_nll_found']:.3f}, top1 {val['imit_top1_found']:.3f}"
        print(f"  epoch {e}: train loss {row['train_loss']:.3f} top1 {row['train_top1']:.3f}; val nll {val['nll']:.3f} "
              f"top1 {val['top1']:.3f} value MAE {val['value_mae']:.3f}, tangles over the bound "
              f"{val['over_upper']:.3f}{imit}; {time.time() - t0:.0f}s")
        state["epoch"] += 1
        state["step"] = 0
        save()
        last_save = time.time()
    extract_info = json.load(open(os.path.join(args.out, "extract.json"), encoding="utf-8"))
    keys = ("batch", "tangle_batch", "lr", "w_value", "w_upper", "seed") + \
           (("paths_source", "w_imit", "climb_share") if paths else ()) + \
           (("paths_round", "found_share") if getattr(args, "paths_round", None) is not None else ())
    save_atomic({"kind": args.model, "hp": hp, "state": state["best"], "history": state["history"],
                 "best_loss": state["best_loss"], "params": params, "extract": extract_info["params"],
                 "args": {k: getattr(args, k) for k in keys}},
                os.path.join(folder, "model.pt"))
    print(f"wrote {folder}/model.pt (the epoch with the least val loss, {state['best_loss']:.3f}), "
          f"{time.time() - t0:.0f}s")
    return 0


def load_model(path: str) -> nn.Module:
    m = torch.load(path, weights_only=False)
    model = build_model(m["kind"], **m["hp"])
    model.load_state_dict(m["state"])
    return model.eval()


def model_path(args) -> str:
    return os.path.join(args.out, args.name, "model.pt")


# --------------------------------------------------------------------------
# --offline
# --------------------------------------------------------------------------

def bucket(c: int) -> str:
    lo = c // 10 * 10
    return f"{lo}-{lo + 9}"


def offline(args) -> int:
    torch.set_num_threads(args.threads)
    model = load_model(model_path(args))
    report = {}
    for name in ("val_atlas", "eval_atlas"):
        st = Store(os.path.join(args.out, name + ".npz"))
        nll, ok, v = evaluate_atlas(model, st)
        d = st["d"]
        groups = defaultdict(list)
        for x in range(len(st)):
            groups[f"{KNOTS[st['knot'][x]]} {CLASSES[st['cls'][x]]}"].append(x)
        report[name] = {g: {"n": len(ix), "top1": float(ok[ix].mean()), "nll": float(nll[ix].mean()),
                            "value_mae": float(np.abs(v[ix] - d[ix]).mean())} for g, ix in sorted(groups.items())}
        report[name]["all"] = {"n": len(st), "top1": float(ok.mean()), "nll": float(nll.mean()),
                               "value_mae": float(np.abs(v - d).mean())}
    st = Store(os.path.join(args.out, "val_tangles.npz"))
    vt, up, cr = evaluate_values(model, st), st["upper"], st["crossings"]
    groups = defaultdict(list)
    for x in range(len(st)):
        groups[bucket(int(cr[x]))].append(x)
    lb = np.ceil((cr - st["c_star"]) / 2)
    # d_hat = lb + softplus(...) > lb, so where the recorded way down is as short as lb it is always "over"
    report["val_tangles"] = {g: {"n": len(ix), "over_upper": float((vt[ix] > up[ix]).mean()),
                                 "over_half": float((vt[ix] > up[ix] + 0.5).mean()),
                                 "at_bound": float((up[ix] == lb[ix]).mean()),
                                 "ratio": float((vt[ix] / up[ix]).mean())} for g, ix in sorted(groups.items())}
    vp_path = os.path.join(args.out, "val_paths" + paths_suffix(args) + ".npz")
    if os.path.exists(vp_path):
        st = Store(vp_path)
        pn, above, vt = evaluate_paths(model, st)
        up, cr = st["upper"], st["crossings"]
        groups = defaultdict(list)
        for x in range(len(st)):
            what = "tangles" if st["src"][x] == 0 else "climbs " + PATH_FROM[st["frm"][x]] if st["src"][x] == 1 \
                else "found " + FOUND_SOURCES[st["source"][x]]
            groups[f"{what} {bucket(int(cr[x]))}"].append(x)
            groups[what].append(x)
        report["val_paths"] = {g: {"n": len(ix), "top1": float((above[ix] == 0).mean()),
                                   "top5": float((above[ix] < 5).mean()), "nll": float(pn[ix].mean()),
                                   "over_half": float((vt[ix] > up[ix] + 0.5).mean()),
                                   "ratio": float((vt[ix] / up[ix]).mean())} for g, ix in sorted(groups.items())}
    with open(os.path.join(args.out, args.name, "offline.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print_offline(args.name, report)
    return 0


def print_offline(name: str, report: dict):
    print(f"\n{name}: the top-scored moves all optimal (top1), -log p(optimal) (nll), |d_hat - d| (MAE)")
    for split in ("val_atlas", "eval_atlas"):
        print(f"  {split}")
        for g, r in report[split].items():
            print(f"    {g:22s} n {r['n']:6d}  top1 {100 * r['top1']:5.1f} %  nll {r['nll']:.3f}  MAE {r['value_mae']:.3f}")
    print("  val tangles: d_hat more than half a move above the recorded moves left (over), the recorded "
          "way as short as the bound (at bound), and d_hat / moves left (ratio)")
    for g, r in report["val_tangles"].items():
        print(f"    crossings {g:8s} n {r['n']:6d}  over {100 * r.get('over_half', r['over_upper']):5.1f} %  "
              f"at bound {100 * r.get('at_bound', 0):5.1f} %  ratio {r['ratio']:.2f}")
    if "val_paths" in report:
        print("  val paths: the recorded move scored first (top1) or among the first 5 (top5), -log p(recorded), "
              "and d_hat against the moves left")
        for g, r in report["val_paths"].items():
            print(f"    {g:26s} n {r['n']:6d}  top1 {100 * r['top1']:5.1f} %  top5 {100 * r['top5']:5.1f} %  "
                  f"nll {r['nll']:.3f}  over {100 * r['over_half']:5.1f} %  ratio {r['ratio']:.2f}")


# --------------------------------------------------------------------------
# --bench
# --------------------------------------------------------------------------

class Guide:
    """A trained model as a search.Policy and search.Value. M4 reads the
    coloring the search carries (colors per PD edge)."""

    def __init__(self, model):
        self.model, self.c_star = model.eval(), 0
        self.colored = getattr(model, "colored", False)

    def classes(self, encs, colorings):
        if not self.colored:
            return None
        assert colorings is not None and all(c is not None for c in colorings), "M4 needs the coloring"
        return [FE.color_classes(e, c) for e, c in zip(encs, colorings)]

    def policy(self, pd, G, moves, depth, colors=None):
        enc = FE.encode(pd, G)
        B = FE.collate([enc], [self.c_star], [FE.rows(enc, moves)], colors=self.classes([enc], [colors]))
        with torch.inference_mode():
            return self.model(tensors(B, self.model.kind))[0].numpy()

    def value(self, pds, colorings=None):
        encs = [FE.encode(P) for P in pds]
        B = FE.collate(encs, [self.c_star] * len(encs), [np.zeros((0, 3), dtype=np.int64)] * len(encs),
                       colors=self.classes(encs, colorings))
        with torch.inference_mode():
            return self.model(tensors(B, self.model.kind))[1].numpy().tolist()


def method_name(name: str, which: str, args) -> str:
    """The method of a result: the model, the search, and its parameters
    that aren't the defaults (so 8a's names stay as they were)."""
    m = f"{name} {METHOD[which]}"
    if which in LEVIN and args.q != Q_DEFAULT:
        m += " qnone" if args.q is None else f" q{args.q}"
    if which.startswith("beam") and args.width != WIDTH_DEFAULT:
        m += f" w{args.width}"
    return m


def run_search(which: str, guide: Guide, p: dict, args, colors=None, quandle=None):
    """One guided search; a colored model (M4) gets the problem's coloring,
    which the search carries along every move."""
    pd, c, cap = to_pd(p["pd"]), p["c_star"], p["cap"]
    guide.c_star = c
    paint = {"colors": colors, "quandle": quandle} if guide.colored else {}
    if guide.colored and not pd:
        paint = {}                    # the crossingless unknot: solved before any policy call
    if which in LEVIN:
        return search.levin(pd, c, cap, args.budget, guide.policy, q=args.q,
                            value=guide.value if which == "levinv" else None, **paint)
    if which.startswith("beam"):
        return search.beam(pd, c, cap, args.budget, guide.policy, width=args.width,
                           value=guide.value if which == "beam" else None, **paint)
    return search.astar(pd, c, cap, args.budget, tie=guide.policy, **paint)


def check_learned(p: dict, res: dict, ctx: dict, base: Optional[dict], args) -> Dict[str, bool]:
    """{check: passed} for the guided results of one problem (see the docstring)."""
    pd, colors, Q, c, cap = ctx["pd"], ctx["colors"], ctx["Q"], p["c_star"], p["cap"]
    out: Dict[str, bool] = {}

    def record(name, ok):
        out[name] = out.get(name, True) and bool(ok)

    lab = p["label"]
    for m, r in res.items():
        what = r["search"]
        if r["moves"] is not None:
            P, C, sizes = bench.walk(pd, [Move(*row) for row in r["moves"]], colors, Q)
            record(bench.R_REPLAY, len(P) == r["end"] and len(sizes) - 1 == r["length"])
            record(bench.R_COLOR, bench.is_coloring(P, C, Q))
            record(bench.R_PEAK, max(sizes) == r["peak"])
            record(bench.R_CAP, max(sizes) <= cap)
            record(bench.R_INV, bench.invariants_of(P) == ctx["base"])
        if r["end"] is not None:
            record(bench.R_FLOOR, r["end"] >= c)
            record(bench.R_SOLVED, r["solved"] == (r["end"] == c))
        else:
            record(bench.R_SOLVED, not r["solved"] and r["status"] in ("budget", "exhausted", "stuck"))
        record(bench.S_EXP, not r["solved"] or r["expansions"] >= r["length"])
        if r["status"] == "exhausted":
            record("learned: only levin and A*tie report exhausted", what in COMPLETE)
        if lab["kind"] == "exact":
            if r["solved"]:
                record(bench.X_LEN, r["length"] >= lab["d"])
                record(bench.X_PEAK, r["peak"] >= lab["b"])
                if what in OPTIMAL:
                    record(bench.X_OPT, r["length"] == lab["d"])
            if what in COMPLETE:
                record(bench.X_EXH, r["status"] != "exhausted")
        if lab["kind"] == "upper" and lab["peak"] <= cap:
            if what in OPTIMAL and r["solved"]:
                record(bench.U_OPT, r["length"] <= lab["upper"])
            if what in COMPLETE:
                record(bench.U_EXH, r["status"] != "exhausted")
        if lab.get("proof") is not None and r["solved"]:
            record(bench.C_PEAK, r["peak"] >= lab["b_min"])
            dw = lab.get("d_within")
            if dw and r["peak"] <= dw["cap"]:
                record(bench.C_DCAP, r["length"] >= dw["moves"])
        if base is not None:
            if what == "astar" and r["solved"] and base["A*"]["solved"]:
                record(L_ASTAR, r["length"] == base["A*"]["length"])
            q = r.get("q")
            if what in LEVIN and q is not None and base["BFS"]["solved"] \
                    and (q + 1) * base["BFS"]["expansions"] <= args.budget:
                record(L_LEVIN, r["solved"] and r["expansions"] <= (q + 1) * base["BFS"]["expansions"])
    return out


def result_row(F, which: str, args) -> dict:
    solved = F.status == "solved"
    r = {"status": F.status, "solved": solved, "end": None, "length": len(F.moves) if solved else None,
         "peak": F.peak, "expansions": F.expansions, "generated": F.generated, "seconds": F.seconds,
         "moves": [move_row(x) for x in F.moves] if solved else None, "search": which}
    if which in LEVIN:
        r["q"] = args.q
    if which == "levinv":
        r["evaluations"] = F.evaluations
    if which.startswith("beam"):
        r["width"] = args.width
    return r


def learned_dir(args, name: str) -> str:
    return os.path.join(args.bench, "results_learned", name)


def load_learned(folder: str, eval_name: str = "eval") -> list:
    rows = []
    for f in sorted(glob.glob(os.path.join(folder, f"{eval_name}_shard*.jsonl"))):
        with open(f, encoding="utf-8") as g:
            rows += [json.loads(line) for line in g]
    return rows


def run_bench(args) -> int:
    t0 = time.time()
    torch.set_num_threads(args.threads)
    model = load_model(model_path(args))
    guide = Guide(model)
    searches = args.searches.split(",")
    unknown = [s for s in searches if s not in SEARCHES]
    if unknown:
        raise ValueError(f"unknown searches {unknown}: use {', '.join(SEARCHES)}")
    methods = {method_name(args.name, s, args): s for s in searches}
    k, n = (int(v) for v in args.shard.split("/"))
    with open(os.path.join(args.bench, args.eval_name + ".jsonl"), encoding="utf-8") as f:
        mine = [json.loads(line) for x, line in enumerate(f) if x % n == k]
    if getattr(args, "families", None):
        keep = [f.strip() for f in args.families.split(";")]
        mine = [p for p in mine if any(p["family"].startswith(f) for f in keep)]
    if args.limit is not None:
        mine = mine[:args.limit]
    folder = learned_dir(args, args.name)
    os.makedirs(folder, exist_ok=True)
    # one file per shard and set of methods, so runs of other methods can write at the same time
    tag = "_".join(sorted(m.split(" ", 1)[1].replace(" ", "-").replace("*", "s") for m in methods))
    out = os.path.join(folder, f"{args.eval_name}_shard{k}of{n}_{tag}.jsonl")
    done = defaultdict(set)
    for r in load_learned(folder, args.eval_name):
        if r["results"] is not None:
            done[r["id"]].update(r["results"])
    base = {r["id"]: r["results"] for r in bench.load_results(SimpleNamespace(out=args.bench, eval_name=args.eval_name))
            if r["results"] is not None}
    todo = [(p, [m for m in methods if m not in done[p["id"]]]) for p in mine]
    todo = [(p, ms) for p, ms in todo if ms]
    print(f"shard {k}/{n}: {len(mine)} problems, {len(todo)} with methods to run ({', '.join(methods)})")
    bases, failed, ran = {}, Counter(), 0
    with open(out, "a", encoding="utf-8") as f:
        for p, ms in todo:
            if time.time() - t0 > args.time_limit:
                break
            try:
                qt, Q, colors = bench.coloring(p, args.seed)
                if p["knot"] not in bases:
                    bases[p["knot"]] = bench.invariants_of([] if p["knot"] == "0_1" else bench.KnotInfo_pd(p["knot"]))
                res = {}
                for m in ms:
                    r = result_row(run_search(methods[m], guide, p, args, colors, Q), methods[m], args)
                    if r["solved"]:
                        r["end"] = p["c_star"]
                    res[m] = r
                ctx = {"pd": to_pd(p["pd"]), "colors": colors, "Q": Q, "base": bases[p["knot"]]}
                results = check_learned(p, res, ctx, base.get(p["id"]), args)
            except Exception as exc:
                res, qt, results = None, None, {"raised: " + repr(exc)[:200]: False}
            bad = [name for name, ok in results.items() if not ok]
            failed.update(bad)
            f.write(json.dumps({
                "id": p["id"], "stratum": p["stratum"], "family": p["family"], "source": p["source"],
                "knot": p["knot"], "c_star": p["c_star"], "crossings": p["crossings"], "cap": p["cap"],
                "split": p["split"], "label": bench.label_row(p["label"]), "quandle": qt, "budget": args.budget,
                "model": args.name, "q": args.q, "width": args.width, "results": res,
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
# expert iteration (step 9): --collect, --extract-found, --found-summary
# --------------------------------------------------------------------------

def found_dir(args) -> str:
    return os.path.join(args.out, "exit")


def load_found(folder: str) -> list:
    """Every line --collect wrote, the earlier rounds first."""
    rows = []
    for f in sorted(glob.glob(os.path.join(folder, "found_r*_shard*.jsonl"))):
        with open(f, encoding="utf-8") as g:
            rows += [json.loads(line) for line in g]
    return sorted(rows, key=lambda r: r["round"])


def best_found(rows) -> Dict[int, dict]:
    """Per problem (its line in the problems file), the shortest path found;
    on a tie, the one of the earliest round."""
    best = {}
    for r in rows:
        if r["solved"] and (r["line"] not in best or r["length"] < best[r["line"]]["length"]):
            best[r["line"]] = r
    return best


def collect_problems(args) -> list:
    """(line, problem) for the problems of --collect-sources in
    --collect-splits, in the order of the problems file."""
    sources, splits = set(args.collect_sources.split(",")), set(args.collect_splits.split(","))
    out = []
    with gzip.open(os.path.join(args.bench, "problems.jsonl.gz"), "rt", encoding="utf-8") as f:
        for line, text in enumerate(f):
            if text.startswith('{"id": "atlas/'):      # most of the file, and never collected
                continue
            p = json.loads(text)
            if p["source"] in sources and p["split"] in splits:
                out.append((line, p))
    return out


def check_found(p: dict, row: dict, ctx: dict) -> Dict[str, bool]:
    """The path a --collect line stores, replayed on its own: a solved line's
    path takes the diagram to c* within the cap with a valid coloring and the
    knot's invariants, in the moves and up to the peak it reports; an
    unsolved line stores none."""
    if not row["solved"] or row["path"] is None:
        return {F_SOLVED: not row["solved"] and row["path"] is None}
    P, C, sizes = bench.walk(ctx["pd"], [Move(*m) for m in row["path"]], ctx["colors"], ctx["Q"])
    return {F_SOLVED: len(P) == p["c_star"] and len(sizes) - 1 == row["length"] and max(sizes) == row["peak"]
            and max(sizes) <= p["cap"] and bench.is_coloring(P, C, ctx["Q"])
            and bench.invariants_of(P) == ctx["base"]}


def collect(args) -> int:
    """Round --round of expert iteration: the model --name searches the
    problems of --collect-sources in --collect-splits that no earlier round
    solved, with each of --collect-searches in turn until one solves; one line
    per problem in data/learn/exit/found_r<round>_shard<K>of<N>.jsonl, checked
    as --bench checks its results, and the stored path replayed on its own.
    Resumes by id over the round's files; exit code 3 when time runs out."""
    t0 = time.time()
    torch.set_num_threads(args.threads)
    guide = Guide(load_model(model_path(args)))
    searches = args.collect_searches.split(",")
    unknown = [s for s in searches if s not in SEARCHES]
    if unknown:
        raise ValueError(f"unknown searches {unknown}: use {', '.join(SEARCHES)}")
    methods = {method_name(args.name, s, args): s for s in searches}
    k, n = (int(v) for v in args.shard.split("/"))
    folder = found_dir(args)
    os.makedirs(folder, exist_ok=True)
    earlier = load_found(folder)
    solved_before = {r["id"] for r in earlier if r["round"] < args.round and r["solved"]}
    done = {r["id"] for r in earlier if r["round"] == args.round}
    mine = [lp for x, lp in enumerate(collect_problems(args)) if x % n == k]
    todo = [(line, p) for line, p in mine if p["id"] not in solved_before and p["id"] not in done]
    if args.limit is not None:
        todo = todo[:args.limit]
    out = os.path.join(folder, f"found_r{args.round}_shard{k}of{n}.jsonl")
    print(f"round {args.round}, shard {k}/{n}: {len(mine)} problems, {sum(p['id'] in solved_before for _, p in mine)} "
          f"solved by an earlier round, {len(todo)} to search ({', '.join(methods)}), {time.time() - t0:.0f}s")
    bases, failed, ran, solved = {}, Counter(), 0, 0
    with open(out, "a", encoding="utf-8") as f:
        for line, p in todo:
            if time.time() - t0 > args.time_limit:
                break
            lab = p["label"]
            row = {"id": p["id"], "line": line, "split": p["split"], "source": p["source"], "family": bench.family(p),
                   "knot": p["knot"], "c_star": p["c_star"], "crossings": p["crossings"], "cap": p["cap"],
                   "upper": lab.get("upper"), "from": lab.get("from"), "round": args.round, "model": args.name,
                   "budget": args.budget, "width": args.width, "q": args.q}
            try:
                qt, Q, colors = bench.coloring(p, args.seed)
                if p["knot"] not in bases:
                    bases[p["knot"]] = bench.invariants_of([] if p["knot"] == "0_1" else bench.KnotInfo_pd(p["knot"]))
                res = {}
                for m, which in methods.items():
                    r = result_row(run_search(which, guide, p, args, colors, Q), which, args)
                    if r["solved"]:
                        r["end"] = p["c_star"]
                    res[m] = r
                    if r["solved"]:
                        break
                first = next((m for m, r in res.items() if r["solved"]), None)
                row.update(searches={m: {x: r[x] for x in ("status", "expansions", "seconds", "length", "peak")}
                                     for m, r in res.items()},
                           solved=first is not None, by=first, path=res[first]["moves"] if first else None,
                           length=res[first]["length"] if first else None, peak=res[first]["peak"] if first else None)
                ctx = {"pd": to_pd(p["pd"]), "colors": colors, "Q": Q, "base": bases[p["knot"]]}
                results = check_learned(p, res, ctx, None, args)
                results.update(check_found(p, row, ctx))
            except Exception as exc:
                row.update(searches=None, solved=False, by=None, path=None, length=None, peak=None)
                results = {"raised: " + repr(exc)[:200]: False}
            bad = [name for name, ok in results.items() if not ok]
            failed.update(bad)
            row.update(checked=sorted(results), failed=bad)
            f.write(json.dumps(row) + "\n")
            f.flush()
            ran += 1
            solved += row["solved"]
    left = len(todo) - ran
    print(f"  searched {ran} problems, solved {solved}, in {time.time() - t0:.0f}s" +
          (f", {left} left: run it again" if left else ""))
    for name, x in failed.items():
        print(f"  FAILED {x} times: {name}")
    if failed:
        return 1
    return INCOMPLETE if left else 0


def found_summary(args) -> int:
    """Per round of --collect: what was searched and solved, per source,
    split and size, by which search, how long the paths are against the
    recorded ones and how high they climb; and the check counts."""
    rows = load_found(found_dir(args))
    if not rows:
        print("no --collect lines yet")
        return 0
    solved_ids, failed, checked = set(), Counter(), Counter()
    for k in sorted({r["round"] for r in rows}):
        rk = [r for r in rows if r["round"] == k]
        print(f"\nround {k} (model {', '.join(sorted({r['model'] for r in rk}))}): {len(rk)} problems searched")
        groups = defaultdict(list)
        for r in rk:
            groups[(r["source"], r["split"])].append(r)
        for (source, split), g in sorted(groups.items()):
            s = [r for r in g if r["solved"]]
            by = Counter(r["by"] for r in s)
            climb = [r["peak"] - r["crossings"] for r in s]
            secs = [sum(x["seconds"] for x in r["searches"].values()) for r in g if r["searches"]]
            print(f"  {source:8s} {split:5s} solved {len(s):5d} of {len(g):5d} ({100 * len(s) / len(g):5.1f} %), "
                  f"by {dict(by)}; length median {np.median([r['length'] for r in s]) if s else 0:.0f}, climbs "
                  f"{Counter(climb).most_common(4)}; seconds median {np.median(secs) if secs else 0:.1f}, "
                  f"sum {sum(secs) / 3600:.1f} h")
            sizes = defaultdict(lambda: [0, 0])
            for r in g:
                b = r["crossings"] // 5 * 5
                sizes[b][0] += r["solved"]
                sizes[b][1] += 1
            print("      by crossings: " + ", ".join(f"{b}-{b + 4}: {a}/{t}" for b, (a, t) in sorted(sizes.items())))
            up = [(r["length"], r["upper"]) for r in s if r["upper"]]
            if up:
                print(f"      against the recorded way down ({len(up)}): length / recorded "
                      f"{np.mean([a / b for a, b in up]):.2f}, shorter in {sum(a < b for a, b in up)}, "
                      f"longer in {sum(a > b for a, b in up)}")
        new = {r["id"] for r in rk if r["solved"]} - solved_ids
        solved_ids |= new
        print(f"  newly solved {len(new)}; solved by some round so far {len(solved_ids)}")
        for r in rk:
            checked.update(r["checked"])
            failed.update(r["failed"])
    print("\nchecks:")
    for name in sorted(set(checked) | set(failed)):
        print(f"  {name:100s} {checked[name] - failed[name]}/{checked[name]}" + (" FAILED" if failed[name] else ""))
    return 1 if failed else 0


# --------------------------------------------------------------------------
# --summary
# --------------------------------------------------------------------------

SHOWN = ("S2", "level", "global", "A*", bench.MONO)


def summary(args) -> int:
    base_rows = [r for r in bench.load_results(SimpleNamespace(out=args.bench, eval_name=args.eval_name))
                 if r["results"] is not None]
    if not base_rows:
        print("no bench results yet")
        return 1
    res, info = defaultdict(dict), {}
    for r in base_rows:
        info[r["id"]] = r
        for m in SHOWN:
            res[r["id"]][m] = r["results"][m]
    learned, failed = [], Counter()
    for folder in sorted(glob.glob(os.path.join(args.bench, "results_learned", "*"))):
        for r in load_learned(folder, args.eval_name):
            failed.update(r["failed"])
            if r["results"] is None:
                continue
            for m, x in r["results"].items():
                res[r["id"]][m] = x
                if m not in learned:
                    learned.append(m)
    if getattr(args, "methods", None):
        keep = [m.strip() for m in args.methods.split(",")]
        learned = [m for m in learned if m in keep]
    methods = list(SHOWN) + learned
    fams = defaultdict(list)
    for i, r in info.items():
        fams[r["family"]].append(i)
    order = sorted(fams, key=bench.family_order)
    budget = max(r["budget"] for r in base_rows)
    for B in (100, budget):
        print(f"\nsolved within {B} expansions (%; level and global have no budget)")
        print(f"  {'family':42s} {'n':>4s}" + "".join(f"{m:>{max(7, len(m) + 1)}s}" for m in methods))
        for fam in order + ["all"]:
            ids = fams[fam] if fam != "all" else list(info)
            cells = []
            for m in methods:
                have = [res[i][m] for i in ids if m in res[i]]
                ok = sum(bench.solved_within(x, B) for x in have)
                txt = f"{100 * ok / len(have):.0f}" if have else "-"
                if have and len(have) < len(ids):
                    txt += "*"
                cells.append(f"{txt:>{max(7, len(m) + 1)}s}")
            print(f"  {fam:42s} {len(ids):4d}" + "".join(cells))
    print("  (* not yet run on every problem of the family)")
    print("\nper method, where solved: moves / d on exact labels, moves / recorded on upper ones; "
          "mean expansions; median seconds of every run")
    for m in methods:
        ex, up, exp, sec = [], [], [], []
        for i in info:
            x = res[i].get(m)
            if x is None:
                continue
            sec.append(x["seconds"])
            if x["solved"] and x["length"] is not None:
                lab = info[i]["label"]
                exp.append(x["expansions"] or 0)
                if lab["kind"] == "exact":
                    ex.append(x["length"] / lab["d"])
                elif lab["kind"] == "upper":
                    up.append(x["length"] / lab["upper"])
        print(f"  {m:22s} solved {len(exp):5d}  /d {np.mean(ex) if ex else float('nan'):.2f}  "
              f"/recorded {np.mean(up) if up else float('nan'):.2f}  expansions {np.mean(exp) if exp else 0:7.1f}  "
              f"median s {np.median(sec) if sec else 0:.2f}")
    only = Counter()
    for i in info:
        if any(res[i].get(m, {}).get("solved") for m in learned) and \
                not any(info[i]["results"][m]["solved"] for m in bench.METHODS):
            only[info[i]["family"]] += 1
    if only:
        print("\nsolved by a guided search and by no baseline: "
              + ", ".join(f"{f} {n}" for f, n in sorted(only.items(), key=lambda x: bench.family_order(x[0]))))
    for folder in sorted(glob.glob(os.path.join(args.out, "*", "offline.json"))):
        print_offline(os.path.basename(os.path.dirname(folder)), json.load(open(folder, encoding="utf-8")))
    print("\nchecks of the guided searches: " + ("all passed" if not failed else
                                                 ", ".join(f"FAILED {n}: {k}" for k, n in failed.items())))
    return 1 if failed else 0


# --------------------------------------------------------------------------
# --self-test
# --------------------------------------------------------------------------

MIN31 = [(1, 5, 2, 4), (3, 1, 4, 6), (5, 3, 6, 2)]
MIN62 = [(1, 8, 2, 9), (3, 11, 4, 10), (5, 1, 6, 12), (7, 2, 8, 3), (9, 7, 10, 6), (11, 5, 12, 4)]
EXAMPLE_B = [(26, 8, 2, 9), (4, 12, 5, 10), (6, 25, 7, 1), (7, 2, 8, 3), (27, 4, 10, 3),
             (12, 6, 1, 5), (9, 25, 27, 26)]                 # untangle.py's example B, 6_2, must climb


def make_world(root: str) -> dict:
    """A bench folder with problems.jsonl.gz from two small atlases and some
    tangles, and a held-out diagram on a train tangle's way down."""
    os.makedirs(root, exist_ok=True)
    problems = []
    for knot, start, cap in (("3_1", MIN31, 6), ("6_2", MIN62, 8)):
        g = X.explore(start, cap)
        lab = X.labels(g)
        q = list(coloring_quandle(Diagram.from_pd(start)))
        for i in range(g.n):
            if lab.d[i] == 0:
                continue
            pd = g.pd(i)
            pid = f"atlas/{knot}_cap{cap}/{i}"
            label = {"kind": "exact", "d": lab.d[i], "dm": lab.dm[i], "b": lab.b[i],
                     "class": X.classify(len(pd), lab.dm[i], lab.b[i]),
                     "opt": [move_row(m) for m in X.optimal_moves(g, lab, i)]}
            p = bench.problem(pid, "atlas", "world", knot, False, lab.c_star, pd, cap, label, {"S2_end": None})
            p["quandle"], p["split"] = q, bench.split_of(knot, pid, False)
            problems.append(p)
    held, k, seed = None, 0, 0
    while k < 24:
        knot, start, cap = (("3_1", MIN31, 6), ("6_2", MIN62, 8))[k % 2]
        T = tangle(start, 6, random.Random(f"world:{seed}"))
        seed += 1
        if len(T.end) <= cap + 1:          # above the atlas, so no tangle is an atlas problem
            continue
        pid = f"tangles/world/{k}"
        rows = [move_row(m) for m in T.untangle]
        label = {"kind": "upper", "upper": len(rows), "peak": len(T.end), "path": rows}
        p = bench.problem(pid, "tangles", "world", knot, None, len(start), T.end, len(T.end) + 2, label,
                          {"steps": 6, "S2_end": len(simplify_r3(T.end).pd)})
        p["quandle"] = list(coloring_quandle(Diagram.from_pd(start)))
        p["split"] = "test" if k % 6 == 5 else "val" if k % 6 == 4 else "train"
        problems.append(p)
        k += 1
        if held is None and p["split"] == "train" and len(rows) >= 3:
            P1 = apply(T.end, T.untangle[0])[0]
            if len(P1) > cap:
                q = bench.problem("tangles/world/held", "tangles", "world", knot, None, len(start), P1,
                                  len(P1) + 2, {"kind": "upper", "upper": len(rows) - 1, "peak": len(P1),
                                                "path": rows[1:]}, {"steps": 6, "S2_end": None})
                q["quandle"], q["split"] = p["quandle"], "test"
                q["info"]["S2_end"] = len(simplify_r3(P1).pd)
                problems.append(q)
                held = X.key_of(P1)
    # climbs: example B with two kinks (9 crossings, above the atlas), down by removing them and then
    # B's way down, which climbs to 8
    b_path = [move_row(m) for m in search.astar(EXAMPLE_B, 6, 8, 1000).moves]
    q62 = list(coloring_quandle(Diagram.from_pd(MIN62)))
    for k in range(4):
        T = tangle(EXAMPLE_B, 2, random.Random(f"world:climb:{k}"), p1=1.0, p2=0.0)
        rows = [move_row(m) for m in T.untangle] + b_path
        label = {"kind": "upper", "upper": len(rows), "peak": 9, "path": rows,
                 "from": "composite" if k % 2 == 0 else "A*", "dm": None, "proof": "A*mono", "class": "plateau",
                 "b": None, "b_min": 9, "d_within": None}
        p = bench.problem(f"climbs/world/{k}", "climbs", "world", "6_2", None, 6, T.end, len(T.end) + 2, label,
                          {"S2_end": None, "class": "plateau"})
        p["quandle"], p["split"] = q62, "val" if k == 3 else "train"
        problems.append(p)
    with gzip.open(os.path.join(root, "problems.jsonl.gz"), "wt", encoding="utf-8") as f:
        for p in problems:
            f.write(json.dumps(p) + "\n")
    return {"problems": problems, "held": held}


def cinfo_line(folder: str) -> str:
    info = json.load(open(os.path.join(folder, "extract_colors.json"), encoding="utf-8"))
    return ", ".join(f"{s} {r['nontrivial']}/{r['states']} colored" for s, r in info["stores"].items())


def batch_invariant(model, store: Store, idx, atol: float = 1e-4):
    """Each state's scores and value in a batch are the ones it gets alone."""
    B, _ = store.batch(idx)
    with torch.inference_mode():
        z, v = model(tensors(B, model.kind))
        for k, x in enumerate(idx):
            zx, vx = model(tensors(store.batch([x])[0], model.kind))
            assert torch.allclose(zx, z[torch.from_numpy(B.row_state == k)], atol=atol), (model.kind, x)
            assert torch.allclose(vx, v[k:k + 1], atol=atol), (model.kind, x)


def scores_of(model, pd, c_star: int = 0) -> np.ndarray:
    """The sorted scores of every legal move, and the value."""
    enc = FE.encode(pd)
    with torch.inference_mode():
        z, v = model(tensors(FE.collate([enc], [c_star]), model.kind))
    return np.concatenate([np.sort(z.numpy()), v.numpy()])


def params_of(path: str) -> List[torch.Tensor]:
    return [v.clone() for v in torch.load(path, weights_only=False)["model"].values()]


def self_test(args) -> int:
    t0 = time.time()
    torch.set_num_threads(2)
    tmp = tempfile.mkdtemp(prefix="learn_selftest_")
    try:
        wb, wl = os.path.join(tmp, "bench"), os.path.join(tmp, "learn")
        world = make_world(wb)
        problems = world["problems"]
        assert world["held"] is not None
        print(f"world: {len(problems)} problems, {time.time() - t0:.0f}s")

        # extraction: its checks pass, and the held-out diagram on a train tangle stays out
        ex = SimpleNamespace(bench=wb, out=wl, per_train=400, per_val=60, per_eval=60, per_path=100,
                             check_share=0.5, path_share=1.0, seed=0)
        assert extract(ex) == 0
        info = json.load(open(os.path.join(wl, "extract.json"), encoding="utf-8"))
        assert info["opt_checked"] > 50, info
        stores = load_stores(wl, STORES)
        assert all(len(stores[s]) for s in STORES), {s: len(stores[s]) for s in STORES}

        # a stored batch is what features.collate makes of the same diagrams, optimal moves included
        st = stores["train_atlas"]
        idx = np.arange(0, len(st), max(1, len(st) // 25))[:25]
        B, target = st.batch(idx)
        rows_of = lambda F_: sorted(map(tuple, F_.round(6).tolist()))
        parts, part_targets = [], []
        for x in idx:
            p = problems[int(st["line"][x])]
            assert p["source"] == "atlas" and p["split"] == "train" and len(p["pd"]) == st["crossings"][x]
            enc = FE.encode(to_pd(p["pd"]))
            Bx, tx = st.batch([x])
            Bc = FE.collate([enc], [p["c_star"]])
            assert rows_of(FE.move_features(Bx)) == rows_of(FE.move_features(Bc)), x
            assert rows_of(FE.dart_features(Bx)) == rows_of(FE.dart_features(Bc)), x
            assert rows_of(FE.m0_features(Bx)) == rows_of(FE.m0_features(Bc)), x
            Bo = FE.collate([enc], [p["c_star"]], [FE.rows(enc, [Move(*r) for r in p["label"]["opt"]])])
            assert rows_of(FE.move_features(Bx)[tx]) == rows_of(FE.move_features(Bo)), x
            assert st["d"][x] == p["label"]["d"]
            parts.append(FE.move_features(Bx))
            part_targets.append(tx)
        assert rows_of(FE.move_features(B)) == rows_of(np.concatenate(parts))
        assert target.sum() == sum(t.sum() for t in part_targets) == st["n_opt"][idx].sum()
        tt = stores["train_tangles"]
        held_keys = {problem_key(p) for p in problems if p["split"] != "train"}
        for x in range(len(tt)):
            p = problems[int(tt["line"][x])]
            P = replay(to_pd(p["pd"]), [Move(*r) for r in p["label"]["path"][:int(tt["step"][x])]])[0]
            assert X.key_of(P) not in held_keys, "a held-out diagram among the training tangles"
            assert tt["upper"][x] == p["label"]["upper"] - tt["step"][x]
            if x % 7 == 0:
                Bx, _ = tt.batch([x])
                assert rows_of(FE.dart_features(Bx)) == rows_of(FE.dart_features(FE.collate([FE.encode(P)], [0])))
        assert info["skipped"].get("held", 0) >= 1, "the world puts a held-out diagram on a train tangle"
        print(f"stores: {', '.join(f'{s} {len(stores[s])}' for s in STORES)}; a stored batch gives the "
              f"features and optimal moves of the same diagrams; {time.time() - t0:.0f}s")

        # the recorded ways down (8b): each stored state's target is its recorded next move, a legal move,
        # nothing held out is stored for training, and the tangles' states are 8a's
        ex.per_climb = 100
        assert extract_paths(ex) == 0
        pinfo = json.load(open(os.path.join(wl, "extract_paths.json"), encoding="utf-8"))
        paths = load_stores(wl, ("train_paths", "val_paths"))
        for s, st_ in paths.items():
            assert (st_["src"] == 0).any() and (st_["src"] == 1).any(), s
            Bp, tp = st_.batch(np.arange(len(st_)))
            assert tp.sum() == len(st_) and (np.bincount(Bp.row_state[tp], minlength=len(st_)) == 1).all()
            for x in range(len(st_)):
                p = problems[int(st_["line"][x])]
                rows_ = p["label"]["path"]
                P = replay(to_pd(p["pd"]), [Move(*r) for r in rows_[:int(st_["step"][x])]])[0]
                if s == "train_paths":
                    assert X.key_of(P) not in held_keys, "a held-out diagram among the training paths"
                assert st_["upper"][x] == len(rows_) - st_["step"][x] and st_["crossings"][x] == len(P)
                B1, t1 = st_.batch([x])
                enc = FE.encode(P)
                row = np.array([B1.kind[t1][0], B1.a[t1][0], B1.b[t1][0]])
                assert FE.move_of(enc, row) == Move(*rows_[int(st_["step"][x])]), (s, x)
                assert rows_of(FE.dart_features(B1)) == rows_of(FE.dart_features(FE.collate([enc], [0])))
        t_states = {(int(a), int(b)) for a, b, c in zip(tt["line"], tt["step"], [0] * len(tt))}
        p_states = {(int(a), int(b)) for a, b, c in zip(paths["train_paths"]["line"], paths["train_paths"]["step"],
                                                        paths["train_paths"]["src"]) if c == 0}
        assert t_states == p_states, "the tangles' training states are 8a's"
        assert pinfo["skipped"].get("tangles", 0) >= 1, pinfo   # the planted held-out diagram
        print(f"paths: {pinfo['counts']}, skipped {pinfo['skipped']}; each target is the recorded move, "
              f"nothing held out; {time.time() - t0:.0f}s")

        # training: the loss goes down for every model
        base = dict(out=wl, name=None, epochs=None, batch=64, tangle_batch=16, lr=3e-3, w_value=0.5, w_upper=0.5,
                    threads=2, time_limit=600, save_every=1e9, limit_states=None, max_steps=None, seed=0,
                    hidden=None, layers=4, paths_source="none", w_imit=0.25, climb_share=0.5)
        for kind, epochs in (("M0", 3), ("M1", 4), ("M2", 4)):
            a = SimpleNamespace(**{**base, "model": kind, "epochs": epochs})
            assert train(a) == 0
            h = torch.load(os.path.join(wl, kind, "model.pt"), weights_only=False)["history"]
            assert h[-1]["train_loss"] < h[0]["train_loss"], (kind, h)
        # imitating the recorded ways down (8b): the loss and the recorded moves' nll go down
        for source in ("tangles", "all"):
            a = SimpleNamespace(**{**base, "model": "M2", "name": "M2" + source, "epochs": 4, "paths_source": source})
            assert train(a) == 0
            h = torch.load(os.path.join(wl, "M2" + source, "model.pt"), weights_only=False)["history"]
            assert h[-1]["train_loss"] < h[0]["train_loss"] and h[-1]["train_imit"] < h[0]["train_imit"], (source, h)
            assert "val_imit_top1" in h[-1]
        assert offline(SimpleNamespace(out=wl, name="M2all", threads=2)) == 0
        rep = json.load(open(os.path.join(wl, "M2all", "offline.json"), encoding="utf-8"))
        assert any(k.startswith("climbs") for k in rep["val_paths"]), rep["val_paths"].keys()
        # M2 fits 500 atlas states: their top-scored moves are optimal
        a = SimpleNamespace(**{**base, "model": "M2", "name": "M2fit", "epochs": 15, "limit_states": 500,
                               "tangle_batch": 0})
        assert train(a) == 0
        fit = load_model(os.path.join(wl, "M2fit", "model.pt"))
        _, ok, _ = evaluate_atlas(fit, st, np.arange(min(500, len(st))))
        assert ok.mean() >= 0.9, ok.mean()
        print(f"M2 fits 500 training states: top move optimal on {100 * ok.mean():.1f} %; {time.time() - t0:.0f}s")
        # M3 (8b): attention sees only its own diagram, and the scores don't depend on the PD's labels
        torch.manual_seed(0)
        m3 = build_model("M3", hidden=32, layers=4).eval()
        batch_invariant(m3, st, np.arange(0, len(st), max(1, len(st) // 12))[:12])
        batch_invariant(m3, paths["train_paths"], np.arange(min(8, len(paths["train_paths"]))))
        rng = random.Random(0)
        for x in range(0, len(st), max(1, len(st) // 10)):
            pd = to_pd(problems[int(st["line"][x])]["pd"])
            assert np.allclose(scores_of(m3, X.relabeled(pd, rng)), scores_of(m3, pd), atol=1e-4), x
        a = SimpleNamespace(**{**base, "model": "M3", "name": "M3fit", "epochs": 15, "limit_states": 500,
                               "tangle_batch": 0})
        assert train(a) == 0
        fit = load_model(os.path.join(wl, "M3fit", "model.pt"))
        _, ok, _ = evaluate_atlas(fit, st, np.arange(min(500, len(st))))
        assert ok.mean() >= 0.9, ok.mean()
        print(f"M3: a state's scores alone and in a batch agree, relabeling changes none, and it fits 500 "
              f"training states ({100 * ok.mean():.1f} %); {time.time() - t0:.0f}s")

        # M4 (8b): a coloring per stored state, checked; the model sees only which darts share a color
        ex.check_share = 0.05
        assert extract_colors(ex) == 0
        cst = load_stores(wl, STORES + PATH_STORES)
        assert all(s.colored for s in cst.values())
        # the world's knots, 3_1 and 6_2, have quandles that color them non-constantly
        assert all(s["nontrivial"].all() for s in cst.values())
        for x in range(0, len(cst["train_atlas"]), max(1, len(cst["train_atlas"]) // 15)):
            p = problems[int(cst["train_atlas"]["line"][x])]
            P = to_pd(p["pd"])
            o, n = int(cst["train_atlas"]["dart_off"][x]), int(cst["train_atlas"]["n_darts"][x])
            cls = cst["train_atlas"]["color"][o:o + n]
            # the classes are those of some coloring by the knot's quandle: they satisfy the crossing rules
            enc = FE.encode(P)
            col = {int(e): int(k) for e, k in zip(enc.edge, cls)}
            assert cls.max() > 0 and len(col) == 2 * len(P)
            # the over-strand keeps its color, and the under-strand keeps its own exactly when it meets
            # its own color (1 - t is a unit mod p)
            assert all(col[b] == col[d] and (col[a] == col[c]) == (col[a] == col[b]) for a, b, c, d in P), x
        torch.manual_seed(0)
        m4 = build_model("M4", hidden=32, layers=4).eval()
        idx = np.arange(0, len(cst["train_atlas"]), max(1, len(cst["train_atlas"]) // 12))[:12]
        batch_invariant(m4, cst["train_atlas"], idx)
        batch_invariant(m4, cst["train_paths"], np.arange(min(8, len(cst["train_paths"]))))
        B4, _ = cst["train_atlas"].batch(idx)
        with torch.inference_mode():
            colored_z = m4(tensors(B4, "M4"))[0]
            for blk in m4.attention:
                blk.same.copy_(torch.randn(blk.heads) * 3)
            assert not torch.allclose(m4(tensors(B4, "M4"))[0], colored_z, atol=1e-4), "the color bias acts"
            B4.color = np.zeros_like(B4.color)
            const_z = m4(tensors(B4, "M4"))[0]
            for blk in m4.attention:
                blk.same.zero_()
            assert torch.allclose(m4(tensors(B4, "M4"))[0], const_z, atol=1e-5), "a constant coloring: no bias"
        a = SimpleNamespace(**{**base, "model": "M4", "name": "M4", "epochs": 4, "paths_source": "all"})
        assert train(a) == 0
        h = torch.load(os.path.join(wl, "M4", "model.pt"), weights_only=False)["history"]
        assert h[-1]["train_loss"] < h[0]["train_loss"], h
        print(f"M4: {cinfo_line(wl)}; batches agree with single states, the color bias acts on a coloring and "
              f"not on a constant one, and it trains; {time.time() - t0:.0f}s")
        # stopping and resuming gives the same parameters as running straight through
        for name, stop in (("straight", None), ("resumed", 7)):
            a = SimpleNamespace(**{**base, "model": "M1", "name": name, "epochs": 2, "max_steps": stop})
            rc = train(a)
            if stop is not None:
                assert rc == INCOMPLETE
                a.max_steps = None
                assert train(a) == 0
        A, Bp = params_of(os.path.join(wl, "straight", "ckpt.pt")), params_of(os.path.join(wl, "resumed", "ckpt.pt"))
        assert all(torch.allclose(x, y, atol=1e-6) for x, y in zip(A, Bp))
        print(f"resuming from a checkpoint gives the parameters of an uninterrupted run; {time.time() - t0:.0f}s")

        # offline
        assert offline(SimpleNamespace(out=wl, name="M2", threads=2)) == 0

        # the bench: the baselines, then the guided searches, all checked
        ev = [p for p in problems if p["split"] in ("test", "novel")]
        ev = sorted(ev, key=lambda p: unit("eval:" + p["id"]))
        ev = [p for p in ev if p["source"] == "atlas"][:18] + [p for p in ev if p["source"] == "tangles"]
        with open(os.path.join(wb, "eval.jsonl"), "w", encoding="utf-8") as f:
            for p in ev:
                f.write(json.dumps({**p, "stratum": bench.stratum(p), "family": bench.family(p)}) + "\n")
        bargs = SimpleNamespace(out=wb, eval_name="eval", shard="0/1", time_limit=600, seed=0, budget=300,
                                r3_budget=1000)
        assert bench.run(bargs) == 0
        rargs = SimpleNamespace(out=wl, bench=wb, eval_name="eval", name="M2", searches="levin,beam,astar",
                                shard="0/1", time_limit=600, budget=300, q=4, width=8, threads=2, seed=0, limit=None)
        assert run_bench(rargs) == 0
        assert run_bench(SimpleNamespace(**{**vars(rargs), "name": "M1", "searches": "levin"})) == 0
        # M4 searches carry the problem's coloring; every check, the coloring's included, passes
        assert run_bench(SimpleNamespace(**{**vars(rargs), "name": "M4", "searches": "levin,levinv,beam"})) == 0
        assert all(not r["failed"] for r in load_learned(learned_dir(rargs, "M4")))
        assert run_bench(rargs) == 0                       # nothing left to run
        rows = load_learned(learned_dir(rargs, "M2"))
        assert len(rows) == len(ev) and all(not r["failed"] for r in rows)
        checked = set().union(*(r["checked"] for r in rows))
        for name in (bench.R_REPLAY, bench.X_OPT, bench.U_EXH, bench.X_EXH, L_ASTAR, L_LEVIN):
            assert name in checked, name
        solved = sum(x["solved"] for r in rows for x in r["results"].values())
        # the variants of step 8b: their own method names, so they resume apart from the defaults
        vargs = SimpleNamespace(**{**vars(rargs), "searches": "levinv,beamnov,levin", "q": None})
        assert run_bench(vargs) == 0
        assert run_bench(SimpleNamespace(**{**vars(rargs), "searches": "levinv"})) == 0
        n_lines = len(load_learned(learned_dir(rargs, "M2")))
        assert run_bench(vargs) == 0 and len(load_learned(learned_dir(rargs, "M2"))) == n_lines
        have = defaultdict(set)
        for r in load_learned(learned_dir(rargs, "M2")):
            assert not r["failed"], r["failed"]
            have[r["id"]].update(r["results"])
            for m, x in r["results"].items():
                assert x["search"] in SEARCHES and (x.get("q", 4) is None) == ("qnone" in m), (m, x.get("q"))
            if all(x.get("q", 4) is None for x in r["results"].values() if x["search"] in LEVIN):
                assert L_LEVIN not in r["checked"], "the (q + 1) x BFS bound is only checked with a q"
        want = {"M2 levin", "M2 beam w8", "M2 A*tie", "M2 levin+v qnone", "M2 beam nov w8", "M2 levin qnone",
                "M2 levin+v"}
        assert all(v == want for v in have.values()), have
        # each variant is the search it names: the stored results are those of direct calls
        g2 = Guide(load_model(os.path.join(wl, "M2", "model.pt")))
        stored = {}
        for r in load_learned(learned_dir(rargs, "M2")):
            for m, x in r["results"].items():
                stored[(r["id"], m)] = x
        for p in ev[:8]:
            g2.c_star = p["c_star"]
            pd_, c_, cap_ = to_pd(p["pd"]), p["c_star"], p["cap"]
            for m, F in (("M2 levin qnone", search.levin(pd_, c_, cap_, 300, g2.policy, q=None)),
                         ("M2 levin+v", search.levin(pd_, c_, cap_, 300, g2.policy, q=4, value=g2.value)),
                         ("M2 beam nov w8", search.beam(pd_, c_, cap_, 300, g2.policy, width=8))):
                x = stored[(p["id"], m)]
                assert (x["status"], x["expansions"], x["moves"]) == \
                       (F.status, F.expansions, [move_row(y) for y in F.moves] if F.status == "solved" else None), m
        valued = [x["evaluations"] for r in load_learned(learned_dir(rargs, "M2")) for m, x in r["results"].items()
                  if x["search"] == "levinv"]
        assert valued and max(valued) > 0, valued
        assert summary(SimpleNamespace(out=wl, bench=wb, eval_name="eval")) == 0
        print(f"bench: {len(ev)} problems, {solved} of {3 * len(ev)} guided runs solved, every check passed; "
              f"the variants (levin+v, beam without value, q none) run and resume under their own names; "
              f"{time.time() - t0:.0f}s")

        # corruptions, each caught by its check
        model = load_model(os.path.join(wl, "M2", "model.pt"))
        bases = {}
        base_res = {r["id"]: r["results"] for r in bench.load_results(bargs)}

        def checks_of(p, res):
            qt, Q, colors = bench.coloring(p, 0)
            if p["knot"] not in bases:
                bases[p["knot"]] = bench.invariants_of(bench.KnotInfo_pd(p["knot"]))
            ctx = {"pd": to_pd(p["pd"]), "colors": colors, "Q": Q, "base": bases[p["knot"]]}
            return check_learned(p, res, ctx, base_res.get(p["id"]), rargs)

        byid = {p["id"]: p for p in ev}
        atlas_row = next(r for r in rows if r["source"] == "atlas" and r["results"]["M2 A*tie"]["solved"]
                         and r["results"]["M2 levin"]["solved"] and r["label"]["d"] >= 1)
        tangle_row = next(r for r in rows if r["source"] == "tangles" and r["label"]["peak"] <= r["cap"])
        p, res = byid[atlas_row["id"]], atlas_row["results"]
        assert all(checks_of(p, res).values())
        bad = copy.deepcopy(res)
        bad["M2 levin"]["moves"] = bad["M2 levin"]["moves"][:-1]
        assert not checks_of(p, bad)[bench.R_REPLAY]
        bad = copy.deepcopy(res)
        bad["M2 levin"]["peak"] += 1
        assert not checks_of(p, bad)[bench.R_PEAK]
        bad = copy.deepcopy(res)
        r = bad["M2 A*tie"]
        E = replay(to_pd(p["pd"]), [Move(*x) for x in r["moves"]])[0]
        up = Move("R1+", 0, 0, sign=1)
        E2 = apply(E, up)[0]
        down = next(m for m in legal_moves(E2) if m.kind == "R1-")
        r["moves"] = r["moves"] + [move_row(up), move_row(down)]
        r["length"] += 2
        r["peak"] = max(r["peak"], len(E2))
        c = checks_of(p, bad)
        assert c[bench.R_REPLAY] and c[bench.R_PEAK] and not c[bench.X_OPT], c
        p, res = byid[tangle_row["id"]], copy.deepcopy(tangle_row["results"])
        res["M2 levin"].update(status="exhausted", solved=False, end=None, length=None, moves=None, peak=None)
        assert not checks_of(p, res)[bench.U_EXH]
        print("corruptions caught: a path without its last move, a wrong peak, A*tie longer than d, "
              "levin exhausted on a tangle")

        # expert iteration (step 9). --collect: round 0 searches 12 of the train and val tangles and climbs;
        # round 1, with a budget of 4, the other 12, solving few; round 2 exactly what neither solved. Every check
        # passes, and a second run of a round has nothing left
        cargs = SimpleNamespace(out=wl, bench=wb, name="M2all", round=0, shard="0/1", time_limit=600,
                                collect_sources="tangles,climbs", collect_splits="train,val",
                                collect_searches="beamnov,beam", budget=300, q=4, width=8, threads=2, seed=0, limit=12)
        targets = {p["id"] for p in problems if p["source"] in ("tangles", "climbs") and p["split"] in ("train", "val")}
        by_round = lambda k: [r for r in load_found(found_dir(cargs)) if r["round"] == k]
        assert collect(cargs) == 0
        r0 = by_round(0)
        assert len(r0) == 12 and all(r["solved"] for r in r0)
        assert collect(SimpleNamespace(**{**vars(cargs), "round": 1, "budget": 4, "limit": None})) == 0
        r1 = by_round(1)
        assert {r["id"] for r in r1} == targets - {r["id"] for r in r0}, "round 1 skips what round 0 solved"
        assert any(not r["solved"] for r in r1)
        r2args = SimpleNamespace(**{**vars(cargs), "round": 2, "limit": None})
        assert collect(r2args) == 0
        r2 = by_round(2)
        assert {r["id"] for r in r2} == targets - {r["id"] for r in r0 + r1 if r["solved"]} and r2
        assert collect(r2args) == 0 and len(by_round(2)) == len(r2), "resumes: nothing left"
        for r in r0 + r1 + r2:
            assert not r["failed"] and F_SOLVED in r["checked"] and (r["path"] is not None) == r["solved"], r
        assert found_summary(cargs) == 0
        # a stored path is replayed on its own: without its last move, or missing, it fails
        allp = {p["id"]: p for p in problems}
        row = next(r for r in r0 if r["solved"] and r["length"] >= 2)
        p = allp[row["id"]]
        qt, Q, colors = bench.coloring(p, 0)
        ctx = {"pd": to_pd(p["pd"]), "colors": colors, "Q": Q, "base": bench.invariants_of(bench.KnotInfo_pd(p["knot"]))}
        assert check_found(p, row, ctx)[F_SOLVED]
        assert not check_found(p, {**row, "path": row["path"][:-1]}, ctx)[F_SOLVED]
        assert not check_found(p, {**row, "path": None}, ctx)[F_SOLVED]          # "solved" with no path
        print(f"collect: round 0 solved {sum(r['solved'] for r in r0)} of {len(r0)}, round 1 (budget 4) "
              f"{sum(r['solved'] for r in r1)} of the {len(r1)} others, round 2 searched the {len(r2)} left; every "
              f"check passed, it resumes, and a stored path missing a move or missing altogether is caught; "
              f"{time.time() - t0:.0f}s")

        # --extract-found: plant, in a round before 0, two paths of a train tangle: A*'s, shorter than the
        # recorded one, and the same with a kink added and removed at the end; and a test problem on A*'s way
        lines = {p["id"]: x for x, p in enumerate(problems)}
        for p in problems:
            if p["source"] == "tangles" and p["split"] == "train":
                Fa = search.astar(to_pd(p["pd"]), p["c_star"], p["cap"], 5000)
                if Fa.status == "solved" and 3 <= len(Fa.moves) < p["label"]["upper"]:
                    break
        else:
            raise AssertionError("no train tangle where A* beats the recorded way down")
        short = [move_row(m) for m in Fa.moves]
        E = replay(to_pd(p["pd"]), Fa.moves)[0]
        kink = Move("R1+", 0, 0, sign=1)
        E2 = apply(E, kink)[0]
        long_ = short + [move_row(kink), move_row(next(m for m in legal_moves(E2) if m.kind == "R1-"))]
        planted = [{"id": p["id"], "line": lines[p["id"]], "round": -1, "solved": True, "path": rows_,
                    "length": len(rows_), "peak": Fa.peak} for rows_ in (long_, short)]
        with open(os.path.join(found_dir(cargs), "found_r-1_shard0of1.jsonl"), "w", encoding="utf-8") as f:
            for r in planted:
                f.write(json.dumps(r) + "\n")
        P1 = apply(to_pd(p["pd"]), Fa.moves[0])[0]
        q = bench.problem("tangles/world/held9", "tangles", "world", p["knot"], None, p["c_star"], P1, len(P1) + 2,
                          {"kind": "none"}, {"steps": 6, "S2_end": None})
        q["quandle"], q["split"] = p["quandle"], "test"
        with gzip.open(os.path.join(wb, "problems.jsonl.gz"), "at", encoding="utf-8") as f:
            f.write(json.dumps(q) + "\n")
        problems_now = problems + [q]
        held_now = {problem_key(x) for x in problems_now if x["split"] != "train"}
        assert extract_paths(ex, rnd=1) == 0
        finfo = json.load(open(os.path.join(wl, "extract_paths_r1.json"), encoding="utf-8"))
        rst = load_stores(wl, ("train_paths_r1", "val_paths_r1"))
        best = best_found([r for r in load_found(found_dir(cargs)) if r["round"] < 1])
        for s, st_ in rst.items():
            old = paths["train_paths" if s.startswith("train") else "val_paths"]
            used_lines = set(st_["line"][st_["src"] == SRC_FOUND].tolist())
            for x in range(len(st_)):
                pp = problems_now[int(st_["line"][x])]
                if st_["src"][x] == SRC_FOUND:
                    rows_ = best[int(st_["line"][x])]["path"]
                    assert len(rows_) < pp["label"].get("upper", 10 ** 9), "a found path replaces only a longer one"
                else:
                    rows_ = pp["label"]["path"]
                    assert int(st_["line"][x]) not in used_lines, "a problem's states are all recorded or all found"
                P = replay(to_pd(pp["pd"]), [Move(*r) for r in rows_[:int(st_["step"][x])]])[0]
                if s.startswith("train"):
                    assert X.key_of(P) not in held_now, "a held-out diagram among the training paths"
                assert st_["upper"][x] == len(rows_) - st_["step"][x] and st_["crossings"][x] == len(P)
                B1, t1 = st_.batch([x])
                assert FE.move_of(FE.encode(P), np.array([B1.kind[t1][0], B1.a[t1][0], B1.b[t1][0]])) == \
                    Move(*rows_[int(st_["step"][x])]), (s, x)
            # the recorded states are --extract-paths' ones, but those of the problems a found path replaces
            keep = lambda S_: {(int(a), int(b), int(c)) for a, b, c in zip(S_["line"], S_["step"], S_["src"])
                               if c != SRC_FOUND and int(a) not in used_lines}
            assert keep(st_) == keep(old) and len(st_) - (st_["src"] == SRC_FOUND).sum() == len(keep(old))
        tp = rst["train_paths_r1"]
        mine = np.flatnonzero(tp["line"] == lines[p["id"]])
        want, P = [], to_pd(p["pd"])
        for x, m in enumerate(Fa.moves):
            if X.key_of(P) not in held_now:
                want.append(x)
            P = apply(P, m)[0]
        assert 1 not in want and sorted(tp["step"][mine].tolist()) == want, \
            "the planted tangle: A*'s path, without the held-out diagram after its first move"
        assert finfo["skipped"].get("found tangles", 0) >= 1 and finfo["passed"], finfo
        # training on the found paths lowers their imitation loss
        a = SimpleNamespace(**{**base, "model": "M2", "name": "M9", "epochs": 4, "paths_source": "all",
                               "paths_round": 1, "found_share": 0.34, "tangle_batch": 24})
        assert train(a) == 0
        h = torch.load(os.path.join(wl, "M9", "model.pt"), weights_only=False)["history"]
        assert h[-1]["train_imit_found"] < h[0]["train_imit_found"], h
        assert ("val_imit_nll_found" in h[-1]) == bool((rst["val_paths_r1"]["src"] == SRC_FOUND).any())
        assert offline(SimpleNamespace(out=wl, name="M9", threads=2, paths_round=1)) == 0
        print(f"extract-found: {finfo['found_used']}; the shortest path per problem, replacing the recorded states, "
              f"nothing held out; training lowers the found moves' loss; {time.time() - t0:.0f}s")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\nall self-test checks passed ({time.time() - t0:.0f}s)")
    return 0


# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    for m in ("extract", "extract_paths", "extract_colors", "train", "offline", "bench", "summary", "self_test",
              "collect", "extract_found", "found_summary"):
        mode.add_argument("--" + m.replace("_", "-"), action="store_true", dest="do_" + m)
    ap.add_argument("--bench-dir", dest="bench", default="data/bench")
    ap.add_argument("--out", default="data/learn")
    ap.add_argument("--eval-name", default="eval")
    ap.add_argument("--seed", type=int, default=0)
    # extract
    ap.add_argument("--per-train", type=int, default=10000)
    ap.add_argument("--per-val", type=int, default=1500)
    ap.add_argument("--per-eval", type=int, default=1000)
    ap.add_argument("--per-path", type=int, default=4)
    ap.add_argument("--per-climb", type=int, default=12, help="--extract-paths: diagrams along each climb's path")
    ap.add_argument("--redo", action="store_true", help="--extract-colors: redo the stores already colored")
    ap.add_argument("--check-share", type=float, default=0.015, help="atlas states whose optimal moves are applied")
    ap.add_argument("--path-share", type=float, default=0.05, help="tangle paths replayed to the end")
    # train
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--name", default=None, help="the model's folder in --out (default: --model)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--tangle-batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--w-value", type=float, default=0.5)
    ap.add_argument("--w-upper", type=float, default=0.5)
    ap.add_argument("--paths-source", choices=("none", "tangles", "all"), default="none",
                    help="imitate the recorded next moves of the tangles' (and climbs') ways down "
                         "(train_paths.npz, from --extract-paths); none: 8a's value-only tangles")
    ap.add_argument("--w-imit", type=float, default=0.25)
    ap.add_argument("--climb-share", type=float, default=0.5, help="of the paths batch, with --paths-source all")
    ap.add_argument("--hidden", type=int, default=None)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--time-limit", type=float, default=540)
    ap.add_argument("--save-every", type=float, default=120)
    ap.add_argument("--limit-states", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    # bench
    ap.add_argument("--searches", default="levin", help="among " + ", ".join(SEARCHES) + ", separated by ','")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--budget", type=int, default=1000)
    ap.add_argument("--q", type=lambda s: None if s.lower() == "none" else int(s), default=Q_DEFAULT,
                    help="levin: one breadth-first expansion after every q guided ones ('none': never)")
    ap.add_argument("--width", type=int, default=WIDTH_DEFAULT)
    ap.add_argument("--limit", type=int, default=None, help="only the first N problems of the shard")
    ap.add_argument("--families", default=None,
                    help="only the problems whose family starts with one of these, separated by ';'")
    ap.add_argument("--methods", default=None,
                    help="--summary: only these guided methods, e.g. 'M2 levin,M2 levin+v', separated by ','")
    # expert iteration (step 9)
    ap.add_argument("--round", type=int, default=None,
                    help="--collect: the round searching; --extract-found: the round's stores, from the rounds before")
    ap.add_argument("--collect-sources", default="unknots,climbs")
    ap.add_argument("--collect-splits", default="train,val")
    ap.add_argument("--collect-searches", default="beamnov,beam",
                    help="--collect: each in turn, until one solves")
    ap.add_argument("--paths-round", type=int, default=None,
                    help="--train, --offline: {train,val}_paths_r<k>.npz instead of {train,val}_paths.npz")
    ap.add_argument("--found-share", type=float, default=0.0,
                    help="--train: of the paths batch, the states along paths found (with --paths-round)")
    args = ap.parse_args()
    if args.threads is None:
        args.threads = 1 if args.do_bench or args.do_collect else 2
    if (args.do_collect or args.do_extract_found) and args.round is None:
        ap.error("--collect and --extract-found need --round")
    if args.do_self_test:
        return self_test(args)
    if args.do_extract_found:
        return extract_paths(args, rnd=args.round)
    if args.do_found_summary:
        return found_summary(args)
    if args.do_extract:
        return extract(args)
    if args.do_extract_paths:
        return extract_paths(args)
    if args.do_extract_colors:
        return extract_colors(args)
    if args.do_train:
        if not args.model:
            ap.error("--train needs --model")
        return train(args)
    if args.do_summary:
        return summary(args)
    args.name = args.name or args.model
    if not args.name:
        ap.error("--offline, --bench and --collect need --name (or --model)")
    if args.do_offline:
        return offline(args)
    if args.do_collect:
        return collect(args)
    return run_bench(args)


if __name__ == "__main__":
    sys.exit(main())
