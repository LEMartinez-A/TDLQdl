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
from quandle import Diagram
from moves import Move, apply, legal_moves
from baseline import move_row
from untangle import tangle, replay, simplify_r3
from trace_data import coloring_quandle

KNOTS = ("0_1", "3_1", "4_1", "5_1", "5_2", "6_2")
CLASSES = ("monotone", "plateau", "climb")
DART_FIELDS = ("nxt", "prv", "twin", "region", "side", "label", "parity")
REGION_FIELDS = ("degree", "site", "ones")
STORES = ("train_atlas", "val_atlas", "eval_atlas", "train_tangles", "val_tangles")
SEARCHES = ("levin", "beam", "astar")
METHOD = {"levin": "levin", "beam": "beam", "astar": "A*tie"}
OPTIMAL = {"A*tie"}                        # the fewest moves within the cap
COMPLETE = {"levin", "A*tie"}              # exhausted is a proof
INCOMPLETE = 3

E_OPT = "extract: an optimal move of a sampled atlas state leads to a state with d - 1"
E_SLOT = "extract: the rows of the optimal moves give the moves back"
E_HELD = "extract: no training diagram is a problem outside train"
E_PATH = "extract: a sampled tangle's untangle replays to c*"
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


class Store:
    """The arrays a Writer saved, read into memory, and batches of them."""

    def __init__(self, path: str):
        with np.load(path) as z:
            self.z = {k: z[k] for k in z.files}
        self.n = len(self.z["n_darts"])
        self.moves = "pair_off" in self.z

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
            parity=g("parity"), dart_state=dart_state, kind=kind, a=a, b=b, row_state=row_state)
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
    T.update(x_dart=torch.from_numpy(FE.dart_features(B)), nxt=L(B.nxt), prv=L(B.prv), twin=L(B.twin),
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


class DartNet(nn.Module):
    """M2: message passing on the darts of the map."""

    def __init__(self, kind: str = "M2", hidden: int = 64, layers: int = 4, **_):
        super().__init__()
        self.kind, H = kind, hidden
        self.inp = nn.Linear(FE.DART_SIZE, H)
        self.steps = nn.ModuleList([nn.Sequential(nn.Linear(4 * H, H), nn.ReLU(), nn.Linear(H, H))
                                    for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(H) for _ in range(layers)])
        self.removal = mlp(3 * H + 3, H, 1)
        self.kink = mlp(3 * H + 1, H, 1)
        self.bigon = mlp(4 * H + 3, H, 1)
        self.val = mlp(2 * H + 1, H, 1)

    def forward(self, T):
        h = torch.relu(self.inp(T["x_dart"]))
        for step, norm in zip(self.steps, self.norms):
            h = norm(h + step(torch.cat([h, h[T["nxt"]], h[T["prv"]], h[T["twin"]]], 1)))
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


def build_model(kind: str, **hp) -> nn.Module:
    return DartNet(kind, **hp) if kind == "M2" else Flat(kind, **hp)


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

EPOCHS = {"M0": 6, "M1": 10, "M2": 30}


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


def validate(model, stores, args) -> dict:
    va = stores["val_atlas"]
    nll, ok, v = evaluate_atlas(model, va)
    d = va["d"].astype(np.float32)
    vt = evaluate_values(model, stores["val_tangles"])
    up = stores["val_tangles"]["upper"].astype(np.float32)
    huber = float(F.smooth_l1_loss(torch.from_numpy(v), torch.from_numpy(d)))
    onesided = float((np.maximum(vt - up, 0) ** 2).mean()) if len(vt) else 0.0
    return {"nll": float(nll.mean()), "top1": float(ok.mean()), "value_mae": float(np.abs(v - d).mean()),
            "huber": huber, "over_upper": float((vt > up).mean()) if len(vt) else 0.0, "onesided": onesided,
            "loss": float(nll.mean()) + args.w_value * huber + args.w_upper * onesided}


def save_atomic(obj, path: str):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def train(args) -> int:
    t0 = time.time()
    torch.set_num_threads(args.threads)
    folder = model_dir(args)
    os.makedirs(folder, exist_ok=True)
    stores = load_stores(args.out, ("train_atlas", "val_atlas", "train_tangles", "val_tangles"))
    ta, tt = stores["train_atlas"], stores["train_tangles"]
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
                tidx = np.random.default_rng([args.seed, e, s]).integers(0, len(tt), args.tangle_batch)
                Bt, _ = tt.batch(tidx)
                _, vt = model(tensors(Bt, args.model))
                up = torch.from_numpy(tt["upper"][tidx].astype(np.float32))
                onesided = (F.relu(vt - up) ** 2).mean()
                loss = loss + args.w_upper * onesided
                sums["onesided"] += onesided.item()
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
               **{"val_" + k: v for k, v in val.items()}, "seconds": round(state["seconds"] + time.time() - mark[0])}
        sums = Counter()
        state["history"].append(row)
        if state["best_loss"] is None or val["loss"] < state["best_loss"]:
            state["best_loss"], state["best"] = val["loss"], copy.deepcopy(model.state_dict())
        print(f"  epoch {e}: train loss {row['train_loss']:.3f} top1 {row['train_top1']:.3f}; val nll {val['nll']:.3f} "
              f"top1 {val['top1']:.3f} value MAE {val['value_mae']:.3f}, tangles over the bound "
              f"{val['over_upper']:.3f}; {time.time() - t0:.0f}s")
        state["epoch"] += 1
        state["step"] = 0
        save()
        last_save = time.time()
    extract_info = json.load(open(os.path.join(args.out, "extract.json"), encoding="utf-8"))
    save_atomic({"kind": args.model, "hp": hp, "state": state["best"], "history": state["history"],
                 "best_loss": state["best_loss"], "params": params, "extract": extract_info["params"],
                 "args": {k: getattr(args, k) for k in ("batch", "tangle_batch", "lr", "w_value", "w_upper", "seed")}},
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


# --------------------------------------------------------------------------
# --bench
# --------------------------------------------------------------------------

class Guide:
    """A trained model as a search.Policy and search.Value."""

    def __init__(self, model):
        self.model, self.c_star = model.eval(), 0

    def policy(self, pd, G, moves, depth):
        enc = FE.encode(pd, G)
        B = FE.collate([enc], [self.c_star], [FE.rows(enc, moves)])
        with torch.inference_mode():
            return self.model(tensors(B, self.model.kind))[0].numpy()

    def value(self, pds):
        encs = [FE.encode(P) for P in pds]
        B = FE.collate(encs, [self.c_star] * len(encs), [np.zeros((0, 3), dtype=np.int64)] * len(encs))
        with torch.inference_mode():
            return self.model(tensors(B, self.model.kind))[1].numpy().tolist()


def run_search(which: str, guide: Guide, p: dict, args):
    pd, c, cap = to_pd(p["pd"]), p["c_star"], p["cap"]
    guide.c_star = c
    if which == "levin":
        return search.levin(pd, c, cap, args.budget, guide.policy, q=args.q)
    if which == "beam":
        return search.beam(pd, c, cap, args.budget, guide.policy, width=args.width, value=guide.value)
    return search.astar(pd, c, cap, args.budget, tie=guide.policy)


def check_learned(p: dict, res: dict, ctx: dict, base: Optional[dict], args) -> Dict[str, bool]:
    """{check: passed} for the guided results of one problem (see the docstring)."""
    pd, colors, Q, c, cap = ctx["pd"], ctx["colors"], ctx["Q"], p["c_star"], p["cap"]
    out: Dict[str, bool] = {}

    def record(name, ok):
        out[name] = out.get(name, True) and bool(ok)

    lab = p["label"]
    for m, r in res.items():
        what = m.split()[-1]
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
            if what == "A*tie" and r["solved"] and base["A*"]["solved"]:
                record(L_ASTAR, r["length"] == base["A*"]["length"])
            if what == "levin" and base["BFS"]["solved"] and (args.q + 1) * base["BFS"]["expansions"] <= args.budget:
                record(L_LEVIN, r["solved"] and r["expansions"] <= (args.q + 1) * base["BFS"]["expansions"])
    return out


def result_row(F) -> dict:
    solved = F.status == "solved"
    return {"status": F.status, "solved": solved, "end": None, "length": len(F.moves) if solved else None,
            "peak": F.peak, "expansions": F.expansions, "generated": F.generated, "seconds": F.seconds,
            "moves": [move_row(x) for x in F.moves] if solved else None}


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
    methods = {f"{args.name} {METHOD[s]}": s for s in searches}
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
    out = os.path.join(folder, f"{args.eval_name}_shard{k}of{n}.jsonl")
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
                    r = result_row(run_search(methods[m], guide, p, args))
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
    with gzip.open(os.path.join(root, "problems.jsonl.gz"), "wt", encoding="utf-8") as f:
        for p in problems:
            f.write(json.dumps(p) + "\n")
    return {"problems": problems, "held": held}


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

        # training: the loss goes down for every model
        base = dict(out=wl, name=None, epochs=None, batch=64, tangle_batch=16, lr=3e-3, w_value=0.5, w_upper=0.5,
                    threads=2, time_limit=600, save_every=1e9, limit_states=None, max_steps=None, seed=0,
                    hidden=None, layers=4)
        for kind, epochs in (("M0", 3), ("M1", 4), ("M2", 4)):
            a = SimpleNamespace(**{**base, "model": kind, "epochs": epochs})
            assert train(a) == 0
            h = torch.load(os.path.join(wl, kind, "model.pt"), weights_only=False)["history"]
            assert h[-1]["train_loss"] < h[0]["train_loss"], (kind, h)
        # M2 fits 500 atlas states: their top-scored moves are optimal
        a = SimpleNamespace(**{**base, "model": "M2", "name": "M2fit", "epochs": 15, "limit_states": 500,
                               "tangle_batch": 0})
        assert train(a) == 0
        fit = load_model(os.path.join(wl, "M2fit", "model.pt"))
        _, ok, _ = evaluate_atlas(fit, st, np.arange(min(500, len(st))))
        assert ok.mean() >= 0.9, ok.mean()
        print(f"M2 fits 500 training states: top move optimal on {100 * ok.mean():.1f} %; {time.time() - t0:.0f}s")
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
        assert run_bench(rargs) == 0                       # nothing left to run
        rows = load_learned(learned_dir(rargs, "M2"))
        assert len(rows) == len(ev) and all(not r["failed"] for r in rows)
        checked = set().union(*(r["checked"] for r in rows))
        for name in (bench.R_REPLAY, bench.X_OPT, bench.U_EXH, bench.X_EXH, L_ASTAR, L_LEVIN):
            assert name in checked, name
        solved = sum(x["solved"] for r in rows for x in r["results"].values())
        assert summary(SimpleNamespace(out=wl, bench=wb, eval_name="eval")) == 0
        print(f"bench: {len(ev)} problems, {solved} of {3 * len(ev)} guided runs solved, every check passed; "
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
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\nall self-test checks passed ({time.time() - t0:.0f}s)")
    return 0


# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    for m in ("extract", "train", "offline", "bench", "summary", "self_test"):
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
    ap.add_argument("--check-share", type=float, default=0.015, help="atlas states whose optimal moves are applied")
    ap.add_argument("--path-share", type=float, default=0.05, help="tangle paths replayed to the end")
    # train
    ap.add_argument("--model", choices=("M0", "M1", "M2"))
    ap.add_argument("--name", default=None, help="the model's folder in --out (default: --model)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--tangle-batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--w-value", type=float, default=0.5)
    ap.add_argument("--w-upper", type=float, default=0.5)
    ap.add_argument("--hidden", type=int, default=None)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--time-limit", type=float, default=540)
    ap.add_argument("--save-every", type=float, default=120)
    ap.add_argument("--limit-states", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    # bench
    ap.add_argument("--searches", default="levin")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--budget", type=int, default=1000)
    ap.add_argument("--q", type=int, default=4)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="only the first N problems of the shard")
    ap.add_argument("--families", default=None,
                    help="only the problems whose family starts with one of these, separated by ';'")
    args = ap.parse_args()
    if args.threads is None:
        args.threads = 1 if args.do_bench else 2
    if args.do_self_test:
        return self_test(args)
    if args.do_extract:
        return extract(args)
    if args.do_train:
        if not args.model:
            ap.error("--train needs --model")
        return train(args)
    if args.do_summary:
        return summary(args)
    args.name = args.name or args.model
    if not args.name:
        ap.error("--offline and --bench need --name (or --model)")
    if args.do_offline:
        return offline(args)
    return run_bench(args)


if __name__ == "__main__":
    sys.exit(main())
