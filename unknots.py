"""
unknots.py

Step 7c: the hard unknot diagrams of Applebaum et al. (arXiv:2409.09032),
from their public bucket gs://gdm-unknotting (DeepMind, CC-BY 4.0), which
Dranowski, Kabkov & Tubbenhauer (arXiv:2603.07955) use as their benchmark:

  very_hard_unknots.csv   the 385 "very hard" diagrams, 15 to 59 crossings,
                          that "survived many snappy simplify attempts"
  hard_unknots.csv        2.6 million hard diagrams (1 GB); --fetch keeps a
                          seeded sample of rows, each with its byte offset

--fetch writes both to datasets/gdm_unknotting/, checking the very hard file
against the bucket's MD5. (The file very_hard_unknots_2.csv in Dranowski's
repo is not this one: every diagram has 1 to 5 crossings switched, and most
of them aren't unknots.)

--run proves, for each diagram, what it needs, as climb.py does:

  certificate  S2 removes nothing from it and ends certified, so every way
               down adds a crossing first: b >= c + 1, class climb
  A*mono       search.astar with monotone=True is exhausted within
               --mono-budget, so dm is None and b >= c, class plateau or
               climb
  monotone     A*mono takes it down to the crossingless unknot without
               adding crossings; its path is kept as the label
  unknown      none of these

No way down is searched for the others: A* with 1000 expansions solves no
30-step tangle (~36 crossings), and these have 15 to 59.

Checks (exit code 1 on any failure of ours, 2 when only the data has
problems, 3 when --time-limit stopped the run):
  data         the PD is a planar knot diagram (checked before spherogram,
               which dies on non-planar codes) with the unknot's invariants
  proof        those of climb.check_candidate: a certificate gets A*mono
               exhausted (search.py, not the R3 search of S2), A* within its
               own crossings exhausted, no R1 or R2 site per spherogram and
               spherogram's level removing nothing; an A*mono proof gets S1,
               S2 and level above 0; a path replays with its coloring to 0
               crossings, with the unknot's invariants

One line per diagram in data/unknots/unknots_seed<S>_shard<K>of<N>.jsonl,
with the ends of S1, S2 and spherogram's level and global. --summary also
reads ppo_agent.py's results (data/unknots/ppo/) and checks them.

Needs the venv (see requirements.txt). Run from TDLQdl/:
    .venv/Scripts/python -B unknots.py --self-test
"""

from __future__ import annotations
import argparse
import csv
import glob
import hashlib
import io
import json
import os
import random
import statistics
import sys
import tempfile
import time
import urllib.request
from collections import Counter, defaultdict
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional

from quandle import Diagram, Quandle
from regions import region_graph
from moves import apply, segment_coloring
from untangle import tangle, simplify_r3
from check_moves import random_coloring, invariants
from trace_data import parse_pd, UNKNOT, KINK
import exact_bfs as X
import search
import climb

BUCKET = "https://storage.googleapis.com/gdm-unknotting"
VERY_HARD = "very_hard_unknots"
VERY_HARD_MD5 = "94c2cea08a9c0b3d40a3b0bad07623c8"        # the bucket's ETag, an MD5
VERY_HARD_SIZE = 184987
HARD = "hard_unknots"
HARD_SIZE = 1004183257
DATASET = "datasets/gdm_unknotting"
INCOMPLETE = 3

U_PD = "data: a planar knot diagram"
U_INV = "data: the unknot's invariants"
DATA_CHECKS = (U_PD, U_INV)

# row 34 of very_hard_unknots.csv (Applebaum et al., CC-BY 4.0): 17 crossings,
# S2 certifies it after an R3 search of 6 diagrams
HARD17 = [(1, 11, 2, 10), (2, 27, 3, 28), (3, 31, 4, 30), (31, 5, 32, 4), (5, 25, 6, 24), (23, 7, 24, 6),
          (32, 7, 33, 8), (8, 13, 9, 14), (9, 19, 10, 18), (11, 20, 12, 21), (12, 34, 13, 33),
          (17, 14, 18, 15), (15, 28, 16, 29), (29, 16, 30, 17), (19, 34, 20, 1), (21, 26, 22, 27),
          (25, 22, 26, 23)]

_BASE = None


def base() -> tuple:
    """The unknot's invariants, those of a kink."""
    global _BASE
    if _BASE is None:
        _BASE = invariants(Diagram.from_pd(KINK))
    return _BASE


def set_of(stem: str) -> str:
    return "very hard" if stem == VERY_HARD else "hard" if stem.startswith(HARD) else stem


# --------------------------------------------------------------------------
# --fetch
# --------------------------------------------------------------------------

def http_get(url: str, start: Optional[int] = None, end: Optional[int] = None) -> bytes:
    headers = {"User-Agent": "tdlqdl-unknots"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{end}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
        return r.read()


def sample_rows(read: Callable[[int, int], bytes], size: int, chunks: int, rows_per_chunk: int,
                chunk_bytes: int, rng: random.Random) -> list:
    """(byte offset, line) of rows_per_chunk whole lines after each of chunks
    seeded offsets, read(start, end) giving bytes start..end inclusive. The
    line cut by each offset is dropped, and so is the header, which is cut
    at offset 0 too."""
    offsets = sorted({rng.randrange(max(1, size - chunk_bytes)) for _ in range(chunks)})
    out = {}
    for o in offsets:
        data = read(o, min(size, o + chunk_bytes) - 1)
        pos = data.find(b"\n") + 1                  # the first whole line starts after a newline
        taken = 0
        while pos and taken < rows_per_chunk:
            nl = data.find(b"\n", pos)
            if nl < 0:
                break                               # the last line is cut
            out[o + pos] = data[pos:nl].rstrip(b"\r")
            taken += 1
            pos = nl + 1
    return sorted(out.items())


def fetch(args) -> int:
    os.makedirs(args.dataset, exist_ok=True)
    data = http_get(f"{BUCKET}/{VERY_HARD}.csv")
    md5 = hashlib.md5(data).hexdigest()
    if md5 != VERY_HARD_MD5 or len(data) != VERY_HARD_SIZE:
        print(f"{VERY_HARD}.csv changed in the bucket: md5 {md5}, {len(data)} bytes")
        return 1
    with open(os.path.join(args.dataset, f"{VERY_HARD}.csv"), "wb") as f:
        f.write(data)
    print(f"{VERY_HARD}.csv: {len(data)} bytes, md5 {md5} as in the bucket")

    size = int(urllib.request.urlopen(urllib.request.Request(
        f"{BUCKET}/{HARD}.csv", method="HEAD", headers={"User-Agent": "tdlqdl-unknots"}), timeout=60)
        .headers["Content-Length"])
    if size != HARD_SIZE:
        print(f"{HARD}.csv changed in the bucket: {size} bytes")
        return 1
    rows = sample_rows(lambda a, b: http_get(f"{BUCKET}/{HARD}.csv", a, b), size, args.chunks,
                       args.rows_per_chunk, args.chunk_bytes, random.Random(f"{args.seed}:{HARD}"))
    path = os.path.join(args.dataset, f"{HARD}_sample_seed{args.seed}.csv")
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["pd_code", "offset"])
        for offset, line in rows:
            w.writerow([next(csv.reader([line.decode()]))[0], offset])
    print(f"{path}: {len(rows)} rows from {args.chunks} chunks of {HARD}.csv ({size} bytes)")
    return 0


# --------------------------------------------------------------------------
# one diagram
# --------------------------------------------------------------------------

def read_data(patterns) -> list:
    """{id, file, row, offset, text} of every row of every CSV file."""
    out = []
    for path in sorted({f for g in patterns for f in glob.glob(g)}):
        stem = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8", newline="") as f:
            for i, row in enumerate(csv.DictReader(f)):
                out.append({"id": f"unknots/{stem}/{i}", "file": path.replace(os.sep, "/"), "row": i,
                            "offset": int(row["offset"]) if row.get("offset") else None,
                            "text": row["pd_code"]})
    return out


def data_problems(P) -> List[str]:
    try:
        D = Diagram.from_pd(P)
    except (ValueError, KeyError, IndexError):
        return [U_PD]
    if len(region_graph(D).boundary) != len(P) + 2:
        return [U_PD]
    return [] if invariants(D) == base() else [U_INV]


def prove(P, args):
    """(proof, class, b, b_min, path, expansions) of a diagram of the unknot."""
    c = len(P)
    S2 = simplify_r3(P, budget=args.r3_budget)
    if not S2.moves and S2.status == "certified":
        return "certificate", "climb", None, c + 1, None, S2.r3_states
    F = search.astar(P, 0, c, args.mono_budget, monotone=True)
    if F.status == "exhausted":
        return "A*mono", "plateau-or-climb", None, c, None, F.expansions
    if F.status == "solved":
        return None, "monotone", c, c, F.moves, F.expansions
    return None, None, None, c, None, F.expansions


def context(rec: dict, args) -> dict:
    P = climb.to_pd(rec["pd"])
    D = Diagram.from_pd(P)
    colors = segment_coloring(D, random_coloring(D, 3, -1, random.Random(f"{args.seed}:{rec['id']}")))
    return {"X0": P, "colors": colors, "Q": Quandle.alexander(3, -1), "base": base()}


def check(rec: dict, args, atlas) -> tuple:
    """({check: passed}, the S1, S2 and spherogram ends) of one record, by
    climb.check_candidate: the diagram is its own X0, with an empty walk."""
    results, info = climb.check_candidate(rec, {"name": UNKNOT, "crossing_number": 0}, context(rec, args),
                                          args, atlas if rec["proof"] else None)
    if rec["proof"] is None:
        results.pop(climb.M_FAIL, None)         # only a proof claims that S1, S2 and level fail
    return results, info


def process(item: dict, args, atlas) -> dict:
    t = time.time()
    rec = {"id": item["id"], "file": item["file"], "row": item["row"], "offset": item["offset"],
           "set": set_of(item["id"].split("/")[1]), "pd": None, "crossings": None, "data": [], "failed": []}
    try:
        P = parse_pd(item["text"])
    except (ValueError, SyntaxError):
        rec["data"] = [U_PD]
        return {**rec, "seconds": round(time.time() - t, 2)}
    rec.update(pd=[list(x) for x in P], crossings=len(P), data=data_problems(P))
    if rec["data"]:
        return {**rec, "seconds": round(time.time() - t, 2)}
    try:
        proof, cls, b, b_min, path, spent = prove(P, args)
        label = {"kind": "none"}
        if path is not None:
            label = {"kind": "upper", "upper": len(path), "peak": max(climb.sizes_along(P, path)),
                     "path": climb.rows_of(path), "from": "A*mono", "d_within": None}
        rec.update(proof=proof, proof_expansions=spent, **{"class": cls}, b=b, b_min=b_min, label=label,
                   walk=[])
        results, info = check(rec, args, atlas)
        rec.update(info)
        rec["checked"] = sorted(results)
        rec["failed"] = [name for name, ok in results.items() if not ok]
    except Exception as exc:
        rec["failed"] = ["raised: " + repr(exc)[:200]]
    return {**rec, "seconds": round(time.time() - t, 2)}


# --------------------------------------------------------------------------
# --run, --summary, --show
# --------------------------------------------------------------------------

def out_path(args) -> str:
    k, n = args.shard.split("/")
    return os.path.join(args.out, f"unknots_seed{args.seed}_shard{k}of{n}.jsonl")


def load_records(args) -> list:
    files = args.results or sorted(glob.glob(os.path.join(args.out, "unknots_*.jsonl")))
    rows = []
    for f in files:
        with open(f, encoding="utf-8") as g:
            rows += [json.loads(line) for line in g]
    return rows


def run(args, atlas=None) -> int:
    t0 = time.time()
    if atlas is None:
        atlas = climb.Atlas(args.atlas) if args.atlas else climb.Atlas()
    k, n = (int(v) for v in args.shard.split("/"))
    items = read_data(args.data)
    mine = [x for i, x in enumerate(items) if i % n == k]
    out = out_path(args)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    done = set()                                # over every shard file, so the shards can change
    for path in glob.glob(os.path.join(args.out, f"unknots_seed{args.seed}_shard*.jsonl")):
        with open(path, encoding="utf-8") as f:
            done |= {json.loads(line)["id"] for line in f}
    todo = [x for x in mine if x["id"] not in done]
    print(f"shard {k}/{n}: {len(mine)} of {len(items)} diagrams, {len(done)} done before, {len(todo)} to go")
    failed, data, ran = Counter(), Counter(), 0
    with open(out, "a", encoding="utf-8") as f:
        for item in todo:
            if time.time() - t0 > args.time_limit:
                break
            rec = process(item, args, atlas)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            failed.update(rec["failed"])
            data.update(rec["data"])
            ran += 1
    left = len(todo) - ran
    print(f"  ran {ran} diagrams, {time.time() - t0:.0f}s" + (f", {left} left: run it again" if left else ""))
    for name, x in data.items():
        print(f"  data problem, {x} times: {name}")
    for name, x in failed.items():
        print(f"  FAILED {x} times: {name}")
    if failed:
        return 1
    if left:
        return INCOMPLETE
    return 2 if data else 0


def duplicates(records) -> int:
    """How many loaded diagrams repeat an earlier one up to relabeling."""
    keys = [X.key_of(climb.to_pd(r["pd"])) for r in records if r["pd"] is not None and not r["data"]]
    return len(keys) - len(set(keys))


def ppo_lines(folder: str) -> list:
    rows = []
    for f in sorted(glob.glob(os.path.join(folder, "*.jsonl"))):
        with open(f, encoding="utf-8") as g:
            rows += [json.loads(line) for line in g]
    return rows


P_ID = "ppo: every line is a loaded diagram"
P_ZERO = "ppo: solved exactly when its fewest crossings are 0"
P_END = "ppo: an end above 0 has the unknot's invariants and its recorded crossings"


def check_ppo(lines, records) -> Dict[str, bool]:
    by_id = {r["id"]: r for r in records}
    out = {P_ID: True, P_ZERO: True, P_END: True}
    for x in lines:
        out[P_ID] &= x["id"] in by_id and by_id[x["id"]]["crossings"] == x["start"]
        out[P_ZERO] &= x["solved"] == (x["min_crossings"] == 0)
        end = climb.to_pd(x["best_pd"])
        out[P_END] &= len(end) == x["min_crossings"] and (not end or invariants(Diagram.from_pd(end)) == base())
    return out


def summary(args) -> int:
    records = load_records(args)
    if not records:
        print("no records")
        return 1
    loaded = [r for r in records if not r["data"]]
    print(f"{len(records)} diagrams, {len(records) - len(loaded)} with data problems, "
          f"{duplicates(records)} repeated up to relabeling")
    for name, x in Counter(p for r in records for p in r["data"]).items():
        print(f"  data problem, {x} times: {name}")
    by_set = defaultdict(list)
    for r in loaded:
        by_set[r["set"]].append(r)
    for s, rows in sorted(by_set.items(), key=lambda kv: kv[0] != "very hard"):
        c = [r["crossings"] for r in rows]
        print(f"\n{s}: {len(rows)} diagrams, {min(c)}-{max(c)} crossings ({statistics.mean(c):.1f} on average)")
        print("  proof: " + ", ".join(f"{k or 'none'} {v}" for k, v in Counter(r.get("proof") for r in rows).items()))
        print("  class: " + ", ".join(f"{k or 'unknown'} {v}" for k, v in Counter(r.get("class") for r in rows).items()))
        ok = [r for r in rows if "S1" in r]
        if ok:
            reach = lambda f: sum(f(r) == 0 for r in ok)
            print(f"  reach 0 crossings: S1 {reach(lambda r: r['S1'])}, S2 {reach(lambda r: r['S2'][0])}, "
                  f"level {reach(lambda r: r['spherogram']['level'])}, "
                  f"global {reach(lambda r: r['spherogram']['global'])} of {len(ok)}")
            print(f"  S1 removes something from {sum(r['S1'] < r['crossings'] for r in ok)}; "
                  f"global ends at {statistics.mean(r['spherogram']['global'] / r['crossings'] for r in ok):.2f} "
                  f"of the crossings on average, and below them on "
                  f"{sum(r['spherogram']['global'] < r['crossings'] for r in ok)}")
            exp = [r["proof_expansions"] for r in ok if r.get("proof")]
            if exp:
                print(f"  diagrams the proof examined: median {statistics.median(exp)}, max {max(exp)}")
    checked, failed = Counter(), Counter()
    for r in loaded:
        checked.update(r.get("checked", []))
        failed.update(r["failed"])
    print("\nchecks:")
    for name in sorted(set(checked) | set(failed)):
        print(f"  {name:75s} {checked[name] - failed[name]}/{checked[name]}"
              + ("" if not failed[name] else f"  FAILED {failed[name]}"))

    ppo_ok = True
    by_id = {r["id"]: r for r in loaded}
    for folder in args.ppo:
        lines = ppo_lines(folder)
        if not lines:
            continue
        print(f"\nDranowski's PPO agent (ppo_agent.py), {os.path.basename(folder)}: {len(lines)} episodes")
        by_stem = defaultdict(lambda: defaultdict(dict))
        for x in lines:
            by_stem[x["id"].split("/")[1]][x["repeat"]][x["id"]] = x
        for stem, reps in sorted(by_stem.items()):
            pct = [100 * sum(x["solved"] for x in eps.values()) / len(eps) for eps in reps.values()]
            ids = set().union(*reps.values())
            times = Counter(sum(reps[r][i]["solved"] for r in reps if i in reps[r]) for i in ids)
            full = sum(len(eps) for eps in reps.values()) == len(ids) * len(reps)
            steps = [x["steps"] for eps in reps.values() for x in eps.values() if x["solved"]]
            secs = [x["seconds"] for eps in reps.values() for x in eps.values()]
            print(f"  {stem}: {len(ids)} diagrams x {len(reps)} runs" + ("" if full else " (incomplete)")
                  + f"; solved per run {', '.join(f'{p:.1f}%' for p in pct)}; mean {statistics.mean(pct):.1f}%"
                  + (f" +- {statistics.stdev(pct):.1f}" if len(pct) > 1 else "")
                  + (" (the paper: 94.6% +- 1.1 over 10 runs)" if stem == VERY_HARD else ""))
            print(f"    solved in no run {times[0]}, in some {sum(v for k, v in times.items() if 0 < k < len(reps))}, "
                  f"in every run {times[len(reps)]}; macro steps when solved: median "
                  f"{statistics.median(steps) if steps else '-'}; seconds per episode: median "
                  f"{statistics.median(secs):.1f}, max {max(secs):.0f}")
            size = defaultdict(list)
            for eps in reps.values():
                for x in eps.values():
                    size[min(x["start"] // 5 * 5, 40)].append(x["solved"])
            print("    solved by crossings: " + ", ".join(
                f"{lo}{'+' if lo == 40 else f'-{lo + 4}'} {100 * sum(v) / len(v):.0f}% of {len(v)}"
                for lo, v in sorted(size.items())))
            ours = [by_id[i] for i in ids if i in by_id and "S1" in by_id[i]]
            if ours:
                print(f"    on these diagrams our global reaches 0 on {sum(r['spherogram']['global'] == 0 for r in ours)}"
                      f" of {len(ours)}, and the plateau certificate proves that "
                      f"{sum(r.get('proof') == 'certificate' for r in ours)} must climb")
        results = check_ppo(lines, loaded)
        for name, ok in results.items():
            print(f"  {name:75s} {'ok' if ok else 'FAILED'}")
        ppo_ok &= all(results.values())
    bad = sum(failed.values()) or not ppo_ok
    print("\nSOME CHECKS FAILED" if bad else "\nall checks passed")
    return 1 if bad else 0


def show(args) -> int:
    for r in load_records(args):
        if r["id"] == args.show:
            print(json.dumps({k: v for k, v in r.items() if k != "pd"}, indent=1))
            print("pd:", r["pd"])
            return 0
    print("no such id")
    return 1


# --------------------------------------------------------------------------
# self-test
# --------------------------------------------------------------------------

def self_test(args) -> int:
    t0 = time.time()
    bad = []

    def expect(ok, what):
        print(("  ok    " if ok else "  FAIL  ") + what)
        if not ok:
            bad.append(what)

    # the sampler, on a made-up file
    lines = [b"pd_code"] + [f'"[[{i}, {i + 1}, {i + 2}, {i + 3}]]"'.encode() * (1 + i % 3) for i in range(300)]
    fake = b"\n".join(lines) + b"\n"
    read = lambda a, b: fake[a:b + 1]
    rows = sample_rows(read, len(fake), 6, 5, 150, random.Random(1))
    expect(rows == sample_rows(read, len(fake), 6, 5, 150, random.Random(1)) and len(rows) > 10,
           f"the sampler is deterministic ({len(rows)} rows)")
    expect(all(fake[o:o + len(x)] == x and fake[o - 1:o] == b"\n" and fake[o + len(x):o + len(x) + 1] == b"\n"
               for o, x in rows), "each sampled row is a whole line at its offset")
    expect(all(x in lines[1:] for _, x in rows), "the header and the cut lines are never sampled")

    with tempfile.TemporaryDirectory() as tmp:
        rng = random.Random("unknots self-test")
        T = tangle(KINK, 8, rng)
        n = 2 * len(HARD17)
        relabeled = [tuple(e % n + 1 for e in x) for x in HARD17]
        trefoil = [(1, 5, 2, 4), (3, 1, 4, 6), (5, 3, 6, 2)]
        nonplanar = [(1, 3, 2, 4), (2, 4, 3, 1)]
        hopf = [(4, 1, 3, 2), (2, 3, 1, 4)]
        files = {f"{VERY_HARD}.csv": [HARD17, trefoil, nonplanar, hopf],
                 f"{HARD}_sample_seed0.csv": [T.end, relabeled]}
        for name, pds in files.items():
            with open(os.path.join(tmp, name), "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(["pd_code", "offset"])
                for i, pd in enumerate(pds):
                    w.writerow([str([list(x) for x in pd]), 1000 * i])
        targs = SimpleNamespace(data=[os.path.join(tmp, "*.csv")], out=os.path.join(tmp, "out"), results=None,
                                ppo=[os.path.join(tmp, "ppo")], shard="0/1", time_limit=1e9, seed=0,
                                r3_budget=args.r3_budget, mono_budget=args.mono_budget, atlas=None)
        code = run(targs)
        expect(code == 2, f"--run exits 2, with data problems only ({code})")
        rec = {r["id"]: r for r in load_records(targs)}
        hard, dup, tang = (rec[f"unknots/{VERY_HARD}/0"], rec[f"unknots/{HARD}_sample_seed0/1"],
                           rec[f"unknots/{HARD}_sample_seed0/0"])
        expect(hard["proof"] == "certificate" and hard["class"] == "climb" and hard["b_min"] == 18
               and not hard["failed"] and hard["label"]["kind"] == "none" and hard["set"] == "very hard",
               "the hard unknot of 17 crossings is certified, class climb, b >= 18, every check passing")
        expect(hard["S1"] == 17 and hard["S2"] == [17, "certified"] and hard["spherogram"]["level"] == 17,
               "S1, S2 and level remove nothing from it")
        expect(dup["proof"] == "certificate" and dup["set"] == "hard", "its relabeled copy too")
        expect(tang["class"] == "monotone" and tang["label"]["kind"] == "upper" and not tang["failed"]
               and climb.L_REPLAY in tang["checked"] and tang["offset"] == 0,
               f"a tangled unknot ({tang['crossings']} crossings) goes down by A*mono, its path replaying to []")
        expect(rec[f"unknots/{VERY_HARD}/1"]["data"] == [U_INV], "a trefoil is caught by its invariants")
        expect(rec[f"unknots/{VERY_HARD}/2"]["data"] == [U_PD], "a non-planar code is caught, before spherogram")
        expect(rec[f"unknots/{VERY_HARD}/3"]["data"] == [U_PD], "the Hopf link is caught")
        expect(duplicates(load_records(targs)) == 1, "the relabeled copy is counted as a repeat")
        expect(run(targs) == 0 and len(load_records(targs)) == 6, "a second --run resumes with nothing to do")
        expect(summary(targs) == 0, "--summary passes")

        # ppo_agent.py's lines, as --summary checks them
        recs = load_records(targs)
        good = {"id": hard["id"], "repeat": 0, "start": 17, "solved": True, "min_crossings": 0, "best_pd": [],
                "steps": 9, "seconds": 1.0}
        stuck = {**good, "solved": False, "min_crossings": 17, "best_pd": [list(x) for x in HARD17]}
        expect(all(check_ppo([good, stuck], recs).values()), "ppo: a solved and an unsolved episode pass")
        expect(not check_ppo([{**good, "start": 16}], recs)[P_ID], "ppo: a line of another diagram is caught")
        expect(not check_ppo([{**good, "min_crossings": 2}], recs)[P_ZERO], "ppo: solved above 0 crossings is caught")
        expect(not check_ppo([{**stuck, "min_crossings": 3, "best_pd": [list(x) for x in trefoil]}], recs)[P_END],
               "ppo: a trefoil as its end is caught")
        os.makedirs(targs.ppo[0])
        with open(os.path.join(targs.ppo[0], "ppo_test.jsonl"), "w", encoding="utf-8") as f:
            f.write(json.dumps({**good, "start": 16}) + "\n")
        expect(summary(targs) == 1, "--summary fails on a bad ppo line")

        # a smaller R3 budget: S2 can't certify, so A*mono proves it
        small = SimpleNamespace(**{**vars(targs), "r3_budget": 1})
        r = process({"id": "unknots/x/0", "file": "x", "row": 0, "offset": None,
                     "text": str([list(x) for x in HARD17])}, small, climb.Atlas())
        expect(r["proof"] == "A*mono" and r["class"] == "plateau-or-climb" and not r["failed"]
               and climb.M_FAIL in r["checked"], "with an R3 budget of 1, A*mono proves it instead")

        # corruptions, each caught by its check
        def caught(change, name, what, base_rec):
            r = json.loads(json.dumps(base_rec))
            change(r)
            results, _ = check(r, targs, climb.Atlas())
            expect(results.get(name) is False, what)

        caught(lambda r: r.update(proof="certificate", **{"class": "climb"}, b=None,
                                  b_min=r["crossings"] + 1, label={"kind": "none"}),
               climb.K_SPH, "a certificate on a diagram with a site is caught", tang)
        caught(lambda r: r["label"].update(path=r["label"]["path"][:-1], upper=r["label"]["upper"] - 1),
               climb.L_REPLAY, "a path missing its last move is caught", tang)
        caught(lambda r: r.update(proof="A*mono"), climb.M_FAIL,
               "an A*mono proof on a diagram S2 takes down is caught", tang)
    print(f"\n{len(bad)} failed, {time.time() - t0:.0f}s" if bad else f"\nall passed, {time.time() - t0:.0f}s")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--fetch", action="store_true", help="download the data to --dataset")
    ap.add_argument("--run", action="store_true", help="prove and check the diagrams of one --shard")
    ap.add_argument("--summary", action="store_true", help="the tables of every output file, and PPO's")
    ap.add_argument("--show", metavar="ID", help="print one record")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--dataset", default=DATASET, help="where --fetch writes")
    ap.add_argument("--data", nargs="*", default=[f"{DATASET}/*.csv"], help="CSV files with a pd_code column")
    ap.add_argument("--out", default="data/unknots")
    ap.add_argument("--results", nargs="*", help="output files for --summary and --show (default: all in --out)")
    ap.add_argument("--ppo", nargs="*", default=["data/unknots/ppo", "data/unknots/ppo_100000_steps"],
                    help="folders of ppo_agent.py's results, one per model")
    ap.add_argument("--atlas", default="data/atlas")
    ap.add_argument("--chunks", type=int, default=20, help="--fetch: byte offsets sampled in hard_unknots.csv")
    ap.add_argument("--rows-per-chunk", type=int, default=100)
    ap.add_argument("--chunk-bytes", type=int, default=65536)
    ap.add_argument("--mono-budget", type=int, default=5000, help="expansions of the A*mono proof")
    ap.add_argument("--r3-budget", type=int, default=5000, help="most diagrams one R3 search of S2 visits")
    ap.add_argument("--shard", default="0/1", metavar="K/N")
    ap.add_argument("--time-limit", type=float, default=540, help="seconds per --run, then exit 3")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.self_test:
        return self_test(args)
    if args.fetch:
        return fetch(args)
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
