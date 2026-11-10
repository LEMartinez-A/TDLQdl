"""
trace_data.py

Load knot diagrams with Reidemeister traces in the format of the brief
Instructivo_base_de_datos.tex (step 7a), check everything the brief asks for,
translate each trace step into a move of our engine (moves.Move), add a
coloring, and simplify each initial diagram with S1, S2 and spherogram, as
advisor_data.py does for the advisor's diagrams.

The input is one or more JSON Lines files, one per generation method, with one
record per line and the brief's fields:

  id              a unique identifier
  nudo            the knot's KnotInfo name, e.g. 6_2 (0_1 for the unknot)
  espejo          whether the diagrams are of the mirror of KnotInfo's knot
  pd_minimo       KnotInfo's pd_notation, with the chirality of the initial
                  diagram ([] for the unknot)
  pd_inicial      the diagram to simplify
  traza           the steps from pd_inicial towards pd_minimo: each a move
                  type (R1+, R1-, R2+, R2-, R3) and the PD code it gives
  traza_completa  whether the last PD code of the trace is pd_minimo
  metodo          how the record was generated, kept as it is

The brief doesn't fix how a step is written, so a step is a pair [type, PD]
or a dict with a type key (tipo, movimiento, move, type, kind) and a PD key
(pd, pd_resultante, resultado, result). Types are read with any minus sign
and spacing, and a PD code may be a string.

What it checks, per record. Data problems (findings for whoever made the
data; exit code 2):
  schema      every field with its type, and a unique id;
  PD          pd_inicial and pd_minimo are planar one-component knot diagrams
              (every edge label twice, crossings + 2 regions), checked before
              spherogram sees them, since it recurses forever on non-planar
              codes;
  knot        nudo is a KnotInfo knot; pd_minimo has its crossing number and
              is KnotInfo's diagram or a mirror of it, reflected or with every
              crossing switched (KnotInfo.variants), with the chirality espejo
              says (either one when the knot is amphichiral); pd_inicial has
              the knot's check_moves.invariants; without a complete trace,
              where S2 or global reach KnotInfo's diagram, its chirality;
  duplicates  the initial diagram, up to relabeling and orientation
              (moves.canonical), appears once among all the files read;
  trace       every step has a type and a planar knot diagram, changes the
              crossings as its type says, and is one Reidemeister move of
              that type (identify); traza_completa says whether the trace
              ends at pd_minimo.
Our own checks (exit code 1): the translated moves replay to the trace's end
with a coloring, and baseline.simplify_checks on S1 and S2.

Each step is translated on our own copy of the diagram: from our current PD
code P and the next PD code N of the trace, identify finds the moves on P
whose result is N up to relabeling. Removals and R3 are tried at every site of
their kind. An R1+ or R2+ is found through its reverse: N has a kink or bigon
whose removal gives P, and moves.edge_map takes the strands it merges to edges
of P, which leaves at most 4 candidate moves. An R2+ that pushes a segment
over itself is not a move of our engine (the move graph is directed, see
exact_bfs.py); it is translated into two R1+, the outer kink and then an inner
one on its loop, and listed in the record's trace.split.

A record is written when its PD codes, knot and initial diagram pass, to
data/traces/<source>/<file>.jsonl, in baseline.py's format, so that
baseline.describe and later steps read it like the other data:
  tangled    pd_inicial and its coloring, by a quandle that colors the knot
             non-constantly (coloring_quandle) unless --quandle fixes one;
  untangle   the translated moves, when the trace is complete; then minimal
             is where they end, pd_minimo up to relabeling, with its colors,
             so that replay(tangled, untangle) == minimal exactly;
  trace      the declared types, the translated moves (also of a partial or
             failed trace), split, profile and where it ends;
  S1, S2 and spherogram as in baseline.py (null with --no-baselines, except
  spherogram level, which the brief's share of hard cases needs);
  source {file, line, id}, mirror (espejo, as checked) and method (metodo).

--self-test builds records in the brief's format, as the student would with
spherogram's moves, plus deliberately broken ones, and checks that the loader
passes the first and catches each of the others. --sample-out DIR keeps the
clean ones as an example of the format. --show ID prints one loaded record.

Needs the venv (see requirements.txt). Run from TDLQdl/:
    .venv/Scripts/python trace_data.py --data datasets/<delivery>/
    .venv/Scripts/python trace_data.py --self-test
"""

from __future__ import annotations
import argparse
import ast
import copy
import glob
import json
import os
import random
import sys
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import spherogram
from spherogram.links.simplify import (possible_type_III_moves, reidemeister_I,
                                       reidemeister_I_and_II, reidemeister_III,
                                       reverse_type_I, reverse_type_II)

from quandle import Diagram, Quandle
from regions import region_graph, r1_sites, r2_sites, r3_sites
from moves import (PD, CROSSING_CHANGE, Move, apply, canonical, canonical_numbering,
                   segment_coloring, is_coloring, successors)
from untangle import replay, removal, simplify_r12, simplify_r3
from check_moves import random_coloring, invariants
from check_knotinfo import alexander_matrix, nullity_mod_p
from baseline import simplify_checks, simplified_rows, sph_crossings, move_row, color_rows, describe
from advisor_data import KnotInfo, switched, source_of

UNKNOT = "0_1"
KINK = [(1, 1, 2, 2)]
KINDS = ("R1+", "R1-", "R2+", "R2-", "R3")
INVERSE = {"R1+": "R1-", "R1-": "R1+", "R2+": "R2-", "R2-": "R2+", "R3": "R3"}
FIELDS = ("id", "nudo", "espejo", "pd_minimo", "pd_inicial", "traza", "traza_completa", "metodo")
STEP_TYPE_KEYS = ("tipo", "movimiento", "move", "type", "kind")
STEP_PD_KEYS = ("pd", "pd_resultante", "resultado", "result")
PRIMES = [p for p in range(3, 51) if all(p % q for q in range(2, p))]

# the checks on the data, as the report names them
C_SCHEMA = "schema: every field, with its type"
C_ID = "schema: a unique id"
C_PD_INI = "PD: pd_inicial is a planar knot diagram with crossings"
C_PD_MIN = "PD: pd_minimo is a planar knot diagram"
C_KNOT = "knot: nudo is a KnotInfo knot"
C_MIN_SIZE = "knot: pd_minimo has the crossing number"
C_MIN_KI = "knot: pd_minimo is KnotInfo's diagram or a mirror of it"
C_MIN_CHIR = "knot: pd_minimo has the chirality espejo says"
C_INV = "knot: pd_inicial has the knot's invariants"
C_SIMP_CHIR = "knot: where S2 or global reach KnotInfo's diagram, espejo's chirality"
C_DUP = "duplicates: the initial diagram is new"
C_STEP_FORM = "trace: every step has a known type and a PD code"
C_STEP_PD = "trace: every step's PD is a planar knot diagram"
C_STEP_CHANGE = "trace: every step changes the crossings as its type says"
C_STEP_MOVE = "trace: every step is one Reidemeister move of its type"
C_COMPLETE = "trace: traza_completa says whether it ends at pd_minimo"
# our own checks
E_REPLAY = "engine: the translated moves replay to the trace's end"
E_COLOR = "engine: the coloring carried along is a coloring"


# --------------------------------------------------------------------------
# reading the brief's format
# --------------------------------------------------------------------------

def parse_pd(x) -> PD:
    """A PD code from a list of 4-lists (or its string), as int tuples."""
    if isinstance(x, str):
        x = ast.literal_eval(x)
    pd = [tuple(int(e) for e in c) for c in x]
    if any(len(c) != 4 for c in pd):
        raise ValueError("a crossing without 4 edge labels")
    return pd


def parse_kind(s) -> Optional[str]:
    """R1+, R1-, R2+, R2- or R3, written with any minus sign and spacing."""
    s = str(s).replace("−", "-").replace("–", "-").replace(" ", "").upper()
    return s if s in KINDS else None


def parse_step(step) -> Tuple[Optional[str], PD]:
    """(type, PD) of a trace step: a pair, or a dict with a type and a PD key."""
    if isinstance(step, dict):
        kind = next((step[k] for k in STEP_TYPE_KEYS if k in step), None)
        pd = next((step[k] for k in STEP_PD_KEYS if k in step), None)
    elif isinstance(step, (list, tuple)) and len(step) == 2:
        kind, pd = step
    else:
        raise ValueError("a step is a pair [type, PD] or a dict")
    if pd is None:
        raise ValueError("a step without its PD code")
    return parse_kind(kind), parse_pd(pd)


def pd_problem(pd: PD) -> Optional[str]:
    """None for a planar one-component knot diagram ([] is the crossingless
    unknot), else what is wrong with it."""
    if not pd:
        return None
    if set(Counter(e for x in pd for e in x).values()) != {2}:
        return "an edge label not used exactly twice"
    try:
        D = Diagram.from_pd(pd)
    except ValueError as exc:
        return ("more than one component" if "single closed component" in str(exc)
                else "edges not oriented consistently")
    n = region_graph(D).n_regions
    return None if n == len(pd) + 2 else f"not planar: {n} regions for {len(pd)} crossings"


def schema_problem(raw) -> Optional[str]:
    if not isinstance(raw, dict):
        return "the record is not a JSON object"
    missing = [f for f in FIELDS if f not in raw]
    if missing:
        return f"missing {', '.join(missing)}"
    wrong = [f for f, ok in (
        ("id", isinstance(raw["id"], (str, int)) and not isinstance(raw["id"], bool)),
        ("nudo", isinstance(raw["nudo"], str)),
        ("espejo", isinstance(raw["espejo"], bool)),
        ("pd_minimo", isinstance(raw["pd_minimo"], (list, str))),
        ("pd_inicial", isinstance(raw["pd_inicial"], (list, str))),
        ("traza", raw["traza"] is None or isinstance(raw["traza"], list)),
        ("traza_completa", isinstance(raw["traza_completa"], bool))) if not ok]
    return f"wrong type: {', '.join(wrong)}" if wrong else None


# --------------------------------------------------------------------------
# identifying a step as a move of our engine
# --------------------------------------------------------------------------

def _sides_of(G, edge: int) -> List[Tuple[int, int]]:
    """(region, side) for the two sides of the segment with this PD label."""
    k = G.segments.tolist().index(edge)
    return [(int(r), G.boundary[int(r)].tolist().index(k)) for r in G.edge_index[:, k]]


def _kinks_on(P: PD, edges) -> List[Move]:
    """The R1+ moves on these edges of P, on both sides and of both signs."""
    if not P:
        return [Move("R1+", sign=s) for s in (1, -1)]
    G = region_graph(Diagram.from_pd(P))
    return [Move("R1+", r, i, sign=s) for e in edges for r, i in _sides_of(G, e) for s in (1, -1)]


def _fingers_on(P: PD, e1: int, e2: int) -> List[Move]:
    """The R2+ moves between these two edges of P, each over the other."""
    G = region_graph(Diagram.from_pd(P))
    s1, s2 = dict(_sides_of(G, e1)), dict(_sides_of(G, e2))
    return [Move("R2+", r, i, j) for r in s1 if r in s2
            for i, j in ((s1[r], s2[r]), (s2[r], s1[r]))]


def fingerprint(pd: PD) -> tuple:
    """A cheap invariant of the diagram up to relabeling: the regions' (sides,
    labels 1) pairs. moves.canonical takes about 15 times as long, so it is
    computed only for the candidates whose fingerprint matches."""
    if not pd:
        return ()
    G = region_graph(Diagram.from_pd(pd))
    return tuple(sorted((len(b), int(G.label[b].sum())) for b in G.boundary))


def candidates(P: PD, N: PD, kind: str) -> List[List[Move]]:
    """
    The move sequences on P to try for one step of this kind to N. Removals
    and R3: one per site. R1+ and R2+: undo the step on N, at each kink or
    bigon of N whose removal gives P up to relabeling, and take the strands
    the removal merges back to edges of P (moves.edge_map); the moves there
    are the candidates. When the bigon's two strands merge into one segment,
    the step pushed a segment over itself, which our engine does as two R1+.
    """
    if kind in ("R1-", "R2-", "R3"):
        if not P:
            return []
        G = region_graph(Diagram.from_pd(P))
        sites = {"R1-": r1_sites, "R2-": r2_sites, "R3": r3_sites}[kind](G)
        return [[Move(kind, r)] for r in sites]
    fp_P, key_P, back = fingerprint(P), None, None
    GN = region_graph(Diagram.from_pd(N))
    undo = "R1-" if kind == "R1+" else "R2-"
    out, pairs = [], []      # single moves first: a pair of R1+ only when no R2+ does it
    for r in (r1_sites(GN) if kind == "R1+" else r2_sites(GN)):
        N2 = apply(N, Move(undo, r))[0]
        if fingerprint(N2) != fp_P:
            continue
        if key_P is None:
            key_P, number_P = canonical_numbering(P)
            back = {v: e for e, v in number_P.items()}
        key, number = canonical_numbering(N2)
        if key != key_P:
            continue
        removed = set(GN.corners[r].tolist())
        merged = sorted({e for i in removed for e in N[i]} & {e for x in N2 for e in x})
        mapped = [back[number[e]] for e in merged]
        if kind == "R1+":
            out += [[m] for m in _kinks_on(P, mapped)]
        elif len(mapped) == 2:
            out += [[m] for m in _fingers_on(P, *mapped)]
        else:
            old = {e for x in P for e in x}
            for m1 in _kinks_on(P, mapped):
                P1 = apply(P, m1)[0]
                new = sorted({e for x in P1 for e in x} - old)
                pairs += [[m1, m2] for m2 in _kinks_on(P1, mapped + new)]
    return out + pairs


def identify(P: PD, N: PD, kind: str) -> Optional[List[Move]]:
    """Moves on P, one or (for an R2+ of a segment over itself) two R1+,
    whose result is N up to relabeling; None when there are none."""
    fp, key = fingerprint(N), None
    for moves in candidates(P, N, kind):
        Q = replay(P, moves)[0]
        if fingerprint(Q) != fp:
            continue
        key = canonical(N) if key is None else key
        if canonical(Q) == key:
            return moves
    return None


def identify_brute(P: PD, N: PD, kind: str, two_kinks: bool = False) -> Optional[List[Move]]:
    """identify by trying every legal move (and, with two_kinks, every pair of
    R1+ for an R2+), for the self-test."""
    key = canonical(N)
    for m, Q in successors(P):
        if m.kind == kind and canonical(Q) == key:
            return [m]
    if kind == "R2+" and two_kinks:
        for m1, P1 in successors(P):
            if m1.kind == "R1+":
                for m2, P2 in successors(P1):
                    if m2.kind == "R1+" and canonical(P2) == key:
                        return [m1, m2]
    return None


def translate(start: PD, colors, quandle, steps):
    """
    Follow the trace on our engine, carrying the coloring. Returns the moves,
    the steps split into two R1+, the profile of crossings, where it ends
    (PD, colors), and None or (check, detail) for the first step that fails.
    """
    P, C = start, colors
    moves, split, profile = [], [], [len(start)]
    for k, (kind, N) in enumerate(steps):
        problem = pd_problem(N)
        if problem:
            return moves, split, profile, P, C, (C_STEP_PD, f"step {k}: {problem}")
        if len(N) - len(P) != CROSSING_CHANGE[kind]:
            return moves, split, profile, P, C, (
                C_STEP_CHANGE, f"step {k}: {kind} goes from {len(P)} to {len(N)} crossings")
        found = identify(P, N, kind)
        if found is None:
            return moves, split, profile, P, C, (
                C_STEP_MOVE, f"step {k}: no single {kind} move gives its PD code")
        for m in found:
            P, C = apply(P, m, C, quandle)
            moves.append(m)
            profile.append(len(P))
        if len(found) > 1:
            split.append(k)
    return moves, split, profile, P, C, None


# --------------------------------------------------------------------------
# colorings
# --------------------------------------------------------------------------

def coloring_quandle(D: Diagram) -> Optional[Tuple[int, int]]:
    """The first Alexander quandle (Z/p, t), p an odd prime up to 50, that
    colors the knot non-constantly (p^nullity > p): t = -1 (dihedral) first,
    then t = 2..p-2. None when there is none, e.g. when the Alexander
    polynomial is 1."""
    for p in PRIMES:
        for t in [-1] + list(range(2, p - 1)):
            if p ** nullity_mod_p(alexander_matrix(D, t), p) > p:
                return p, t
    return None


# --------------------------------------------------------------------------
# one record
# --------------------------------------------------------------------------

@dataclass
class Outcome:
    where: dict                                  # file, line, id
    data: Dict[str, bool] = field(default_factory=dict)
    ours: Dict[str, bool] = field(default_factory=dict)
    details: Dict[str, str] = field(default_factory=dict)
    record: Optional[dict] = None

    def check(self, name: str, ok: bool, detail: str = "", ours: bool = False) -> bool:
        (self.ours if ours else self.data)[name] = bool(ok)
        if not ok and detail:
            self.details[name] = detail
        return bool(ok)


class Loader:
    """What the records of one run share: KnotInfo, the ids and diagrams seen,
    and each knot's quandle and invariants."""

    def __init__(self, args):
        self.args = args
        self.ki = KnotInfo()
        self.ids: Dict[str, dict] = {}
        self.diagrams: Dict[tuple, dict] = {}
        self.knot_cache: Dict[str, tuple] = {}
        self.fixed = None if args.quandle == "auto" else tuple(int(v) for v in args.quandle.split(","))

    def knot(self, name):
        """(crossing number, {canonical: mirrored}, invariants, amphichiral,
        quandle) of a knot, or None if KnotInfo doesn't have it."""
        if name not in self.knot_cache:
            if name == UNKNOT:
                D = Diagram.from_pd(KINK)
                self.knot_cache[name] = (0, {(): False}, invariants(D), True, None)
            elif name in self.ki.knots:
                D = Diagram.from_pd(self.ki.pd(name))
                self.knot_cache[name] = (self.ki.crossing_number(name), self.ki.variants(name),
                                         invariants(D), self.ki.amphichiral(name),
                                         self.fixed or coloring_quandle(D))
            else:
                self.knot_cache[name] = None
        return self.knot_cache[name]

    def record(self, raw, where: dict) -> Outcome:
        out = Outcome(where)
        problem = schema_problem(raw)
        if not out.check(C_SCHEMA, problem is None, problem or ""):
            return out
        rid = str(raw["id"])
        out.where["id"] = rid
        first = self.ids.setdefault(rid, where)
        out.check(C_ID, first is where, f"also at {first.get('file')}:{first.get('line')}")

        pds = {}
        for name, check in (("pd_inicial", C_PD_INI), ("pd_minimo", C_PD_MIN)):
            try:
                pds[name] = parse_pd(raw[name])
                problem = pd_problem(pds[name]) or (
                    "no crossings" if name == "pd_inicial" and not pds[name] else None)
            except (ValueError, TypeError, SyntaxError) as exc:
                problem = f"unreadable: {exc}"
            out.check(check, problem is None, problem or "")
        if not (out.data[C_PD_INI] and out.data[C_PD_MIN]):
            return out
        start, minimal = pds["pd_inicial"], pds["pd_minimo"]
        name, espejo = raw["nudo"], raw["espejo"]

        knot = self.knot(name)
        if not out.check(C_KNOT, knot is not None, f"{name} is not in KnotInfo"):
            return out
        c, variants, base, amphichiral, quandle = knot
        out.check(C_MIN_SIZE, len(minimal) == c, f"{len(minimal)} crossings, {name} has {c}")
        key_min = canonical(minimal)
        if out.check(C_MIN_KI, key_min in variants, f"not a diagram KnotInfo gives for {name}"):
            out.check(C_MIN_CHIR, amphichiral or variants[key_min] == espejo,
                      f"espejo is {espejo} but pd_minimo is "
                      f"{'the mirror of ' if variants[key_min] else ''}KnotInfo's diagram")
        out.check(C_INV, invariants(Diagram.from_pd(start)) == base,
                  f"the determinant or coloring counts are not those of {name}")
        key_start = canonical(start)
        first = self.diagrams.setdefault(key_start, where)
        out.check(C_DUP, first is where, f"same diagram as {first.get('file')}:{first.get('line')} "
                                         f"(id {first.get('id')})")
        usable = all(out.data.get(k, True) for k in (C_ID, C_KNOT, C_MIN_SIZE, C_MIN_KI, C_MIN_CHIR,
                                                     C_INV, C_DUP))

        # the coloring, and the trace on our engine
        tag = f"{self.args.seed}:{where['source']}:{rid}"
        p, t = quandle or (3, -1)
        Q = Quandle.alexander(p, t)
        D = Diagram.from_pd(start)
        colors = segment_coloring(D, random_coloring(D, p, t, random.Random(tag)))
        trace = self.trace(raw, start, colors, Q, key_min, c, variants, out)
        complete = trace is not None and trace["translated"] and trace["ends"]["at_pd_minimo"]
        if not usable:
            return out

        # the baselines and the checks of S1 and S2
        random.seed(tag)
        L = spherogram.Link(start)
        L.simplify("level")
        sph = {"level": len(L.crossings)}
        S1 = S2 = None
        if self.args.baselines:
            S1 = simplify_r12(start, colors, Q)
            S2 = simplify_r3(start, colors, Q, self.args.r3_budget)
            L = spherogram.Link(start)
            L.simplify("global")
            sph["global"] = len(L.crossings)
            reached = [S2.pd, [tuple(x) for x in L.PD_code()]]
            if len(S2.pd) > c:
                sph["global from S2"] = sph_crossings(S2.pd, "global")
            for name_, ok in simplify_checks(start, colors, c, base, S1, S2, Q).items():
                out.check(name_, ok, ours=True)
            if not complete:
                hits = [variants[canonical(P)] for P in reached if canonical(P) in variants]
                if hits and not amphichiral:
                    out.check(C_SIMP_CHIR, hits[0] == espejo,
                              f"espejo is {espejo}, but the diagram simplifies to "
                              f"{'the mirror of ' if hits[0] else ''}KnotInfo's diagram")

        rec = {
            "name": name, "crossing_number": c, "seed": tag, "steps": None, "p1": None, "p2": None,
            "quandle": [p, t], "coloring": "non-constant" if len(set(colors.values())) > 1 else "constant",
            "source": {"file": where["file"], "line": where["line"], "id": rid},
            "mirror": espejo, "method": raw["metodo"],
            "minimal": ({"pd": trace["end"], "colors": trace["end_colors"]} if complete
                        else {"pd": minimal, "colors": None}),
            "tangled": {"pd": start, "colors": color_rows(colors)},
            "tangle": None,
            "untangle": trace["moves"] if complete else None,
            "trace": None if trace is None else {k: v for k, v in trace.items()
                                                  if k not in ("end", "end_colors")},
        }
        if S1 is not None:
            rec.update(simplified_rows(S1, S2, sph))
        else:
            rec.update({"S1": None, "S2": None, "spherogram": sph})
        out.record = rec
        return out

    def trace(self, raw, start, colors, Q, key_min, c, variants, out: Outcome) -> Optional[dict]:
        """Check and translate the trace; None when there is none."""
        steps_raw = raw["traza"] or []
        steps = []
        for k, step in enumerate(steps_raw):
            try:
                kind, pd = parse_step(step)
                if kind is None:
                    raise ValueError(f"unknown type {step}")
            except (ValueError, TypeError, SyntaxError) as exc:
                out.check(C_STEP_FORM, False, f"step {k}: {exc}"[:200])
                return None
            steps.append((kind, pd))
        if steps:
            out.check(C_STEP_FORM, True)
        # traza_completa against the trace's own last PD code
        last = steps[-1][1] if steps else start
        at_min = pd_problem(last) is None and canonical(last) == key_min
        out.check(C_COMPLETE, raw["traza_completa"] == at_min,
                  f"traza_completa is {raw['traza_completa']}, but the trace "
                  f"{'ends' if at_min else 'does not end'} at pd_minimo")
        if not steps:
            return None
        moves, split, profile, P, C, failure = translate(start, colors, Q, steps)
        for check in (C_STEP_PD, C_STEP_CHANGE, C_STEP_MOVE):
            if failure is None or failure[0] != check:
                out.check(check, True)
            else:
                out.check(check, False, failure[1])
                break
        out.check(E_REPLAY, replay(start, moves, colors, Q) == (P, C), ours=True)
        out.check(E_COLOR, is_coloring(P, C, Q), ours=True)
        translated = failure is None
        key_end = canonical(P)
        return {
            "declared": [k for k, _ in steps], "moves": [move_row(m) for m in moves],
            "split": split, "translated": translated,
            "failure": None if translated else failure[1],
            "profile": profile, "max_crossings": max(profile),
            "ends": {"crossings": len(P) if translated else None,
                     "at_pd_minimo": translated and key_end == key_min,
                     "at_crossing_number": translated and len(P) == c,
                     "at_knotinfo_diagram": translated and key_end in variants},
            "end": P, "end_colors": color_rows(C),
        }


# --------------------------------------------------------------------------
# a run
# --------------------------------------------------------------------------

def input_files(paths) -> List[str]:
    files = []
    for p in paths:
        files += sorted(glob.glob(os.path.join(p, "*.jsonl"))) if os.path.isdir(p) else [p]
    return [f.replace(os.sep, "/") for f in files]


def out_path(path: str, out_root: str) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    return os.path.join(out_root, source_of(path), stem + ".jsonl")


def load_files(files, args) -> List[Outcome]:
    """Load, check and write every record of the files, in order."""
    loader = Loader(args)
    outcomes = []
    for path in files:
        out = out_path(path, args.out_root)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(path, encoding="utf-8") as f, open(out, "w", encoding="utf-8") as g:
            for line, text in enumerate(f, 1):
                if not text.strip():
                    continue
                where = {"file": path, "line": line, "source": source_of(path)}
                try:
                    raw = json.loads(text)
                except json.JSONDecodeError as exc:
                    o = Outcome(where)
                    o.check(C_SCHEMA, False, f"not JSON: {exc}")
                    outcomes.append(o)
                    continue
                try:
                    o = loader.record(raw, where)
                except Exception as exc:
                    o = Outcome(where)
                    o.check("raised", False, repr(exc)[:300], ours=True)
                outcomes.append(o)
                if o.record is not None:
                    g.write(json.dumps(o.record, ensure_ascii=False) + "\n")
    return outcomes


def report(outcomes: List[Outcome], files, args) -> int:
    rows = [o.record for o in outcomes if o.record is not None]
    ki = KnotInfo()
    print(f"{len(outcomes)} records in {len(files)} files, {len(rows)} written "
          f"(PD codes, knot and initial diagram fine)")

    # per file, as advisor_data.report
    if rows:
        print("\n  tangled: mean/max crossings. S1, S2, level, global: % reaching the crossing number.")
        print(f"  {'file':>28}  {'records':>7}  {'tangled':>9}  {'S1':>6}  {'S2':>6}  {'level':>6}  {'global':>6}")
        by_file = defaultdict(list)
        for r in rows:
            by_file[os.path.basename(r["source"]["file"])].append(r)

        def line(label, rs):
            c = lambda r: r["crossing_number"]
            pct = lambda ok: f"{100 * sum(map(ok, rs)) / len(rs):5.1f}%"
            na = lambda key, ok: pct(ok) if all(r[key] is not None for r in rs) else "    --"
            sizes = [len(r["tangled"]["pd"]) for r in rs]
            print(f"  {label[-28:]:>28}  {len(rs):7d}  {f'{sum(sizes) / len(rs):.1f}/{max(sizes)}':>9}  "
                  f"{na('S1', lambda r: len(r['S1']['pd']) == c(r))}  "
                  f"{na('S2', lambda r: len(r['S2']['pd']) == c(r))}  "
                  f"{pct(lambda r: r['spherogram']['level'] == c(r))}  "
                  + (pct(lambda r: r['spherogram']['global'] == c(r))
                     if all('global' in r['spherogram'] for r in rs) else "    --"))

        for name, rs in by_file.items():
            line(name, rs)
        line("all", rows)

        # what the brief asks for in variety, as statistics
        names = Counter(r["name"] for r in rows)
        knotted = [r for r in rows if r["name"] != UNKNOT]
        chiral = [r for r in knotted if not ki.amphichiral(r["name"])]
        share = lambda n, d: f"{n} of {d} ({100 * n / d:.0f}%)" if d else "0"
        excess = [len(r["tangled"]["pd"]) - r["crossing_number"] for r in rows]
        print(f"\n  variety: {len(names)} knots; 3_1, 4_1, 5_1: "
              f"{share(sum(names[k] for k in ('3_1', '4_1', '5_1')), len(rows))}; unknot: "
              f"{share(names[UNKNOT], len(rows))} (at most 10%)")
        print(f"    alternating: {share(sum(ki.alternating(r['name']) for r in knotted), len(knotted))}; "
              f"mirrors among the chiral: {share(sum(r['mirror'] for r in chiral), len(chiral))}; "
              f"determinant > 1: {share(sum(ki.determinant(r['name']) > 1 for r in knotted), len(knotted))}")
        print(f"    crossings above the minimum: min {min(excess)}, mean {sum(excess) / len(excess):.1f}, "
              f"max {max(excess)}; largest initial diagram {max(len(r['tangled']['pd']) for r in rows)}; "
              f"methods (files): {len(files)}")
        qs = Counter((tuple(r["quandle"]), r["coloring"]) for r in rows)
        print("    colorings: " + ", ".join(f"(Z/{p}, t={t}) {kind} {n}" for ((p, t), kind), n in sorted(qs.items())))

        traced = [r for r in rows if r["trace"] is not None]
        good = [r for r in traced if r["trace"]["translated"]]
        print(f"\n  traces: {len(traced)} of {len(rows)} records have one; {len(good)} translate step by step, "
              f"{sum(r['untangle'] is not None for r in rows)} of them complete")
        if good:
            ends = lambda key: sum(r["trace"]["ends"][key] for r in good)
            climbs = sum(any(b > a for a, b in zip(r["trace"]["profile"], r["trace"]["profile"][1:]))
                         for r in good)
            print(f"    they reach the crossing number in {ends('at_crossing_number')}, at a diagram of "
                  f"KnotInfo's in {ends('at_knotinfo_diagram')}; {climbs} add crossings on the way; "
                  f"{sum(len(r['trace']['split']) for r in good)} steps pushed a segment over itself "
                  f"(translated as two R1+)")

        level_fails = [r for r in rows if r["spherogram"]["level"] > r["crossing_number"]]
        print(f"\n  hard cases: level stays above the crossing number in "
              f"{share(len(level_fails), len(rows))} (the brief asks for at least a third)")
        if all("global" in r["spherogram"] for r in rows):
            g = [r for r in rows if r["spherogram"]["global"] > r["crossing_number"]]
            print(f"    global too: {len(g)}" + (": " + ", ".join(f"{r['source']['id']} ({r['name']})"
                                                             for r in g[:20]) if g else ""))

    # the problems, by check
    data_fail = defaultdict(list)
    ours_fail = defaultdict(list)
    for o in outcomes:
        for check, ok in o.data.items():
            if not ok:
                data_fail[check].append(o)
        for check, ok in o.ours.items():
            if not ok:
                ours_fail[check].append(o)
    data_fail, ours_fail = dict(data_fail), dict(ours_fail)
    counted = Counter(k for o in outcomes for k in o.data)
    print("\n  checks on the data (failed / checked):")
    for check in counted:
        print(f"    {check:72s} {len(data_fail.get(check, [])):5d} / {counted[check]:5d}")
    if data_fail:
        print("\n  data problems, by check (file:line id: detail):")
        for check, os_ in data_fail.items():
            print(f"    {check}")
            for o in os_[:args.examples]:
                w = o.where
                print(f"      {os.path.basename(w['file'])}:{w['line']} {w.get('id', '?')}: "
                      f"{o.details.get(check, '')}")
            if len(os_) > args.examples:
                print(f"      ... and {len(os_) - args.examples} more")
    if args.failures:
        with open(args.failures, "w", encoding="utf-8") as f:
            for check, os_ in data_fail.items():
                for o in os_:
                    f.write(json.dumps({"file": o.where["file"], "line": o.where["line"],
                                        "id": o.where.get("id"), "check": check,
                                        "detail": o.details.get(check, "")}, ensure_ascii=False) + "\n")
        print(f"\n  every data problem written to {args.failures}")
    checked = Counter(k for o in outcomes for k in o.ours)
    print("\n  our own checks (failed / checked):")
    for check in checked:
        print(f"    {check:72s} {len(ours_fail.get(check, [])):5d} / {checked[check]:5d}")
    if ours_fail:
        print("\nOUR CHECKS FAILED, first ones:")
        for check, os_ in ours_fail.items():
            for o in os_[:3]:
                print(f"    {check}: {o.where['file']}:{o.where['line']} {o.details.get(check, '')}")
        return 1
    if data_fail:
        print("\nour checks passed; the data has problems (above)")
        return 2
    print("\nall checks passed")
    return 0


def run(args) -> int:
    files = input_files(args.data)
    if not files:
        print(f"no JSONL files in {args.data}")
        return 1
    start = time.time()
    outcomes = load_files(files, args)
    code = report(outcomes, files, args)
    print(f"({time.time() - start:.1f}s; written to {args.out_root}/)")
    return code


def show(args) -> int:
    found = 0
    for path in input_files(args.data):
        out = out_path(path, args.out_root)
        if not os.path.exists(out):
            continue
        for line in open(out, encoding="utf-8"):
            r = json.loads(line)
            if r["source"]["id"] == args.show:
                found += 1
                T = r["trace"]
                if T:
                    print(f"{r['source']['id']} ({r['name']}{', mirror' if r['mirror'] else ''}), "
                          f"declared: {' '.join(T['declared'])}")
                    print(f"  translated: {' '.join(str(Move(*m)) for m in T['moves'])}"
                          + (f"  (split steps {T['split']})" if T["split"] else "")
                          + ("" if T["translated"] else f"  FAILED at {T['failure']}"))
                    print(f"  crossings {' '.join(map(str, T['profile']))}; ends {T['ends']}")
                if r["S1"] is not None:
                    describe(r, out)
                else:
                    print(f"  spherogram: {r['spherogram']}\n")
    if not found:
        print(f"no record {args.show} in the output of {args.data}; load it first")
        return 1
    return 0


# --------------------------------------------------------------------------
# self-test: records made as the student would make them
# --------------------------------------------------------------------------

def sph_pd(L) -> PD:
    return [tuple(int(e) for e in x) for x in L.PD_code()]


def sph_move(P: PD, kind: str, rng: random.Random) -> Optional[PD]:
    """One move of this kind at a random place, made with spherogram's
    functions (called as check_moves.spherogram_results does), or None when
    the place drawn doesn't admit it."""
    L = spherogram.Link(P)
    if kind == "R1+":
        reverse_type_I(L, rng.choice(L.crossing_strands()), "n", rng.choice(("left", "right")),
                       rebuild=True)
    elif kind == "R2+":
        F = rng.choice([F for F in L.faces() if len(F) > 1])
        a, b = rng.sample(range(len(F)), 2)
        reverse_type_II(L, F[a], F[b], "n1", "n2", rebuild=True)
    elif kind == "R3":
        options = possible_type_III_moves(L)
        if not options:
            return None
        reidemeister_III(L, rng.choice(options))
        L._rebuild(True)
    else:
        C = rng.choice(L.crossings)
        if kind == "R1-":
            if C not in [B for B, _ in C.adjacent]:
                return None
            reidemeister_I(L, C)
        else:
            reidemeister_I_and_II(L, C)
        L._rebuild(True)
    Q = sph_pd(L)
    ok = (len(Q) - len(P) == CROSSING_CHANGE[kind] and pd_problem(Q) is None
          and (kind != "R3" or canonical(Q) != canonical(P)))
    return Q if ok else None


def sph_walk(start: PD, steps: int, rng: random.Random,
             weights=(.3, .1, .25, .15, .2)) -> List[Tuple[str, PD]]:
    """A random walk of spherogram moves that adds more crossings than it
    removes, never down to the crossingless diagram: [(kind, PD after)]."""
    P, walk = start, []
    for _ in range(30 * steps):
        if len(walk) == steps:
            break
        kind = rng.choices(KINDS, weights)[0]
        if len(P) + CROSSING_CHANGE[kind] < 1:
            continue
        Q = sph_move(P, kind, rng)
        if Q is not None:
            walk.append((kind, Q))
            P = Q
    return walk


def walk_record(rid, name, espejo, pd_min, start, walk, style="dict", method=None) -> dict:
    """A record of the brief: the walk reversed, from its end to its start."""
    pds = [start] + [Q for _, Q in walk]

    def step(kind, pd):
        if style == "pair":
            return [kind.replace("-", "−"), pd]
        if style == "string":
            return {"movimiento": kind, "pd_resultante": str([list(x) for x in pd])}
        return {"tipo": kind, "pd": [list(x) for x in pd]}

    return {"id": rid, "nudo": name, "espejo": espejo, "pd_minimo": [list(x) for x in pd_min],
            "pd_inicial": [list(x) for x in pds[-1]],
            "traza": [step(INVERSE[walk[i][0]], pds[i]) for i in reversed(range(len(walk)))],
            "traza_completa": True,
            "metodo": method or {"nombre": "caminata con spherogram, invertida",
                                 "pasos": len(walk), "semilla": rid,
                                 "versiones": {"spherogram": spherogram.__version__}}}


# Example B of untangle.py, a diagram of 6_2 that must climb, as the atlas
# stores it, and its shortest way down from atlas.py --show 6_2, R1+(3, 1, +1)
# R3(0) R3(0) R2-(3), as the PD code after each move. Each move is addressed
# on the atlas's PD code of the state it leaves, so the next one starts from
# moves.canonical of the PD code given here; the codes are written out so the
# self-test doesn't depend on the functions it tests.
B_KEY = [(1, 9, 2, 8), (3, 11, 4, 10), (6, 13, 7, 14), (9, 3, 10, 2), (11, 5, 12, 4),
         (12, 7, 13, 8), (14, 5, 1, 6)]
B_TRACE = [
    ("R1+", [(1, 9, 2, 8), (3, 11, 4, 10), (6, 16, 7, 14), (9, 3, 10, 2), (11, 5, 12, 4),
             (12, 7, 13, 8), (14, 5, 1, 6), (13, 16, 15, 15)]),
    ("R3", [(16, 4, 1, 3), (4, 9, 5, 10), (5, 13, 6, 12), (7, 15, 8, 14), (11, 2, 12, 3),
            (13, 7, 14, 6), (15, 9, 16, 8), (1, 10, 2, 11)]),
    ("R3", [(16, 6, 1, 5), (2, 11, 3, 12), (4, 9, 5, 10), (6, 14, 7, 13), (8, 16, 9, 15),
            (12, 3, 13, 4), (14, 8, 15, 7), (1, 11, 2, 10)]),
    ("R2-", [(1, 14, 3, 13), (4, 12, 5, 11), (6, 15, 7, 1), (10, 4, 11, 3), (12, 6, 13, 5),
             (14, 7, 15, 10)]),
]

# a planar-looking but non-planar code (Gauss word 1 2 1 2), and the Hopf link
NON_PLANAR = [(1, 2, 3, 4), (2, 3, 1, 4)]
HOPF = [(4, 1, 3, 2), (2, 3, 1, 4)]


def clean_records(ki: KnotInfo) -> List[dict]:
    """Records the loader must pass, in two files: walks, and special cases."""
    walks = []
    plan = [("3_1", False, 16), ("3_1", True, 16), ("4_1", False, 16), ("4_1", True, 12),
            ("5_1", False, 16), ("5_2", False, 18), ("5_2", True, 18), ("6_2", False, 18),
            ("7_4", False, 18), ("8_19", False, 18), ("12a_43", False, 10),
            # spherogram's mirror switches every crossing, which for 7_6 is a
            # different diagram from the reflected mirror
            ("7_6", True, 14)]
    styles = ["dict", "pair", "string"]
    for k, (name, espejo, steps) in enumerate(plan):
        rng = random.Random(f"walk:{name}:{espejo}")
        L = spherogram.Link(ki.pd(name))
        start = sph_pd(L.mirror() if espejo else L)
        pd_min = start if espejo else ki.pd(name)
        walks.append(walk_record(f"walk-{name}{'-m' if espejo else ''}", name, espejo, pd_min, start,
                                 sph_walk(start, steps, rng), styles[k % 3]))

    special = []
    # example B: up one crossing, two R3 and down two, to KnotInfo's 6_2
    special.append({"id": "atlas-B", "nudo": "6_2", "espejo": False,
                    "pd_minimo": ki.pd("6_2"), "pd_inicial": [list(x) for x in B_KEY],
                    "traza": [{"tipo": k, "pd": [list(x) for x in P]} for k, P in B_TRACE],
                    "traza_completa": True, "metodo": {"nombre": "atlas exacto, camino más corto"}})

    # an R2+ that pushes a segment over itself: a 3_1 with an extra kink, then
    # nested kinks of opposite signs on one segment, then S1 down to 3_1. The
    # nested kinks are found by trying every pair of R1+ on one edge and its
    # new loop, for a bigon whose removal leaves one segment and gives back A,
    # where no single R2+ gives the same diagram.
    K = ki.pd("3_1")
    A = apply(K, Move("R1+", 0, 0, sign=1))[0]
    singles = {canonical(Q) for m, Q in successors(A) if m.kind == "R2+"}
    pushed = None
    for m1, A1 in successors(A):
        if m1.kind != "R1+":
            continue
        for m2, A2 in successors(A1):
            if m2.kind != "R1+" or canonical(A2) in singles:
                continue
            G2 = region_graph(Diagram.from_pd(A2))
            if any(len({e for i in set(G2.corners[r].tolist()) for e in A2[i]}
                       & {e for x in apply(A2, Move("R2-", r))[0] for e in x}) == 1
                   and canonical(apply(A2, Move("R2-", r))[0]) == canonical(A)
                   for r in r2_sites(G2)):
                pushed = A2
                break
        if pushed:
            break
    assert pushed is not None, "no R2+ of a segment over itself found"
    trace, P = [{"tipo": "R2+", "pd": sph_pd(spherogram.Link(pushed))}], pushed
    while (m := removal(P)) is not None:
        P = apply(P, m)[0]
        trace.append({"tipo": m.kind, "pd": sph_pd(spherogram.Link(P))})
    special.append({"id": "self-R2", "nudo": "3_1", "espejo": False, "pd_minimo": [list(x) for x in K],
                    "pd_inicial": [list(x) for x in A], "traza": trace, "traza_completa": True,
                    "metodo": {"nombre": "a mano: R2+ de un tramo sobre sí mismo"}})

    # the unknot: from [] to a kink with our engine, then spherogram
    rng = random.Random("walk:0_1")
    kink = apply([], Move("R1+", sign=1))[0]
    walk = [("R1+", kink)] + sph_walk(kink, 14, rng, weights=(.35, .05, .3, .1, .2))
    special.append(walk_record("walk-0_1", UNKNOT, False, [], [], walk))

    # no trace, and a partial trace
    rng = random.Random("walk:5_2:notrace")
    start = sph_pd(spherogram.Link(ki.pd("5_2")))
    r = walk_record("notrace-5_2", "5_2", False, ki.pd("5_2"), start, sph_walk(start, 14, rng))
    r.update(traza=None, traza_completa=False)
    special.append(r)
    rng = random.Random("walk:7_4:partial")
    start = sph_pd(spherogram.Link(ki.pd("7_4")))
    r = walk_record("partial-7_4", "7_4", False, ki.pd("7_4"), start, sph_walk(start, 14, rng))
    r.update(traza=r["traza"][:6], traza_completa=False)
    special.append(r)
    return [walks, special]


def broken_records(clean: List[dict]) -> List[Tuple[object, set]]:
    """Each clean record broken in one way, with the checks that must catch
    it: (record or raw line, {checks, at least one of which fails})."""
    by_id = {r["id"]: r for r in clean}
    walks = [r for r in clean if r["id"].startswith("walk-") and r["nudo"] != UNKNOT]
    out = []

    def broken(rid, new_id, change, expected):
        r = copy.deepcopy(by_id[rid])
        r["id"] = new_id
        change(r)
        out.append((r, expected))

    kinds = lambda r: [parse_step(s)[0] for s in r["traza"]]

    def pick(pattern):
        """The first walk whose trace has these types in a row, and where."""
        for r in walks:
            ks = kinds(r)
            for k in range(len(ks) - len(pattern) + 1):
                if all(ks[k + i] in p for i, p in enumerate(pattern)):
                    return r["id"], k
        raise AssertionError(f"no walk has {pattern} in its trace")

    rid, k = pick([("R1-",)])

    def wrong_kind(r):
        r["traza"][k] = {"tipo": "R2-", "pd": parse_step(r["traza"][k])[1]}
    broken(rid, "bad-kind", wrong_kind, {C_STEP_CHANGE})

    rid, k2 = pick([("R3",), ("R1-", "R2-", "R1+", "R2+")])
    broken(rid, "bad-two-moves", lambda r: r["traza"].pop(k2), {C_STEP_MOVE})

    broken("walk-3_1", "bad-nonplanar", lambda r: r.update(pd_inicial=NON_PLANAR), {C_PD_INI})
    broken("walk-3_1", "bad-link", lambda r: r.update(pd_inicial=HOPF), {C_PD_INI})

    def edge_once(r):
        r["pd_inicial"][0][0] = 999
    broken("walk-4_1", "bad-edge", edge_once, {C_PD_INI})

    def truncated(r):
        r["traza"] = r["traza"][:4]
    broken("walk-5_1", "bad-complete", truncated, {C_COMPLETE})

    broken("walk-4_1", "bad-knot", lambda r: r.update(nudo="3_1"), {C_MIN_SIZE, C_MIN_KI, C_INV})
    broken("walk-5_2", "bad-mirror", lambda r: r.update(espejo=True), {C_MIN_CHIR})

    def positive_pd(r):
        r["pd_minimo"] = ast.literal_eval(
            next(k for k in KnotInfo().knots.values() if k["name"] == "12a_43")["positive_pd_notation"])
    broken("walk-12a_43", "bad-positive-pd", positive_pd, {C_MIN_CHIR, C_MIN_KI})

    def switch_step(r):
        P = parse_step(r["traza"][2])[1]
        r["traza"].insert(3, {"tipo": "R3", "pd": [list(x) for x in switched(P)]})
    broken("walk-8_19", "bad-switch", switch_step, {C_STEP_MOVE})

    def duplicate(r):
        P = parse_pd(r["pd_inicial"])
        rng = random.Random("dup")
        edges = sorted({e for x in P for e in x})
        new = dict(zip(edges, rng.sample(range(1000), len(edges))))
        Q = [[new[e] for e in (c, d, a, b)] for a, b, c, d in P]
        rng.shuffle(Q)
        r.update(pd_inicial=Q, traza=None, traza_completa=False)
    broken("walk-5_2", "bad-duplicate", duplicate, {C_DUP})

    broken("walk-3_1-m", "bad-missing", lambda r: r.pop("pd_minimo"), {C_SCHEMA})

    def same_id(r):
        r["pd_inicial"] = [list(x) for x in parse_step(r["traza"][0])[1]]
        r["traza"] = r["traza"][1:]
        r["id"] = "walk-5_1"
    broken("walk-6_2", "bad-same-id", same_id, {C_ID})

    out.append(("{not json", {C_SCHEMA}))
    return out


def self_test(args) -> int:
    start_time = time.time()
    ki = KnotInfo()
    walks, special = clean_records(ki)
    clean = walks + special
    bad = broken_records(clean)
    sizes = [len(parse_pd(r["pd_inicial"])) for r in clean]
    print(f"made {len(clean)} clean records ({min(sizes)} to {max(sizes)} crossings, "
          f"{sum(len(r['traza'] or []) for r in clean)} trace steps) and {len(bad)} broken ones, "
          f"{time.time() - start_time:.1f}s")

    with tempfile.TemporaryDirectory() as tmp:
        folder = os.path.join(tmp, "sample")
        os.makedirs(folder)
        names = ["a_walks.jsonl", "b_special.jsonl", "c_broken.jsonl"]
        contents = [[json.dumps(r, ensure_ascii=False) for r in walks],
                    [json.dumps(r, ensure_ascii=False) for r in special],
                    [r if isinstance(r, str) else json.dumps(r, ensure_ascii=False) for r, _ in bad]]
        for name, lines in zip(names, contents):
            with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        if args.sample_out:
            os.makedirs(args.sample_out, exist_ok=True)
            for name, lines in zip(names[:2], contents[:2]):
                with open(os.path.join(args.sample_out, name), "w", encoding="utf-8") as f:
                    f.write("\n".join(lines) + "\n")
            print(f"the clean records are in {args.sample_out}")
        args.data, args.out_root = [folder], os.path.join(tmp, "out")
        outcomes = load_files(input_files(args.data), args)
        code = report(outcomes, input_files(args.data), args)

    print("\nself-test:")
    failures = []

    def expect(ok, what):
        if not ok:
            failures.append(what)

    expect(code == 2, f"the run exits with 2 (data problems only), not {code}")
    expect(len(outcomes) == len(clean) + len(bad), "one outcome per record")
    ours = [(o.where, k) for o in outcomes for k, v in o.ours.items() if not v]
    expect(not ours, f"our own checks pass: {ours[:3]}")
    good, broken_ = outcomes[:len(clean)], outcomes[len(clean):]
    for o, r in zip(good, clean):
        failed = [k for k, v in o.data.items() if not v]
        expect(not failed, f"{r['id']} passes, but fails {failed} {[o.details.get(k) for k in failed]}")
        expect(o.record is not None, f"{r['id']} is written")
    for o, (r, expected) in zip(broken_, bad):
        failed = {k for k, v in o.data.items() if not v}
        rid = r["id"] if isinstance(r, dict) else r
        expect(failed & expected, f"{rid} is caught by {expected}, but fails {failed}")
    print(f"  {len(clean)} clean records pass, {len(bad)} broken ones are caught by their checks"
          if not failures else "")

    # the translated traces replay exactly, and end where the trace says
    rec = {o.record["source"]["id"]: o.record for o in good if o.record}
    for rid, r in rec.items():
        if r["untangle"] is not None:
            Q = Quandle.alexander(*r["quandle"])
            end = replay(r["tangled"]["pd"], [Move(*m) for m in r["untangle"]],
                         dict(map(tuple, r["tangled"]["colors"])), Q)
            expect(end == ([tuple(x) for x in r["minimal"]["pd"]], dict(map(tuple, r["minimal"]["colors"]))),
                   f"{rid}: untangle replays to minimal")
    complete = [rid for rid, r in rec.items() if r["untangle"] is not None]
    expect(len(complete) == len(clean) - 2, f"every trace but two is complete: {complete}")
    expect(rec["self-R2"]["trace"]["split"] == [0], "the R2+ of a segment over itself is split")
    expect(rec["partial-7_4"]["trace"]["translated"] and rec["partial-7_4"]["untangle"] is None,
           "the partial trace translates, without untangle")
    expect(rec["notrace-5_2"]["trace"] is None, "no trace gives trace null")
    expect(rec["atlas-B"]["spherogram"]["level"] == 7 and rec["atlas-B"]["S2"]["status"] == "certified",
           "example B: level and S2 stay at 7")
    expect(max(rec["atlas-B"]["trace"]["profile"]) == 8, "example B's trace climbs to 8")
    expect(all(r["coloring"] == "non-constant" for r in rec.values() if r["name"] != UNKNOT),
           "every knot gets a non-constant coloring")
    expect(rec["walk-4_1"]["quandle"] == [5, -1] and rec["walk-5_2"]["quandle"] == [7, -1],
           "4_1 gets Z/5 and 5_2 Z/7")

    # the pruned identification agrees with trying every move, on small diagrams
    tried = 0
    for r in clean:
        P = parse_pd(r["pd_inicial"])
        for step in r["traza"] or []:
            kind, N = parse_step(step)
            found = identify(P, N, kind)
            # pairs of R1+ are tried by brute force only on small diagrams
            if len(P) <= 8 and (found is None or len(found) == 1 or len(P) <= 6):
                slow = identify_brute(P, N, kind, two_kinks=kind == "R2+" and len(P) <= 6)
                expect((found is None) == (slow is None) and (found is None or len(found) == len(slow)),
                       f"{r['id']}: identify {found} agrees with brute force {slow}")
                tried += 1
            if found is None:
                break
            P = replay(P, found)[0]
    print(f"  identify agrees with trying every move on {tried} steps of up to 8 crossings")
    expect(tried > 30, "enough steps compared")

    if failures:
        print(f"\n{len(failures)} SELF-TEST FAILURES:")
        for x in failures:
            print("  ", x)
        return 1
    print(f"\nall self-test checks passed ({time.time() - start_time:.1f}s)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--data", nargs="*", default=[], help="JSONL files, or folders of them")
    ap.add_argument("--out-root", default="data/traces",
                    help="output folder; each file goes to <out-root>/<source>/<file>.jsonl")
    ap.add_argument("--seed", type=int, default=0,
                    help="record ID uses random.Random(f'{seed}:{source}:{ID}') for its coloring")
    ap.add_argument("--quandle", default="auto",
                    help="p,t for one Alexander quandle Z/p, x*y = t x + (1-t) y, for every "
                         "record, or auto for a quandle per knot that colors it non-constantly")
    ap.add_argument("--r3-budget", type=int, default=5000, help="most diagrams one R3 search of S2 visits")
    ap.add_argument("--baselines", action=argparse.BooleanOptionalAction, default=True,
                    help="run S1, S2 and spherogram's global (level always runs)")
    ap.add_argument("--examples", type=int, default=10, help="records listed per data problem")
    ap.add_argument("--failures", help="write every data problem to this JSONL file")
    ap.add_argument("--show", metavar="ID", help="print one loaded record of the data files")
    ap.add_argument("--self-test", action="store_true", help="check the loader on synthetic records")
    ap.add_argument("--sample-out", help="with --self-test, keep the clean synthetic records here")
    args = ap.parse_args()
    if args.self_test:
        return self_test(args)
    if not args.data:
        ap.error("--data is needed, unless --self-test")
    return show(args) if args.show else run(args)


if __name__ == "__main__":
    sys.exit(main())
