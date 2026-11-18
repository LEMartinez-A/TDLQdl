"""
exact_bfs.py

An exact atlas of small knot diagrams. explore(start, cap) visits every
diagram that Reidemeister moves reach from the minimal diagram `start` without
ever going over `cap` crossings, compared up to relabeling and orientation
(moves.canonical), and keeps the graph of moves between them. labels(graph)
reads off, for each diagram D with c(D) crossings, c* being the crossing
number:

    d    the fewest moves to a diagram with c* crossings, never going over the
         cap. A distance *with a cap*: a path above the cap could be shorter
    dm   the fewest moves using only R1-, R2- and R3, i.e. never adding a
         crossing, or None when there is no such path. Exact: such a path
         never goes over c(D) <= cap
    b    the least, over all paths to c*, of the most crossings along the
         path. Exact too: a path with a lower maximum fits under the cap

and optimal_moves(graph, labels, i) the first moves of the shortest paths. So
each diagram falls in one of three classes:

    monotone  dm is not None: it goes down without ever going up
    plateau   dm is None and b == c(D): it must go up, but never above c(D)
    climb     b > c(D): it must go above its own size, by b - c(D) crossings

What the cap limits: a diagram with b > cap is not in the atlas at all, and d
may shrink with a larger cap. Running cap - 1 too shows both (compare_caps).

The graph. A state is the canonical key of a diagram, which is itself a PD
code (sorted crossings, edges renumbered from 1), stored as bytes. States are
expanded in the order they are found, so a search stopped by time_limit or
max_expand resumes where it stopped: explore(start, cap, graph). Each expanded
state keeps the id of the state each of its moves leads to, and the kind of
the move, in moves.successors(pd, cap) order; the labels are then read off the
graph, over its reversed edges, without applying any more moves.

The graph is directed. Every move has a reverse among the legal moves except
an R2- whose two strands become one segment, such as two kinks of opposite
signs that meet in a bigon: undoing it would push a segment over itself,
which neither moves.py's R2+ nor spherogram's reverse_type_II offers. Two R1+
moves rebuild that diagram, so it stays in the atlas; only d may be one more
than with that move. check_labels checks that every move without a reverse
is such an R2-. (Not every such R2- lacks one: another R2+ elsewhere can give
the same diagram.)

Aliasing. A policy that scores each legal move by an observation of it and
takes the best can be optimal everywhere only if some ranking of the
observations puts, in every state, an optimal move strictly on top: a tie
between an optimal move and another one is lost with positive probability
(Proposition 6 of the braid proposal, for such a policy). score_order decides
this exactly, by a greedy argument, for these observations of a move:

    D6        the kind of move, the crossings and whether there is an R1 or R2
              site: the part of Dranowski et al.'s 6 numbers that describes
              the state (the rest is history)
    local k   the kind of move and the colors after k rounds of
              Weisfeiler-Leman refinement on the region graph (labels on the
              edges) of its region and of the regions across the sides it
              uses, k = 0..3: what a k-layer message-passing network can tell
              apart, with a per-move scorer
    global k  local k together with the multiset of all k-round colors: the
              same network with a global readout
    map k     the same refinement on the planar map instead: one node per
              side of each region (a dart), joined to the next and previous
              side around its region and to the same segment seen from the
              other region, starting from the segment's label, whether it
              leaves its crossing over or under, and the region's sides. A
              move is seen through its darts in their cyclic order, so this is
              what a network that sees the embedding can tell apart
    mapglobal 3  map 3 together with the multiset of all dart colors

The region graph alone can't see the cyclic order of the sides: in three
kinks of the unknot, all monogons on one region, removing two of the kinks
leaves an R2 bigon and removing the third doesn't, and no refinement of the
region graph tells them apart. The map schemes can.

Labels and aliasing are those of the capped problem: at cap crossings no move
that adds crossings is available.

atlas.py runs this on KnotInfo and checks it against invariants, tangles and
spherogram. Run from TDLQdl/ (numpy only):
    python -B exact_bfs.py
"""

from __future__ import annotations
from array import array
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import os
import pickle
import random
import time

from quandle import Diagram
from regions import RegionGraph, region_graph, r1_sites, r2_sites, least_rotation
from moves import PD, Move, CROSSING_CHANGE, apply, canonical, legal_moves, successors

KINDS = ("R1-", "R2-", "R3", "R1+", "R2+")
CODE = {k: i for i, k in enumerate(KINDS)}
DOWN = frozenset(CODE[k] for k in ("R1-", "R2-", "R3"))   # never add a crossing


def encode(key) -> bytes:
    """A canonical key as bytes: its edges are 1..2n, so n <= 127 fits."""
    return bytes(e for x in key for e in x)


def decode(b: bytes) -> PD:
    return [tuple(b[i:i + 4]) for i in range(0, len(b), 4)]


def key_of(pd: PD) -> bytes:
    return encode(canonical(pd))


# --------------------------------------------------------------------------
# the graph
# --------------------------------------------------------------------------

@dataclass
class Graph:
    start: PD                   # the minimal diagram the search starts from
    cap: int                    # no state has more crossings
    keys: List[bytes]           # per state, its canonical key; state 0 is the start
    level: bytearray            # per state, its crossings
    adj: List[array] = field(default_factory=list)   # per expanded state, the state each move leads to
    kinds: List[bytes] = field(default_factory=list) # per expanded state, the kind of each move (CODE)
    index: Dict[bytes, int] = field(default_factory=dict, repr=False)

    @property
    def n(self) -> int:
        return len(self.keys)

    @property
    def done(self) -> bool:
        return len(self.adj) == len(self.keys)

    def pd(self, i: int) -> PD:
        return decode(self.keys[i])

    def moves(self, i: int) -> List[Move]:
        """The moves of state i, addressed on its PD code, aligned with adj[i]."""
        pd = self.pd(i)
        return [m for m in legal_moves(pd) if len(pd) + CROSSING_CHANGE[m.kind] <= self.cap]


def explore(start: PD, cap: int, graph: Optional[Graph] = None,
            time_limit: Optional[float] = None, max_expand: Optional[int] = None) -> Graph:
    """
    Breadth-first search from start over every move that stays within cap
    crossings. With graph, continue that search. Stops early, between two
    states, after time_limit seconds or max_expand states; graph.done says
    whether it finished.
    """
    if not 0 <= cap <= 127:
        raise ValueError("cap must be between 0 and 127")
    if graph is None:
        start = [tuple(int(e) for e in x) for x in start]
        if len(start) > cap:
            raise ValueError("the start has more crossings than the cap")
        graph = Graph(start, cap, [key_of(start)], bytearray([len(start)]))
        graph.index[graph.keys[0]] = 0
    elif graph.cap != cap:
        raise ValueError(f"that search has cap {graph.cap}, not {cap}")
    keys, level, index, adj, kinds = graph.keys, graph.level, graph.index, graph.adj, graph.kinds
    t0, expanded = time.monotonic(), 0
    while len(adj) < len(keys):
        if max_expand is not None and expanded >= max_expand:
            break
        if time_limit is not None and expanded % 64 == 0 and time.monotonic() - t0 > time_limit:
            break
        nb, kd = array("i"), bytearray()
        for m, q in successors(decode(keys[len(adj)]), cap):
            k = encode(canonical(q))
            j = index.get(k)
            if j is None:
                j = len(keys)
                keys.append(k)
                level.append(len(q))
                index[k] = j
            nb.append(j)
            kd.append(CODE[m.kind])
        adj.append(nb)
        kinds.append(bytes(kd))
        expanded += 1
    return graph


def save(g: Graph, path: str) -> None:
    """Pickle the graph, through a temporary file so a kill can't leave half."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump({"start": g.start, "cap": g.cap, "keys": g.keys, "level": bytes(g.level),
                     "adj": g.adj, "kinds": g.kinds}, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def load(path: str) -> Graph:
    with open(path, "rb") as f:
        x = pickle.load(f)
    g = Graph(x["start"], x["cap"], x["keys"], bytearray(x["level"]), x["adj"], x["kinds"])
    g.index = {k: i for i, k in enumerate(g.keys)}
    return g


# --------------------------------------------------------------------------
# labels
# --------------------------------------------------------------------------

@dataclass
class Labels:
    c_star: int                 # the crossing number: the start's crossings
    goals: List[int]            # the states with c_star crossings
    d: List[int]                # fewest moves to a goal, within the cap
    dm: List[Optional[int]]     # fewest moves never adding a crossing, or None
    b: List[int]                # least, over paths to a goal, of the most crossings on the path


def _reversed(g: Graph) -> Tuple[array, array]:
    """The reversed edges, compressed: the states with a move into v are
    into[start[v]:start[v + 1]]."""
    count = array("i", bytes(4 * (g.n + 1)))
    for a in g.adj:
        for v in a:
            count[v + 1] += 1
    for v in range(g.n):
        count[v + 1] += count[v]
    start, into, pos = array("i", count), array("i", bytes(4 * count[g.n])), array("i", count)
    for u, a in enumerate(g.adj):
        for v in a:
            into[pos[v]] = u
            pos[v] += 1
    return start, into


def _bfs(g: Graph, rev, sources: Sequence[int], down_only: bool = False) -> List[Optional[int]]:
    """Fewest moves from each state to a source, by search from the sources
    over the reversed edges; down_only keeps the moves that don't add crossings."""
    start, into = rev
    L = g.level
    dist: List[Optional[int]] = [None] * g.n
    for s in sources:
        dist[s] = 0
    queue = deque(sources)
    while queue:
        v = queue.popleft()
        dv = dist[v] + 1
        for x in range(start[v], start[v + 1]):
            u = into[x]
            if dist[u] is None and (not down_only or L[v] <= L[u]):
                dist[u] = dv
                queue.append(u)
    return dist


def _bottleneck(g: Graph, rev, goals: Sequence[int], c_star: int) -> List[int]:
    """b by buckets of thresholds: b(u) = max(c(u), min over the moves u -> v of b(v))."""
    start, into = rev
    b: List[Optional[int]] = [None] * g.n
    buckets: List[List[int]] = [[] for _ in range(g.cap + 1)]
    for s in goals:
        b[s] = c_star
        buckets[c_star].append(s)
    for t in range(c_star, g.cap + 1):
        stack = buckets[t]
        while stack:
            v = stack.pop()
            if b[v] != t:
                continue
            for x in range(start[v], start[v + 1]):
                u = into[x]
                cand = max(t, g.level[u])
                if b[u] is None or cand < b[u]:
                    b[u] = cand
                    buckets[cand].append(u)
    return b


def labels(g: Graph) -> Labels:
    if not g.done:
        raise ValueError("the search has not finished")
    c_star = min(g.level)
    if c_star != len(g.start):
        raise ValueError(f"found a diagram with {c_star} crossings: the start is not minimal")
    goals = [i for i in range(g.n) if g.level[i] == c_star]
    rev = _reversed(g)
    return Labels(c_star, goals, _bfs(g, rev, goals), _bfs(g, rev, goals, down_only=True),
                  _bottleneck(g, rev, goals, c_star))


def classify(c: int, dm: Optional[int], b: int) -> str:
    return "monotone" if dm is not None else ("plateau" if b == c else "climb")


def optimal_indices(g: Graph, lab: Labels, i: int) -> List[int]:
    """The positions in adj[i] of the moves that start a shortest path."""
    return [x for x, v in enumerate(g.adj[i]) if lab.d[v] == lab.d[i] - 1]


def optimal_moves(g: Graph, lab: Labels, i: int) -> List[Move]:
    ms = g.moves(i)
    return [ms[x] for x in optimal_indices(g, lab, i)]


def shortest_path(g: Graph, lab: Labels, i: int) -> Tuple[List[Move], List[int]]:
    """A shortest path from state i to a goal: its moves, each addressed on the
    PD code of the state it leaves, and the states it visits after i."""
    moves, states = [], []
    for _ in range(lab.d[i]):       # at most d steps, so a wrong label can't loop forever
        xs = optimal_indices(g, lab, i)
        if not xs:
            break
        moves.append(g.moves(i)[xs[0]])
        i = g.adj[i][xs[0]]
        states.append(i)
    return moves, states


# --------------------------------------------------------------------------
# checks, shared with atlas.py
# --------------------------------------------------------------------------

def _one_segment(pd: PD, crossings) -> bool:
    """Whether deleting these crossings, joining a with c and b with d at each,
    leaves all their strands as a single segment."""
    parent: Dict[int, int] = {}

    def find(e):
        while parent.get(e, e) != e:
            e = parent[e]
        return e

    for i in crossings:
        a, b, c, d = pd[i]
        for p, q in ((a, c), (b, d)):
            p, q = find(p), find(q)
            if p != q:
                parent[max(p, q)] = min(p, q)
    return len({find(e) for i in crossings for e in pd[i]}) == 1


def check_labels(g: Graph, lab: Labels) -> Dict[str, bool]:
    """{check: passed} for the graph and labels, on every state and move."""
    n, L, d, dm, b, c = g.n, g.level, lab.d, lab.dm, lab.b, lab.c_star
    goal = lambda u: L[u] == c

    def reverses_as_expected(u):
        """A move u -> v lacks a reverse only when it is an R2- whose two
        strands become one segment. (Such a move can still have one: another
        R2+ elsewhere may give the same diagram.)"""
        # u in adj[v] scans a short array; a set per state took ~340 MB at 468 000 states
        lacking = [x for x, v in enumerate(g.adj[u]) if u not in g.adj[v]]
        if not lacking:
            return True
        pd, moves = g.pd(u), g.moves(u)
        G = region_graph(Diagram.from_pd(pd))
        return all(moves[x].kind == "R2-" and _one_segment(pd, set(G.corners[moves[x].region].tolist()))
                   for x in lacking)

    def dm_ok(u):
        if goal(u):
            return dm[u] == 0
        down = [dm[v] for v, k in zip(g.adj[u], g.kinds[u]) if k in DOWN and dm[v] is not None]
        return dm[u] == (min(down) + 1 if down else None)

    return {
        "graph: each move changes the crossings as its kind says":
            all(L[v] - L[u] == CROSSING_CHANGE[KINDS[k]] for u in range(n)
                for v, k in zip(g.adj[u], g.kinds[u])),
        "graph: a move lacks a reverse only when it is an R2- leaving one segment":
            all(reverses_as_expected(u) for u in range(n)),
        "graph: nothing over the cap, nothing below the start": max(L) <= g.cap and min(L) == c,
        "d: every state reaches a minimal diagram": None not in d,
        "d: 0 exactly at the minimal diagrams": all((d[u] == 0) == goal(u) for u in range(n)),
        "d: no move gets more than one closer": all(d[u] <= d[v] + 1 for u in range(n) for v in g.adj[u]),
        "d: each other state has a move one closer":
            all(goal(u) or any(d[v] == d[u] - 1 for v in g.adj[u]) for u in range(n)),
        "d: at least half the extra crossings": all(d[u] >= -(-(L[u] - c) // 2) for u in range(n)),
        "dm: at least d": all(dm[u] is None or dm[u] >= d[u] for u in range(n)),
        "dm: one more than its best way down without adding crossings": all(dm_ok(u) for u in range(n)),
        "b: the larger of its crossings and its best neighbor's b":
            all(b[u] == (c if goal(u) else max(L[u], min(b[v] for v in g.adj[u]))) for u in range(n)),
    }


def check_paths(g: Graph, lab: Labels, states: Sequence[int]) -> Dict[str, bool]:
    """Each shortest path replays with moves.apply, one step closer each time.
    Each move is addressed on the PD code of the state it leaves, as stored."""
    ok = True
    for i in states:
        moves, path = shortest_path(g, lab, i)
        prev = i
        for m, j in zip(moves, path):
            ok &= key_of(apply(g.pd(prev), m)[0]) == g.keys[j] and lab.d[j] == lab.d[prev] - 1
            prev = j
        ok &= len(moves) == lab.d[i] and lab.d[prev] == 0
    return {"paths: shortest paths replay, one move closer each time": ok}


def relabeled(pd: PD, rng: random.Random) -> PD:
    """The same diagram with its edges renamed, its crossings shuffled and,
    half the time, its orientation reversed: (a, b, c, d) -> (c, d, a, b)."""
    edges = sorted({e for x in pd for e in x})
    new = dict(zip(edges, rng.sample(range(1, 3 * len(edges) + 2), len(edges))))
    flip = rng.random() < .5
    out = [tuple(new[e] for e in ((x[2], x[3], x[0], x[1]) if flip else x)) for x in pd]
    rng.shuffle(out)
    return out


def check_keys(g: Graph, states: Sequence[int], rng: random.Random) -> Dict[str, bool]:
    planar = relabel = True
    for i in states:
        pd = g.pd(i)
        if pd:
            planar &= region_graph(Diagram.from_pd(pd)).n_regions == len(pd) + 2 == g.level[i] + 2
        relabel &= key_of(relabeled(pd, rng)) == g.keys[i]
    return {"keys: each is a planar PD code with its crossings": planar,
            "keys: relabeled and reversed, a diagram keeps its key": relabel}


def check_tangles(g: Graph, lab: Labels, tangles: int, seed: str) -> Tuple[Dict[str, bool], int]:
    """Diagrams that untangle.tangle makes from the start without going over
    the cap are in the atlas, no further than their recorded way back, which
    never adds crossings. Returns the checks and how many tangles qualified."""
    from untangle import tangle
    ok, kept = True, 0
    for k in range(tangles):
        rng = random.Random(f"{seed}:{k}")
        T = tangle(g.start, rng.randint(1, 2 * (g.cap - lab.c_star) + 2), rng)
        pd, top = g.start, len(g.start)
        for m in T.moves:
            pd = apply(pd, m)[0]
            top = max(top, len(pd))
        if top > g.cap:
            continue
        kept += 1
        i = g.index.get(key_of(T.end))
        ok &= i is not None and lab.dm[i] is not None and lab.d[i] <= lab.dm[i] <= len(T.untangle)
    return {"tangles: in the atlas, no further than their way back": ok}, kept


def compare_caps(lo: Graph, lab_lo: Labels, hi: Graph, lab_hi: Labels) -> Tuple[Dict[str, bool], dict]:
    """The atlas with cap N - 1 against the one with cap N, the same start."""
    within = [i for i in range(hi.n) if hi.level[i] <= lo.cap]
    common = [(i, lo.index[hi.keys[i]]) for i in within if hi.keys[i] in lo.index]
    checks = {
        "caps: the smaller atlas is part of the larger": all(k in hi.index for k in lo.keys),
        "caps: a state under both caps is in the smaller atlas exactly when b fits it":
            all((hi.keys[i] in lo.index) == (lab_hi.b[i] <= lo.cap) for i in within),
        "caps: dm and b don't depend on the cap":
            all(lab_hi.dm[i] == lab_lo.dm[j] and lab_hi.b[i] == lab_lo.b[j] for i, j in common),
        "caps: d never grows with the cap": all(lab_hi.d[i] <= lab_lo.d[j] for i, j in common),
    }
    stats = {"common": len(common), "only_with_larger_cap": len(within) - len(common),
             "d_shrinks": sum(lab_hi.d[i] < lab_lo.d[j] for i, j in common)}
    return checks, stats


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------

def level_table(g: Graph, lab: Labels) -> List[dict]:
    """Per number of crossings: how many states, in each class, and their d."""
    rows = {}
    for i in range(g.n):
        c = g.level[i]
        r = rows.setdefault(c, {"crossings": c, "states": 0, "monotone": 0, "plateau": 0, "climb": 0,
                                "most_climb": 0, "d_sum": 0, "d_max": 0})
        r["states"] += 1
        r[classify(c, lab.dm[i], lab.b[i])] += 1
        r["most_climb"] = max(r["most_climb"], lab.b[i] - c)
        r["d_sum"] += lab.d[i]
        r["d_max"] = max(r["d_max"], lab.d[i])
    return [rows[c] for c in sorted(rows)]


# --------------------------------------------------------------------------
# aliasing
# --------------------------------------------------------------------------

SCHEMES = ("D6", "local0", "local1", "local2", "local3", "global1", "global2", "global3",
           "map1", "map2", "map3", "mapglobal3")


def _intern(x: tuple) -> int:
    """A color: the hash of its description, the same for equal descriptions
    within a run. (Python's hash of tuples of ints and strings is fixed within
    a process; 64-bit collisions are negligible at these sizes, and keeping a
    table instead would take gigabytes on the larger atlases.)"""
    return hash(x)


def wl_colors(G: RegionGraph, k: int) -> List[List[int]]:
    """colors[t][r] for t = 0..k: Weisfeiler-Leman on the region graph, starting
    from the number of sides, refining by the (label, color) of the region
    across each side. Colors are comparable across diagrams within a run."""
    across = [[(int(G.label[s]), int(G.edge_index[1, s] if G.edge_index[0, s] == r else G.edge_index[0, s]))
               for s in G.boundary[r].tolist()] for r in range(G.n_regions)]
    colors = [[_intern((0, len(b))) for b in G.boundary]]
    for t in range(1, k + 1):
        c = colors[-1]
        colors.append([_intern((t, c[r], tuple(sorted((lab, c[o]) for lab, o in across[r]))))
                       for r in range(G.n_regions)])
    return colors


def map_colors(G: RegionGraph, k: int) -> Tuple[List[List[int]], List[List[int]]]:
    """Weisfeiler-Leman on the darts of the planar map: dart (r, i) is side i
    of region r. Returns colors[t][dart] for t = 0..k and dart[r][i], the
    index of each dart."""
    dart, twin_of, start = [], {}, []
    for r, b in enumerate(G.boundary):
        dart.append(list(range(len(start), len(start) + len(b))))
        for i, s in enumerate(b.tolist()):
            twin_of.setdefault(s, []).append(len(start))
            start.append((r, i, s))
    nxt = [dart[r][(i + 1) % len(dart[r])] for r, i, s in start]
    prv = [dart[r][(i - 1) % len(dart[r])] for r, i, s in start]
    twin = [next(t for t in twin_of[s] if t != x) for x, (r, i, s) in enumerate(start)]
    colors = [[_intern(("m0", int(G.label[s]), int(G.darts[r][i][1]) % 2, len(G.boundary[r])))
               for r, i, s in start]]
    for t in range(1, k + 1):
        c = colors[-1]
        colors.append([_intern(("m", t, c[x], c[nxt[x]], c[prv[x]], c[twin[x]])) for x in range(len(start))])
    return colors, dart


def observations(pd: PD, moves: Sequence[Move]) -> Dict[str, list]:
    """{scheme: the observation of each move} for moves addressed on pd."""
    if not pd:
        obs = [(m.kind, m.sign, "no crossings") for m in moves]
        return {s: obs for s in SCHEMES}
    G = region_graph(Diagram.from_pd(pd))
    colors = wl_colors(G, 3)
    has = bool(r1_sites(G) or r2_sites(G))

    def side(c, r, i):
        s = int(G.boundary[r][i])
        a, b = int(G.edge_index[0, s]), int(G.edge_index[1, s])
        return int(G.label[s]), c[b if a == r else a]

    def local(c, m):
        if m.kind == "R1+":
            return m.kind, m.sign, c[m.region], side(c, m.region, m.i)
        if m.kind == "R2+":
            return m.kind, c[m.region], side(c, m.region, m.i), side(c, m.region, m.j)
        return m.kind, c[m.region]

    out = {"D6": [(m.kind, len(pd), has) for m in moves]}
    for k in range(4):
        out[f"local{k}"] = [local(colors[k], m) for m in moves]
    for k in range(1, 4):
        whole = _intern(("all", k, tuple(sorted(colors[k]))))
        out[f"global{k}"] = [(whole, o) for o in out[f"local{k}"]]

    mcolors, dart = map_colors(G, 3)

    def on_map(c, m):
        r = m.region
        if m.kind == "R1+":
            return m.kind, m.sign, c[dart[r][m.i]]
        if m.kind == "R2+":
            return m.kind, c[dart[r][m.i]], c[dart[r][m.j]], (m.j - m.i) % len(dart[r])
        return m.kind, least_rotation([c[x] for x in dart[r]])

    for k in range(1, 4):
        out[f"map{k}"] = [on_map(mcolors[k], m) for m in moves]
    whole = _intern(("all darts", tuple(sorted(mcolors[3]))))
    out["mapglobal3"] = [(whole, o) for o in out["map3"]]
    return out


def score_order(states: Sequence[Tuple[Sequence[int], Sequence[int]]]):
    """
    states: per state, the observation classes of its optimal moves and of its
    other moves. Is there a ranking of the classes that puts, in every state, a
    class with only optimal moves strictly on top? Greedy: a class is safe
    when no pending state has it among its bad classes (with a non-optimal
    move); ranking a safe class next satisfies every pending state where it is
    pure (only optimal moves), and hurts none. Safety only grows as states
    leave, so the order of choice doesn't matter: if the greedy gets stuck,
    every class left in the pending states is bad in one of them, so whatever
    is ranked highest among them loses that state, and no ranking works.
    Returns (feasible, pending states, a witness: one or two states that no
    ranking satisfies together, or None).
    """
    pure = [set(o) - set(x) for o, x in states]
    bad = [(set(o) | set(x)) - p for p, (o, x) in zip(pure, states)]
    pure_in, blockers = defaultdict(list), defaultdict(int)
    for s, (p, q) in enumerate(zip(pure, bad)):
        for c in p:
            pure_in[c].append(s)
        for c in q:
            blockers[c] += 1
    classes = set(pure_in) | set(blockers)
    safe = [c for c in classes if blockers[c] == 0]
    pending = set(range(len(states)))
    while safe:
        c = safe.pop()
        for s in pure_in[c]:
            if s in pending:
                pending.remove(s)
                for c2 in bad[s]:
                    blockers[c2] -= 1
                    if blockers[c2] == 0:
                        safe.append(c2)
    witness = None
    if pending:
        bad_in = defaultdict(set)
        for s in pending:
            for c in bad[s]:
                bad_in[c].add(s)
        for s in sorted(pending):
            if not pure[s]:
                witness = (s,)
                break
            others = set.intersection(*(bad_in[c] for c in pure[s])) - {s}
            hit = next((t for t in sorted(others) if pure[t] <= bad[s]), None)
            if hit is not None:
                witness = (s, hit)
                break
    return not pending, pending, witness


@dataclass
class AliasingInput:
    states: List[Tuple[str, int]]                  # (atlas name, state id) of each decision state
    classes: Dict[str, List[Tuple[array, array]]]  # per scheme, per state: optimal and other classes
    value_groups: Dict[str, Dict[int, set]]        # per global scheme: readout -> distances seen


def aliasing_input(atlases: Dict[str, Tuple[Graph, Labels]]) -> AliasingInput:
    """The observation classes of every state that isn't minimal, pooled
    over the atlases given as {name: (graph, labels)}."""
    out = AliasingInput([], {s: [] for s in SCHEMES}, {s: defaultdict(set) for s in SCHEMES if "global" in s})
    for name, (g, lab) in atlases.items():
        for i in range(g.n):
            if lab.d[i] == 0:
                continue
            pd = g.pd(i)
            opt = set(optimal_indices(g, lab, i))
            obs = observations(pd, g.moves(i))
            out.states.append((name, i))
            for s in SCHEMES:
                cls = [hash(o) for o in obs[s]]
                out.classes[s].append((array("q", sorted({c for x, c in enumerate(cls) if x in opt})),
                                       array("q", sorted({c for x, c in enumerate(cls) if x not in opt}))))
                if s in out.value_groups and obs[s]:
                    out.value_groups[s][obs[s][0][0]].add(lab.d[i])
    return out


def aliasing(inp: AliasingInput) -> Dict[str, dict]:
    """Per scheme: whether some ranking is optimal everywhere, how many states
    are left pending, and a witness as (atlas name, state id)."""
    out = {}
    for s in SCHEMES:
        feasible, pending, witness = score_order(inp.classes[s])
        out[s] = {"classes": len({c for o, x in inp.classes[s] for c in (*o, *x)}),
                  "feasible": feasible, "pending": len(pending),
                  "witness": None if witness is None else [inp.states[w] for w in witness]}
        if s in inp.value_groups:
            groups = inp.value_groups[s]
            out[s]["value_groups"] = len(groups)
            out[s]["value_groups_mixed"] = sum(len(v) > 1 for v in groups.values())
    return out


# --------------------------------------------------------------------------
# self-test
# --------------------------------------------------------------------------

if __name__ == "__main__":
    minimal = {"0_1": [], "3_1": [(1, 5, 2, 4), (3, 1, 4, 6), (5, 3, 6, 2)],
               "4_1": [(4, 2, 5, 1), (8, 6, 1, 5), (6, 3, 7, 4), (2, 7, 3, 8)]}
    # name: (cap, states per crossing number), counted with this engine on
    # 2026-11-06; the counts at cap - 1 are the first entries
    expected = {"0_1": (3, [1, 2, 6, 34]), "3_1": (6, [1, 5, 89, 1477]), "4_1": (6, [1, 18, 412])}
    rng = random.Random(0)
    atlases = {}
    t0 = time.time()
    for name, pd in minimal.items():
        cap, counts = expected[name]
        g = explore(pd, cap)
        lab = labels(g)
        per = [sum(1 for x in g.level if x == c) for c in range(len(pd), cap + 1)]
        assert per == counts, (name, per)
        checks = {**check_labels(g, lab), **check_paths(g, lab, range(g.n)),
                  **check_keys(g, rng.sample(range(g.n), min(g.n, 300)), rng)}
        tangled, kept = check_tangles(g, lab, 60, f"self-test:{name}")
        assert kept >= 20, (name, kept)
        lo = explore(pd, cap - 1)
        caps, stats = compare_caps(lo, labels(lo), g, lab)
        checks.update(tangled)
        checks.update(caps)
        failed = [what for what, ok in checks.items() if not ok]
        assert not failed, (name, failed)
        assert sum(counts[:-1]) == lo.n and stats["only_with_larger_cap"] == 0, (name, stats)
        rows = level_table(g, lab)
        print(f"{name}: cap {cap}, {g.n} diagrams {per}, {len(checks)} checks passed, "
              f"{kept} tangles in the atlas; classes by crossings: "
              + ", ".join(f"{r['crossings']}: {r['monotone']}/{r['plateau']}/{r['climb']}" for r in rows))
        atlases[name] = (g, lab)

    # stopping and resuming gives the same graph
    g = explore(minimal["3_1"], 6, max_expand=200)
    assert not g.done
    while not g.done:
        g = explore(minimal["3_1"], 6, g, max_expand=500)
    full = atlases["3_1"][0]
    assert g.keys == full.keys and g.adj == full.adj and g.kinds == full.kinds

    # the fixed examples of untangle.py and the kink
    g, lab = atlases["3_1"]
    A = [(7, 4, 8, 3), (4, 7, 5, 1), (5, 3, 6, 2), (8, 1, 2, 6)]
    C = [(8, 5, 2, 10), (2, 12, 14, 7), (20, 8, 10, 7), (5, 11, 16, 12), (16, 4, 1, 14), (4, 11, 20, 1)]
    a, c = g.index[key_of(A)], g.index[key_of(C)]
    assert lab.d[a] == lab.dm[a] == 2 and lab.b[a] == 4, (lab.d[a], lab.dm[a], lab.b[a])
    assert 2 <= lab.d[c] <= lab.dm[c] <= 3, (lab.d[c], lab.dm[c])
    g0, lab0 = atlases["0_1"]
    k = g0.index[key_of([(1, 1, 2, 2)])]
    assert lab0.d[k] == lab0.dm[k] == 1 and lab0.b[k] == 1

    # the ranking test on hand-made cases
    assert score_order([([1], [2]), ([1], [3])])[0]
    feasible, pending, witness = score_order([([1], [2]), ([2], [1])])
    assert not feasible and pending == {0, 1} and witness == (0, 1)
    assert score_order([([1], [1, 2])])[2] == (0,)          # an optimal move looks like another one
    assert score_order([([1], [2]), ([2], [3]), ([3], [4])])[0]
    feasible, pending, witness = score_order([([1], [2]), ([2], [3]), ([3], [1])])
    assert not feasible and len(pending) == 3 and witness is None   # stuck, but no two states alone

    # Weisfeiler-Leman colors don't depend on how the diagram is labeled
    for i in rng.sample(range(g.n), 50):
        pd = g.pd(i)
        assert sorted(wl_colors(region_graph(Diagram.from_pd(pd)), 3)[3]) == \
            sorted(wl_colors(region_graph(Diagram.from_pd(relabeled(pd, rng))), 3)[3])

    # aliasing on the three small atlases together; a finer observation can
    # only make a ranking easier to find
    result = aliasing(aliasing_input(atlases))
    for s in SCHEMES:
        r = result[s]
        print(f"  aliasing {s:8s} {r['classes']:6d} classes: "
              + ("a ranking works" if r["feasible"] else
                 f"no ranking works, {r['pending']} states pending, witness {r['witness']}"))
    for k in range(3):
        assert not result[f"local{k}"]["feasible"] or result[f"local{k + 1}"]["feasible"]
    for k in range(1, 4):
        assert not result[f"local{k}"]["feasible"] or result[f"global{k}"]["feasible"]
    for k in range(1, 3):
        assert not result[f"map{k}"]["feasible"] or result[f"map{k + 1}"]["feasible"]
    assert not result["map3"]["feasible"] or result["mapglobal3"]["feasible"]

    # three kinks on the unknot: removing two of them leaves an R2 bigon, the
    # third doesn't; the region graph can't tell them apart, the map can
    g0, lab0 = atlases["0_1"]
    i = g0.index[key_of([(1, 2, 2, 3), (4, 4, 5, 3), (6, 6, 1, 5)])]
    obs, opt = observations(g0.pd(i), g0.moves(i)), set(optimal_indices(g0, lab0, i))
    kinks = [x for x, m in enumerate(g0.moves(i)) if m.kind == "R1-"]
    assert len(kinks) == 3 and len(opt & set(kinks)) == 2
    assert len({obs["global3"][x] for x in kinks}) == 1
    assert {obs["map3"][x] for x in kinks if x in opt}.isdisjoint({obs["map3"][x] for x in kinks if x not in opt})
    print(f"\nall self-test checks passed ({time.time() - t0:.1f}s)")
