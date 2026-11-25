"""
features.py

Step 8: what the networks see of a knot diagram, and where each legal move
sits in it. numpy only.

A diagram is encoded on the darts of its planar map, numbered as
exact_bfs.map_colors numbers them: dart (r, i) is side i of region r
(regions.py), and the darts of region r are start[r] .. start[r] + k - 1 for
its k sides, counterclockwise. Each dart has a next and a previous dart
around its region and a twin, the same segment seen from the region on its
other side. With 4n darts and n + 2 regions, that is the map itself: the
planar embedding that the region graph alone doesn't carry (step 6).

Every legal move is a row (kind, a, b) of a table read off the encoding:

    R1-, R2-, R3   (0, 1 or 2, region, 0)          one per site region
    R1+            (3, dart, 0 for sign +1, 1 for -1)    the 8n kinks
    R2+            (4, dart i, dart j)              every ordered pair of
                                                    darts of one region

so a network that scores darts, pairs of darts and regions scores every
move at once, without applying any. rows(enc, moves) gives the rows of a
list of moves.Move, move_of the move of a row, and table(enc) the rows of
every legal move: the same set as moves.legal_moves.

The networks' inputs, all from the encoding:
    m0_numbers     Dranowski et al.'s observation without what needs an
                   episode's history (their step counter and whether the last
                   action reduced): crossings / 10, components (1), whether
                   simplify('basic') would reduce (an R1 or R2 site), a bias
    move_features  M1's local features of each move: its kind and sign; its
                   region's sides, labels 1 and site, and the mean over the
                   region's sides of their label and of the sides and site of
                   the region across; for the sides i and j of R1+ and R2+,
                   their label and slot parity and the sides and site of the
                   region across; how far j is from i; and whether the diagram
                   has R1, R2 and R3 sites
    dart_features  M2's input per dart: its label and slot parity, and the
                   sides and site of its region and of the region across

collate joins several encodings, and the rows of their moves, into one
batch, with every index shifted, so the same code scores one diagram in a
search and many in training.

Run from TDLQdl/ (numpy only), for the self-test:
    python -B features.py
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from quandle import Diagram
from regions import RegionGraph, region_graph, r1_sites, r2_sites, r3_sites
from moves import PD, Move

KIND = {"R1-": 0, "R2-": 1, "R3": 2, "R1+": 3, "R2+": 4}
KINDS = tuple(KIND)
DEGREES = 6                     # one-hot of sides: 1, 2, ..., 5, 6 or more
SITES = 4                       # one-hot of a region's site: none, R1, R2, R3
M0_SIZE = 4 + 5 + 1             # the numbers, then the move's kind and sign
DART_SIZE = 2 + 2 * (DEGREES + SITES) + 1
MOVE_SIZE = (5 + 1 + (DEGREES + 1 + SITES) + (DEGREES + SITES + 1) + (2 + DEGREES + SITES)
             + (2 + DEGREES + SITES + 3) + 4)


@dataclass
class Encoded:
    crossings: int
    degree: np.ndarray          # (R,) sides of each region
    start: np.ndarray           # (R,) its first dart
    site: np.ndarray            # (R,) 0 none, 1 R1, 2 R2, 3 R3 (a region is at most one)
    ones: np.ndarray            # (R,) its sides with label 1
    region: np.ndarray          # (D,) the region of each dart
    side: np.ndarray            # (D,) its index in the region
    nxt: np.ndarray             # (D,) the next dart around the region
    prv: np.ndarray             # (D,) the previous one
    twin: np.ndarray            # (D,) the same segment, from the other side
    label: np.ndarray           # (D,) its segment's label
    parity: np.ndarray          # (D,) 1 when it leaves its crossing over, 0 under
    pairs: np.ndarray           # (P, 2) the darts (i, j) of every R2+
    edge: np.ndarray            # (D,) the PD label of its segment, for colorings per PD edge

    @property
    def n_darts(self) -> int:
        return len(self.region)

    @property
    def n_regions(self) -> int:
        return len(self.degree)


def encode(pd: PD, G: Optional[RegionGraph] = None) -> Encoded:
    """The darts of a diagram with crossings (the crossingless unknot has none)."""
    if not pd:
        raise ValueError("the crossingless unknot has no darts")
    if G is None:
        G = region_graph(Diagram.from_pd(pd))
    degree = np.array([len(b) for b in G.boundary], dtype=np.int64)
    start = np.concatenate([[0], np.cumsum(degree)[:-1]]).astype(np.int64)
    region = np.repeat(np.arange(len(degree)), degree)
    side = np.arange(len(region)) - start[region]
    nxt = start[region] + (side + 1) % degree[region]
    prv = start[region] + (side - 1) % degree[region]
    seg = np.concatenate(G.boundary).astype(np.int64)
    order = np.argsort(seg, kind="stable")          # each segment is two darts, in two regions
    twin = np.empty(len(seg), dtype=np.int64)
    twin[order[0::2]], twin[order[1::2]] = order[1::2], order[0::2]
    site = np.zeros(len(degree), dtype=np.int64)
    for code, sites in ((1, r1_sites(G)), (2, r2_sites(G)), (3, r3_sites(G))):
        site[sites] = code
    label = G.label[seg].astype(np.int64)
    parity = np.concatenate([d[:, 1] % 2 for d in G.darts]).astype(np.int64)
    ones = np.array([int(G.label[b].sum()) for b in G.boundary], dtype=np.int64)
    pairs = [(s + i, s + j) for s, k in zip(start.tolist(), degree.tolist())
             for i in range(k) for j in range(k) if i != j]
    return Encoded(len(pd), degree, start, site, ones, region, side, nxt, prv, twin, label, parity,
                   np.array(pairs, dtype=np.int64).reshape(-1, 2), np.asarray(G.segments)[seg].astype(np.int64))


def color_classes(enc: Encoded, colors) -> np.ndarray:
    """(D,) the color class of each dart's segment under a coloring per PD
    edge ({label: color}): darts of one class have the same color. Only
    equality is kept, since the names of the colors mean nothing (any
    automorphism of the quandle renames them)."""
    c = np.array([colors[int(e)] for e in enc.edge])
    return np.unique(c, return_inverse=True)[1].astype(np.int64).ravel()


def rows(enc: Encoded, moves: Sequence[Move]) -> np.ndarray:
    """(M, 3): the row (kind, a, b) of each move, addressed on the encoded diagram."""
    out = np.empty((len(moves), 3), dtype=np.int64)
    start = enc.start
    for x, m in enumerate(moves):
        k = KIND[m.kind]
        if k < 3:
            out[x] = k, m.region, 0
        elif k == 3:
            out[x] = 3, start[m.region] + m.i, 0 if m.sign > 0 else 1
        else:
            out[x] = 4, start[m.region] + m.i, start[m.region] + m.j
    return out


def move_of(enc: Encoded, row) -> Move:
    k, a, b = (int(v) for v in row)
    if k < 3:
        return Move(KINDS[k], a)
    r, i = int(enc.region[a]), int(enc.side[a])
    if k == 3:
        return Move("R1+", r, i, sign=1 if b == 0 else -1)
    return Move("R2+", r, i, int(enc.side[b]))


def table(enc: Encoded) -> np.ndarray:
    """(M, 3): the rows of every legal move (not in moves.legal_moves's order)."""
    sites = np.flatnonzero(enc.site)
    removal = np.stack([enc.site[sites] - 1, sites, np.zeros_like(sites)], 1)
    d = np.arange(enc.n_darts)
    kinks = np.stack([np.full(2 * len(d), 3), np.repeat(d, 2), np.tile([0, 1], len(d))], 1)
    bigons = np.concatenate([np.full((len(enc.pairs), 1), 4), enc.pairs], 1)
    return np.concatenate([removal, kinks, bigons]).astype(np.int64)


def m0_numbers(enc: Encoded) -> np.ndarray:
    has = bool(((enc.site == 1) | (enc.site == 2)).any())
    return np.array([enc.crossings / 10, 1.0, float(has), 1.0], dtype=np.float32)


# --------------------------------------------------------------------------
# batches
# --------------------------------------------------------------------------

@dataclass
class Batch:
    n_states: int
    crossings: np.ndarray       # (S,)
    c_star: np.ndarray          # (S,)
    numbers: np.ndarray         # (S, 4) m0_numbers
    has_site: np.ndarray        # (S, 3) whether the diagram has an R1, R2, R3 site
    degree: np.ndarray          # (R,) the regions of every state, one after another
    site: np.ndarray
    ones: np.ndarray
    region_state: np.ndarray    # (R,) the state of each region
    region: np.ndarray          # (D,) the darts of every state, indices shifted
    side: np.ndarray
    nxt: np.ndarray
    prv: np.ndarray
    twin: np.ndarray
    label: np.ndarray
    parity: np.ndarray
    dart_state: np.ndarray      # (D,)
    kind: np.ndarray            # (M,) the rows, a and b shifted to the batch's regions or darts
    a: np.ndarray
    b: np.ndarray
    row_state: np.ndarray       # (M,)
    color: Optional[np.ndarray] = None   # (D,) color_classes, compared within a state only


def collate(encs: Sequence[Encoded], c_stars: Sequence[int],
            row_lists: Optional[Sequence[np.ndarray]] = None, colors: Optional[Sequence[np.ndarray]] = None) -> Batch:
    """One batch of encodings; row_lists[s] are rows of state s (default:
    table), colors[s] its color_classes (optional)."""
    if row_lists is None:
        row_lists = [table(e) for e in encs]
    nd = np.array([e.n_darts for e in encs])
    nr = np.array([e.n_regions for e in encs])
    doff = np.concatenate([[0], np.cumsum(nd)[:-1]])
    roff = np.concatenate([[0], np.cumsum(nr)[:-1]])
    cat = lambda f, off: np.concatenate([getattr(e, f) + o for e, o in zip(encs, off)])
    plain = lambda f: np.concatenate([getattr(e, f) for e in encs])
    kind = np.concatenate([r[:, 0] for r in row_lists])
    shift_a = np.concatenate([np.where(r[:, 0] < 3, ro, do) for r, ro, do in zip(row_lists, roff, doff)])
    shift_b = np.concatenate([np.where(r[:, 0] == 4, do, 0) for r, do in zip(row_lists, doff)])
    has_site = np.array([[(e.site == k).any() for k in (1, 2, 3)] for e in encs], dtype=np.float32)
    return Batch(
        n_states=len(encs),
        crossings=np.array([e.crossings for e in encs]), c_star=np.asarray(c_stars, dtype=np.int64),
        numbers=np.stack([m0_numbers(e) for e in encs]), has_site=has_site,
        degree=plain("degree"), site=plain("site"), ones=plain("ones"),
        region_state=np.repeat(np.arange(len(encs)), nr),
        region=cat("region", roff), side=plain("side"), nxt=cat("nxt", doff), prv=cat("prv", doff),
        twin=cat("twin", doff), label=plain("label"), parity=plain("parity"),
        dart_state=np.repeat(np.arange(len(encs)), nd),
        kind=kind, a=np.concatenate([r[:, 1] for r in row_lists]) + shift_a,
        b=np.concatenate([r[:, 2] for r in row_lists]) + shift_b,
        row_state=np.repeat(np.arange(len(encs)), [len(r) for r in row_lists]),
        color=None if colors is None else np.concatenate([np.asarray(c, dtype=np.int64) for c in colors]))


def _onehot(x: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros((len(x), n), dtype=np.float32)
    out[np.arange(len(x)), x] = 1
    return out


def _degree_hot(deg: np.ndarray) -> np.ndarray:
    return _onehot(np.minimum(deg, DEGREES) - 1, DEGREES)


def dart_features(B: Batch) -> np.ndarray:
    """(D, DART_SIZE) float32: M2's input per dart."""
    own, across = B.region, B.region[B.twin]
    return np.concatenate([
        B.label[:, None].astype(np.float32), B.parity[:, None].astype(np.float32),
        _degree_hot(B.degree[own]), _onehot(B.site[own], SITES),
        _degree_hot(B.degree[across]), _onehot(B.site[across], SITES),
        (B.ones[own] / B.degree[own])[:, None].astype(np.float32)], 1)


COLOR_SIZE = 4


def color_features(B: Batch) -> np.ndarray:
    """(D, COLOR_SIZE) float32: M4's input per dart from the coloring, which
    only says which segments share a color: whether the next and the previous
    dart around its region have its color, the share of its diagram's darts
    with its color, and whether the coloring is constant."""
    S = int(B.dart_state.max()) + 1 if len(B.dart_state) else 0
    c = B.color
    key = B.dart_state * (int(c.max()) + 1) + c
    _, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    per_state = np.bincount(B.dart_state, minlength=S)
    classes = np.bincount(B.dart_state[np.unique(key, return_index=True)[1]], minlength=S)
    return np.stack([c == c[B.nxt], c == c[B.prv], counts[inv] / per_state[B.dart_state],
                     classes[B.dart_state] == 1], 1).astype(np.float32)


def m0_features(B: Batch) -> np.ndarray:
    """(M, M0_SIZE) float32: M0 sees the diagram's numbers and the move's kind and sign only."""
    sign = np.where(B.kind == 3, np.where(B.b == 0, 1.0, -1.0), 0.0).astype(np.float32)
    return np.concatenate([B.numbers[B.row_state], _onehot(B.kind, 5), sign[:, None]], 1)


def move_features(B: Batch) -> np.ndarray:
    """(M, MOVE_SIZE) float32: M1's local features of each move."""
    M = len(B.kind)
    dart_move = B.kind >= 3
    pair = B.kind == 4
    da = np.where(dart_move, B.a, 0)
    db = np.where(pair, B.b, 0)
    reg = np.where(dart_move, B.region[da], B.a)
    sign = np.where(B.kind == 3, np.where(B.b == 0, 1.0, -1.0), 0.0).astype(np.float32)

    def side_of(d, on):
        across = B.region[B.twin[d]]
        f = np.concatenate([B.label[d, None].astype(np.float32), B.parity[d, None].astype(np.float32),
                            _degree_hot(B.degree[across]), _onehot(B.site[across], SITES)], 1)
        return f * on[:, None]

    k = B.degree[reg]
    offset = (B.side[db] - B.side[da]) % k
    gap = np.stack([offset / k, offset == 1, offset == k - 1], 1).astype(np.float32) * pair[:, None]
    # around the move's region: the mean over its sides of the region across (sides, site) and the label
    across = B.region[B.twin]
    per_dart = np.concatenate([_degree_hot(B.degree[across]), _onehot(B.site[across], SITES),
                               B.label[:, None].astype(np.float32)], 1)
    around = np.zeros((len(B.degree), per_dart.shape[1]), dtype=np.float32)
    np.add.at(around, B.region, per_dart)
    around /= B.degree[:, None]
    out = np.concatenate([
        _onehot(B.kind, 5), sign[:, None],
        _degree_hot(k), (B.ones[reg] / k)[:, None].astype(np.float32), _onehot(B.site[reg], SITES),
        around[reg], side_of(da, dart_move), side_of(db, pair), gap,
        (B.crossings[B.row_state] / 10)[:, None].astype(np.float32), B.has_site[B.row_state]], 1)
    assert out.shape == (M, MOVE_SIZE)
    return out


# --------------------------------------------------------------------------
# self-test
# --------------------------------------------------------------------------

if __name__ == "__main__":
    import random
    import time
    from collections import Counter
    import exact_bfs as X
    from moves import legal_moves, _legal
    from untangle import tangle

    t0 = time.time()
    MINIMAL = {"3_1": [(1, 5, 2, 4), (3, 1, 4, 6), (5, 3, 6, 2)],
               "4_1": [(4, 2, 5, 1), (8, 6, 1, 5), (6, 3, 7, 4), (2, 7, 3, 8)],
               "6_2": [(1, 8, 2, 9), (3, 11, 4, 10), (5, 1, 6, 12), (7, 2, 8, 3), (9, 7, 10, 6), (11, 5, 12, 4)],
               "8_19": [(2, 14, 3, 13), (5, 11, 6, 10), (7, 15, 8, 14), (9, 5, 10, 4), (11, 7, 12, 6),
                        (12, 2, 13, 1), (15, 9, 16, 8), (16, 4, 1, 3)]}          # KnotInfo's pd_notation
    B_ = [(26, 8, 2, 9), (4, 12, 5, 10), (6, 25, 7, 1), (7, 2, 8, 3), (27, 4, 10, 3),
          (12, 6, 1, 5), (9, 25, 27, 26)]
    diagrams = [("kink", [(1, 1, 2, 2)]), ("B", B_)] + list(MINIMAL.items())
    for name, pd in MINIMAL.items():
        for k in range(6):
            diagrams.append((f"{name} tangled {k}", tangle(pd, 10 + 5 * k, random.Random(f"{name}:{k}")).end))
    g = X.explore(MINIMAL["3_1"], 6)
    diagrams += [(f"atlas 3_1 {i}", g.pd(i)) for i in random.Random(0).sample(range(1, g.n), 150)]

    rng = random.Random(1)
    n_moves = Counter()
    for name, pd in diagrams:
        G = region_graph(Diagram.from_pd(pd))
        enc = encode(pd, G)
        n, D = len(pd), enc.n_darts
        assert D == 4 * n and enc.n_regions == n + 2, name
        # the map: next and previous invert each other, twins pair darts of different regions
        assert (enc.nxt[enc.prv] == np.arange(D)).all() and (enc.prv[enc.nxt] == np.arange(D)).all(), name
        assert (enc.twin[enc.twin] == np.arange(D)).all() and (enc.twin != np.arange(D)).all(), name
        assert (enc.region[enc.twin] != enc.region).all(), name
        seg = np.concatenate(G.boundary)
        assert (seg[enc.twin] == seg).all(), name
        # numbered as exact_bfs.map_colors numbers darts
        _, dart = X.map_colors(G, 0)
        assert [list(range(s, s + k)) for s, k in zip(enc.start.tolist(), enc.degree.tolist())] == dart, name
        # the table is legal_moves exactly, and rows and move_of are inverse
        legal = _legal(G)
        assert legal == legal_moves(pd)
        R = rows(enc, legal)
        T = table(enc)
        assert len({tuple(r) for r in R.tolist()}) == len(legal) == len(T), name
        assert sorted(map(tuple, R.tolist())) == sorted(map(tuple, T.tolist())), name
        assert [move_of(enc, r) for r in R] == legal, name
        assert (T[:, 0] == 3).sum() == 8 * n and (T[:, 0] == 4).sum() == int((enc.degree * (enc.degree - 1)).sum())
        n_moves.update(KINDS[k] for k in T[:, 0])
        # features: shapes, and a relabeled or reversed copy gives the same multisets
        Bt = collate([enc], [0])
        assert dart_features(Bt).shape == (D, DART_SIZE) and m0_features(Bt).shape == (len(T), M0_SIZE)
        F = move_features(Bt)
        assert np.isfinite(F).all() and F.shape == (len(T), MOVE_SIZE)
        Q = X.relabeled(pd, rng)
        E = encode(Q)
        BQ = collate([E], [0])
        same = lambda a, b: sorted(map(tuple, a.round(6).tolist())) == sorted(map(tuple, b.round(6).tolist()))
        assert same(F, move_features(BQ)) and same(dart_features(Bt), dart_features(BQ)), name
        assert same(m0_features(Bt), m0_features(BQ)), name
    # a batch is its states, shifted: the features of a batch are the states' own, in order
    encs = [encode(pd) for _, pd in diagrams[:20]]
    whole = collate(encs, [0] * 20)
    parts = [collate([e], [0]) for e in encs]
    assert np.array_equal(move_features(whole), np.concatenate([move_features(p) for p in parts]))
    assert np.array_equal(dart_features(whole), np.concatenate([dart_features(p) for p in parts]))
    assert (whole.twin[whole.twin] == np.arange(len(whole.twin))).all()
    assert (whole.dart_state[whole.twin] == whole.dart_state).all()
    reg = np.where(whole.kind >= 3, whole.region[np.where(whole.kind >= 3, whole.a, 0)], whole.a)
    assert (whole.region_state[reg] == whole.row_state).all()
    assert (whole.dart_state[whole.b[whole.kind == 4]] == whole.row_state[whole.kind == 4]).all()
    try:
        encode([])
        raise AssertionError("encoded the crossingless unknot")
    except ValueError:
        pass

    # colorings (M4): the classes are the colors' equality, and the features don't change when an
    # automorphism of the quandle renames the colors, nor under relabeling; constant gives all ones
    from quandle import Quandle, find_colorings
    from moves import segment_coloring, edge_map
    colored = []
    for name, p, t in (("3_1", 3, -1), ("4_1", 5, -1), ("3_1", 7, 3)):     # (Z/7, 3): not involutory
        Qd = Quandle.alexander(p, t)
        D0 = Diagram.from_pd(MINIMAL[name])
        col = max((segment_coloring(D0, x) for x in find_colorings(D0, Qd)), key=lambda x: len(set(x.values())))
        assert len(set(col.values())) > 1, name
        for k in range(4):
            T_ = tangle(MINIMAL[name], 8 + 4 * k, random.Random(f"color:{name}:{k}"), col, Qd)
            colored.append((T_.end, T_.end_colors, p))
    for pd, col, p in colored:
        enc = encode(pd)
        cls = color_classes(enc, col)
        same_color = np.array([col[int(e)] for e in enc.edge])
        assert ((cls[:, None] == cls[None, :]) == (same_color[:, None] == same_color[None, :])).all()
        Bc = collate([enc], [0], colors=[cls])
        Fc = color_features(Bc)
        assert Fc.shape == (enc.n_darts, COLOR_SIZE) and Fc[:, 3].max() == 0     # not constant
        for a, b in ((2, 1), (p - 1, 3), (1, 1)):        # x -> a x + b, an automorphism of (Z/p, t)
            ren = {e: (a * x + b) % p for e, x in col.items()}
            assert np.array_equal(color_features(collate([enc], [0], colors=[color_classes(enc, ren)])), Fc)
        Q = X.relabeled(pd, rng)
        em = edge_map(pd, Q)
        E = encode(Q)
        BQ = collate([E], [0], colors=[color_classes(E, {em[e]: x for e, x in col.items()})])
        both = lambda B_: np.concatenate([dart_features(B_), color_features(B_)], 1)
        assert sorted(map(tuple, both(Bc).round(6).tolist())) == sorted(map(tuple, both(BQ).round(6).tolist()))
        const = color_features(collate([enc], [0], colors=[np.zeros(enc.n_darts, dtype=np.int64)]))
        assert (const == 1).all()
    encs = [encode(pd) for pd, _, _ in colored]
    cls = [color_classes(e, col) for e, (_, col, _) in zip(encs, colored)]
    whole = collate(encs, [0] * len(encs), colors=cls)
    assert np.array_equal(color_features(whole),
                          np.concatenate([color_features(collate([e], [0], colors=[c])) for e, c in zip(encs, cls)]))
    print(f"{len(colored)} colored tangles: color classes are equal colors, and their features don't change "
          f"under automorphisms of the quandle or relabeling; a batch's are its states'")
    print(f"{len(diagrams)} diagrams, {sum(n_moves.values())} moves {dict(n_moves)}: the table is "
          f"legal_moves exactly, rows and move_of invert each other, the map is consistent, and the "
          f"features don't change under relabeling and reversal")
    print(f"\nall self-test checks passed ({time.time() - t0:.1f}s)")
