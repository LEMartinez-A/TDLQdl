"""
regions.py

The region graph of a knot diagram: the dual of its projection, built from the
PD code because the PD code keeps the planar embedding.

    node  = region, a complementary face of the projection on S^2
    edge  = segment, i.e. a PD edge: the piece of strand between two
            consecutive crossings; it joins the regions on its two sides
    label = 0 if the segment is over at both of its crossings or under at both,
            1 if it is over at one and under at the other

Switching every crossing changes no label, so the labels can't tell a diagram
from its mirror. The sign of a reference crossing (crossing 0) is the one
extra bit that fixes this: it doesn't depend on the knot's orientation and it
flips under either mirror.

The labels show the simplifying Reidemeister moves locally:
    region with 1 side                                        -> R1 (a kink)
    region with 2 sides, both labels 0                         -> R2
    region with 3 sides, exactly one label 1, 3 distinct crossings -> R3
The distinct-crossings condition matters: a 0-0 bigon with a kink poking into
one of its tips is a 3-sided region with labels 0, 0, 1 that is not an R3
triangle. In every region the number of labels 1 has the parity of the number
of sides, since each corner has one over side and one under side; so a
monogon's label is always 1.

check_knotinfo.py validates all of this against spherogram on every KnotInfo
knot and on randomly tangled diagrams.
"""

from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from quandle import Diagram


@dataclass
class RegionGraph:
    n_regions: int
    segments: np.ndarray        # (n_seg,)    PD edge label of each segment, increasing
    edge_index: np.ndarray      # (2, n_seg)  the regions on the two sides of each segment
    label: np.ndarray           # (n_seg,)    0 = over-over or under-under, 1 = mixed
    boundary: List[np.ndarray]  # per region, its segments counterclockwise (region on the left)
    corners: List[np.ndarray]   # per region, the crossing where each boundary segment ends
    darts: List[np.ndarray]     # per region, (k, 2): the (crossing, slot) each boundary segment leaves from
    ref_crossing: int           # the reference crossing, always 0
    ref_sign: int               # its sign: independent of orientation, flips under mirror
    at_ref: np.ndarray          # (n_seg,)    1 for the segments that end at the reference crossing
    color: Optional[np.ndarray] = None   # (n_seg,) Fox coloring per segment, if one was given

    def degree(self) -> np.ndarray:
        return np.array([len(b) for b in self.boundary])


def region_graph(diagram: Diagram, colors: Optional[Dict[int, int]] = None) -> RegionGraph:
    """
    Trace the regions of a diagram built by Diagram.from_pd.

    A dart (X, s) leaves crossing X through slot s with the region on its left.
    Following its edge to the other end (Y, t) and leaving Y through slot t - 1,
    the previous slot counterclockwise, keeps the same region on the left, so
    the darts of a region list its boundary counterclockwise. Regions are
    numbered by their first dart, scanning crossings and then slots in order.

    In the PD convention slots 0, 2 are under and 1, 3 are over, so a segment
    whose ends sit at slots s and t has label (s + t) % 2.

    colors, a coloring per PD edge as moves.py carries it, goes on the
    segments: Fox colorings live on arcs, and an arc is a chain of segments.
    """
    pd = diagram.pd
    if pd is None:
        raise ValueError("the region graph needs a PD code; build the diagram with Diagram.from_pd")
    where: Dict[int, List[Tuple[int, int]]] = {}
    for ci, x in enumerate(pd):
        for slot, e in enumerate(x):
            where.setdefault(e, []).append((ci, slot))

    def other_end(dart):
        a, b = where[pd[dart[0]][dart[1]]]
        return b if a == dart else a

    region_of: Dict[Tuple[int, int], int] = {}
    faces, corners, darts = [], [], []
    for start in ((ci, s) for ci in range(len(pd)) for s in range(4)):
        if start in region_of:
            continue
        r = len(faces)
        edges, xs, ds = [], [], []
        dart = start
        while dart not in region_of:
            region_of[dart] = r
            edges.append(pd[dart[0]][dart[1]])
            ds.append(dart)
            y, t = other_end(dart)
            xs.append(y)
            dart = (y, (t - 1) % 4)
        faces.append(edges)
        corners.append(np.array(xs))
        darts.append(np.array(ds))

    segments = np.array(sorted(where))
    index = {e: k for k, e in enumerate(segments.tolist())}
    ends = [where[e] for e in segments.tolist()]
    edge_index = np.array([[region_of[a] for a, _ in ends],
                           [region_of[b] for _, b in ends]])
    label = np.array([(a[1] + b[1]) % 2 for a, b in ends])
    at_ref = np.array([int(a[0] == 0 or b[0] == 0) for a, b in ends])
    boundary = [np.array([index[e] for e in edges]) for edges in faces]
    color = None if colors is None else np.array([colors[e] for e in segments.tolist()])
    return RegionGraph(len(faces), segments, edge_index, label, boundary, corners, darts,
                       0, diagram.crossings[0][3], at_ref, color)


def least_rotation(seq) -> tuple:
    """A cyclic sequence up to rotation, as its least rotation."""
    seq = tuple(int(x) for x in seq)
    return min((seq[i:] + seq[:i] for i in range(len(seq))), default=seq)


def boundary_cycles(G: RegionGraph, regions: Optional[List[int]] = None,
                    clockwise: bool = False) -> Counter:
    """The boundaries of `regions` (default: all) as cyclic sequences of PD edge
    labels, counterclockwise unless clockwise=True. Region numbering drops out,
    so this compares region graphs of relabeled or mirrored diagrams."""
    regions = range(G.n_regions) if regions is None else regions
    step = -1 if clockwise else 1
    return Counter(least_rotation(G.segments[G.boundary[r]][::step]) for r in regions)


# --------------------------------------------------------------------------
# Reidemeister sites, read off the labels
# --------------------------------------------------------------------------

def r1_sites(G: RegionGraph) -> List[int]:
    """Monogons: each is a kink that R1 removes."""
    return [r for r, b in enumerate(G.boundary) if len(b) == 1]


def r2_sites(G: RegionGraph) -> List[int]:
    """Bigons with both labels 0: one strand over at both crossings, the other
    under at both, so R2 removes the pair."""
    return [r for r, b in enumerate(G.boundary) if len(b) == 2 and not G.label[b].any()]


def r3_sites(G: RegionGraph) -> List[int]:
    """Triangles with three distinct crossings and labels 0, 0, 1: one strand
    over at both its crossings, one under at both, one in the middle."""
    return [r for r, (b, x) in enumerate(zip(G.boundary, G.corners))
            if len(b) == 3 and G.label[b].sum() == 1 and len(set(x.tolist())) == 3]


def switch_crossings(diagram: Diagram) -> Diagram:
    """
    The mirror image in the same projection: every crossing switched. The new
    incoming under-edge is the old incoming over-edge, slot 3 at a positive
    crossing and slot 1 at a negative one, so (a, b, c, d) becomes (d, a, b, c)
    or (b, c, d, a). The cyclic order at each crossing, and so every region,
    is unchanged.
    """
    if diagram.pd is None:
        raise ValueError("switch_crossings needs a PD code; build the diagram with Diagram.from_pd")
    return Diagram.from_pd([(d, a, b, c) if sign == 1 else (b, c, d, a)
                            for (a, b, c, d), (_, _, _, sign) in zip(diagram.pd, diagram.crossings)])


# --------------------------------------------------------------------------
# self-test
# --------------------------------------------------------------------------

if __name__ == "__main__":
    # Expected values were cross-checked against spherogram's Link.faces(),
    # has_reidemeister_I_or_II and possible_type_III_moves when written.
    cases = {
        # name: (PD, sorted degrees, #R1, #R2, #R3)
        "3_1":   ([(1, 5, 2, 4), (3, 1, 4, 6), (5, 3, 6, 2)], [2, 2, 2, 3, 3], 0, 0, 0),
        "4_1":   ([(4, 2, 5, 1), (8, 6, 1, 5), (6, 3, 7, 4), (2, 7, 3, 8)],
                  [2, 2, 3, 3, 3, 3], 0, 0, 0),
        "kink":  ([(1, 1, 2, 2)], [1, 1, 2], 2, 0, 0),
        # 3_1 after one crossing-increasing R2 (spherogram backtrack, seed 0)
        "3_1+R2": ([(1, 7, 2, 6), (7, 3, 8, 2), (3, 1, 4, 10), (9, 5, 10, 4), (8, 5, 9, 6)],
                   [2, 2, 2, 3, 3, 4, 4], 0, 1, 1),
        # 3_1 after two R1 (backtrack), one kink inside the other's loop: the
        # inner kink pokes into the tip of a 0-0 bigon, making a triangle with
        # labels 0, 0, 1 that is not R3
        "3_1+R1": ([(1, 9, 2, 8), (9, 3, 10, 2), (7, 1, 8, 10), (6, 4, 7, 3), (5, 5, 6, 4)],
                   [1, 2, 2, 3, 3, 3, 6], 1, 0, 1),
        # KnotInfo's 8_19: minimal and non-alternating, with one R3 triangle
        "8_19":  ([(2, 14, 3, 13), (5, 11, 6, 10), (7, 15, 8, 14), (9, 5, 10, 4),
                   (11, 7, 12, 6), (12, 2, 13, 1), (15, 9, 16, 8), (16, 4, 1, 3)],
                  [2, 2, 2, 2, 3, 3, 4, 4, 5, 5], 0, 0, 1),
    }
    for name, (pd, degrees, n1, n2, n3) in cases.items():
        D = Diagram.from_pd(pd)
        G = region_graph(D)
        n = len(pd)
        deg = G.degree()
        assert G.n_regions == n + 2 and sorted(deg.tolist()) == degrees, (name, deg)
        assert G.edge_index.shape == (2, 2 * n) and sorted(G.segments.tolist()) == sorted({e for x in pd for e in x})
        # every segment sits between the two regions whose boundaries contain it
        for k, (r, s) in enumerate(G.edge_index.T):
            assert k in G.boundary[r] and k in G.boundary[s]
        # each boundary segment leaves from its dart, and arrives at its corner
        for b, x, ds in zip(G.boundary, G.corners, G.darts):
            assert [pd[X][s] for X, s in ds] == G.segments[b].tolist(), name
            assert np.array_equal(np.roll(ds[:, 0], -1), x), name
        # colors per PD edge go on the segments, in the same order
        colors = {e: (7 * e) % 5 for x in pd for e in x}
        assert [colors[e] for e in G.segments.tolist()] == region_graph(D, colors).color.tolist()
        assert G.color is None
        # parity: #labels 1 has the parity of the number of sides
        assert all(G.label[b].sum() % 2 == len(b) % 2 for b in G.boundary), name
        assert (len(r1_sites(G)), len(r2_sites(G)), len(r3_sites(G))) == (n1, n2, n3), name
        assert G.ref_sign == D.crossings[0][3] and G.at_ref.sum() == len(set(pd[0]))
        # mirror in the same projection: same regions and labels, the bit flips
        M = switch_crossings(D)
        H = region_graph(M)
        assert [x[3] for x in M.crossings] == [-x[3] for x in D.crossings], name
        assert boundary_cycles(H) == boundary_cycles(G), name
        assert dict(zip(H.segments.tolist(), H.label.tolist())) == dict(zip(G.segments.tolist(), G.label.tolist()))
        assert H.ref_sign == -G.ref_sign
        print(f"{name:7s} {G.n_regions} regions, degrees {sorted(deg.tolist())}, "
              f"labels 1: {int(G.label.sum())}/{2 * n}, sites R1/R2/R3: {n1}/{n2}/{n3}, ref_sign {G.ref_sign:+d}")

    # boundaries run counterclockwise: spherogram's Link.faces() reversed
    G = region_graph(Diagram.from_pd(cases["3_1"][0]))
    assert sorted(boundary_cycles(G)) == [(1, 3, 5), (1, 4), (2, 5), (2, 6, 4), (3, 6)]
    # the fake R3 triangle has a repeated crossing
    G = region_graph(Diagram.from_pd(cases["3_1+R1"][0]))
    fake = [r for r, b in enumerate(G.boundary) if len(b) == 3 and G.label[b].sum() == 1]
    assert len(fake) == 2 and len(r3_sites(G)) == 1

    # alternating diagrams have every label 1
    assert all(region_graph(Diagram.from_pd(cases[k][0])).label.all() for k in ("3_1", "4_1", "kink"))
    assert not region_graph(Diagram.from_pd(cases["8_19"][0])).label.all()
    # a hand-typed diagram has no planar embedding
    try:
        region_graph(Diagram.trefoil())
        raise AssertionError("region_graph accepted a diagram without a PD code")
    except ValueError:
        pass

    G = region_graph(Diagram.from_pd(cases["3_1+R2"][0]))
    print("\n3_1+R2 region graph:")
    print("segments (PD labels):", G.segments)
    print("edge_index (regions on each side):\n", G.edge_index)
    print("label:", G.label)
    print("boundaries (segment indices, counterclockwise):", [b.tolist() for b in G.boundary])
    print("R1/R2/R3 sites (regions):", r1_sites(G), r2_sites(G), r3_sites(G))
    print("\nall self-test checks passed")
