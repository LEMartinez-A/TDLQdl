"""
moves.py

Reidemeister moves on PD codes, carrying a quandle coloring along.

A move is addressed on the region graph of the current diagram (regions.py),
which is what a network sees. Side i of region r is the segment
boundary[r][i], seen from r.

    R1-  region             a monogon (r1_sites): delete the kink
    R2-  region             a 0-0 bigon (r2_sites): pull the two strands apart
    R3   region             a triangle (r3_sites): slide its strands across
    R1+  region, i, sign    a kink of that sign on side i, inside the region
    R2+  region, i, j       side i pushed over side j, across the region

A diagram with n crossings has 8n R1+ moves and sum k(k-1) R2+ moves over its
regions of k sides, the same as spherogram's reverse_type_I and
reverse_type_II. A segment never has the same region on both sides (a knot
diagram has no bridge), so sides i != j are always different segments.

undo(pd, move, new) gives the R1-, R2- or R3 that takes the result of an R1+,
R2+ or R3 back to pd exactly, so tangling a diagram with random moves also
records how to untangle it.

successors(pd, max_crossings) gives every legal move with its result at once,
building the region graph a single time, for searches (exact_bfs.py).

The empty PD [] is the crossingless unknot. R1- can reach it, and R1+ (with a
sign only) leaves it.

Labels are stable, so a sequence of moves stays readable: edges a move doesn't
touch keep their label, merged edges keep the smallest one, new edges take
max+1, max+2, ...; surviving crossings keep their order and new ones go at the
end, so crossing 0, and with it the mirror bit, changes only when deleted.

Colorings are Fox colorings per segment, {PD edge label: color}, for any
Quandle: at every crossing (a, b, c, d) the over-strand keeps its color,
b = d, and c = a * b at a positive crossing, c = a / b at a negative one.
Edges a move keeps keep their color, and the new ones follow from these rules.
The coloring of [] is the one color of its single edge.

check_moves.py validates all of this against spherogram and knot invariants.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from quandle import Diagram, Quandle
from regions import RegionGraph, region_graph, r1_sites, r2_sites, r3_sites

PD = List[Tuple[int, int, int, int]]
Coloring = Dict[int, int]


@dataclass(frozen=True)
class Move:
    kind: str          # "R1-", "R2-", "R3", "R1+" or "R2+"
    region: int = 0
    i: int = 0         # R1+, R2+: a side of the region
    j: int = 0         # R2+: the side that side i passes over
    sign: int = 0      # R1+: the sign of the new crossing

    def __str__(self) -> str:
        args = {"R1+": f"{self.region}, {self.i}, {self.sign:+d}",
                "R2+": f"{self.region}, {self.i} over {self.j}"}.get(self.kind, str(self.region))
        return f"{self.kind}({args})"


REMOVING, ADDING = ("R1-", "R2-"), ("R1+", "R2+")
CROSSING_CHANGE = {"R1-": -1, "R2-": -2, "R3": 0, "R1+": 1, "R2+": 2}


def legal_moves(pd: PD) -> List[Move]:
    """Every move the diagram admits, removing ones first."""
    if not pd:
        return [Move("R1+", sign=1), Move("R1+", sign=-1)]
    return _legal(region_graph(Diagram.from_pd(pd)))


def _legal(G: RegionGraph) -> List[Move]:
    """legal_moves, read off the region graph of a diagram with crossings."""
    moves = ([Move("R1-", r) for r in r1_sites(G)] + [Move("R2-", r) for r in r2_sites(G)]
             + [Move("R3", r) for r in r3_sites(G)])
    for r, b in enumerate(G.boundary):
        moves += [Move("R1+", r, i, sign=s) for i in range(len(b)) for s in (1, -1)]
        moves += [Move("R2+", r, i, j) for i in range(len(b)) for j in range(len(b)) if i != j]
    return moves


# --------------------------------------------------------------------------
# helpers on PD codes
# --------------------------------------------------------------------------

def _where(pd: PD) -> Dict[int, List[Tuple[int, int]]]:
    where: Dict[int, List[Tuple[int, int]]] = {}
    for ci, x in enumerate(pd):
        for s, e in enumerate(x):
            where.setdefault(e, []).append((ci, s))
    return where


def _outgoing(slot: int, sign: int) -> bool:
    """Whether the strand leaves a crossing of this sign through this slot:
    slot 2 always, and the over-strand runs d -> b (+1) or b -> d (-1)."""
    return slot == 2 or slot == (1 if sign == 1 else 3)


def _crossing(in_u: int, out_u: int, in_o: int, out_o: int, sign: int) -> Tuple[int, int, int, int]:
    """The PD tuple of a crossing from its under and over edges and its sign."""
    return (in_u, out_o, out_u, in_o) if sign == 1 else (in_u, in_o, out_u, out_o)


def _head(pd: PD, signs: List[int], where, dart) -> Tuple[Tuple[int, int], bool]:
    """The end of the dart's edge where the strand arrives, and whether the
    dart runs along the strand."""
    X, s = dart
    a, b = where[pd[X][s]]
    other = b if a == dart else a
    forward = _outgoing(s, signs[X])
    return (other if forward else dart), forward


def canonical(pd: PD) -> tuple:
    """
    The diagram on S^2 up to relabeling. For each crossing and each
    orientation of the knot, number the edges in walk order from the
    crossing's outgoing under-edge and sort the tuples; keep the least.
    Reversing the knot turns (a, b, c, d) into (c, d, a, b).
    """
    return canonical_numbering(pd)[0]


def canonical_numbering(pd: PD) -> Tuple[tuple, Dict[int, int]]:
    """
    canonical(pd), and the numbering {edge label: number} that gives it. Two
    PD codes with the same key are the same diagram, and edges with the same
    number correspond under an isomorphism, which may reverse the knot's
    orientation.
    """
    if not pd:
        return (), {}
    best, best_number = None, None
    for rev in (False, True):
        P = [tuple(x[2:]) + tuple(x[:2]) if rev else tuple(x) for x in pd]
        where = _where(P)
        for start in range(len(P)):
            number: Dict[int, int] = {}
            ci, s = start, 2
            while P[ci][s] not in number:
                e = P[ci][s]
                number[e] = len(number) + 1
                a, b = where[e]
                ci, t = b if a == (ci, s) else a
                s = (t + 2) % 4
            key = tuple(sorted(tuple(number[e] for e in x) for x in P))
            if best is None or key < best:
                best, best_number = key, number
    return best, best_number


def edge_map(source: PD, target: PD) -> Optional[Dict[int, int]]:
    """{edge of source: edge of target} for an isomorphism between two PD codes
    of the same diagram (up to relabeling and orientation), or None when they
    are different diagrams. With symmetries, one isomorphism among several."""
    (k1, n1), (k2, n2) = canonical_numbering(source), canonical_numbering(target)
    if k1 != k2:
        return None
    back = {v: e for e, v in n2.items()}
    return {e: back[v] for e, v in n1.items()}


# --------------------------------------------------------------------------
# colorings per segment
# --------------------------------------------------------------------------

def segment_coloring(diagram: Diagram, arc_coloring) -> Coloring:
    """A coloring of the arcs (as find_colorings gives it) per PD edge."""
    colors: Coloring = {}
    for (a, b, c, d), (a_in, a_over, a_out, _) in zip(diagram.pd, diagram.crossings):
        colors[a], colors[c] = int(arc_coloring[a_in]), int(arc_coloring[a_out])
        colors[b] = colors[d] = int(arc_coloring[a_over])
    return colors


def is_coloring(pd: PD, colors: Coloring, quandle: Quandle) -> bool:
    if not pd:
        return len(colors) == 1
    if set(colors) != {e for x in pd for e in x}:
        return False
    for (a, b, c, d), (_, _, _, sign) in zip(pd, Diagram.from_pd(pd).crossings):
        rule = quandle.op if sign == 1 else quandle.inv_op
        if colors[b] != colors[d] or colors[c] != rule(colors[a], colors[b]):
            return False
    return True


def _complete(pd: PD, signs: List[int], colors: Coloring, quandle: Quandle) -> Coloring:
    """Fill in the uncolored edges from the crossing rules, forwards and
    backwards, until nothing changes."""
    colors = dict(colors)
    changed = True
    while changed:
        changed = False
        for (a, b, c, d), sign in zip(pd, signs):
            for u, v in ((b, d), (d, b)):
                if u in colors and v not in colors:
                    colors[v] = colors[u]
                    changed = True
            if b not in colors:
                continue
            fwd, back = (quandle.op, quandle.inv_op) if sign == 1 else (quandle.inv_op, quandle.op)
            if a in colors and c not in colors:
                colors[c] = fwd(colors[a], colors[b])
                changed = True
            elif c in colors and a not in colors:
                colors[a] = back(colors[c], colors[b])
                changed = True
    if not is_coloring(pd, colors, quandle):
        raise ValueError("the coloring does not carry over; was it a coloring of the old diagram?")
    return colors


# --------------------------------------------------------------------------
# the moves
# --------------------------------------------------------------------------

def _delete(pd: PD, ids, colors: Optional[Coloring]):
    """R1- and R2-: delete the crossings, joining each strand straight through
    them (a with c, b with d). Every merged edge keeps its smallest label."""
    parent: Dict[int, int] = {}

    def find(e):
        while parent.get(e, e) != e:
            e = parent[e]
        return e

    for i in ids:
        a, b, c, d = pd[i]
        for p, q in ((a, c), (b, d)):
            p, q = find(p), find(q)
            if p != q:
                parent[max(p, q)] = min(p, q)
    new = [tuple(find(e) for e in x) for i, x in enumerate(pd) if i not in ids]
    if colors is None:
        return new, None
    if not new:
        return new, {find(pd[0][0]): colors[pd[0][0]]}
    # a merged edge takes the color of its pieces that still reach a crossing
    out: Coloring = {}
    for x, y in zip((x for i, x in enumerate(pd) if i not in ids), new):
        for e, f in zip(x, y):
            if out.setdefault(f, colors[e]) != colors[e]:
                raise ValueError("the coloring does not carry over; was it a coloring of the old diagram?")
    return new, out


def _add_kink(pd: PD, signs, where, dart, sign: int, top: int):
    """R1+: the dart's edge e becomes e -> K -> loop -> K -> e_b, with the loop
    on the dart's left, which is the strand's left when the dart runs along
    it. With the loop on the left the strand passes under first at a positive
    crossing, and over first at a negative one; on the right, the reverse."""
    e = pd[dart[0]][dart[1]]
    (Y, t), forward = _head(pd, signs, where, dart)
    loop, e_b = top + 1, top + 2
    new = [list(x) for x in pd]
    new[Y][t] = e_b
    if forward == (sign == 1):
        kink = _crossing(e, loop, loop, e_b, sign)
    else:
        kink = _crossing(loop, e_b, e, loop, sign)
    return [tuple(x) for x in new] + [kink], {loop: e, e_b: e}


def _add_bigon(pd: PD, signs, where, over_dart, under_dart, top: int):
    """
    R2+: a finger of the over-dart's edge pushed across the region and over
    the under-dart's edge. Each edge e splits into e -> m -> e_b, and the new
    crossings P, Q go at the end.

    Draw the region between the two darts, the over-dart on top running right
    to left and the under-dart below it running left to right (each has the
    region on its left). The finger goes down at P, on the right, and back up
    at Q. So the over-dart meets P first and the under-dart meets Q first;
    a strand running against its dart meets them in the other order. At P the
    finger heads down over a strand heading right, a positive crossing when
    both darts run along their strands, so sign(P) = d1 * d2 = -sign(Q).
    """
    n = len(pd)
    P, Q = n, n + 1
    new = [list(x) for x in pd]
    strands = []
    for dart, (m, e_b) in ((over_dart, (top + 1, top + 2)), (under_dart, (top + 3, top + 4))):
        (Y, t), forward = _head(pd, signs, where, dart)
        new[Y][t] = e_b
        strands.append((pd[dart[0]][dart[1]], m, e_b, 1 if forward else -1))
    (e1, m1, b1, d1), (e2, m2, b2, d2) = strands
    if e1 == e2:
        raise ValueError("R2+ needs two different segments")
    first1, first2 = (P if d1 == 1 else Q), (Q if d2 == 1 else P)
    sign = {P: d1 * d2, Q: -d1 * d2}
    for C in (P, Q):
        in_o, out_o = (e1, m1) if C == first1 else (m1, b1)
        in_u, out_u = (e2, m2) if C == first2 else (m2, b2)
        new.append(_crossing(in_u, out_u, in_o, out_o, sign[C]))
    # the over-strand keeps its color; the under-strand's ends keep theirs
    return [tuple(x) for x in new], {m1: e1, b1: e1, b2: e2}


def _slide(pd: PD, signs, where, darts):
    """
    R3: every crossing keeps its index, its sign and which strand is over;
    each of the three strands now meets its two crossings in the reverse
    order. For the side m from P (slot sp) to Q (slot sq), the edge that came
    into P now comes into Q, m runs from Q to P, and the edge that left Q now
    leaves P. Slots keep their roles, so the tuples stay in PD convention.
    """
    new = [list(x) for x in pd]
    for dart in darts:
        m = pd[dart[0]][dart[1]]
        head, _ = _head(pd, signs, where, dart)
        a, b = where[m]
        (P, sp), (Q, sq) = (b if a == head else a), head
        new[Q][sq], new[Q][(sq + 2) % 4] = pd[P][(sp + 2) % 4], m
        new[P][(sp + 2) % 4], new[P][sp] = m, pd[Q][(sq + 2) % 4]
    return [tuple(x) for x in new]


def apply(pd: PD, move: Move, colors: Optional[Coloring] = None,
          quandle: Optional[Quandle] = None) -> Tuple[PD, Optional[Coloring]]:
    """
    Apply a move to a PD code, and carry a coloring per PD edge along when one
    is given (with its quandle). Returns the new PD code and coloring. Raises
    ValueError when the move doesn't apply to this diagram.
    """
    pd = [tuple(int(e) for e in x) for x in pd]
    if colors is not None and quandle is None:
        raise ValueError("carrying a coloring needs its quandle")
    if move.sign not in ((1, -1) if move.kind == "R1+" else (0,)):
        raise ValueError(f"{move}: R1+ takes sign +1 or -1, other moves none")
    if not pd:
        if move.kind != "R1+":
            raise ValueError("the crossingless unknot only admits R1+")
        e = next(iter(colors)) if colors else 1
        kink = (e, e, e + 1, e + 1) if move.sign == 1 else (e, e + 1, e + 1, e)
        return [kink], None if colors is None else {e: colors[e], e + 1: colors[e]}

    D = Diagram.from_pd(pd)
    G = region_graph(D)
    if not 0 <= move.region < G.n_regions:
        raise ValueError(f"{move}: no region {move.region}")
    sites = {"R1-": r1_sites, "R2-": r2_sites, "R3": r3_sites}
    if move.kind in sites and move.region not in sites[move.kind](G):
        raise ValueError(f"{move}: region {move.region} is not an {move.kind} site")
    if move.kind in REMOVING:
        return _delete(pd, sorted(set(G.corners[move.region].tolist())), colors)
    if move.kind in ADDING:
        k = len(G.darts[move.region])
        if not (0 <= move.i < k and (move.kind == "R1+" or (0 <= move.j < k and move.i != move.j))):
            raise ValueError(f"{move}: region {move.region} has sides 0..{k - 1}")
    elif move.kind != "R3":
        raise ValueError(f"unknown move {move.kind}")

    new, inherit, stale = _result(pd, D, G, [x[3] for x in D.crossings], _where(pd), move)
    if colors is None:
        return new, None
    known = {e: k for e, k in colors.items() if e not in stale}
    known.update({e: colors[f] for e, f in inherit.items()})
    return new, _complete(new, [x[3] for x in Diagram.from_pd(new).crossings], known, quandle)


def _result(pd: PD, D: Diagram, G: RegionGraph, signs, where, move: Move):
    """
    The core of apply, for a move already known to apply to the diagram D of
    pd, with region graph G, crossing signs and _where(pd): the new PD code,
    the new edges whose color comes from an old edge {new: old}, and the old
    edges whose color goes stale. R1- and R2- return no color information, as
    _delete carries colorings itself.
    """
    if move.kind in REMOVING:
        return _delete(pd, sorted(set(G.corners[move.region].tolist())), None)[0], None, None
    darts = [tuple(int(v) for v in dart) for dart in G.darts[move.region]]
    top = max(max(x) for x in pd)
    if move.kind == "R3":
        # the triangle's sides change color; everything else keeps its own
        return _slide(pd, signs, where, darts), {}, set(G.segments[G.boundary[move.region]].tolist())
    if move.kind == "R1+":
        new, inherit = _add_kink(pd, signs, where, darts[move.i], move.sign, top)
    else:
        new, inherit = _add_bigon(pd, signs, where, darts[move.i], darts[move.j], top)
    return new, inherit, set()


def carry(pd: PD, D: Diagram, G: RegionGraph, signs, where, move: Move, colors: Coloring,
          quandle: Quandle) -> Tuple[PD, Coloring]:
    """apply(pd, move, colors, quandle) for a move already known to apply, with
    the pieces _result takes, so a search carries a coloring without
    rebuilding the parent's region graph. Same result as apply."""
    if move.kind in REMOVING:
        return _delete(pd, sorted(set(G.corners[move.region].tolist())), colors)
    new, inherit, stale = _result(pd, D, G, signs, where, move)
    known = {e: k for e, k in colors.items() if e not in stale}
    known.update({e: colors[f] for e, f in inherit.items()})
    return new, _complete(new, [x[3] for x in Diagram.from_pd(new).crossings], known, quandle)


def successors(pd: PD, max_crossings: Optional[int] = None) -> List[Tuple[Move, PD]]:
    """
    Every legal move with the PD code it gives, [(move, apply(pd, move)[0])]
    in legal_moves order, leaving out the moves whose result would have more
    than max_crossings crossings. The region graph is built once, not once per
    move as apply does, which is what makes breadth-first searches affordable.
    """
    pd = [tuple(int(e) for e in x) for x in pd]
    fits = lambda m: max_crossings is None or len(pd) + CROSSING_CHANGE[m.kind] <= max_crossings
    if not pd:
        return [(m, apply(pd, m)[0]) for m in legal_moves(pd) if fits(m)]
    D = Diagram.from_pd(pd)
    G = region_graph(D)
    signs, where = [x[3] for x in D.crossings], _where(pd)
    return [(m, _result(pd, D, G, signs, where, m)[0]) for m in _legal(G) if fits(m)]


def undo(pd: PD, move: Move, new: PD) -> Move:
    """
    The move that takes new = apply(pd, move)[0] back to pd, PD code and
    coloring included, for R1+, R2+ and R3: the R1- on the new kink's loop,
    the R2- on the bigon between the two new middle edges, or the R3 on the
    triangle with the same three sides. (Undoing R1- or R2- means choosing
    among R1+ or R2+ moves, so it isn't offered.)
    """
    H = region_graph(Diagram.from_pd(new))
    if not pd:
        if move.kind != "R1+":
            raise ValueError("the crossingless unknot only admits R1+")
        return Move("R1-", r1_sites(H)[0])
    top = max(max(x) for x in pd)
    if move.kind == "R1+":
        kind, sides = "R1-", {top + 1}
    elif move.kind == "R2+":
        kind, sides = "R2-", {top + 1, top + 3}
    elif move.kind == "R3":
        G = region_graph(Diagram.from_pd(pd))
        kind, sides = "R3", set(G.segments[G.boundary[move.region]].tolist())
    else:
        raise ValueError(f"{move.kind} is undone by choosing an R1+ or R2+ move")
    sites = {"R1-": r1_sites, "R2-": r2_sites, "R3": r3_sites}[kind](H)
    hits = [r for r in sites if set(H.segments[H.boundary[r]].tolist()) == sides]
    if len(hits) != 1:
        raise ValueError(f"{move} did not leave one {kind} site with sides {sorted(sides)}")
    return Move(kind, hits[0])


# --------------------------------------------------------------------------
# self-test
# --------------------------------------------------------------------------

if __name__ == "__main__":
    from quandle import find_colorings

    # The counts of distinct results (up to relabeling) were cross-checked
    # against spherogram's reverse_type_I, reverse_type_II, reidemeister_III
    # and reidemeister_I when written; check_moves.py repeats that check.
    cases = {
        # name: (PD, distinct results of R1-, R2-, R3, R1+, R2+)
        "3_1":    ([(1, 5, 2, 4), (3, 1, 4, 6), (5, 3, 6, 2)], (0, 0, 0, 4, 3)),
        "4_1":    ([(4, 2, 5, 1), (8, 6, 1, 5), (6, 3, 7, 4), (2, 7, 3, 8)], (0, 0, 0, 16, 10)),
        "kink":   ([(1, 1, 2, 2)], (1, 0, 0, 4, 1)),
        "3_1+R2": ([(1, 7, 2, 6), (7, 3, 8, 2), (3, 1, 4, 10), (9, 5, 10, 4), (8, 5, 9, 6)],
                   (0, 1, 1, 40, 31)),
        "3_1+R1": ([(1, 9, 2, 8), (9, 3, 10, 2), (7, 1, 8, 10), (6, 4, 7, 3), (5, 5, 6, 4)],
                   (1, 0, 1, 39, 43)),
        "8_19":   ([(2, 14, 3, 13), (5, 11, 6, 10), (7, 15, 8, 14), (9, 5, 10, 4),
                    (11, 7, 12, 6), (12, 2, 13, 1), (15, 9, 16, 8), (16, 4, 1, 3)],
                   (0, 0, 1, 64, 68)),
    }
    # (Z/7, t=3) colors the trefoil non-trivially and is not involutory, so
    # it tells x * y from x / y; on a constant coloring the two agree
    quandles = {"Z/3": Quandle.dihedral(3), "(Z/7, t=3)": Quandle.alexander(7, 3)}

    def placed_as_asked(pd, m, new) -> bool:
        """R1+: the new crossing has the sign asked, and its loop's outer side is
        what is left of the region, so it holds all the region's old sides.
        R2+: the new crossings have side i's pieces over and side j's under."""
        G = region_graph(Diagram.from_pd(pd))
        top, sides = max(max(x) for x in pd), G.segments[G.boundary[m.region]]
        if m.kind == "R1+":
            H = region_graph(Diagram.from_pd(new))
            k = H.segments.tolist().index(top + 1)
            outer = [r for r in H.edge_index[:, k].tolist() if len(H.boundary[r]) > 1]
            return (Diagram.from_pd(new).crossings[-1][3] == m.sign and len(outer) == 1
                    and set(sides.tolist()) <= set(H.segments[H.boundary[outer[0]]].tolist()))
        if m.kind == "R2+":
            over, under = {int(sides[m.i]), top + 1, top + 2}, {int(sides[m.j]), top + 3, top + 4}
            return all({x[1], x[3]} <= over and {x[0], x[2]} <= under for x in new[-2:])
        return True

    for name, (pd, expected) in cases.items():
        D = Diagram.from_pd(pd)
        n = len(pd)
        moves = legal_moves(pd)
        assert sum(m.kind == "R1+" for m in moves) == 8 * n
        colorings = {q: [segment_coloring(D, c) for c in find_colorings(D, Q)]
                     for q, Q in quandles.items() if Q.n ** D.n_arcs <= 200_000}
        results = {kind: set() for kind in CROSSING_CHANGE}
        for m in moves:
            new, _ = apply(pd, m)
            results[m.kind].add(canonical(new))
            assert len(new) == n + CROSSING_CHANGE[m.kind], (name, m)
            assert placed_as_asked(pd, m, new), (name, m)
            if new:
                N = Diagram.from_pd(new)
                H = region_graph(N)
                assert H.n_regions == len(new) + 2, (name, m)
                assert all(H.label[b].sum() % 2 == len(b) % 2 for b in H.boundary), (name, m)
            # each coloring carries over to a coloring, and different ones stay different
            for q, cs in colorings.items():
                Q = quandles[q]
                images = [apply(pd, m, c, Q)[1] for c in cs]
                assert all(is_coloring(new, c, Q) for c in images), (name, m, q)
                assert len({tuple(sorted(c.items())) for c in images}) == len(images), (name, m, q)
                if new and Q.n ** N.n_arcs <= 20_000:
                    assert len(find_colorings(N, Q)) == len(images), (name, m, q)
            # the inverse move gives back the same PD code and coloring, labels included
            if m.kind in ("R1+", "R2+", "R3"):
                c = max(colorings["Z/3"], key=lambda c: len(set(c.values())))
                new, carried = apply(pd, m, c, quandles["Z/3"])
                assert apply(new, undo(pd, m, new), carried, quandles["Z/3"]) == (pd, c), (name, m)
        counts = tuple(len(results[k]) for k in ("R1-", "R2-", "R3", "R1+", "R2+"))
        assert counts == expected, (name, counts)
        # successors gives the same results as apply, move by move, and its cap
        # leaves out exactly the moves that would go over it
        everything = successors(pd)
        assert everything == [(m, apply(pd, m)[0]) for m in moves], name
        for cap in (n - 1, n, n + 1):
            assert successors(pd, cap) == [(m, q) for m, q in everything if len(q) <= cap], (name, cap)
        # carry gives apply's PD code and coloring, move by move, for every coloring
        aux = (D, region_graph(D), [x[3] for x in D.crossings], _where(pd))
        for q, cs in colorings.items():
            for c in cs[:4]:
                for m in moves:
                    assert carry(pd, *aux, m, c, quandles[q]) == apply(pd, m, c, quandles[q]), (name, q, m)
        print(f"{name:7s} {len(moves):3d} moves, distinct results R1-/R2-/R3/R1+/R2+: "
              f"{'/'.join(map(str, counts))}; colorings carried over: "
              f"{', '.join(f'{len(c)} for {q}' for q, c in colorings.items())}")

    # edge_map: an isomorphism onto a relabeled, shuffled and maybe reversed copy
    import random
    rng = random.Random(0)
    flip = lambda P: {(c, d, a, b) for a, b, c, d in P}
    for name, (pd, _) in cases.items():
        for _ in range(5):
            edges = sorted({e for x in pd for e in x})
            new = dict(zip(edges, rng.sample(range(100), len(edges))))
            other = [tuple(new[e] for e in x) for x in pd]
            if rng.random() < .5:
                other = list(flip(other))
            rng.shuffle(other)
            m = edge_map(pd, other)
            image = {tuple(m[e] for e in x) for x in pd}
            assert m is not None and image in (set(other), flip(other)), name
            assert sorted(m.values()) == sorted({e for x in other for e in x}), name
    assert edge_map(cases["3_1"][0], cases["4_1"][0]) is None
    assert edge_map([], []) == {}

    # the kink unwinds to the crossingless unknot, and the unknot winds back up
    kink = cases["kink"][0]
    assert apply(kink, Move("R1-", r1_sites(region_graph(Diagram.from_pd(kink)))[0])) == ([], None)
    assert apply([], Move("R1+", sign=1), {1: 2}, quandles["Z/3"]) == ([(1, 1, 2, 2)], {1: 2, 2: 2})
    for m in legal_moves([]):
        new = apply([], m)[0]
        assert Diagram.from_pd(new).crossings[0][3] == m.sign and apply(new, undo([], m, new))[0] == []
    assert successors([]) == [(m, apply([], m)[0]) for m in legal_moves([])] and successors([], 0) == []

    # the tangled trefoils simplify back to the trefoil's diagram
    def simplify(pd):
        trace = []
        while True:
            removing = [m for m in legal_moves(pd) if m.kind in REMOVING]
            if not removing:
                return pd, trace
            pd = apply(pd, removing[0])[0]
            trace.append(removing[0])

    for name in ("3_1+R2", "3_1+R1"):
        end, trace = simplify(cases[name][0])
        assert canonical(end) == canonical(cases["3_1"][0]), name
        print(f"{name} simplifies to 3_1 by {' '.join(map(str, trace))}")

    # a move that doesn't apply is refused
    for pd, m in ((cases["3_1"][0], Move("R1-", 0)), (cases["3_1"][0], Move("R2+", 0, 1, 1)),
                  (cases["3_1"][0], Move("R1+", 0, 0, sign=0)), ([], Move("R2-", 0))):
        try:
            apply(pd, m)
            raise AssertionError(f"{m} was accepted")
        except ValueError:
            pass

    print("\nall self-test checks passed")
