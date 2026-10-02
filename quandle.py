"""
quandle.py

Represent knot diagrams as heterogeneous graphs (arc-nodes + crossing-nodes)
carrying quandle-coloring data as node/edge features, suitable as input to a
GNN (PyTorch Geometric HeteroData, DGL heterograph, or a plain message-passing
loop over the returned arrays).
 
Design
------
Arc = maximal strand segment between two undercrossings (a Wirtinger generator).
Crossing = a relation  out = in *^eps over,  eps = sign of crossing.
 
Graph:
    node type 'arc'      : one node per arc
    node type 'crossing' : one node per crossing
    edges ('arc','role','crossing') for role in {in, over, out}, both directions
    crossing.sign in {+1,-1} is a crossing-node feature
    the role of each incident edge is a categorical edge feature
 
Coloring:
    A quandle X is given as a Cayley table Q (n x n int array), Q[x,y] = x*y.
    A coloring is a function arcs -> X satisfying, at every crossing,
        color[out] = Q[color[in], color[over]]        if sign = +1
        color[out] = Qinv[color[in], color[over]]     if sign = -1
    (Qinv[x,y] is defined by Q[Qinv[x,y], y] = x, i.e. right-division by y.)
 
This module gives you:
    Quandle            - Cayley-table quandle with alexander()/dihedral() constructors
    Diagram            - crossings as (in_arc, over_arc, out_arc, sign) tuples;
                         Diagram.from_pd builds one from a PD code
    find_colorings     - brute-force enumeration of Col_X(D)
    build_hetero_graph - turn (Diagram, Quandle, coloring) into feature arrays;
                         this arc-crossing graph is kept as a baseline for the
                         region graph in regions.py
    reflection_embed   - map a Z/n (dihedral quandle) coloring to affine reflection
                         matrices, so the quandle operation becomes conjugation
"""
 
from __future__ import annotations
from dataclasses import dataclass, field
from itertools import product
from typing import List, Tuple, Dict, Optional
import numpy as np
 
 
# --------------------------------------------------------------------------
# Quandle
# --------------------------------------------------------------------------
 
@dataclass
class Quandle:
    table: np.ndarray  # (n, n) int array, table[x, y] = x * y
 
    @property
    def n(self) -> int:
        return self.table.shape[0]
 
    def op(self, x: int, y: int) -> int:
        return int(self.table[x, y])
 
    def inv_op(self, x: int, y: int) -> int:
        """Solve for z such that z * y = x  (right-division by y)."""
        col = self.table[:, y]
        hits = np.where(col == x)[0]
        if len(hits) == 0:
            raise ValueError(f"no z with z*{y}={x} in this quandle")
        return int(hits[0])
 
    @staticmethod
    def alexander(n: int, t: int) -> "Quandle":
        """Alexander quandle Z/n with x*y = t*x + (1-t)*y mod n.
        t = -1 gives the classical dihedral / Fox n-coloring quandle."""
        xs = np.arange(n).reshape(-1, 1)
        ys = np.arange(n).reshape(1, -1)
        table = (t * xs + (1 - t) * ys) % n
        return Quandle(table.astype(int))
 
    @staticmethod
    def dihedral(n: int) -> "Quandle":
        return Quandle.alexander(n, t=-1)
 
    def is_quandle(self) -> bool:
        n = self.n
        # idempotency: x*x = x
        if not all(self.op(x, x) == x for x in range(n)):
            return False
        # right-invertibility: for all x,y exists unique z with z*y=x
        for y in range(n):
            col = self.table[:, y]
            if sorted(col.tolist()) != list(range(n)):
                return False
        # self-distributivity: (x*y)*z = (x*z)*(y*z)
        for x, y, z in product(range(n), repeat=3):
            if self.op(self.op(x, y), z) != self.op(self.op(x, z), self.op(y, z)):
                return False
        return True
 
 
# --------------------------------------------------------------------------
# Diagram
# --------------------------------------------------------------------------
 
@dataclass
class Diagram:
    n_arcs: int
    # each crossing: (in_arc, over_arc, out_arc, sign)
    crossings: List[Tuple[int, int, int, int]]
    # PD code this diagram was built from, if any; it keeps the planar embedding
    pd: Optional[List[Tuple[int, int, int, int]]] = None

    @staticmethod
    def trefoil() -> "Diagram":
        # standard 3-crossing diagram, arcs 0,1,2, all positive crossings
        # relation at each crossing: out = in * over  (dihedral: 2*over - in)
        return Diagram(
            n_arcs=3,
            crossings=[
                (0, 1, 2, 1),
                (1, 2, 0, 1),
                (2, 0, 1, 1),
            ],
        )

    @staticmethod
    def from_pd(pd) -> "Diagram":
        """
        Build a knot diagram from a PD code in the KnotInfo / KnotAtlas /
        spherogram convention: crossing (a, b, c, d) lists its four edge labels
        counterclockwise starting from the incoming under-edge a, so c is the
        outgoing under-edge and b, d lie on the over-strand. Every edge label
        appears exactly twice. Knots only (one component).

        Crossing i keeps index i. Arc k is the k-th arc met walking the knot
        from the outgoing under-edge of crossing 0. The sign is +1 when the
        over-strand runs d -> b and -1 when it runs b -> d, which is
        spherogram's Crossing.sign. At a +1 crossing the under-strand passes
        from the right of the over-strand to its left, and out = in * over.

        check_knotinfo.py validates this against every KnotInfo knot.
        """
        pd = [tuple(int(e) for e in x) for x in pd]
        if not pd or any(len(x) != 4 for x in pd):
            raise ValueError("a PD code needs at least one crossing of 4 edge labels")
        where: Dict[int, List[Tuple[int, int]]] = {}
        for ci, x in enumerate(pd):
            for slot, e in enumerate(x):
                where.setdefault(e, []).append((ci, slot))
        if any(len(v) != 2 for v in where.values()):
            raise ValueError("each PD edge label must appear exactly twice")

        # walk the knot, entering crossing 0 along its incoming under-edge;
        # each step leaves the current crossing through the opposite slot
        arc_of: Dict[int, int] = {}
        over_in: Dict[int, int] = {}      # crossing -> slot where the over-strand enters
        n_arcs = 0
        ci, slot = 0, 0
        for _ in range(2 * len(pd)):
            if slot == 2:
                raise ValueError(f"edge enters crossing {ci} at its outgoing under-slot")
            if slot == 0:                   # passing under starts a new arc
                n_arcs += 1
            else:
                over_in[ci] = slot
            out_slot = (slot + 2) % 4
            e = pd[ci][out_slot]
            arc_of[e] = n_arcs - 1
            a, b = where[e]
            ci, slot = b if a == (ci, out_slot) else a
        if (ci, slot) != (0, 0) or len(arc_of) != len(where):
            raise ValueError("PD code is not a single closed component")

        crossings = [(arc_of[a], arc_of[b], arc_of[c], 1 if over_in[ci] == 3 else -1)
                     for ci, (a, b, c, d) in enumerate(pd)]
        return Diagram(n_arcs, crossings, pd)

 
# --------------------------------------------------------------------------
# Colorings
# --------------------------------------------------------------------------
 
def check_coloring(diagram: Diagram, quandle: Quandle, coloring: np.ndarray) -> bool:
    for (a_in, a_over, a_out, sign) in diagram.crossings:
        x, y = int(coloring[a_in]), int(coloring[a_over])
        pred = quandle.op(x, y) if sign == 1 else quandle.inv_op(x, y)
        if pred != int(coloring[a_out]):
            return False
    return True
 
 
def find_colorings(diagram: Diagram, quandle: Quandle,
                    max_enum: int = 200_000) -> List[np.ndarray]:
    """Brute-force enumeration of Col_X(D). Fine for small n / few arcs;
    for larger cases replace with a constraint-propagation solve."""
    n = quandle.n
    total = n ** diagram.n_arcs
    if total > max_enum:
        raise ValueError(
            f"n_arcs={diagram.n_arcs}, |X|={n}: {total} candidates exceeds "
            f"max_enum={max_enum}. Use a linear (Alexander) solver instead."
        )
    colorings = []
    for combo in product(range(n), repeat=diagram.n_arcs):
        coloring = np.array(combo)
        if check_coloring(diagram, quandle, coloring):
            colorings.append(coloring)
    return colorings
 
 
# --------------------------------------------------------------------------
# Heterogeneous graph construction (feature arrays, framework-agnostic)
# --------------------------------------------------------------------------
 
@dataclass
class HeteroGraph:
    arc_x: np.ndarray            # (n_arcs, n)         one-hot coloring per arc
    crossing_x: np.ndarray       # (n_crossings, 1)    sign feature
    edge_index_a2c: np.ndarray   # (2, n_edges)         arc -> crossing
    edge_index_c2a: np.ndarray   # (2, n_edges)         crossing -> arc
    edge_attr: np.ndarray        # (n_edges, 4)         one-hot role {in,over,out} + sign
 
 
ROLE_IN, ROLE_OVER, ROLE_OUT = 0, 1, 2
 
 
def build_hetero_graph(diagram: Diagram, quandle: Quandle,
                        coloring: np.ndarray) -> HeteroGraph:
    n = quandle.n
    arc_x = np.eye(n)[coloring]                      # (n_arcs, n) one-hot
    crossing_x = np.array([[c[3]] for c in diagram.crossings], dtype=float)
 
    src_a, dst_c, roles = [], [], []
    for ci, (a_in, a_over, a_out, sign) in enumerate(diagram.crossings):
        for arc, role in [(a_in, ROLE_IN), (a_over, ROLE_OVER), (a_out, ROLE_OUT)]:
            src_a.append(arc)
            dst_c.append(ci)
            roles.append(role)
 
    edge_index_a2c = np.array([src_a, dst_c])
    edge_index_c2a = np.array([dst_c, src_a])
 
    n_edges = len(roles)
    edge_attr = np.zeros((n_edges, 4))
    for i, role in enumerate(roles):
        edge_attr[i, role] = 1.0
        ci = dst_c[i]
        edge_attr[i, 3] = diagram.crossings[ci][3]   # sign, shared feature
 
    return HeteroGraph(arc_x, crossing_x, edge_index_a2c, edge_index_c2a, edge_attr)
 
 
def to_pyg_hetero_data_snippet() -> str:
    """Not executed here (torch_geometric not required by this module) --
    shows how to lift a HeteroGraph into a PyG HeteroData object."""
    return '''
from torch_geometric.data import HeteroData
import torch
 
def to_pyg(hg: HeteroGraph) -> HeteroData:
    data = HeteroData()
    data['arc'].x = torch.tensor(hg.arc_x, dtype=torch.float)
    data['crossing'].x = torch.tensor(hg.crossing_x, dtype=torch.float)
    data['arc', 'role', 'crossing'].edge_index = torch.tensor(hg.edge_index_a2c, dtype=torch.long)
    data['arc', 'role', 'crossing'].edge_attr = torch.tensor(hg.edge_attr, dtype=torch.float)
    data['crossing', 'rev_role', 'arc'].edge_index = torch.tensor(hg.edge_index_c2a, dtype=torch.long)
    data['crossing', 'rev_role', 'arc'].edge_attr = torch.tensor(hg.edge_attr, dtype=torch.float)
    return data
'''
 
 
# --------------------------------------------------------------------------
# Reflection embedding (conjugation quandle view)
# --------------------------------------------------------------------------

def reflection_embed(coloring: np.ndarray, n: int) -> np.ndarray:
    """
    Map a dihedral-quandle (Z/n, t=-1) coloring to the affine reflections
        R_k = [[-1, k], [0, 1]]   (x -> k - x, acting on (x, 1)^T over Z/n)
    Since R_b R_a R_b^{-1} = R_{2b-a}, the dihedral operation a*b = 2b - a
    becomes conjugation, so a valid coloring satisfies the Wirtinger relations
    as matrices. Returns an (n_arcs, 2, 2) int array reduced mod n; flatten to
    (n_arcs, 4) as a node-feature block if you want matrix coordinates rather
    than a categorical label.

    These have det -1, so they are not in SL_2. (The old parabolic_embed used
    P_k = [[1,0],[k,1]], which all commute, so conjugation did nothing.) For
    the parabolic SL_2 view use parabolic.parabolic_operation.
    """
    mats = np.zeros((len(coloring), 2, 2), dtype=int)
    for i, k in enumerate(coloring):
        mats[i] = np.array([[-1 % n, int(k) % n], [0, 1]])
    return mats


# --------------------------------------------------------------------------
# self-test
# --------------------------------------------------------------------------

if __name__ == "__main__":
    from math import gcd

    # --- sanity check against the Alexander polynomial ---
    # Hand-typed trefoil, its mirror (same arcs, all signs -1), and PD codes in
    # KnotInfo's convention: its 3_1 is the right-handed trefoil (all signs +1),
    # 4_1 has mixed signs, and a one-crossing kink is the unknot.
    trefoil = Diagram.trefoil()
    mirror = Diagram(trefoil.n_arcs,
                     [(a, b, c, -s) for (a, b, c, s) in trefoil.crossings])
    t31 = Diagram.from_pd([(1, 5, 2, 4), (3, 1, 4, 6), (5, 3, 6, 2)])
    f41 = Diagram.from_pd([(4, 2, 5, 1), (8, 6, 1, 5), (6, 3, 7, 4), (2, 7, 3, 8)])
    kink = Diagram.from_pd([(1, 1, 2, 2)])
    assert [c[3] for c in t31.crossings] == [1, 1, 1]
    assert sorted(c[3] for c in f41.crossings) == [-1, -1, 1, 1]
    assert (t31.n_arcs, f41.n_arcs, kink.n_arcs) == (3, 4, 1)

    # All of these have a cyclic Alexander module Z[t^+-1]/(Delta), so the
    # Alexander quandle (Z/n, t) has exactly n * gcd(Delta(t), n) colorings:
    # one free translation times the solutions of Delta(t)*x = 0 in Z/n.
    # t = n-1 = -1 is the dihedral case, n * gcd(det, n). The mirror and 4_1
    # are what exercise inv_op.
    cases = {
        "trefoil": (trefoil, lambda t: t * t - t + 1),
        "mirror":  (mirror,  lambda t: t * t - t + 1),
        "3_1 pd":  (t31,     lambda t: t * t - t + 1),
        "4_1 pd":  (f41,     lambda t: t * t - 3 * t + 1),
        "kink pd": (kink,    lambda t: 1),
    }
    dihedral_counts = {name: {} for name in cases}
    for n in range(2, 8):
        for t in range(1, n):
            if gcd(t, n) != 1:
                continue
            Q = Quandle.alexander(n, t)
            assert Q.is_quandle(), f"Alexander (Z/{n}, t={t}) failed quandle axioms"
            for name, (D, delta) in cases.items():
                cols = find_colorings(D, Q)
                predicted = n * gcd(delta(t), n)
                assert len(cols) == predicted, (name, n, t, len(cols), predicted)
                if t == n - 1:
                    dihedral_counts[name][n] = len(cols)
                    # every coloring must satisfy the Wirtinger relations as reflections
                    for c in cols:
                        R = reflection_embed(c, n)
                        for (a_in, a_over, a_out, _) in D.crossings:
                            assert np.array_equal((R[a_over] @ R[a_in] @ R[a_over]) % n,
                                                  R[a_out])
    print("Alexander coloring counts == n*gcd(Delta(t), n) for n = 2..7 on:", ", ".join(cases))
    for name, counts in dihedral_counts.items():
        print(f"  {name:8s} dihedral counts by n: {counts}")

    # --- build one heterogeneous graph example ---
    Q3 = Quandle.dihedral(3)
    cols = find_colorings(trefoil, Q3)
    nontrivial = [c for c in cols if len(set(c.tolist())) > 1]
    assert (len(cols), len(nontrivial)) == (9, 6)
    print(f"\ntrefoil mod 3: {len(cols)} total, {len(nontrivial)} nontrivial")
    hg = build_hetero_graph(trefoil, Q3, nontrivial[0])
    assert hg.arc_x.shape == (3, 3) and hg.crossing_x.shape == (3, 1)
    assert hg.edge_index_a2c.shape == (2, 9) and hg.edge_attr.shape == (9, 4)
    print("arc_x (one-hot colors):\n", hg.arc_x)
    print("crossing_x (signs):\n", hg.crossing_x.ravel())
    print("edge_index arc->crossing:\n", hg.edge_index_a2c)
    print("edge_attr (role one-hot | sign):\n", hg.edge_attr)

    R = reflection_embed(nontrivial[0], 3)
    print("\nreflections R_k = [[-1,k],[0,1]] over Z/3:")
    for k, m in zip(nontrivial[0], R):
        print(f"  color {k} -> \n{m}")

    print("\nall self-test checks passed")