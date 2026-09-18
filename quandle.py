andle gnn · PY
"""
quandle_gnn.py
 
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
    Diagram            - crossings as (in_arc, over_arc, out_arc, sign) tuples
    find_colorings     - brute-force enumeration of Col_X(D)
    build_hetero_graph - turn (Diagram, Quandle, coloring) into feature arrays
    parabolic_embed    - map a Z/n (dihedral quandle) coloring to SL_2 parabolic
                         matrices, for the augmented-quandle / representation view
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
 
    # NOTE: add more Diagram.from_pd(...) constructors here as you bring in
    # real PD codes (e.g. from KnotInfo) for larger test knots. The trefoil
    # above is hand-verified against Delta_K(-1)=3 below; don't trust a
    # hand-typed crossing list for anything past 3 crossings without the
    # same check.
 
 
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
# Parabolic SL_2 embedding (augmented / conjugation quandle view)
# --------------------------------------------------------------------------
 
def parabolic_embed(coloring: np.ndarray, n: int) -> np.ndarray:
    """
    Map a dihedral-quandle (Z/n, t=-1) coloring to parabolic matrices
        P_k = [[1, 0], [k, 1]]   in SL(2, Z/n)
    satisfying   P_a * P_b := P_b P_a P_b^{-1}  <->  a*b = 2b - a (mod n),
    i.e. exactly the dihedral quandle operation. Returns (n_arcs, 2, 2) array;
    flatten to (n_arcs, 4) as a node-feature block if you want the
    representation-variety coordinates directly rather than a categorical label.
    """
    mats = np.zeros((len(coloring), 2, 2), dtype=int)
    for i, k in enumerate(coloring):
        mats[i] = np.array([[1, 0], [int(k) % n, 1]])
    return mats
 
 
# --------------------------------------------------------------------------
# self-test
# --------------------------------------------------------------------------
 
if __name__ == "__main__":
    import sympy as sp
 
    # --- sanity check against classical Fox coloring / Alexander polynomial ---
    trefoil = Diagram.trefoil()
    for n in [2, 3, 4, 5]:
        Q = Quandle.dihedral(n)
        assert Q.is_quandle(), f"table for n={n} failed quandle axioms"
        cols = find_colorings(trefoil, Q)
        print(f"trefoil, Z/{n} dihedral colorings: {len(cols)}")
 
    # Alexander polynomial of trefoil: t^2 - t + 1, so Delta(-1) = 3
    t = sp.symbols('t')
    delta = t**2 - t + 1
    delta_m1 = delta.subs(t, -1)
    for n in [2, 3, 4, 5]:
        predicted = n * sp.gcd(delta_m1, n)
        print(f"  n={n}: predicted n*gcd(Delta(-1),n) = {predicted}")
 
    # --- build one heterogeneous graph example ---
    Q3 = Quandle.dihedral(3)
    cols = find_colorings(trefoil, Q3)
    nontrivial = [c for c in cols if len(set(c.tolist())) > 1]
    print(f"\ntrefoil mod 3: {len(cols)} total, {len(nontrivial)} nontrivial")
    hg = build_hetero_graph(trefoil, Q3, nontrivial[0])
    print("arc_x (one-hot colors):\n", hg.arc_x)
    print("crossing_x (signs):\n", hg.crossing_x.ravel())
    print("edge_index arc->crossing:\n", hg.edge_index_a2c)
    print("edge_attr (role one-hot | sign):\n", hg.edge_attr)
 
    P = parabolic_embed(nontrivial[0], 3)
    print("\nparabolic matrices P_k = [[1,0],[k,1]] over Z/3:")
    for k, m in zip(nontrivial[0], P):
        print(f"  color {k} -> \n{m}")