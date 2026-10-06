from typing import List, Dict, Tuple, Set

def get_arc_roles(pd_code: List[List[int]]) -> Dict[int, List[Tuple[int, str]]]:
    """
    Maps each arc to its roles at its endpoint crossings.
    PD convention: X[under_in, over_in, under_out, over_out]
    """
    arc_roles = {}
    for c_idx, crossing in enumerate(pd_code):
        u_in, o_in, u_out, o_out = crossing
        
        # Track underpass vs overpass positions
        roles = [(u_in, 'under'), (u_out, 'under'), (o_in, 'over'), (o_out, 'over')]
        for arc, role in roles:
            if arc not in arc_roles:
                arc_roles[arc] = []
            arc_roles[arc].append((c_idx, role))
    return arc_roles

def analyze_edge_weights(pd_code: List[List[int]]) -> Dict[int, int]:
    """
    Determines edge weights w(e) in {0, 1}:
    - w(e) = 1: Alternating arc (transitions between underpass and overpass).
    - w(e) = 0: Non-alternating arc (under-to-under or over-to-over).
    """
    arc_roles = get_arc_roles(pd_code)
    weights = {}
    
    for arc, roles in arc_roles.items():
        if len(roles) == 2:
            role1, role2 = roles[0][1], roles[1][1]
            weights[arc] = 1 if role1 != role2 else 0
        else:
            # Self-looping kink arc or boundary arc
            weights[arc] = 0
            
    return weights

def find_non_necessary_crossings(pd_code: List[List[int]]) -> Dict[str, List]:
    """
    Identifies redundant/non-necessary crossings:
    1. R1 Kinks (a strand self-crosses).
    2. R2 Pokes / Bigons (two crossings sharing two strands).
    3. Local w=0 collapsible crossings.
    """
    redundancies = {"r1_kinks": [], "r2_pokes": [], "w0_collapsible": []}
    
    # 1. Detect R1 Kinks
    for idx, c in enumerate(pd_code):
        u_in, o_in, u_out, o_out = c
        if u_in == u_out or o_in == o_out:
            redundancies["r1_kinks"].append((idx, c))

    # 2. Detect R2 Pokes (bigons sharing 2 arcs)
    n = len(pd_code)
    for i in range(n):
        for j in range(i + 1, n):
            shared_arcs = set(pd_code[i]).intersection(set(pd_code[j]))
            if len(shared_arcs) == 2:
                redundancies["r2_pokes"].append((i, j))

    # 3. Detect w=0 internal edges (local component G_0)
    weights = analyze_edge_weights(pd_code)
    w0_arcs = {arc for arc, w in weights.items() if w == 0}
    
    arc_roles = get_arc_roles(pd_code)
    for arc in w0_arcs:
        if arc in arc_roles and len(arc_roles[arc]) == 2:
            c1_idx, c2_idx = arc_roles[arc][0][0], arc_roles[arc][1][0]
            if c1_idx != c2_idx:
                redundancies["w0_collapsible"].append((arc, c1_idx, c2_idx))

    return redundancies

def reduce_pd_code(pd_code: List[List[int]]) -> Tuple[List[List[int]], Dict[int, int]]:
    """
    Executes localized Tietze move reduction on non-necessary crossings
    and returns (reduced_pd_code, edge_weights).
    """
    current_pd = [list(c) for c in pd_code]
    changed = True
    
    while changed:
        changed = False
        redundancies = find_non_necessary_crossings(current_pd)
        
        # --- Handle R1 Kinks ---
        if redundancies["r1_kinks"]:
            c_idx, c = redundancies["r1_kinks"][0]
            u_in, o_in, u_out, o_out = c
            
            # Determine which arc is bypassed
            if u_in == u_out:  # underpass loop
                old_arc, new_arc = o_in, o_out
            else:  # overpass loop
                old_arc, new_arc = u_in, u_out
                
            # Perform arc substitution throughout the diagram
            current_pd.pop(c_idx)
            current_pd = [[new_arc if arc == old_arc else arc for arc in cross] for cross in current_pd]
            changed = True
            continue

        # --- Handle Local w=0 / R2 Collapsible Component ---
        if redundancies["w0_collapsible"]:
            target_arc, c1_idx, c2_idx = redundancies["w0_collapsible"][0]
            
            # Perform Tietze substitution across crossing C2 using C1
            c1 = current_pd[c1_idx]
            c2 = current_pd[c2_idx]
            
            # Find replacement arc from C1
            other_arcs_c1 = [a for a in c1 if a != target_arc]
            replacement_arc = other_arcs_c1[0]  # Local substitution
            
            # Substitute target_arc with replacement_arc in C2 and remove C1
            current_pd[c2_idx] = [replacement_arc if a == target_arc else a for a in c2]
            current_pd.pop(c1_idx)
            changed = True
            continue

    # Re-index remaining arcs continuously: 1, 2, ..., N
    unique_arcs = sorted(list({arc for cross in current_pd for arc in cross}))
    arc_mapping = {old_arc: new_arc + 1 for new_arc, old_arc in enumerate(unique_arcs)}
    
    reduced_pd = [[arc_mapping[arc] for arc in cross] for cross in current_pd]
    reduced_weights = analyze_edge_weights(reduced_pd)
    
    return reduced_pd, reduced_weights

# =====================================================================
# Demonstration / Test Cases
# =====================================================================

if __name__ == "__main__":
    # Input PD code from the user's graph example:
    # C1: X[1, 6, 2, 7], C2: X[2, 8, 3, 7], C3: X[3, 8, 4, 9], C4: X[9, 4, 10, 5], C5: X[5, 10, 6, 1]
    input_pd = [
        [1, 6, 2, 7],
        [2, 8, 3, 7],
        [3, 8, 4, 9],
        [9, 4, 10, 5],
        [5, 10, 6, 1]
    ]

    print("--- 1. Initial Analysis ---")
    weights = analyze_edge_weights(input_pd)
    print("Arc Weights w(e):", weights)
    
    redundancies = find_non_necessary_crossings(input_pd)
    print("Detected Redundancies:", redundancies)

    print("\n--- 2. Tietze Reduction Process ---")
    reduced_pd, reduced_weights = reduce_pd_code(input_pd)
    
    print("Reduced PD Code:")
    for i, c in enumerate(reduced_pd, 1):
        print(f"  C_{i}: X{c}")
        
    print("\nNew Arc Weights after reduction:")
    print(reduced_weights)