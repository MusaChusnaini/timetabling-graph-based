from collections import defaultdict
from typing import Any, Dict, FrozenSet, List, Set, Tuple
import networkx as nx

from overlap_utils import (
    PAIRWISE_TIME_TYPES,
    is_time_overlap,
    is_time_room_overlap,
    violates_pairwise_time_constraint,
)
from schema import DistributionConstraint, TimetablingInstance


def build_hard_ct_graph(
    instance: TimetablingInstance, constraints: List[DistributionConstraint]
) -> nx.Graph:
    G = nx.Graph()
    for cid, cls in instance.classes.items():
        verts = [(cid, t.id) for t in cls.time_options]
        G.add_nodes_from(verts)
        for i in range(len(verts)):
            for j in range(i + 1, len(verts)):
                G.add_edge(verts[i], verts[j])

    hard_extra = {"SameRoom", "MaxDays", "MaxDayLoad", "MaxBlock"}
    for dc in constraints:
        if not dc.required:
            continue
        if dc.ctype not in PAIRWISE_TIME_TYPES and dc.ctype not in hard_extra:
            continue
        for i in range(len(dc.class_ids)):
            for j in range(i + 1, len(dc.class_ids)):
                c1_id, c2_id = dc.class_ids[i], dc.class_ids[j]
                if c1_id == c2_id:
                    continue
                c1, c2 = instance.classes[c1_id], instance.classes[c2_id]
                for t1 in c1.time_options:
                    for t2 in c2.time_options:
                        if violates_pairwise_time_constraint(
                            dc.ctype, dc.params, t1, t2, i, j, include_hard_extra=True
                        ):
                            G.add_edge((c1_id, t1.id), (c2_id, t2.id))
    return G


def build_hard_cr_graph(
    instance: TimetablingInstance, constraints: List[DistributionConstraint]
) -> nx.Graph:
    G = nx.Graph()
    for cid, cls in instance.classes.items():
        verts = [(cid, ro.room_id) for ro in cls.room_options]
        G.add_nodes_from(verts)
        for i in range(len(verts)):
            for j in range(i + 1, len(verts)):
                G.add_edge(verts[i], verts[j])

    for dc in constraints:
        if not dc.required or dc.ctype not in {"SameRoom", "DifferentRoom", "Overlap"}:
            continue
        for i in range(len(dc.class_ids)):
            for j in range(i + 1, len(dc.class_ids)):
                c1_id, c2_id = dc.class_ids[i], dc.class_ids[j]
                if c1_id == c2_id:
                    continue
                c1, c2 = instance.classes[c1_id], instance.classes[c2_id]
                for r1 in c1.room_options:
                    for r2 in c2.room_options:
                        conflict = False
                        if dc.ctype == "SameRoom" and r1.room_id != r2.room_id:
                            conflict = True
                        elif dc.ctype in {"DifferentRoom", "Overlap"} and r1.room_id == r2.room_id:
                            conflict = True
                        if conflict:
                            G.add_edge((c1_id, r1.room_id), (c2_id, r2.room_id))
    return G


def build_soft_ct_graph(
    instance: TimetablingInstance,
    constraints: List[DistributionConstraint],
    G_ct_h: nx.Graph,
) -> nx.Graph:
    G = nx.Graph()
    G.add_nodes_from(G_ct_h.nodes())
    edge_weights: Dict[Tuple[Any, Any], float] = defaultdict(float)

    for dc in constraints:
        if dc.required or dc.ctype not in PAIRWISE_TIME_TYPES:
            continue
        for i in range(len(dc.class_ids)):
            for j in range(i + 1, len(dc.class_ids)):
                c1_id, c2_id = dc.class_ids[i], dc.class_ids[j]
                if c1_id == c2_id:
                    continue
                c1, c2 = instance.classes[c1_id], instance.classes[c2_id]
                for t1 in c1.time_options:
                    v1 = (c1_id, t1.id)
                    if v1 not in G:
                        continue
                    for t2 in c2.time_options:
                        v2 = (c2_id, t2.id)
                        if v2 not in G or G_ct_h.has_edge(v1, v2):
                            continue
                        if violates_pairwise_time_constraint(dc.ctype, dc.params, t1, t2, i, j):
                            edge_key = (v1, v2) if v1 < v2 else (v2, v1)
                            edge_weights[edge_key] += dc.penalty

    for (u, v), w in edge_weights.items():
        if w > 0:
            G.add_edge(u, v, weight=w)
    return G


def build_same_attendees_ctr_graph(
    instance: TimetablingInstance,
    dc: DistributionConstraint,
    valid_triples: Set[Tuple[str, int, str]],
) -> nx.Graph:
    G = nx.Graph()
    cset = set(dc.class_ids)
    nodes = [tr for tr in valid_triples if tr[0] in cset]
    G.add_nodes_from(nodes)

    for i in range(len(nodes)):
        c1, t1_id, r1_id = nodes[i]
        t1 = instance.classes[c1].get_time(t1_id)
        r1 = instance.rooms[r1_id]
        for j in range(i + 1, len(nodes)):
            c2, t2_id, r2_id = nodes[j]
            if c1 == c2:
                continue
            t2 = instance.classes[c2].get_time(t2_id)
            if is_time_overlap(t1, t2):
                continue
            r2 = instance.rooms[r2_id]
            if is_time_room_overlap(t1, r1, t2, r2):
                G.add_edge(nodes[i], nodes[j])
    return G


def kellerman_clique_cover(G: nx.Graph) -> List[Set[Any]]:
    """Heuristik Kellerman (Gramm et al., 2006) untuk maximal clique cover (Section 4.4)."""
    cliques: List[Set[Any]] = []
    processed: Set[Any] = set()
    nodes_ordered = sorted(G.nodes(), key=lambda x: G.degree(x), reverse=True)

    for v in nodes_ordered:
        prev_neighbors = {u for u in G.neighbors(v) if u in processed}
        if not prev_neighbors:
            processed.add(v)
            continue

        uncovered = set(prev_neighbors)
        for clq in cliques:
            if clq.issubset(prev_neighbors):
                clq.add(v)
                uncovered -= clq

        while uncovered:
            u = next(iter(uncovered))
            best_clq = None
            best_overlap = 0
            for clq in cliques:
                if v in clq:
                    continue
                inter = clq & prev_neighbors
                if u in inter and len(inter) > best_overlap:
                    best_overlap = len(inter)
                    best_clq = clq

            if best_clq is not None and best_overlap > 1:
                new_clq = (best_clq & prev_neighbors) | {v}
            else:
                new_clq = {u, v}
                for w in sorted(prev_neighbors, key=lambda x: G.degree(x), reverse=True):
                    if all(G.has_edge(w, z) for z in new_clq):
                        new_clq.add(w)

            cliques.append(new_clq)
            uncovered -= new_clq

        processed.add(v)

    maximal_cliques: List[Set[Any]] = []
    for clq in cliques:
        expanded = set(clq)
        candidates = set.intersection(*(set(G.neighbors(x)) for x in expanded)) - expanded
        for cand in sorted(candidates, key=lambda x: G.degree(x), reverse=True):
            if all(G.has_edge(cand, x) for x in expanded):
                expanded.add(cand)
        if expanded not in maximal_cliques:
            maximal_cliques.append(expanded)

    return maximal_cliques


def star_cover(G: nx.Graph) -> List[Tuple[Any, List[Any]]]:
    """Algorithm 1: Create star cover (Section 4.5)."""
    stars: List[Tuple[Any, List[Any]]] = []
    unlabeled_edges: Set[Tuple[Any, Any]] = {
        (u, v) if u < v else (v, u) for u, v in G.edges()
    }
    unlabeled_vertices: Set[Any] = {v for v in G.nodes() if G.degree(v) > 0}

    def unlab_deg(v: Any) -> int:
        cnt = 0
        for nb in G.neighbors(v):
            ek = (v, nb) if v < nb else (nb, v)
            if ek in unlabeled_edges:
                cnt += 1
        return cnt

    while unlabeled_vertices and unlabeled_edges:
        V = sorted(unlabeled_vertices, key=unlab_deg, reverse=True)
        v = V[0]
        if unlab_deg(v) == 0:
            unlabeled_vertices.remove(v)
            continue
        leaves = []
        for nb in G.neighbors(v):
            ek = (v, nb) if v < nb else (nb, v)
            if ek in unlabeled_edges:
                leaves.append(nb)
                unlabeled_edges.remove(ek)
        if leaves:
            stars.append((v, leaves))
        unlabeled_vertices.remove(v)

    return stars


def special_star_cover(G: nx.Graph) -> List[Tuple[Any, List[Any], float]]:
    """Algorithm 2 & 3: Create special star cover untuk soft constraint graph (Section 4.6)."""
    all_stars: List[Tuple[Any, List[Any], float]] = []
    subgraphs_edges: Dict[float, List[Tuple[Any, Any]]] = defaultdict(list)

    for u, v, data in G.edges(data=True):
        w = float(data.get("weight", 1.0))
        subgraphs_edges[w].append((u, v))

    for weight, edges in subgraphs_edges.items():
        G_prime = nx.Graph()
        G_prime.add_edges_from(edges)
        unlabeled_edges: Set[Tuple[Any, Any]] = {
            (u, v) if u < v else (v, u) for u, v in G_prime.edges()
        }
        unlabeled_vertices: Set[Any] = set(G_prime.nodes())

        def unlab_deg(v: Any) -> int:
            cnt = 0
            for nb in G_prime.neighbors(v):
                ek = (v, nb) if v < nb else (nb, v)
                if ek in unlabeled_edges:
                    cnt += 1
            return cnt

        while unlabeled_vertices and unlabeled_edges:
            V = sorted(unlabeled_vertices, key=unlab_deg, reverse=True)
            v = V[0]
            if unlab_deg(v) == 0:
                unlabeled_vertices.remove(v)
                continue

            grouped_by_class: Dict[str, List[Any]] = defaultdict(list)
            for nb in G_prime.neighbors(v):
                ek = (v, nb) if v < nb else (nb, v)
                if ek in unlabeled_edges:
                    grouped_by_class[nb[0]].append(nb)
                    unlabeled_edges.remove(ek)

            for leaf_group in grouped_by_class.values():
                all_stars.append((v, leaf_group, weight))

            unlabeled_vertices.remove(v)

    return all_stars


def complete_bipartite_cover(
    G: nx.Graph, V1: List[Any], V2: List[Any]
) -> List[Tuple[List[Any], List[Any]]]:
    """Complete bipartite cover untuk overlap-conflict graph (Section 4.7)."""
    if G.number_of_edges() == 0:
        return []

    if len(V1) >= len(V2):
        primary, secondary = V1, V2
    else:
        primary, secondary = V2, V1

    groups: Dict[FrozenSet[Any], List[Any]] = defaultdict(list)
    sec_set = set(secondary)
    for u in primary:
        if u not in G:
            continue
        nbrs = frozenset(nb for nb in G.neighbors(u) if nb in sec_set)
        if nbrs:
            groups[nbrs].append(u)

    covers: List[Tuple[List[Any], List[Any]]] = []
    for nbrs, u_list in groups.items():
        covers.append((u_list, list(nbrs)))
    return covers


def find_odd_cycles(G: nx.Graph, max_depth: int = 7, max_cycles: int = 1000) -> List[List[Any]]:
    """Bounded DFS untuk mencari useful odd cycles (Section 4.8)."""
    found_cycles: List[List[Any]] = []
    seen_canonical: Set[FrozenSet[Any]] = set()
    nodes = sorted(G.nodes())

    for start_node in nodes:
        if len(found_cycles) >= max_cycles:
            break

        def dfs(curr: Any, path: List[Any], visited: Set[Any]) -> bool:
            if len(path) >= 5 and (len(path) % 2 == 1):
                if G.has_edge(curr, start_node):
                    distinct_classes = len({v[0] for v in path})
                    if distinct_classes <= len(path) // 2:
                        canon = frozenset(path)
                        if canon not in seen_canonical:
                            seen_canonical.add(canon)
                            found_cycles.append(list(path))
                            return True
            if len(path) >= max_depth:
                return False
            for nb in G.neighbors(curr):
                if nb > start_node and nb not in visited:
                    visited.add(nb)
                    path.append(nb)
                    if dfs(nb, path, visited):
                        return True
                    path.pop()
                    visited.remove(nb)
            return False

        dfs(start_node, [start_node], {start_node})

    return found_cycles