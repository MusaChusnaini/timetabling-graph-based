from typing import Dict, List, Set, Tuple
import networkx as nx

from overlap_utils import PAIRWISE_TIME_TYPES, is_time_unavailable, violates_pairwise_time_constraint
from schema import DistributionConstraint, TimetablingInstance


def reduce_distribution_constraints(
    instance: TimetablingInstance,
) -> Tuple[List[DistributionConstraint], Dict[str, int]]:
    """Menghapus distribution constraints yang redundan (Section 5 & Tabel 12)."""
    stats = {
        "total_initial": len(instance.constraints),
        "single_class": 0,
        "zero_penalty": 0,
        "no_violation": 0,
        "subset_classes": 0,
        "subset_special_notoverlap": 0,
    }

    step1: List[DistributionConstraint] = []
    for dc in instance.constraints:
        if len(set(dc.class_ids)) <= 1:
            stats["single_class"] += 1
            continue
        if (not dc.required) and dc.penalty == 0:
            stats["zero_penalty"] += 1
            continue
        if dc.ctype in PAIRWISE_TIME_TYPES:
            has_any_conflict = False
            for i in range(len(dc.class_ids)):
                for j in range(i + 1, len(dc.class_ids)):
                    c1 = instance.classes[dc.class_ids[i]]
                    c2 = instance.classes[dc.class_ids[j]]
                    for t1 in c1.time_options:
                        for t2 in c2.time_options:
                            if violates_pairwise_time_constraint(
                                dc.ctype, dc.params, t1, t2, i, j, include_hard_extra=dc.required
                            ):
                                has_any_conflict = True
                                break
                        if has_any_conflict:
                            break
                    if has_any_conflict:
                        break
                if has_any_conflict:
                    break
            if not has_any_conflict:
                stats["no_violation"] += 1
                continue
        step1.append(dc)

    hard_same_attendees_sets = [
        set(dc.class_ids) for dc in step1 if dc.required and dc.ctype == "SameAttendees"
    ]

    final_constraints: List[DistributionConstraint] = []
    for idx, dc in enumerate(step1):
        cset = set(dc.class_ids)
        if dc.ctype == "NotOverlap":
            if any(cset.issubset(sa_set) for sa_set in hard_same_attendees_sets):
                stats["subset_special_notoverlap"] += 1
                continue

        is_redundant_subset = False
        for jdx, other in enumerate(step1):
            if idx == jdx:
                continue
            if (
                dc.ctype == other.ctype
                and dc.required == other.required
                and dc.penalty == other.penalty
                and dc.params == other.params
                and dc.ctype != "Precedence"
            ):
                oset = set(other.class_ids)
                if cset < oset or (cset == oset and idx > jdx):
                    is_redundant_subset = True
                    break
        if is_redundant_subset:
            stats["subset_classes"] += 1
            continue

        final_constraints.append(dc)

    stats["total_removed"] = stats["total_initial"] - len(final_constraints)
    return final_constraints, stats


def reduce_fixed(G: nx.Graph) -> int:
    """Algorithm 4: Reduction by fixed vertices."""
    removed_count = 0

    def get_fixed_neighbors() -> Set[Tuple]:
        by_class: Dict[str, List[Tuple]] = {}
        for v in G.nodes():
            by_class.setdefault(v[0], []).append(v)
        neighbors: Set[Tuple] = set()
        for cid, verts in by_class.items():
            if len(verts) == 1:
                fv = verts[0]
                for nb in G.neighbors(fv):
                    if nb[0] != cid:
                        neighbors.add(nb)
        return neighbors

    N = get_fixed_neighbors()
    while N:
        for v in list(N):
            if v in G:
                G.remove_node(v)
                removed_count += 1
        N = get_fixed_neighbors()
    return removed_count


def reduce_clique(G: nx.Graph, clique_cover_fn) -> int:
    """Algorithm 5: Reduction by cliques."""
    removed_count = 0
    by_class: Dict[str, Set[Tuple]] = {}
    for v in G.nodes():
        by_class.setdefault(v[0], set()).add(v)

    cliques = clique_cover_fn(G)
    to_remove: Set[Tuple] = set()
    for omega in cliques:
        classes_in_omega = {v[0] for v in omega}
        for cid in classes_in_omega:
            if by_class.get(cid) and by_class[cid].issubset(omega):
                for v in omega:
                    if v[0] != cid:
                        to_remove.add(v)

    for v in to_remove:
        if v in G:
            G.remove_node(v)
            removed_count += 1
    return removed_count


def reduce_graph(G: nx.Graph, clique_cover_fn) -> Dict[str, int]:
    """Algorithm 6: Graph reduction algorithm (alternating Fixed & Clique)."""
    fixed_removed = 0
    clique_removed = 0
    while True:
        r_fix = reduce_fixed(G)
        r_clq = reduce_clique(G, clique_cover_fn)
        fixed_removed += r_fix
        clique_removed += r_clq
        if r_fix == 0 and r_clq == 0:
            break
    return {
        "fixed_removed": fixed_removed,
        "clique_removed": clique_removed,
        "total_removed": fixed_removed + clique_removed,
    }


def get_valid_triples(
    instance: TimetablingInstance,
    allowed_ct: Set[Tuple[str, int]],
    allowed_cr: Set[Tuple[str, str]],
) -> Set[Tuple[str, int, str]]:
    triples: Set[Tuple[str, int, str]] = set()
    for cid, cls in instance.classes.items():
        for t in cls.time_options:
            if (cid, t.id) not in allowed_ct:
                continue
            for ro in cls.room_options:
                if (cid, ro.room_id) not in allowed_cr:
                    continue
                room = instance.rooms[ro.room_id]
                if not is_time_unavailable(t, room.unavailable):
                    triples.add((cid, t.id, ro.room_id))
    return triples