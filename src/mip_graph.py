import os
import time
from typing import Any, Dict, List, Set, Tuple
import networkx as nx

from graph_covers import (
    build_hard_cr_graph,
    build_hard_ct_graph,
    build_same_attendees_ctr_graph,
    build_soft_ct_graph,
    complete_bipartite_cover,
    find_odd_cycles,
    kellerman_clique_cover,
    special_star_cover,
    star_cover,
)
from mip_basic import HighsMIPBuilder, VarRef, parse_highs_log
from overlap_utils import is_time_overlap, is_time_room_overlap
from preprocessing import get_valid_triples, reduce_distribution_constraints, reduce_graph
from schema import TimetablingInstance


def build_and_solve_graph_mip(
    instance: TimetablingInstance,
    time_limit_sec: int = 300,
    threads: int = 4,
    log_path: str = "results/graph_highs.log",
) -> Tuple[HighsMIPBuilder, Dict[str, Any]]:
    t0 = time.perf_counter()

    # Tahap A: Reduksi Distribution Constraints & Konstruksi Graf Awal
    reduced_constraints, dist_red_stats = reduce_distribution_constraints(instance)
    G_ct_h = build_hard_ct_graph(instance, reduced_constraints)
    G_cr_h = build_hard_cr_graph(instance, reduced_constraints)

    # Tahap B: Reduksi Simpul Graf (Algorithm 4, 5, 6)
    ct_red_stats = reduce_graph(G_ct_h, kellerman_clique_cover)
    cr_red_stats = reduce_graph(G_cr_h, kellerman_clique_cover)

    allowed_ct = set(G_ct_h.nodes())
    allowed_cr = set(G_cr_h.nodes())
    valid_triples = get_valid_triples(instance, allowed_ct, allowed_cr)

    # Sinkronkan kembali jika seluruh kombinasi ruangan suatu (c, t) tidak tersedia
    surviving_ct = {(c, t) for (c, t, _) in valid_triples}
    surviving_cr = {(c, r) for (c, _, r) in valid_triples}
    G_ct_h.remove_nodes_from([n for n in list(G_ct_h.nodes()) if n not in surviving_ct])
    G_cr_h.remove_nodes_from([n for n in list(G_cr_h.nodes()) if n not in surviving_cr])

    G_ct_s = build_soft_ct_graph(instance, reduced_constraints, G_ct_h)

    # Tahap C: Ekstraksi Covers & Odd Cycles
    cliques_ct = kellerman_clique_cover(G_ct_h)
    special_stars_ct = special_star_cover(G_ct_s)
    odd_cycles_ct = find_odd_cycles(G_ct_h, max_depth=7, max_cycles=500)

    # Mulai Konstruksi Model MIP
    builder = HighsMIPBuilder(f"GraphMIP_{instance.name}")

    x: Dict[Tuple[str, int, str], VarRef] = {}
    y: Dict[Tuple[str, int], VarRef] = {}
    w: Dict[Tuple[str, str], VarRef] = {}

    for cid, tid in sorted(surviving_ct):
        y[(cid, tid)] = builder.add_binary_var(f"y_{cid}_{tid}")
    for cid, rid in sorted(surviving_cr):
        w[(cid, rid)] = builder.add_binary_var(f"w_{cid}_{rid}")
    for cid, tid, rid in sorted(valid_triples):
        x[(cid, tid, rid)] = builder.add_binary_var(f"x_{cid}_{tid}_{rid}")

    # 1. Primary Scheduling Constraints (Section 8)
    for cid in instance.classes:
        builder.add_constraint(
            [(x[(c, t, r)], 1.0) for (c, t, r) in valid_triples if c == cid], "==", 1.0, f"assign_{cid}"
        )
    for cid, tid in surviving_ct:
        terms = [(x[(c, t, r)], 1.0) for (c, t, r) in valid_triples if c == cid and t == tid]
        terms.append((y[(cid, tid)], -1.0))
        builder.add_constraint(terms, "==", 0.0, f"link_y_{cid}_{tid}")
    for cid, rid in surviving_cr:
        terms = [(x[(c, t, r)], 1.0) for (c, t, r) in valid_triples if c == cid and r == rid]
        terms.append((w[(cid, rid)], -1.0))
        builder.add_constraint(terms, "==", 0.0, f"link_w_{cid}_{rid}")

    # Anti room double-booking
    room_triples: Dict[str, list] = {}
    for (cid, tid, rid), var in x.items():
        if rid != "DUMMY_ROOM":
            room_triples.setdefault(rid, []).append((cid, tid, var))

    for rid, items in room_triples.items():
        for i in range(len(items)):
            c1, t1_id, v1 = items[i]
            t1 = instance.classes[c1].get_time(t1_id)
            for j in range(i + 1, len(items)):
                c2, t2_id, v2 = items[j]
                if c1 == c2:
                    continue
                t2 = instance.classes[c2].get_time(t2_id)
                if is_time_overlap(t1, t2):
                    builder.add_constraint([(v1, 1.0), (v2, 1.0)], "<=", 1.0)

    # 2. Clique Constraints (Section 6.1)
    for idx, omega in enumerate(cliques_ct):
        if len(omega) > 1:
            builder.add_constraint([(y[v], 1.0) for v in omega if v in y], "<=", 1.0, f"clique_{idx}")

    # 3. Special Star Constraints untuk Soft Constraints (Section 6.2)
    dist_obj_terms: List[Tuple[VarRef, float]] = []
    for idx, (v_in, leaves, weight) in enumerate(special_stars_ct):
        p_var = builder.add_binary_var(f"p_star_{idx}")
        terms = [(y[v_in], 1.0)] + [(y[vl], 1.0) for vl in leaves] + [(p_var, -1.0)]
        builder.add_constraint(terms, "<=", 1.0, f"sstar_{idx}")
        dist_obj_terms.append((p_var, weight))

    # 4. Odd-Cycle Valid Inequalities (Section 6.3)
    for idx, cycle in enumerate(odd_cycles_ct):
        rhs = float((len(cycle) - 1) // 2)
        builder.add_constraint([(y[v], 1.0) for v in cycle if v in y], "<=", rhs, f"odd_cycle_{idx}")

    # 5. SameRoom, DifferentRoom, dan SameAttendees Time-Room Star Cover (Section 6.4 - 6.5)
    for dc in reduced_constraints:
        if dc.ctype == "SameRoom":
            for i in range(len(dc.class_ids)):
                for j in range(i + 1, len(dc.class_ids)):
                    c1_id, c2_id = dc.class_ids[i], dc.class_ids[j]
                    c1_rooms = [r for (c, r) in surviving_cr if c == c1_id]
                    c2_rooms = [r for (c, r) in surviving_cr if c == c2_id]
                    for r1 in c1_rooms:
                        other_w = [(w[(c2_id, r2)], 1.0) for r2 in c2_rooms if r2 != r1]
                        if not other_w:
                            continue
                        if dc.required:
                            builder.add_constraint([(w[(c1_id, r1)], 1.0)] + other_w, "<=", 1.0)
                        elif dc.penalty > 0:
                            p_var = builder.add_binary_var(f"p_sr_{dc.id}_{c1_id}_{c2_id}_{r1}")
                            builder.add_constraint(
                                [(w[(c1_id, r1)], 1.0)] + other_w + [(p_var, -1.0)], "<=", 1.0
                            )
                            dist_obj_terms.append((p_var, dc.penalty))

        elif dc.ctype == "DifferentRoom":
            for i in range(len(dc.class_ids)):
                for j in range(i + 1, len(dc.class_ids)):
                    c1_id, c2_id = dc.class_ids[i], dc.class_ids[j]
                    common_r = {r for (c, r) in surviving_cr if c == c1_id} & {
                        r for (c, r) in surviving_cr if c == c2_id
                    }
                    for rid in common_r:
                        if dc.required:
                            builder.add_constraint(
                                [(w[(c1_id, rid)], 1.0), (w[(c2_id, rid)], 1.0)], "<=", 1.0
                            )
                        elif dc.penalty > 0:
                            p_var = builder.add_binary_var(f"p_dr_{dc.id}_{c1_id}_{c2_id}_{rid}")
                            builder.add_constraint(
                                [(w[(c1_id, rid)], 1.0), (w[(c2_id, rid)], 1.0), (p_var, -1.0)], "<=", 1.0
                            )
                            dist_obj_terms.append((p_var, dc.penalty))

        elif dc.ctype == "SameAttendees":
            G_ctr = build_same_attendees_ctr_graph(instance, dc, valid_triples)
            if G_ctr.number_of_edges() == 0:
                continue
            if dc.required:
                stars_ctr = star_cover(G_ctr)
                for s_idx, (v_in, leaves) in enumerate(stars_ctr):
                    M = float(len({vl[0] for vl in leaves}))
                    terms = [(x[v_in], M)] + [(x[vl], 1.0) for vl in leaves]
                    builder.add_constraint(terms, "<=", M, f"sa_hard_star_{dc.id}_{s_idx}")
            elif dc.penalty > 0:
                for u, v in G_ctr.edges():
                    G_ctr[u][v]["weight"] = dc.penalty
                s_stars_ctr = special_star_cover(G_ctr)
                for s_idx, (v_in, leaves, weight) in enumerate(s_stars_ctr):
                    p_var = builder.add_binary_var(f"p_sa_star_{dc.id}_{s_idx}")
                    terms = [(x[v_in], 1.0)] + [(x[vl], 1.0) for vl in leaves] + [(p_var, -1.0)]
                    builder.add_constraint(terms, "<=", 1.0)
                    dist_obj_terms.append((p_var, weight))

    # 6. Student Sectioning & Graph-Based Conflict Reduction (Section 7)
    e: Dict[Tuple[str, str], VarRef] = {}
    b: Dict[Tuple[str, str], VarRef] = {}
    mandatory_classes: Set[str] = set()

    for course_id, course in instance.courses.items():
        if len(course.configs) == 1:
            cfg = next(iter(course.configs.values()))
            for sp in cfg.subparts.values():
                if len(sp.class_ids) == 1:
                    mandatory_classes.add(sp.class_ids[0])

    for sid, student in instance.students.items():
        for course_id in student.course_ids:
            course = instance.courses[course_id]
            if len(course.configs) == 1:
                cfg = next(iter(course.configs.values()))
                for sp in cfg.subparts.values():
                    if len(sp.class_ids) == 1:
                        cid = sp.class_ids[0]
                        e[(sid, cid)] = builder.add_binary_var(f"e_{sid}_{cid}", lb=1.0, ub=1.0)
                    else:
                        for cid in sp.class_ids:
                            e[(sid, cid)] = builder.add_binary_var(f"e_{sid}_{cid}")
                        builder.add_constraint([(e[(sid, cid)], 1.0) for cid in sp.class_ids], "==", 1.0)
            else:
                for cfg_id, cfg in course.configs.items():
                    b[(sid, cfg_id)] = builder.add_binary_var(f"b_{sid}_{cfg_id}")
                    for sp in cfg.subparts.values():
                        for cid in sp.class_ids:
                            e[(sid, cid)] = builder.add_binary_var(f"e_{sid}_{cid}")
                        terms = [(e[(sid, cid)], 1.0) for cid in sp.class_ids] + [(b[(sid, cfg_id)], -1.0)]
                        builder.add_constraint(terms, "==", 0.0)
                builder.add_constraint([(b[(sid, cfg_id)], 1.0) for cfg_id in course.configs], "==", 1.0)

    for cid, cls in instance.classes.items():
        s_vars = [(e[(sid, cid)], 1.0) for sid in instance.students if (sid, cid) in e]
        if s_vars:
            builder.add_constraint(s_vars, "<=", float(cls.limit))
        if cls.parent_id:
            for sid in instance.students:
                if (sid, cid) in e and (sid, cls.parent_id) in e:
                    builder.add_constraint([(e[(sid, cid)], 1.0), (e[(sid, cls.parent_id)], -1.0)], "<=", 0.0)

    hard_sa_sets = [set(dc.class_ids) for dc in reduced_constraints if dc.required and dc.ctype == "SameAttendees"]
    hard_no_sets = [set(dc.class_ids) for dc in reduced_constraints if dc.required and dc.ctype == "NotOverlap"]

    all_cids = sorted(instance.classes.keys())
    student_obj_terms: List[Tuple[VarRef, float]] = []

    for i in range(len(all_cids)):
        c1_id = all_cids[i]
        c1 = instance.classes[c1_id]
        s1 = set(instance.get_students_for_class(c1_id))
        if not s1:
            continue
        for j in range(i + 1, len(all_cids)):
            c2_id = all_cids[j]
            c2 = instance.classes[c2_id]
            common_students = sorted(s1 & set(instance.get_students_for_class(c2_id)))
            if not common_students:
                continue

            # Section 7.2: Impossible conflicts pruning
            if any({c1_id, c2_id}.issubset(sa) for sa in hard_sa_sets):
                continue
            if c1.course_id == c2.course_id:
                if c1.config_id != c2.config_id:
                    continue
                if c1.subpart_id == c2.subpart_id:
                    continue
                if c1.parent_id and instance.classes[c1.parent_id].subpart_id == c2.subpart_id and c1.parent_id != c2_id:
                    continue
                if c2.parent_id and instance.classes[c2.parent_id].subpart_id == c1.subpart_id and c2.parent_id != c1_id:
                    continue

            # Bangun bipartite overlap-conflict graphs (Section 7.3)
            skip_time_ov = any({c1_id, c2_id}.issubset(no_s) for no_s in hard_no_sets)
            G_time_ov = nx.Graph()
            V1_t = [(c1_id, tid) for (c, tid) in surviving_ct if c == c1_id]
            V2_t = [(c2_id, tid) for (c, tid) in surviving_ct if c == c2_id]

            if not skip_time_ov:
                for u in V1_t:
                    t1 = c1.get_time(u[1])
                    for v in V2_t:
                        t2 = c2.get_time(v[1])
                        if is_time_overlap(t1, t2):
                            G_time_ov.add_edge(u, v)

            G_tr_ov = nx.Graph()
            V1_tr = [tr for tr in valid_triples if tr[0] == c1_id]
            V2_tr = [tr for tr in valid_triples if tr[0] == c2_id]
            for u in V1_tr:
                t1 = c1.get_time(u[1])
                r1 = instance.rooms[u[2]]
                for v in V2_tr:
                    t2 = c2.get_time(v[1])
                    if is_time_overlap(t1, t2):
                        continue
                    r2 = instance.rooms[v[2]]
                    if is_time_room_overlap(t1, r1, t2, r2):
                        G_tr_ov.add_edge(u, v)

            if G_time_ov.number_of_edges() == 0 and G_tr_ov.number_of_edges() == 0:
                continue

            o_var = builder.add_binary_var(f"o_{c1_id}_{c2_id}")
            for A, B in complete_bipartite_cover(G_time_ov, V1_t, V2_t):
                terms = [(y[v], 1.0) for v in A + B] + [(o_var, -1.0)]
                builder.add_constraint(terms, "<=", 1.0)
            for A, B in complete_bipartite_cover(G_tr_ov, V1_tr, V2_tr):
                terms = [(x[v], 1.0) for v in A + B] + [(o_var, -1.0)]
                builder.add_constraint(terms, "<=", 1.0)

            # Section 7.1: Inevitable conflicts untuk mandatory class pairs
            if c1_id in mandatory_classes and c2_id in mandatory_classes:
                student_obj_terms.append((o_var, float(len(common_students))))
            else:
                for sid in common_students:
                    chi = builder.add_binary_var(f"chi_{sid}_{c1_id}_{c2_id}")
                    builder.add_constraint(
                        [(o_var, 1.0), (e[(sid, c1_id)], 1.0), (e[(sid, c2_id)], 1.0), (chi, -1.0)], "<=", 2.0
                    )
                    student_obj_terms.append((chi, 1.0))

    # 7. Objective Function (Section 9)
    obj_terms: List[Tuple[VarRef, float]] = []
    for cid, tid in surviving_ct:
        obj_terms.append((y[(cid, tid)], instance.weights["time"] * instance.classes[cid].get_time(tid).penalty))
    for cid, rid in surviving_cr:
        obj_terms.append((w[(cid, rid)], instance.weights["room"] * instance.classes[cid].get_room_option(rid).penalty))
    for p_var, pen in dist_obj_terms:
        obj_terms.append((p_var, instance.weights["distribution"] * pen))
    for s_var, pen in student_obj_terms:
        obj_terms.append((s_var, instance.weights["student"] * pen))

    builder.set_objective(obj_terms)

    pre_constraints = builder.num_constraints
    pre_variables = builder.num_variables

    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    if os.path.exists(log_path):
        os.remove(log_path)

    res = builder.solve(time_limit_sec=time_limit_sec, threads=threads, log_path=log_path)
    elapsed = time.perf_counter() - t0
    log_stats = parse_highs_log(log_path)

    stats = {
        "model": "Graph-Based MIP",
        "status": res["status"],
        "dist_reduced_pct": round(100.0 * dist_red_stats["total_removed"] / max(1, dist_red_stats["total_initial"]), 2),
        "ct_vertices_removed": ct_red_stats["total_removed"],
        "cr_vertices_removed": cr_red_stats["total_removed"],
        "num_cliques": len(cliques_ct),
        "num_special_stars": len(special_stars_ct),
        "num_odd_cycles": len(odd_cycles_ct),
        "pre_constraints": pre_constraints,
        "pre_variables": pre_variables,
        "post_constraints": log_stats["presolve_constraints"] or pre_constraints,
        "post_variables": log_stats["presolve_variables"] or pre_variables,
        "presolve_time_sec": log_stats["presolve_time_sec"],
        "solve_time_sec": round(elapsed, 4),
        "upper_bound": res["upper_bound"],
        "lower_bound": res["lower_bound"],
        "gap_pct": res["gap_pct"],
        "x_vars": x,
        "e_vars": e,
    }
    return builder, stats