import os
import re
import time
from typing import Any, Dict, List, Tuple
import highspy

from overlap_utils import (
    PAIRWISE_TIME_TYPES,
    is_time_overlap,
    is_time_room_overlap,
    is_time_unavailable,
    violates_pairwise_time_constraint,
)
from schema import TimetablingInstance


class VarRef:
    """Representasi variabel keputusan biner yang terhubung langsung ke kolom HiGHS."""
    __slots__ = ("idx", "name", "value")

    def __init__(self, idx: int, name: str):
        self.idx = idx
        self.name = name
        self.value = None


class HighsMIPBuilder:
    """Pembangun model Mixed Integer Programming (MIP) langsung menggunakan HiGHS API."""

    def __init__(self, name: str):
        self.name = name
        self.vars: List[VarRef] = []
        self._col_costs: List[float] = []
        self._col_lbs: List[float] = []
        self._col_ubs: List[float] = []
        self._rows: List[Tuple[float, float, List[int], List[float]]] = []

    def add_binary_var(self, name: str, lb: float = 0.0, ub: float = 1.0) -> VarRef:
        idx = len(self.vars)
        v = VarRef(idx, name)
        self.vars.append(v)
        self._col_costs.append(0.0)
        self._col_lbs.append(float(lb))
        self._col_ubs.append(float(ub))
        return v

    def add_constraint(
        self, terms: List[Tuple[VarRef, float]], sense: str, rhs: float, name: str = ""
    ) -> None:
        coeff_map: Dict[int, float] = {}
        for var, coef in terms:
            if coef != 0.0:
                coeff_map[var.idx] = coeff_map.get(var.idx, 0.0) + float(coef)

        cols = sorted(k for k, v in coeff_map.items() if abs(v) > 1e-12)
        vals = [coeff_map[k] for k in cols]

        inf = highspy.kHighsInf
        if sense == "<=":
            lb, ub = -inf, float(rhs)
        elif sense == ">=":
            lb, ub = float(rhs), inf
        elif sense == "==":
            lb, ub = float(rhs), float(rhs)
        else:
            raise ValueError(f"Sense tidak dikenal: {sense}")

        self._rows.append((lb, ub, cols, vals))

    def set_objective(self, terms: List[Tuple[VarRef, float]]) -> None:
        for var, coef in terms:
            self._col_costs[var.idx] += float(coef)

    @property
    def num_variables(self) -> int:
        return len(self.vars)

    @property
    def num_constraints(self) -> int:
        return len(self._rows)

    def solve(self, time_limit_sec: int, threads: int, log_path: str) -> Dict[str, Any]:
        h = highspy.Highs()
        try:
            h.setOptionValue("log_to_console", False)
        except Exception:
            h.silent()
        try:
            h.setOptionValue("log_file", log_path)
        except Exception:
            pass
        try:
            h.setOptionValue("time_limit", float(time_limit_sec))
            h.setOptionValue("threads", int(threads))
            h.setOptionValue("mip_rel_gap", 0.0)
        except Exception:
            pass

        for idx in range(len(self.vars)):
            h.addCol(self._col_costs[idx], self._col_lbs[idx], self._col_ubs[idx], 0, [], [])
            h.changeColIntegrality(idx, highspy.HighsVarType.kInteger)

        for lb, ub, cols, vals in self._rows:
            h.addRow(lb, ub, len(cols), cols, vals)

        h.run()

        model_status = h.getModelStatus()
        status_str = h.modelStatusToString(model_status)
        is_opt = model_status == highspy.HighsModelStatus.kOptimal

        info = h.getInfo()
        sol = h.getSolution()
        col_vals = list(sol.col_value) if len(sol.col_value) > 0 else []

        if col_vals:
            for v in self.vars:
                v.value = float(col_vals[v.idx])

        obj_val = float(info.objective_function_value) if col_vals else None
        dual_bound = getattr(info, "mip_dual_bound", None)
        if dual_bound is not None and abs(dual_bound) < 1e20:
            dual_bound = round(float(dual_bound), 4)
        else:
            dual_bound = round(obj_val, 4) if (is_opt and obj_val is not None) else None

        raw_gap = getattr(info, "mip_gap", None)
        if is_opt:
            gap_pct = 0.0
        elif raw_gap is not None and abs(raw_gap) < 1e20:
            gap_pct = round(float(raw_gap) * 100.0, 4)
        else:
            gap_pct = None

        return {
            "status": status_str,
            "is_optimal": is_opt,
            "upper_bound": round(obj_val, 4) if obj_val is not None else None,
            "lower_bound": dual_bound,
            "gap_pct": gap_pct,
        }


def get_val(obj: Any):
    if obj is None:
        return None
    if hasattr(obj, "value"):
        v = obj.value
        return v() if callable(v) else v
    return None


def parse_highs_log(log_path: str) -> Dict[str, Any]:
    info = {
        "presolve_constraints": None,
        "presolve_variables": None,
        "presolve_time_sec": 0.0,
    }
    if not os.path.exists(log_path):
        return info
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    m_pre = re.search(r"Presolved model has (\d+) rows, (\d+) cols", text)
    if m_pre:
        info["presolve_constraints"] = int(m_pre.group(1))
        info["presolve_variables"] = int(m_pre.group(2))

    m_time = re.search(r"Presolve\s*:\s*([0-9.]+)", text)
    if m_time:
        info["presolve_time_sec"] = float(m_time.group(1))

    return info


def build_and_solve_basic_mip(
    instance: TimetablingInstance,
    time_limit_sec: int = 300,
    threads: int = 4,
    log_path: str = "results/basic_highs.log",
) -> Tuple[HighsMIPBuilder, Dict[str, Any]]:
    t0 = time.perf_counter()
    builder = HighsMIPBuilder(f"BasicMIP_{instance.name}")

    # 1. Variabel Keputusan Utama x_{c,t,r}, y_{c,t}, w_{c,r}
    x: Dict[Tuple[str, int, str], VarRef] = {}
    y: Dict[Tuple[str, int], VarRef] = {}
    w: Dict[Tuple[str, str], VarRef] = {}

    for cid, cls in instance.classes.items():
        for t in cls.time_options:
            y[(cid, t.id)] = builder.add_binary_var(f"y_{cid}_{t.id}")
        for ro in cls.room_options:
            w[(cid, ro.room_id)] = builder.add_binary_var(f"w_{cid}_{ro.room_id}")
        for t in cls.time_options:
            for ro in cls.room_options:
                room = instance.rooms[ro.room_id]
                if not is_time_unavailable(t, room.unavailable):
                    x[(cid, t.id, ro.room_id)] = builder.add_binary_var(f"x_{cid}_{t.id}_{ro.room_id}")

    # 2. Primary Scheduling Constraints
    for cid, cls in instance.classes.items():
        valid_x = [
            (x[(cid, t.id, ro.room_id)], 1.0)
            for t in cls.time_options
            for ro in cls.room_options
            if (cid, t.id, ro.room_id) in x
        ]
        builder.add_constraint(valid_x, "==", 1.0, f"assign_{cid}")

        for t in cls.time_options:
            rx = [(x[(cid, t.id, ro.room_id)], 1.0) for ro in cls.room_options if (cid, t.id, ro.room_id) in x]
            rx.append((y[(cid, t.id)], -1.0))
            builder.add_constraint(rx, "==", 0.0, f"link_y_{cid}_{t.id}")

        for ro in cls.room_options:
            tx = [(x[(cid, t.id, ro.room_id)], 1.0) for t in cls.time_options if (cid, t.id, ro.room_id) in x]
            tx.append((w[(cid, ro.room_id)], -1.0))
            builder.add_constraint(tx, "==", 0.0, f"link_w_{cid}_{ro.room_id}")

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

    # 3. Distribution Constraints (Pairwise tanpa reduksi graf)
    dist_obj_terms: List[Tuple[VarRef, float]] = []
    for dc in instance.constraints:
        if dc.ctype in PAIRWISE_TIME_TYPES:
            for i in range(len(dc.class_ids)):
                for j in range(i + 1, len(dc.class_ids)):
                    c1_id, c2_id = dc.class_ids[i], dc.class_ids[j]
                    if c1_id == c2_id:
                        continue
                    c1, c2 = instance.classes[c1_id], instance.classes[c2_id]
                    for t1 in c1.time_options:
                        for t2 in c2.time_options:
                            if violates_pairwise_time_constraint(dc.ctype, dc.params, t1, t2, i, j):
                                if dc.required:
                                    builder.add_constraint(
                                        [(y[(c1_id, t1.id)], 1.0), (y[(c2_id, t2.id)], 1.0)], "<=", 1.0
                                    )
                                elif dc.penalty > 0:
                                    p_var = builder.add_binary_var(f"p_{dc.id}_{c1_id}_{t1.id}_{c2_id}_{t2.id}")
                                    builder.add_constraint(
                                        [(y[(c1_id, t1.id)], 1.0), (y[(c2_id, t2.id)], 1.0), (p_var, -1.0)],
                                        "<=",
                                        1.0,
                                    )
                                    dist_obj_terms.append((p_var, dc.penalty))

        if dc.ctype == "SameAttendees":
            for i in range(len(dc.class_ids)):
                for j in range(i + 1, len(dc.class_ids)):
                    c1_id, c2_id = dc.class_ids[i], dc.class_ids[j]
                    if c1_id == c2_id:
                        continue
                    c1, c2 = instance.classes[c1_id], instance.classes[c2_id]
                    for t1 in c1.time_options:
                        for r1 in c1.room_options:
                            if (c1_id, t1.id, r1.room_id) not in x:
                                continue
                            for t2 in c2.time_options:
                                for r2 in c2.room_options:
                                    if (c2_id, t2.id, r2.room_id) not in x:
                                        continue
                                    if is_time_room_overlap(
                                        t1, instance.rooms[r1.room_id], t2, instance.rooms[r2.room_id]
                                    ):
                                        v1 = x[(c1_id, t1.id, r1.room_id)]
                                        v2 = x[(c2_id, t2.id, r2.room_id)]
                                        if dc.required:
                                            builder.add_constraint([(v1, 1.0), (v2, 1.0)], "<=", 1.0)
                                        elif dc.penalty > 0:
                                            p_var = builder.add_binary_var(
                                                f"p_sa_{dc.id}_{c1_id}_{t1.id}_{r1.room_id}_{c2_id}_{t2.id}_{r2.room_id}"
                                            )
                                            builder.add_constraint(
                                                [(v1, 1.0), (v2, 1.0), (p_var, -1.0)], "<=", 1.0
                                            )
                                            dist_obj_terms.append((p_var, dc.penalty))

        if dc.ctype == "SameRoom":
            for i in range(len(dc.class_ids)):
                for j in range(i + 1, len(dc.class_ids)):
                    c1_id, c2_id = dc.class_ids[i], dc.class_ids[j]
                    c1, c2 = instance.classes[c1_id], instance.classes[c2_id]
                    for r1 in c1.room_options:
                        other_rooms = [
                            (w[(c2_id, r2.room_id)], 1.0) for r2 in c2.room_options if r2.room_id != r1.room_id
                        ]
                        if not other_rooms:
                            continue
                        if dc.required:
                            builder.add_constraint([(w[(c1_id, r1.room_id)], 1.0)] + other_rooms, "<=", 1.0)
                        elif dc.penalty > 0:
                            p_var = builder.add_binary_var(f"p_sr_{dc.id}_{c1_id}_{c2_id}_{r1.room_id}")
                            builder.add_constraint(
                                [(w[(c1_id, r1.room_id)], 1.0)] + other_rooms + [(p_var, -1.0)], "<=", 1.0
                            )
                            dist_obj_terms.append((p_var, dc.penalty))

        if dc.ctype == "DifferentRoom":
            for i in range(len(dc.class_ids)):
                for j in range(i + 1, len(dc.class_ids)):
                    c1_id, c2_id = dc.class_ids[i], dc.class_ids[j]
                    common_r = {r.room_id for r in instance.classes[c1_id].room_options} & {
                        r.room_id for r in instance.classes[c2_id].room_options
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

    # 4. Student Sectioning & Student Conflicts
    e: Dict[Tuple[str, str], VarRef] = {}
    b: Dict[Tuple[str, str], VarRef] = {}

    for sid, student in instance.students.items():
        for course_id in student.course_ids:
            course = instance.courses[course_id]
            if len(course.configs) == 1:
                cfg = next(iter(course.configs.values()))
                for sp in cfg.subparts.values():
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

    # Class capacity & parent-child
    for cid, cls in instance.classes.items():
        s_vars = [(e[(sid, cid)], 1.0) for sid in instance.students if (sid, cid) in e]
        if s_vars:
            builder.add_constraint(s_vars, "<=", float(cls.limit))
        if cls.parent_id:
            for sid in instance.students:
                if (sid, cid) in e and (sid, cls.parent_id) in e:
                    builder.add_constraint([(e[(sid, cid)], 1.0), (e[(sid, cls.parent_id)], -1.0)], "<=", 0.0)

    # Pairwise class overlap & student conflict
    all_cids = sorted(instance.classes.keys())
    chi_vars: List[VarRef] = []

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

            o_var = builder.add_binary_var(f"o_{c1_id}_{c2_id}")

            for t1 in c1.time_options:
                for t2 in c2.time_options:
                    if is_time_overlap(t1, t2):
                        builder.add_constraint(
                            [(y[(c1_id, t1.id)], 1.0), (y[(c2_id, t2.id)], 1.0), (o_var, -1.0)], "<=", 1.0
                        )
                    else:
                        for r1 in c1.room_options:
                            if (c1_id, t1.id, r1.room_id) not in x:
                                continue
                            for r2 in c2.room_options:
                                if (c2_id, t2.id, r2.room_id) not in x:
                                    continue
                                if is_time_room_overlap(
                                    t1, instance.rooms[r1.room_id], t2, instance.rooms[r2.room_id]
                                ):
                                    builder.add_constraint(
                                        [
                                            (x[(c1_id, t1.id, r1.room_id)], 1.0),
                                            (x[(c2_id, t2.id, r2.room_id)], 1.0),
                                            (o_var, -1.0),
                                        ],
                                        "<=",
                                        1.0,
                                    )

            for sid in common_students:
                chi = builder.add_binary_var(f"chi_{sid}_{c1_id}_{c2_id}")
                builder.add_constraint(
                    [(o_var, 1.0), (e[(sid, c1_id)], 1.0), (e[(sid, c2_id)], 1.0), (chi, -1.0)], "<=", 2.0
                )
                chi_vars.append(chi)

    # 5. Objective Function
    obj_terms: List[Tuple[VarRef, float]] = []
    for cid, cls in instance.classes.items():
        for t in cls.time_options:
            obj_terms.append((y[(cid, t.id)], instance.weights["time"] * t.penalty))
        for ro in cls.room_options:
            obj_terms.append((w[(cid, ro.room_id)], instance.weights["room"] * ro.penalty))
    for p_var, pen in dist_obj_terms:
        obj_terms.append((p_var, instance.weights["distribution"] * pen))
    for chi in chi_vars:
        obj_terms.append((chi, instance.weights["student"]))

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
        "model": "Basic MIP",
        "status": res["status"],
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