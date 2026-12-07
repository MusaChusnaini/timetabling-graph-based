from typing import Any, Dict, List, Tuple

from mip_basic import VarRef, get_val
from overlap_utils import (
    PAIRWISE_TIME_TYPES,
    is_time_overlap,
    is_time_room_overlap,
    is_time_unavailable,
    violates_pairwise_time_constraint,
)
from schema import TimetablingInstance


def validate_solution(
    instance: TimetablingInstance,
    x_vars: Dict[Tuple[str, int, str], VarRef],
    e_vars: Dict[Tuple[str, str], VarRef],
) -> Dict[str, Any]:
    errors: List[str] = []

    # 1. Ekstrak jadwal aktif tiap kelas
    schedule: Dict[str, Tuple[int, str]] = {}
    for (cid, tid, rid), var in x_vars.items():
        val = get_val(var)
        if val is not None and round(val) == 1:
            if cid in schedule:
                errors.append(f"Kelas {cid} dijadwalkan lebih dari satu kali!")
            schedule[cid] = (tid, rid)

    for cid in instance.classes:
        if cid not in schedule:
            errors.append(f"Kelas {cid} belum mendapatkan jadwal!")

    if errors:
        return {"is_valid": False, "errors": errors, "recomputed_objective": None}

    # 2. Cek ketersediaan ruangan & anti double-booking ruangan
    cids = sorted(instance.classes.keys())
    for cid, (tid, rid) in schedule.items():
        t_obj = instance.classes[cid].get_time(tid)
        r_obj = instance.rooms[rid]
        if is_time_unavailable(t_obj, r_obj.unavailable):
            errors.append(f"Kelas {cid} ditempatkan di ruang {rid} saat waktu tidak tersedia.")

    for i in range(len(cids)):
        c1 = cids[i]
        t1_id, r1_id = schedule[c1]
        if r1_id == "DUMMY_ROOM":
            continue
        t1 = instance.classes[c1].get_time(t1_id)
        for j in range(i + 1, len(cids)):
            c2 = cids[j]
            t2_id, r2_id = schedule[c2]
            if r1_id == r2_id:
                t2 = instance.classes[c2].get_time(t2_id)
                if is_time_overlap(t1, t2):
                    errors.append(f"Double-booking ruang {r1_id} antara kelas {c1} dan {c2}.")

    # 3. Cek Hard & Soft Distribution Constraints
    dist_penalty_total = 0.0
    for dc in instance.constraints:
        if dc.ctype in PAIRWISE_TIME_TYPES:
            for i in range(len(dc.class_ids)):
                for j in range(i + 1, len(dc.class_ids)):
                    c1, c2 = dc.class_ids[i], dc.class_ids[j]
                    if c1 == c2:
                        continue
                    t1 = instance.classes[c1].get_time(schedule[c1][0])
                    t2 = instance.classes[c2].get_time(schedule[c2][0])
                    if violates_pairwise_time_constraint(dc.ctype, dc.params, t1, t2, i, j):
                        if dc.required:
                            errors.append(f"Pelanggaran hard constraint {dc.id} ({dc.ctype}) pada {c1}, {c2}.")
                        else:
                            dist_penalty_total += dc.penalty

        if dc.ctype == "SameAttendees":
            for i in range(len(dc.class_ids)):
                for j in range(i + 1, len(dc.class_ids)):
                    c1, c2 = dc.class_ids[i], dc.class_ids[j]
                    t1 = instance.classes[c1].get_time(schedule[c1][0])
                    r1 = instance.rooms[schedule[c1][1]]
                    t2 = instance.classes[c2].get_time(schedule[c2][0])
                    r2 = instance.rooms[schedule[c2][1]]
                    if is_time_room_overlap(t1, r1, t2, r2):
                        if dc.required:
                            errors.append(f"Pelanggaran hard SameAttendees (travel) antara {c1} dan {c2}.")
                        else:
                            dist_penalty_total += dc.penalty

        if dc.ctype == "SameRoom":
            for i in range(len(dc.class_ids)):
                for j in range(i + 1, len(dc.class_ids)):
                    c1, c2 = dc.class_ids[i], dc.class_ids[j]
                    if schedule[c1][1] != schedule[c2][1]:
                        if dc.required:
                            errors.append(f"Pelanggaran hard SameRoom antara {c1} dan {c2}.")
                        else:
                            dist_penalty_total += dc.penalty

        if dc.ctype == "DifferentRoom":
            for i in range(len(dc.class_ids)):
                for j in range(i + 1, len(dc.class_ids)):
                    c1, c2 = dc.class_ids[i], dc.class_ids[j]
                    if schedule[c1][1] == schedule[c2][1]:
                        if dc.required:
                            errors.append(f"Pelanggaran hard DifferentRoom antara {c1} dan {c2}.")
                        else:
                            dist_penalty_total += dc.penalty

    # 4. Cek Student Sectioning, Kuota Kelas, dan Konflik Mahasiswa
    enrolled: Dict[str, List[str]] = {cid: [] for cid in instance.classes}
    student_classes: Dict[str, List[str]] = {sid: [] for sid in instance.students}

    for (sid, cid), var in e_vars.items():
        val = get_val(var)
        if val is not None and round(val) == 1:
            enrolled[cid].append(sid)
            student_classes[sid].append(cid)

    for cid, cls in instance.classes.items():
        if len(enrolled[cid]) > cls.limit:
            errors.append(f"Kapasitas kelas {cid} terlampaui ({len(enrolled[cid])} > {cls.limit}).")
        if cls.parent_id:
            for sid in enrolled[cid]:
                if sid not in enrolled[cls.parent_id]:
                    errors.append(f"Mahasiswa {sid} ikut anak {cid} tanpa ikut induk {cls.parent_id}.")

    student_conflicts = 0
    for sid, clist in student_classes.items():
        for i in range(len(clist)):
            c1 = clist[i]
            t1 = instance.classes[c1].get_time(schedule[c1][0])
            r1 = instance.rooms[schedule[c1][1]]
            for j in range(i + 1, len(clist)):
                c2 = clist[j]
                t2 = instance.classes[c2].get_time(schedule[c2][0])
                r2 = instance.rooms[schedule[c2][1]]
                if is_time_overlap(t1, t2) or is_time_room_overlap(t1, r1, t2, r2):
                    student_conflicts += 1

    # 5. Hitung ulang Total Nilai Objektif
    time_pen = sum(instance.classes[cid].get_time(tid).penalty for cid, (tid, _) in schedule.items())
    room_pen = sum(instance.classes[cid].get_room_option(rid).penalty for cid, (_, rid) in schedule.items())

    total_obj = (
        instance.weights["time"] * time_pen
        + instance.weights["room"] * room_pen
        + instance.weights["distribution"] * dist_penalty_total
        + instance.weights["student"] * student_conflicts
    )

    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "recomputed_objective": round(total_obj, 4),
        "breakdown": {
            "time_penalty": time_pen,
            "room_penalty": room_pen,
            "distribution_penalty": dist_penalty_total,
            "student_conflicts": student_conflicts,
        },
        "schedule": schedule,
    }