import os
import xml.etree.ElementTree as ET
from typing import Dict, FrozenSet, List, Tuple
import pandas as pd

from schema import (
    ClassItem,
    Configuration,
    Course,
    DistributionConstraint,
    Room,
    RoomOption,
    Student,
    Subpart,
    TimeOption,
    TimetablingInstance,
)


def _parse_int_set(text: str) -> FrozenSet[int]:
    text = str(text).strip()
    if not text or text.lower() == "nan":
        return frozenset()
    return frozenset(int(float(x)) for x in text.split("|") if x.strip() != "")

def _parse_bitstring(bits: str) -> FrozenSet[int]:
    return frozenset(i for i, ch in enumerate(bits.strip()) if ch == "1")


def generate_toy_instance_csv(folder_path: str) -> None:
    """Membuat dataset mini realistis untuk pengujian ekuivalensi Basic vs Graph MIP."""
    os.makedirs(folder_path, exist_ok=True)

    pd.DataFrame(
        [
            {
                "name": "toy_instance",
                "nr_days": 5,
                "nr_weeks": 2,
                "slots_per_day": 12,
                "psi_time": 1.0,
                "psi_room": 1.0,
                "psi_distribution": 2.0,
                "psi_student": 5.0,
            }
        ]
    ).to_csv(os.path.join(folder_path, "meta.csv"), index=False)

    pd.DataFrame(
        [
            {"room_id": "R101", "capacity": 40, "unavailable": "10|2|0|0|1", "travel_times": "R102:1"},
            {"room_id": "R102", "capacity": 30, "unavailable": "", "travel_times": "R101:1"},
        ]
    ).to_csv(os.path.join(folder_path, "rooms.csv"), index=False)

    pd.DataFrame(
        [
            {"class_id": "C1", "course_id": "CS101", "config_id": "CFG1", "subpart_id": "SP1", "limit": 12, "parent_id": "", "room_required": True},
            {"class_id": "C2", "course_id": "CS101", "config_id": "CFG1", "subpart_id": "SP2", "limit": 6, "parent_id": "C1", "room_required": True},
            {"class_id": "C3", "course_id": "CS101", "config_id": "CFG1", "subpart_id": "SP2", "limit": 6, "parent_id": "C1", "room_required": True},
            {"class_id": "C4", "course_id": "CS102", "config_id": "CFG2", "subpart_id": "SP3", "limit": 12, "parent_id": "", "room_required": True},
            {"class_id": "C5", "course_id": "MATH101", "config_id": "CFG3", "subpart_id": "SP4", "limit": 8, "parent_id": "", "room_required": True},
            {"class_id": "C6", "course_id": "MATH101", "config_id": "CFG3", "subpart_id": "SP4", "limit": 8, "parent_id": "", "room_required": True},
        ]
    ).to_csv(os.path.join(folder_path, "classes.csv"), index=False)

    pd.DataFrame(
        [
            # C1: fixed time (memicu Reduction by Fixed Vertices!)
            {"class_id": "C1", "time_id": 0, "start": 0, "length": 2, "days": "0", "weeks": "0|1", "penalty": 0},
            # C2 & C3: praktikum paralel
            {"class_id": "C2", "time_id": 0, "start": 0, "length": 2, "days": "0", "weeks": "0|1", "penalty": 0},
            {"class_id": "C2", "time_id": 1, "start": 2, "length": 2, "days": "0", "weeks": "0|1", "penalty": 1},
            {"class_id": "C2", "time_id": 2, "start": 4, "length": 2, "days": "1", "weeks": "0|1", "penalty": 0},
            {"class_id": "C3", "time_id": 0, "start": 2, "length": 2, "days": "0", "weeks": "0|1", "penalty": 0},
            {"class_id": "C3", "time_id": 1, "start": 4, "length": 2, "days": "1", "weeks": "0|1", "penalty": 2},
            # C4: CS102
            {"class_id": "C4", "time_id": 0, "start": 0, "length": 2, "days": "0", "weeks": "0|1", "penalty": 0},
            {"class_id": "C4", "time_id": 1, "start": 2, "length": 2, "days": "0", "weeks": "0|1", "penalty": 1},
            {"class_id": "C4", "time_id": 2, "start": 0, "length": 2, "days": "2", "weeks": "0|1", "penalty": 0},
            # C5 & C6: MATH101
            {"class_id": "C5", "time_id": 0, "start": 0, "length": 2, "days": "0", "weeks": "0|1", "penalty": 0},
            {"class_id": "C5", "time_id": 1, "start": 3, "length": 2, "days": "0", "weeks": "0|1", "penalty": 0},
            {"class_id": "C6", "time_id": 0, "start": 3, "length": 2, "days": "0", "weeks": "0|1", "penalty": 1},
            {"class_id": "C6", "time_id": 1, "start": 0, "length": 2, "days": "2", "weeks": "0|1", "penalty": 0},
        ]
    ).to_csv(os.path.join(folder_path, "times.csv"), index=False)

    pd.DataFrame(
        [
            {"class_id": "C1", "room_id": "R101", "penalty": 0},
            {"class_id": "C2", "room_id": "R101", "penalty": 1},
            {"class_id": "C2", "room_id": "R102", "penalty": 0},
            {"class_id": "C3", "room_id": "R101", "penalty": 0},
            {"class_id": "C3", "room_id": "R102", "penalty": 1},
            {"class_id": "C4", "room_id": "R101", "penalty": 0},
            {"class_id": "C4", "room_id": "R102", "penalty": 2},
            {"class_id": "C5", "room_id": "R101", "penalty": 0},
            {"class_id": "C5", "room_id": "R102", "penalty": 0},
            {"class_id": "C6", "room_id": "R101", "penalty": 1},
            {"class_id": "C6", "room_id": "R102", "penalty": 0},
        ]
    ).to_csv(os.path.join(folder_path, "room_options.csv"), index=False)

    students = []
    for i in range(1, 11):
        if i <= 4:
            courses = "CS101|CS102|MATH101"
        elif i <= 7:
            courses = "CS101|MATH101"
        else:
            courses = "CS102|MATH101"
        students.append({"student_id": f"S{i:02d}", "course_ids": courses})
    pd.DataFrame(students).to_csv(os.path.join(folder_path, "students.csv"), index=False)

    pd.DataFrame(
        [
            {"constraint_id": "D1", "ctype": "SameAttendees", "required": True, "penalty": 0, "params": "", "class_ids": "C1|C2|C3"},
            {"constraint_id": "D2", "ctype": "NotOverlap", "required": True, "penalty": 0, "params": "", "class_ids": "C1|C2"},  # Redundan dgn D1!
            {"constraint_id": "D3", "ctype": "DifferentDays", "required": True, "penalty": 0, "params": "", "class_ids": "C1|C4"},
            {"constraint_id": "D4", "ctype": "MinGap", "required": False, "penalty": 3, "params": "1", "class_ids": "C4|C5"},
            {"constraint_id": "D5", "ctype": "SameStart", "required": False, "penalty": 2, "params": "", "class_ids": "C2|C6"},
            {"constraint_id": "D6", "ctype": "Overlap", "required": False, "penalty": 0, "params": "", "class_ids": "C5|C6"},  # Zero penalty -> redundan!
        ]
    ).to_csv(os.path.join(folder_path, "constraints.csv"), index=False)


def load_local_csv(folder_path: str) -> TimetablingInstance:
    meta_df = pd.read_csv(os.path.join(folder_path, "meta.csv"), dtype=str, keep_default_na=False).iloc[0]
    rooms_df = pd.read_csv(os.path.join(folder_path, "rooms.csv"), dtype=str, keep_default_na=False)
    classes_df = pd.read_csv(os.path.join(folder_path, "classes.csv"), dtype=str, keep_default_na=False)
    times_df = pd.read_csv(os.path.join(folder_path, "times.csv"), dtype=str, keep_default_na=False)
    ropt_df = pd.read_csv(os.path.join(folder_path, "room_options.csv"), dtype=str, keep_default_na=False)
    students_df = pd.read_csv(os.path.join(folder_path, "students.csv"), dtype=str, keep_default_na=False)
    cons_df = pd.read_csv(os.path.join(folder_path, "constraints.csv"), dtype=str, keep_default_na=False)

    rooms: Dict[str, Room] = {}
    for _, row in rooms_df.iterrows():
        unavail_list = []
        u_str = row.get("unavailable", "").strip()
        if u_str and u_str.lower() != "nan":
            for block in u_str.split(";"):
                parts = block.split("|")
                if len(parts) >= 4:
                    unavail_list.append(
                        (
                            int(float(parts[0])),
                            int(float(parts[1])),
                            _parse_int_set(parts[2].replace(",", "|")),
                            _parse_int_set(parts[3].replace(",", "|")),
                        )
                    )
        travel_dict = {}
        t_str = row.get("travel_times", "").strip()
        if t_str and t_str.lower() != "nan":
            for item in t_str.split(";"):
                if ":" in item:
                    dest, val = item.split(":")
                    travel_dict[dest.strip()] = int(float(val))
        rooms[row["room_id"].strip()] = Room(
            id=row["room_id"].strip(),
            capacity=int(float(row["capacity"])),
            unavailable=unavail_list,
            travel_times=travel_dict,
        )

    rooms["DUMMY_ROOM"] = Room(id="DUMMY_ROOM", capacity=999999)

    classes: Dict[str, ClassItem] = {}
    courses: Dict[str, Course] = {}

    for _, row in classes_df.iterrows():
        cid = row["class_id"].strip()
        course_id = row["course_id"].strip()
        cfg_id = row["config_id"].strip()
        sp_id = row["subpart_id"].strip()
        parent_raw = row.get("parent_id", "").strip()
        parent_id = None if (not parent_raw or parent_raw.lower() == "nan") else parent_raw
        req_raw = row.get("room_required", "true").strip().lower()
        room_req = req_raw not in {"false", "0", "no"}

        cls_obj = ClassItem(
            id=cid,
            course_id=course_id,
            config_id=cfg_id,
            subpart_id=sp_id,
            limit=int(float(row["limit"])),
            parent_id=parent_id,
            room_required=room_req,
        )
        if not room_req:
            cls_obj.room_options.append(RoomOption(room_id="DUMMY_ROOM", penalty=0.0))

        classes[cid] = cls_obj

        if course_id not in courses:
            courses[course_id] = Course(id=course_id)
        if cfg_id not in courses[course_id].configs:
            courses[course_id].configs[cfg_id] = Configuration(id=cfg_id, course_id=course_id)
        if sp_id not in courses[course_id].configs[cfg_id].subparts:
            courses[course_id].configs[cfg_id].subparts[sp_id] = Subpart(
                id=sp_id, config_id=cfg_id, course_id=course_id
            )
        courses[course_id].configs[cfg_id].subparts[sp_id].class_ids.append(cid)

    for _, row in times_df.iterrows():
        cid = row["class_id"].strip()
        pen_raw = row.get("penalty", "0").strip()
        classes[cid].time_options.append(
            TimeOption(
                id=int(float(row["time_id"])),
                start=int(float(row["start"])),
                length=int(float(row["length"])),
                days=_parse_int_set(row["days"]),
                weeks=_parse_int_set(row["weeks"]),
                penalty=float(pen_raw) if pen_raw else 0.0,
            )
        )

    for _, row in ropt_df.iterrows():
        cid = row["class_id"].strip()
        pen_raw = row.get("penalty", "0").strip()
        if classes[cid].room_required:
            classes[cid].room_options.append(
                RoomOption(room_id=row["room_id"].strip(), penalty=float(pen_raw) if pen_raw else 0.0)
            )

    students: Dict[str, Student] = {}
    for _, row in students_df.iterrows():
        sid = row["student_id"].strip()
        c_list = [x.strip() for x in row["course_ids"].split("|") if x.strip()]
        students[sid] = Student(id=sid, course_ids=c_list)

    constraints: List[DistributionConstraint] = []
    for _, row in cons_df.iterrows():
        p_raw = row.get("params", "").strip()
        params = tuple(int(float(x)) for x in p_raw.split("|") if x.strip() and x.lower() != "nan")
        c_list = [x.strip() for x in row["class_ids"].split("|") if x.strip()]
        req_raw = row["required"].strip().lower()
        pen_raw = row.get("penalty", "0").strip()
        constraints.append(
            DistributionConstraint(
                id=row["constraint_id"].strip(),
                ctype=row["ctype"].strip(),
                required=req_raw in {"true", "1", "yes"},
                penalty=float(pen_raw) if pen_raw else 0.0,
                params=params,
                class_ids=c_list,
            )
        )

    return TimetablingInstance(
        name=meta_df["name"].strip(),
        nr_days=int(float(meta_df["nr_days"])),
        nr_weeks=int(float(meta_df["nr_weeks"])),
        slots_per_day=int(float(meta_df["slots_per_day"])),
        weights={
            "time": float(meta_df["psi_time"]),
            "room": float(meta_df["psi_room"]),
            "distribution": float(meta_df["psi_distribution"]),
            "student": float(meta_df["psi_student"]),
        },
        rooms=rooms,
        courses=courses,
        classes=classes,
        students=students,
        constraints=constraints,
    )

def load_itc2019_xml(xml_path: str) -> TimetablingInstance:
    """Parser XML standar kompetisi ITC 2019 (menggunakan xml.etree.ElementTree bawaan)."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    opt = root.find("optimization")
    weights = {
        "time": float(opt.attrib.get("time", 1)),
        "room": float(opt.attrib.get("room", 1)),
        "distribution": float(opt.attrib.get("distribution", 1)),
        "student": float(opt.attrib.get("student", 1)),
    }

    rooms: Dict[str, Room] = {"DUMMY_ROOM": Room(id="DUMMY_ROOM", capacity=999999)}
    for r_el in root.find("rooms").findall("room"):
        rid = r_el.attrib["id"]
        cap = int(r_el.attrib["capacity"])
        travel = {t_el.attrib["room"]: int(t_el.attrib["value"]) for t_el in r_el.findall("travel")}
        unavail = [
            (
                int(u_el.attrib["start"]),
                int(u_el.attrib["length"]),
                _parse_bitstring(u_el.attrib["days"]),
                _parse_bitstring(u_el.attrib["weeks"]),
            )
            for u_el in r_el.findall("unavailable")
        ]
        rooms[rid] = Room(id=rid, capacity=cap, unavailable=unavail, travel_times=travel)

    courses: Dict[str, Course] = {}
    classes: Dict[str, ClassItem] = {}
    for c_el in root.find("courses").findall("course"):
        course_id = c_el.attrib["id"]
        course_obj = Course(id=course_id)
        for cfg_el in c_el.findall("config"):
            cfg_id = cfg_el.attrib["id"]
            cfg_obj = Configuration(id=cfg_id, course_id=course_id)
            for sp_el in cfg_el.findall("subpart"):
                sp_id = sp_el.attrib["id"]
                sp_obj = Subpart(id=sp_id, config_id=cfg_id, course_id=course_id)
                for cls_el in sp_el.findall("class"):
                    cls_id = cls_el.attrib["id"]
                    limit = int(cls_el.attrib["limit"])
                    parent_id = cls_el.attrib.get("parent")
                    room_req = cls_el.attrib.get("room", "true").lower() != "false"
                    cls_obj = ClassItem(
                        id=cls_id,
                        course_id=course_id,
                        config_id=cfg_id,
                        subpart_id=sp_id,
                        limit=limit,
                        parent_id=parent_id,
                        room_required=room_req,
                    )
                    if not room_req:
                        cls_obj.room_options.append(RoomOption(room_id="DUMMY_ROOM", penalty=0.0))
                    else:
                        for ro_el in cls_el.findall("room"):
                            cls_obj.room_options.append(
                                RoomOption(room_id=ro_el.attrib["id"], penalty=float(ro_el.attrib.get("penalty", 0)))
                            )
                    for idx, to_el in enumerate(cls_el.findall("time")):
                        cls_obj.time_options.append(
                            TimeOption(
                                id=idx,
                                start=int(to_el.attrib["start"]),
                                length=int(to_el.attrib["length"]),
                                days=_parse_bitstring(to_el.attrib["days"]),
                                weeks=_parse_bitstring(to_el.attrib["weeks"]),
                                penalty=float(to_el.attrib.get("penalty", 0)),
                            )
                        )
                    classes[cls_id] = cls_obj
                    sp_obj.class_ids.append(cls_id)
                cfg_obj.subparts[sp_id] = sp_obj
            course_obj.configs[cfg_id] = cfg_obj
        courses[course_id] = course_obj

    students: Dict[str, Student] = {}
    st_root = root.find("students")
    if st_root is not None:
        for s_el in st_root.findall("student"):
            sid = s_el.attrib["id"]
            c_ids = [ce.attrib["id"] for ce in s_el.findall("course")]
            students[sid] = Student(id=sid, course_ids=c_ids)

    constraints: List[DistributionConstraint] = []
    d_root = root.find("distributions")
    if d_root is not None:
        for idx, d_el in enumerate(d_root.findall("distribution")):
            raw_type = d_el.attrib["type"]
            if "(" in raw_type:
                ctype = raw_type.split("(")[0]
                p_str = raw_type.split("(")[1].rstrip(")")
                params = tuple(int(x.strip()) for x in p_str.split(",") if x.strip())
            else:
                ctype = raw_type
                params = ()
            req = d_el.attrib.get("required", "false").lower() == "true"
            pen = float(d_el.attrib.get("penalty", 0))
            c_ids = [ce.attrib["id"] for ce in d_el.findall("class")]
            constraints.append(
                DistributionConstraint(
                    id=f"DIST_{idx}",
                    ctype=ctype,
                    required=req,
                    penalty=pen,
                    params=params,
                    class_ids=c_ids,
                )
            )

    return TimetablingInstance(
        name=root.attrib.get("name", os.path.basename(xml_path)),
        nr_days=int(root.attrib["nrDays"]),
        nr_weeks=int(root.attrib["nrWeeks"]),
        slots_per_day=int(root.attrib["slotsPerDay"]),
        weights=weights,
        rooms=rooms,
        courses=courses,
        classes=classes,
        students=students,
        constraints=constraints,
    )