from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Tuple


@dataclass(frozen=True)
class TimeOption:
    id: int
    start: int
    length: int
    days: FrozenSet[int]
    weeks: FrozenSet[int]
    penalty: float = 0.0


@dataclass(frozen=True)
class RoomOption:
    room_id: str
    penalty: float = 0.0


@dataclass
class Room:
    id: str
    capacity: int
    unavailable: List[Tuple[int, int, FrozenSet[int], FrozenSet[int]]] = field(default_factory=list)
    travel_times: Dict[str, int] = field(default_factory=dict)


@dataclass
class ClassItem:
    id: str
    course_id: str
    config_id: str
    subpart_id: str
    limit: int
    parent_id: Optional[str] = None
    room_required: bool = True
    time_options: List[TimeOption] = field(default_factory=list)
    room_options: List[RoomOption] = field(default_factory=list)

    def get_time(self, time_id: int) -> TimeOption:
        for t in self.time_options:
            if t.id == time_id:
                return t
        raise KeyError(f"Time ID {time_id} tidak ditemukan pada kelas {self.id}")

    def get_room_option(self, room_id: str) -> RoomOption:
        for r in self.room_options:
            if r.room_id == room_id:
                return r
        raise KeyError(f"Room ID {room_id} tidak ditemukan pada kelas {self.id}")


@dataclass
class Subpart:
    id: str
    config_id: str
    course_id: str
    class_ids: List[str] = field(default_factory=list)


@dataclass
class Configuration:
    id: str
    course_id: str
    subparts: Dict[str, Subpart] = field(default_factory=dict)


@dataclass
class Course:
    id: str
    configs: Dict[str, Configuration] = field(default_factory=dict)


@dataclass
class Student:
    id: str
    course_ids: List[str] = field(default_factory=list)


@dataclass
class DistributionConstraint:
    id: str
    ctype: str
    required: bool
    penalty: float
    params: Tuple[int, ...]
    class_ids: List[str]


@dataclass
class TimetablingInstance:
    name: str
    nr_days: int
    nr_weeks: int
    slots_per_day: int
    weights: Dict[str, float]
    rooms: Dict[str, Room]
    courses: Dict[str, Course]
    classes: Dict[str, ClassItem]
    students: Dict[str, Student]
    constraints: List[DistributionConstraint]

    def get_students_for_course(self, course_id: str) -> List[str]:
        return [s.id for s in self.students.values() if course_id in s.course_ids]

    def get_students_for_class(self, class_id: str) -> List[str]:
        course_id = self.classes[class_id].course_id
        return self.get_students_for_course(course_id)

    def get_classes_for_student(self, student_id: str) -> List[str]:
        student = self.students[student_id]
        result = []
        for cid in student.course_ids:
            course = self.courses[cid]
            for cfg in course.configs.values():
                for sp in cfg.subparts.values():
                    result.extend(sp.class_ids)
        return result