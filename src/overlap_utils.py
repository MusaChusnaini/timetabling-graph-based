from typing import FrozenSet, List, Tuple
from schema import Room, TimeOption


def is_time_overlap(t1: TimeOption, t2: TimeOption) -> bool:
    if not (t1.weeks & t2.weeks):
        return False
    if not (t1.days & t2.days):
        return False
    return (t1.start < t2.start + t2.length) and (t2.start < t1.start + t1.length)


def is_time_unavailable(
    t: TimeOption,
    unavailable_list: List[Tuple[int, int, FrozenSet[int], FrozenSet[int]]],
) -> bool:
    for u_start, u_len, u_days, u_weeks in unavailable_list:
        if (t.weeks & u_weeks) and (t.days & u_days):
            if (t.start < u_start + u_len) and (u_start < t.start + t.length):
                return True
    return False


def is_time_room_overlap(t1: TimeOption, r1: Room, t2: TimeOption, r2: Room) -> bool:
    if is_time_overlap(t1, t2):
        return False
    if not (t1.weeks & t2.weeks) or not (t1.days & t2.days):
        return False
    if r1.id == "DUMMY_ROOM" or r2.id == "DUMMY_ROOM":
        return False

    if t1.start + t1.length <= t2.start:
        travel = r1.travel_times.get(r2.id, 0)
        return (t1.start + t1.length) + travel > t2.start
    if t2.start + t2.length <= t1.start:
        travel = r2.travel_times.get(r1.id, 0)
        return (t2.start + t2.length) + travel > t1.start
    return False


PAIRWISE_TIME_TYPES = {
    "SameStart",
    "SameTime",
    "DifferentTime",
    "SameDays",
    "DifferentDays",
    "SameWeeks",
    "DifferentWeeks",
    "Overlap",
    "NotOverlap",
    "SameAttendees",
    "Precedence",
    "Workday",
    "MinGap",
}


def violates_pairwise_time_constraint(
    ctype: str,
    params: Tuple[int, ...],
    t1: TimeOption,
    t2: TimeOption,
    idx1: int = 0,
    idx2: int = 1,
    include_hard_extra: bool = False,
) -> bool:
    if ctype == "SameStart":
        return t1.start != t2.start

    if ctype == "SameTime":
        sub1 = (t1.start <= t2.start) and (t2.start + t2.length <= t1.start + t1.length)
        sub2 = (t2.start <= t1.start) and (t1.start + t1.length <= t2.start + t2.length)
        return not (sub1 or sub2)

    if ctype == "DifferentTime":
        return (t1.start < t2.start + t2.length) and (t2.start < t1.start + t1.length)

    if ctype == "SameDays":
        return not (t1.days.issubset(t2.days) or t2.days.issubset(t1.days))

    if ctype == "DifferentDays":
        return len(t1.days & t2.days) > 0

    if ctype == "SameWeeks":
        return not (t1.weeks.issubset(t2.weeks) or t2.weeks.issubset(t1.weeks))

    if ctype == "DifferentWeeks":
        return len(t1.weeks & t2.weeks) > 0

    if ctype == "Overlap":
        return not is_time_overlap(t1, t2)

    if ctype == "NotOverlap":
        return is_time_overlap(t1, t2)

    if ctype == "SameAttendees":
        return is_time_overlap(t1, t2)

    if ctype == "Precedence":
        if idx1 > idx2:
            t1, t2 = t2, t1
        w1, w2 = min(t1.weeks), min(t2.weeks)
        if w1 != w2:
            return not (w1 < w2)
        d1, d2 = min(t1.days), min(t2.days)
        if d1 != d2:
            return not (d1 < d2)
        return not (t1.start + t1.length <= t2.start)

    if ctype == "Workday":
        S = params[0]
        if (t1.weeks & t2.weeks) and (t1.days & t2.days):
            span = max(t1.start + t1.length, t2.start + t2.length) - min(t1.start, t2.start)
            return span > S
        return False

    if ctype == "MinGap":
        G = params[0]
        if (t1.weeks & t2.weeks) and (t1.days & t2.days):
            if is_time_overlap(t1, t2):
                return True
            if t1.start + t1.length <= t2.start:
                return (t2.start - (t1.start + t1.length)) < G
            return (t1.start - (t2.start + t2.length)) < G
        return False

    if include_hard_extra:
        if ctype == "SameRoom":
            return is_time_overlap(t1, t2)
        if ctype == "MaxDays":
            D = params[0]
            return len(t1.days | t2.days) > D
        if ctype == "MaxDayLoad":
            S = params[0]
            if (t1.weeks & t2.weeks) and (t1.days & t2.days):
                return (t1.length + t2.length) > S
            return False
        if ctype == "MaxBlock":
            M, S = params[0], params[1]
            if (t1.weeks & t2.weeks) and (t1.days & t2.days):
                gap = max(0, max(t1.start, t2.start) - min(t1.start + t1.length, t2.start + t2.length))
                if gap < S:
                    block_len = max(t1.start + t1.length, t2.start + t2.length) - min(t1.start, t2.start)
                    return block_len > M
            return False

    return False