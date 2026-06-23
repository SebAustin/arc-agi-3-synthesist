"""Object tracking: match objects across frames by centroid proximity.

Pure functions — no side effects, no arcengine imports.
"""

from __future__ import annotations

from dataclasses import dataclass

from synthesist.perception.segment import Object


@dataclass(frozen=True)
class ObjectMatch:
    """A matched pair of objects from consecutive frames.

    Attributes:
        prev_obj: Object from the previous frame.
        cur_obj:  Closest object in the current frame.
        distance: Euclidean centroid distance between them.
    """

    prev_obj: Object
    cur_obj: Object
    distance: float


def _centroid_dist(a: Object, b: Object) -> float:
    """Euclidean distance between two object centroids."""
    dr = a.centroid[0] - b.centroid[0]
    dc = a.centroid[1] - b.centroid[1]
    return float((dr**2 + dc**2) ** 0.5)


def match_objects(
    prev_objs: list[Object],
    cur_objs: list[Object],
    *,
    max_dist: float = 20.0,
) -> list[ObjectMatch]:
    """Greedily match objects from ``prev_objs`` to ``cur_objs`` by centroid.

    Each ``prev_obj`` is matched to the nearest same-color object in
    ``cur_objs`` within ``max_dist`` pixels.  Unmatched objects are skipped.

    Args:
        prev_objs: Objects detected in the previous frame.
        cur_objs:  Objects detected in the current frame.
        max_dist:  Maximum centroid distance to consider a match.

    Returns:
        List of ``ObjectMatch`` pairs (possibly shorter than prev_objs).
    """
    if not prev_objs or not cur_objs:
        return []

    # Group cur objects by color for efficient lookup
    cur_by_color: dict[int, list[Object]] = {}
    for obj in cur_objs:
        cur_by_color.setdefault(obj.color, []).append(obj)

    matches: list[ObjectMatch] = []
    used_cur: set[int] = set()  # ids of used cur objects

    for prev in prev_objs:
        candidates = cur_by_color.get(prev.color, [])
        best: ObjectMatch | None = None
        for cur in candidates:
            if id(cur) in used_cur:
                continue
            dist = _centroid_dist(prev, cur)
            if dist <= max_dist and (best is None or dist < best.distance):
                best = ObjectMatch(prev_obj=prev, cur_obj=cur, distance=dist)
        if best is not None:
            used_cur.add(id(best.cur_obj))
            matches.append(best)

    return matches
