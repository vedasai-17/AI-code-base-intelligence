"""Reciprocal Rank Fusion across *different kinds* of retrievers.

The original hybrid search fuses BM25 and semantic results by ``chunk_id``.
Vectorless results are functions/classes/files, not chunks, so they have no
``chunk_id``. Here two results are treated as the same evidence when they are
in the same file and their line ranges overlap enough. Each group's RRF score
is the sum of 1 / (k + rank) over every list it appears in.
"""

RRF_K = 60


def _normalize_path(path: str | None) -> str:
    return (path or "").replace("\\", "/")


def line_overlap(a: dict, b: dict) -> float:
    """Overlap of two line ranges, relative to the shorter range (0..1)."""

    if _normalize_path(a.get("path")) != _normalize_path(b.get("path")):
        return 0.0

    a_start, a_end = a.get("start_line") or 0, a.get("end_line") or 0
    b_start, b_end = b.get("start_line") or 0, b.get("end_line") or 0

    shared = min(a_end, b_end) - max(a_start, b_start) + 1

    if shared <= 0:
        return 0.0

    shorter = min(a_end - a_start + 1, b_end - b_start + 1)

    return shared / max(shorter, 1)


def fuse_ranked_lists(
    ranked_lists: dict[str, list[dict]],
    k: int = RRF_K,
    min_overlap: float = 0.5,
) -> list[dict]:
    """Fuse named ranked lists into one list sorted by RRF score.

    The representative kept for a group is the *narrowest* range seen, so a
    precise function hit wins over a whole-file or 80-line chunk hit.
    """

    groups: list[dict] = []

    for source, results in ranked_lists.items():
        for rank, result in enumerate(results, start=1):
            match = None

            for group in groups:
                if line_overlap(group["item"], result) >= min_overlap:
                    match = group
                    break

            if match is None:
                match = {
                    "item": dict(result),
                    "rrf_score": 0.0,
                    "sources": {},
                }
                groups.append(match)

            elif _span(result) < _span(match["item"]):
                match["item"] = dict(result)

            if source not in match["sources"]:
                match["sources"][source] = rank
                match["rrf_score"] += 1 / (k + rank)

    fused = []

    for group in groups:
        item = group["item"]
        item["rrf_score"] = group["rrf_score"]
        item["sources"] = group["sources"]
        fused.append(item)

    fused.sort(key=lambda item: item["rrf_score"], reverse=True)

    return fused


def _span(result: dict) -> int:
    return (result.get("end_line") or 0) - (result.get("start_line") or 0)
