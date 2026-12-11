from app.services.fused_search import FusedSearchService
from app.services.fusion import fuse_ranked_lists, line_overlap


def hit(path, start, end, **extra):
    return {"path": path, "start_line": start, "end_line": end,
            "content": f"{path}:{start}", **extra}


def test_line_overlap():
    assert line_overlap(hit("a.py", 1, 80), hit("a.py", 10, 20)) == 1.0
    assert line_overlap(hit("a.py", 1, 10), hit("b.py", 1, 10)) == 0.0
    assert line_overlap(hit("a.py", 1, 10), hit("a.py", 11, 20)) == 0.0
    assert line_overlap(hit("a\\b.py", 1, 10), hit("a/b.py", 5, 10)) == 1.0


def test_fusion_merges_chunk_and_function_for_same_code():
    vector = [hit("sec.py", 1, 80, chunk_id=7), hit("cache.py", 1, 40, chunk_id=9)]
    vectorless = [hit("sec.py", 30, 45, node_id=3), hit("auth.py", 5, 20, node_id=4)]

    fused = fuse_ranked_lists({"vector": vector, "vectorless": vectorless})

    top = fused[0]
    assert top["path"] == "sec.py"
    assert top["sources"] == {"vector": 1, "vectorless": 1}
    # narrowest range wins: the function, not the 80-line chunk
    assert (top["start_line"], top["end_line"]) == (30, 45)
    assert top["rrf_score"] == 2 / 61
    assert len(fused) == 3


def test_fusion_found_by_both_beats_found_by_one():
    fused = fuse_ranked_lists(
        {
            "vector": [hit("x.py", 1, 10), hit("y.py", 1, 10)],
            "vectorless": [hit("y.py", 2, 8)],
        }
    )

    assert fused[0]["path"] == "y.py"


class FailingHybrid:
    def search(self, **kwargs):
        raise ConnectionError("pinecone unreachable")


class StaticSearch:
    def __init__(self, results):
        self.results = results

    def search(self, **kwargs):
        return self.results


def test_fused_search_degrades_to_bm25_when_vector_side_is_down():
    service = FusedSearchService(
        hybrid=FailingHybrid(),
        bm25=StaticSearch([hit("a.py", 1, 10, chunk_id=1)]),
        vectorless=StaticSearch([hit("a.py", 3, 6, node_id=2)]),
        use_reranker=False,
    )

    results = service.search(db=None, repository_id=1, query="anything")

    assert results[0]["sources"] == {"bm25": 1, "vectorless": 1}
