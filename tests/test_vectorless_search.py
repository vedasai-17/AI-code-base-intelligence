import json

import pytest

from app.services.tree_index import TreeIndexService
from app.services.vectorless_search import (
    TreeNavigator,
    TreeNode,
    VectorlessSearchService,
    tokenize,
)


def test_tokenize_splits_identifiers_and_stems():
    tokens = tokenize("decode_access_token RerankedSearchService passwords")

    assert "decode_access_token" in tokens
    assert "decod" in tokens
    assert "access" in tokens
    assert "token" in tokens
    assert "rerankedsearchservice" in tokens
    assert "search" in tokens
    assert "password" in tokens


def test_tokenize_matches_query_and_code_forms():
    assert set(tokenize("decoded")) & set(tokenize("decode_access_token"))
    assert set(tokenize("hashed")) & set(tokenize("hash_password"))


def _small_tree():
    return [
        TreeNode(1, None, "repository", "demo", "", None, None, ""),
        TreeNode(2, 1, "directory", "auth", "auth", None, None, ""),
        TreeNode(3, 1, "directory", "search", "search", None, None, ""),
        TreeNode(4, 2, "file", "jwt.py", "auth/jwt.py", 1, 40,
                 "JWT helpers", code_file_id=10),
        TreeNode(5, 4, "function", "decode_token", "auth/jwt.py", 10, 20,
                 "def decode_token(token). Decode a JWT", code_file_id=10),
        TreeNode(6, 3, "file", "bm25.py", "search/bm25.py", 1, 30,
                 "BM25 keyword ranking", code_file_id=11),
    ]


def test_navigator_walks_down_the_right_branch():
    navigator = TreeNavigator(_small_tree(), beam_width=1)

    hits = navigator.search("how is a jwt token decoded", top_k=3)

    assert hits[0]["node"].name == "decode_token"
    assert hits[0]["trail"] == [
        "auth",
        "auth/jwt.py",
        "auth/jwt.py::decode_token",
    ]


def test_navigator_uses_custom_chooser_and_falls_back_on_error():
    navigator = TreeNavigator(_small_tree(), beam_width=1)

    def always_search_branch(query, candidates):
        return [c for c in candidates if c.name in ("search", "bm25.py")]

    hits = navigator.search("jwt", top_k=3, chooser=always_search_branch)
    assert hits[0]["node"].name == "bm25.py"

    def broken(query, candidates):
        raise RuntimeError("llm failed")

    hits = navigator.search("jwt decode", top_k=3, chooser=broken)
    assert hits[0]["node"].name == "decode_token"


def test_service_returns_exact_lines_and_trail(db, repository):
    TreeIndexService().build_repository(db=db, repository_id=repository.id)

    results = VectorlessSearchService().search(
        db=db,
        repository_id=repository.id,
        query="Where are JWT access tokens decoded?",
        top_k=3,
        navigation="lexical",
    )

    top = results[0]

    assert top["path"] == "app/core/security.py"
    assert top["symbol"] == "decode_access_token"
    assert top["content"].startswith("def decode_access_token(token):")
    assert top["trail"][-1] == "app/core/security.py::decode_access_token"
    assert top["chunk_id"] is None
    assert top["source"] == "vectorless"


def test_service_finds_methods_inside_classes(db, repository):
    TreeIndexService().build_repository(db=db, repository_id=repository.id)

    results = VectorlessSearchService().search(
        db=db,
        repository_id=repository.id,
        query="How does user login validate credentials?",
        top_k=3,
    )

    paths = [r["path"] for r in results]
    assert "app/services/auth.py" in paths


def test_service_llm_navigation(db, repository):
    TreeIndexService().build_repository(db=db, repository_id=repository.id)

    class PickFirstLLM:
        calls = 0

        def generate(self, prompt, json_mode=False):
            PickFirstLLM.calls += 1
            assert json_mode is True
            return {"answer": json.dumps({"choices": [0]})}

    results = VectorlessSearchService(llm=PickFirstLLM()).search(
        db=db,
        repository_id=repository.id,
        query="anything",
        top_k=3,
        navigation="llm",
    )

    assert PickFirstLLM.calls >= 1
    assert isinstance(results, list)


def test_service_requires_tree_index(db, repository):
    with pytest.raises(ValueError, match="no tree index"):
        VectorlessSearchService().search(
            db=db,
            repository_id=repository.id,
            query="jwt",
        )
