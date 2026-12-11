"""Compare retrieval methods with Hit@5 and MRR@5.

    python -m evaluation.evaluate_retrieval                     # all methods
    python -m evaluation.evaluate_retrieval --methods bm25 vectorless
    python -m evaluation.evaluate_retrieval --repository-id 3

Methods:
    bm25        lexical BM25 over chunks
    semantic    MiniLM embeddings in Pinecone
    hybrid      BM25 + semantic, RRF
    reranked    hybrid + cross-encoder          (the original RAG retriever)
    vectorless  tree navigation, no embeddings  (needs the tree index)
    fused       reranked(vector + vectorless)   (vector + vectorless, RRF, rerank)

``bm25`` and ``vectorless`` need only PostgreSQL, so they can be evaluated
without Pinecone or the embedding model.
"""

import argparse
import json
from pathlib import Path

from app.core.database import SessionLocal


DEFAULT_REPOSITORY_ID = 2
TOP_K = 5

CASES_PATH = Path(
    "evaluation/retrieval_cases.json"
)

ALL_METHODS = [
    "bm25",
    "semantic",
    "hybrid",
    "reranked",
    "vectorless",
    "fused",
]


def hit_at_k(
    results: list[dict],
    relevant_paths: list[str],
) -> float:
    returned_paths = {
        result["path"]
        for result in results[:TOP_K]
    }

    return float(
        bool(returned_paths & set(relevant_paths))
    )


def reciprocal_rank(
    results: list[dict],
    relevant_paths: list[str],
) -> float:
    relevant = set(relevant_paths)

    for rank, result in enumerate(
        results[:TOP_K],
        start=1,
    ):
        if result["path"] in relevant:
            return 1.0 / rank

    return 0.0


def build_searchers(methods: list[str]) -> dict:
    """Import only what the chosen methods need (Pinecone is optional)."""

    searchers = {}

    if "bm25" in methods:
        from app.services.bm25_search import BM25SearchService

        bm25 = BM25SearchService()
        searchers["bm25"] = lambda db, repo, q: bm25.search(
            db=db, repository_id=repo, query=q, top_k=TOP_K
        )

    if "semantic" in methods:
        from app.services.semantic_search import SemanticSearchService

        semantic = SemanticSearchService()
        searchers["semantic"] = lambda db, repo, q: semantic.search(
            repository_id=repo, query=q, top_k=TOP_K
        )

    if "hybrid" in methods:
        from app.services.hybrid_search import HybridSearchService

        hybrid = HybridSearchService()
        searchers["hybrid"] = lambda db, repo, q: hybrid.search(
            db=db, repository_id=repo, query=q, top_k=TOP_K
        )

    if "reranked" in methods:
        from app.services.reranked_search import RerankedSearchService

        reranked = RerankedSearchService()
        searchers["reranked"] = lambda db, repo, q: reranked.search(
            db=db, repository_id=repo, query=q, top_k=TOP_K
        )

    if "vectorless" in methods:
        from app.services.vectorless_search import VectorlessSearchService

        vectorless = VectorlessSearchService()
        searchers["vectorless"] = lambda db, repo, q: vectorless.search(
            db=db, repository_id=repo, query=q, top_k=TOP_K
        )

    if "fused" in methods:
        from app.services.fused_search import FusedSearchService

        fused = FusedSearchService()
        searchers["fused"] = lambda db, repo, q: fused.search(
            db=db, repository_id=repo, query=q, top_k=TOP_K
        )

    return searchers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repository-id",
        type=int,
        default=DEFAULT_REPOSITORY_ID,
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=ALL_METHODS,
        default=ALL_METHODS,
    )
    args = parser.parse_args()

    with CASES_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        cases = json.load(file)

    db = SessionLocal()
    searchers = build_searchers(args.methods)

    scores = {
        name: {"hit": [], "rr": []}
        for name in searchers
    }

    try:
        for case in cases:
            query = case["query"]
            relevant = case["relevant_paths"]

            print(f"\nQUERY: {query}")

            for name, search in searchers.items():
                results = search(db, args.repository_id, query)

                hit = hit_at_k(results, relevant)
                rr = reciprocal_rank(results, relevant)

                scores[name]["hit"].append(hit)
                scores[name]["rr"].append(rr)

                print(
                    f"{name:10} "
                    f"Hit@{TOP_K}={hit:.0f} "
                    f"RR={rr:.3f}"
                )

        print("\n=== RETRIEVAL EVALUATION ===")

        for name, values in scores.items():
            hit_rate = (
                sum(values["hit"])
                / len(values["hit"])
            )

            mrr = (
                sum(values["rr"])
                / len(values["rr"])
            )

            print(
                f"{name:10} "
                f"Hit@{TOP_K}={hit_rate:.3f} "
                f"MRR@{TOP_K}={mrr:.3f}"
            )

    finally:
        db.close()


if __name__ == "__main__":
    main()
