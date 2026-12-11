"""Offline retrieval evaluation: BM25 vs vectorless, no Pinecone needed.

Indexes a code directory into an in-memory SQLite database (ingestion,
chunking, AST metadata, tree index) and scores the evaluation questions with
Hit@5 and MRR@5. Use it to reproduce the vectorless numbers in the README:

    git archive <commit> | tar -x -C /tmp/code      # code to evaluate
    python -m evaluation.evaluate_offline /tmp/code

Semantic/hybrid/reranked methods need Pinecone and the embedding model; run
``evaluation.evaluate_retrieval`` against the full stack for those.
"""

import importlib.util
import json
import os
import sys
import time
import types

os.environ.setdefault("DATABASE_URL", "sqlite://")
os.environ.setdefault("PINECONE_API_KEY", "not-needed-offline")
os.environ.setdefault("JWT_SECRET_KEY", "not-needed-offline")

# app.services imports the embedding/Pinecone modules; they are not used here.
for _module, _names in {
    "sentence_transformers": ["SentenceTransformer", "CrossEncoder"],
    "pinecone": ["Pinecone", "ServerlessSpec"],
}.items():
    if importlib.util.find_spec(_module) is None:
        _stub = types.ModuleType(_module)
        for _name in _names:
            setattr(_stub, _name, type(_name, (), {}))
        sys.modules[_module] = _stub

from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from app.core.database import Base  # noqa: E402
from app.models import CodeFile, Repository, User  # noqa: E402
from app.services.bm25_search import BM25SearchService  # noqa: E402
from app.services.chunking import ChunkingService  # noqa: E402
from app.services.fusion import fuse_ranked_lists  # noqa: E402
from app.services.ingestion import IngestionService  # noqa: E402
from app.services.metadata_extraction import (  # noqa: E402
    MetadataExtractionService,
)
from app.services.tree_index import TreeIndexService  # noqa: E402
from app.services.vectorless_search import (  # noqa: E402
    VectorlessSearchService,
)


TOP_K = 5
CANDIDATES = 20


def hit_at_k(results, relevant):
    return float(bool({r["path"] for r in results[:TOP_K]} & set(relevant)))


def reciprocal_rank(results, relevant):
    for rank, result in enumerate(results[:TOP_K], start=1):
        if result["path"] in relevant:
            return 1.0 / rank

    return 0.0


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m evaluation.evaluate_offline <code_dir>")

    code_dir = sys.argv[1]

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()

    user = User(email="eval@example.com", password_hash="-")
    db.add(user)
    db.flush()
    repository = Repository(name="eval", owner_id=user.id)
    db.add(repository)
    db.commit()

    files = IngestionService().ingest_repository(
        db=db,
        repository_id=repository.id,
        owner_id=user.id,
        path=code_dir,
    )

    for code_file in db.query(CodeFile):  # Windows paths -> posix
        code_file.path = code_file.path.replace("\\", "/")

    db.commit()

    ChunkingService().chunk_repository(db=db, repository_id=repository.id)
    MetadataExtractionService().extract_repository(
        db=db, repository_id=repository.id
    )
    nodes = TreeIndexService().build_repository(
        db=db, repository_id=repository.id
    )

    print(f"files={files} tree_nodes={nodes}")

    cases_path = os.path.join(code_dir, "evaluation", "retrieval_cases.json")

    if not os.path.exists(cases_path):
        cases_path = "evaluation/retrieval_cases.json"

    with open(cases_path, encoding="utf-8") as file:
        cases = json.load(file)

    bm25 = BM25SearchService()
    vectorless = VectorlessSearchService()
    methods = ("bm25", "vectorless", "bm25+vectorless")
    scores = {m: {"hit": [], "rr": [], "ms": []} for m in methods}

    for case in cases:
        query, relevant = case["query"], case["relevant_paths"]

        start = time.perf_counter()
        lexical = bm25.search(
            db=db, repository_id=repository.id, query=query, top_k=CANDIDATES
        )
        bm25_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        tree = vectorless.search(
            db=db, repository_id=repository.id, query=query, top_k=CANDIDATES
        )
        tree_ms = (time.perf_counter() - start) * 1000

        fused = fuse_ranked_lists({"bm25": lexical, "vectorless": tree})

        print(f"\nQUERY: {query}")

        for name, results, ms in (
            ("bm25", lexical, bm25_ms),
            ("vectorless", tree, tree_ms),
            ("bm25+vectorless", fused, bm25_ms + tree_ms),
        ):
            hit = hit_at_k(results, relevant)
            rr = reciprocal_rank(results, relevant)
            scores[name]["hit"].append(hit)
            scores[name]["rr"].append(rr)
            scores[name]["ms"].append(ms)
            print(f"{name:16} Hit@{TOP_K}={hit:.0f} RR={rr:.3f}")

    print("\n=== OFFLINE RETRIEVAL EVALUATION ===")

    for name, values in scores.items():
        count = len(values["hit"])
        print(
            f"{name:16} "
            f"Hit@{TOP_K}={sum(values['hit']) / count:.3f} "
            f"MRR@{TOP_K}={sum(values['rr']) / count:.3f} "
            f"avg_ms={sum(values['ms']) / count:.1f}"
        )


if __name__ == "__main__":
    main()
