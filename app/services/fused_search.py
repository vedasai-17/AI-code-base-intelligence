"""Vector + vectorless retrieval, fused with RRF and reranked.

    question
       |-- hybrid (BM25 + semantic/Pinecone, RRF)   -> chunk hits
       |-- vectorless tree navigation               -> function/class/file hits
       v
    cross-retriever RRF (match by path + overlapping lines)
       v
    cross-encoder rerank -> top_k

If the vector side is unavailable (e.g. Pinecone is down or not configured),
the search degrades to BM25 + vectorless instead of failing.
"""

import logging

from sqlalchemy.orm import Session

from app.services.fusion import fuse_ranked_lists


logger = logging.getLogger(__name__)


class FusedSearchService:
    def __init__(
        self,
        hybrid=None,
        bm25=None,
        vectorless=None,
        reranker=None,
        use_reranker: bool = True,
    ):
        self._hybrid = hybrid
        self._bm25 = bm25
        self._vectorless = vectorless
        self._reranker = reranker
        self.use_reranker = use_reranker

    # Heavy services (sentence-transformers, Pinecone) load lazily so the
    # class can be imported and unit-tested without them.
    @property
    def hybrid(self):
        if self._hybrid is None:
            from app.services.hybrid_search import HybridSearchService

            self._hybrid = HybridSearchService()

        return self._hybrid

    @property
    def bm25(self):
        if self._bm25 is None:
            from app.services.bm25_search import BM25SearchService

            self._bm25 = BM25SearchService()

        return self._bm25

    @property
    def vectorless(self):
        if self._vectorless is None:
            from app.services.vectorless_search import (
                VectorlessSearchService,
            )

            self._vectorless = VectorlessSearchService()

        return self._vectorless

    @property
    def reranker(self):
        if self._reranker is None:
            from app.services.reranker import RerankerService

            self._reranker = RerankerService()

        return self._reranker

    def search(
        self,
        db: Session,
        repository_id: int,
        query: str,
        top_k: int = 5,
    ) -> list[dict]:
        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty")

        candidate_count = max(top_k * 4, 20)
        ranked_lists: dict[str, list[dict]] = {}

        try:
            ranked_lists["vector"] = self.hybrid.search(
                db=db,
                repository_id=repository_id,
                query=query,
                top_k=candidate_count,
            )
        except Exception as exc:  # Pinecone/embeddings unavailable
            logger.warning("Vector search unavailable, using BM25: %s", exc)

            try:
                ranked_lists["bm25"] = self.bm25.search(
                    db=db,
                    repository_id=repository_id,
                    query=query,
                    top_k=candidate_count,
                )
            except ValueError:
                pass

        try:
            ranked_lists["vectorless"] = self.vectorless.search(
                db=db,
                repository_id=repository_id,
                query=query,
                top_k=candidate_count,
            )
        except ValueError as exc:  # tree index not built yet
            logger.warning("Vectorless search skipped: %s", exc)

        if not ranked_lists:
            raise ValueError("No retriever returned results")

        fused = fuse_ranked_lists(ranked_lists)

        if not self.use_reranker:
            return fused[:top_k]

        return self.reranker.rerank(
            query=query,
            results=fused[:candidate_count],
            top_k=top_k,
        )
