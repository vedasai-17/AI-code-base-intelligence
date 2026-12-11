from typing import Literal

from pydantic import BaseModel, Field


class SemanticSearchRequest(BaseModel):
    repository_id: int
    query: str
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )


class SemanticSearchResult(BaseModel):
    chunk_id: int | None
    path: str | None
    language: str | None
    start_line: int | None
    end_line: int | None
    content: str | None
    score: float


class SemanticSearchResponse(BaseModel):
    query: str
    results: list[SemanticSearchResult]


class BM25SearchRequest(BaseModel):
    repository_id: int
    query: str
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )


class BM25SearchResult(BaseModel):
    chunk_id: int
    path: str
    language: str | None
    start_line: int
    end_line: int
    content: str
    score: float


class BM25SearchResponse(BaseModel):
    query: str
    results: list[BM25SearchResult]


class HybridSearchRequest(BaseModel):
    repository_id: int
    query: str
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )


class HybridSearchResult(BaseModel):
    chunk_id: int
    path: str
    language: str | None
    start_line: int
    end_line: int
    content: str
    rrf_score: float

    semantic_rank: int | None
    bm25_rank: int | None

    semantic_score: float | None
    bm25_score: float | None


class HybridSearchResponse(BaseModel):
    query: str
    results: list[HybridSearchResult]


class RerankedSearchRequest(BaseModel):
    repository_id: int
    query: str
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )


class RerankedSearchResult(BaseModel):
    chunk_id: int
    path: str
    language: str | None
    start_line: int
    end_line: int
    content: str

    rrf_score: float
    reranker_score: float

    semantic_rank: int | None
    bm25_rank: int | None

    semantic_score: float | None
    bm25_score: float | None


class RerankedSearchResponse(BaseModel):
    query: str
    results: list[RerankedSearchResult]

class VectorlessSearchRequest(BaseModel):
    repository_id: int
    query: str
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )
    navigation: Literal["lexical", "llm"] | None = None


class VectorlessSearchResult(BaseModel):
    node_id: int
    node_type: str
    symbol: str | None
    path: str
    language: str | None
    start_line: int
    end_line: int
    content: str
    score: float
    trail: list[str]


class VectorlessSearchResponse(BaseModel):
    query: str
    results: list[VectorlessSearchResult]


class FusedSearchRequest(BaseModel):
    repository_id: int
    query: str
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )


class FusedSearchResult(BaseModel):
    chunk_id: int | None = None
    node_id: int | None = None
    path: str
    language: str | None = None
    start_line: int
    end_line: int
    content: str
    rrf_score: float
    reranker_score: float | None = None
    sources: dict[str, int]
    trail: list[str] | None = None


class FusedSearchResponse(BaseModel):
    query: str
    results: list[FusedSearchResult]
