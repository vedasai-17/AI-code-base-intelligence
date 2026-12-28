from fastapi import FastAPI

from app.api.auth import router as auth_router
from app.api.ingestion import router as ingestion_router
from app.api.repositories import router as repositories_router
from app.api.chunking import router as chunking_router
from app.api.metadata import router as metadata_router
from app.api.search import router as search_router
from app.api.rag import router as rag_router
from app.api.jobs import router as jobs_router
from app.api.semantic_indexing import (
    router as semantic_indexing_router,
)
from app.api.tree_index import router as tree_index_router

app = FastAPI(
    title="AI Codebase Intelligence API",
    version="0.2.0",
)

app.include_router(auth_router)
app.include_router(repositories_router)
# Single indexing steps, hidden from /docs. They still work for testing;
# POST /jobs/index-repository runs all of them in the background.
app.include_router(ingestion_router, include_in_schema=False)
app.include_router(chunking_router, include_in_schema=False)
app.include_router(metadata_router, include_in_schema=False)
app.include_router(semantic_indexing_router, include_in_schema=False)
app.include_router(tree_index_router, include_in_schema=False)
app.include_router(search_router)
app.include_router(rag_router)
app.include_router(jobs_router)

@app.get("/health")
def health():
    return {"status": "ok"}