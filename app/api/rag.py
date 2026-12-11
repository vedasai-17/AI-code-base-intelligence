import httpx
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.core.config import settings
from app.core.database import get_db
from app.models.repository import Repository
from app.models.user import User
from app.schemas.rag import AgenticJobResponse, RAGRequest, RAGResponse
from app.services.agent import AgenticRAGService, QueryRouter
from app.services.cache import CacheService
from app.services.rag import RAGService


router = APIRouter(
    prefix="/rag",
    tags=["RAG"],
)

service = RAGService()
agent_service = AgenticRAGService()
query_router = QueryRouter()
cache = CacheService()


def _get_owned_repository(
    db: Session,
    repository_id: int,
    current_user: User,
) -> Repository:
    repository = db.get(
        Repository,
        repository_id,
    )

    if repository is None:
        raise HTTPException(
            status_code=404,
            detail="Repository not found",
        )

    if repository.owner_id != current_user.id:
        raise HTTPException(
            status_code=403,
            detail="Repository does not belong to current user",
        )

    return repository


def answer_agentic_cached(
    db: Session,
    repository_id: int,
    query: str,
    max_steps: int | None,
) -> dict:
    cache_key = cache.build_rag_key(
        repository_id=repository_id,
        query=f"agentic::{query}",
        top_k=max_steps or settings.agent_max_steps,
    )

    cached = cache.get_json(cache_key)

    if cached is not None:
        cached["cache_hit"] = True
        return cached

    response = agent_service.answer(
        db=db,
        repository_id=repository_id,
        query=query,
        max_steps=max_steps,
    )

    cache.set_json(
        key=cache_key,
        value=response,
        ttl_seconds=settings.rag_cache_ttl_seconds,
    )

    return response


@router.post(
    "/ask",
    response_model=RAGResponse,
)
def ask_repository(
    data: RAGRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _get_owned_repository(db, data.repository_id, current_user)

    mode = data.mode
    route_reason = None

    if mode == "auto":
        decision = query_router.route(data.query)
        mode = decision["route"]
        route_reason = decision["reason"]

    try:
        if mode == "agentic":
            response = answer_agentic_cached(
                db=db,
                repository_id=data.repository_id,
                query=data.query,
                max_steps=data.max_steps,
            )
        else:
            response = dict(
                service.answer(
                    db=db,
                    repository_id=data.repository_id,
                    query=data.query,
                    top_k=data.top_k,
                )
            )
            response["mode"] = "fast"

        response["route_reason"] = route_reason

        return response

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    except httpx.HTTPError:
        raise HTTPException(
            status_code=503,
            detail="LLM service unavailable",
        )


@router.post(
    "/ask/agentic-job",
    response_model=AgenticJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def ask_repository_agentic_job(
    data: RAGRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Run the agent in a Celery worker; poll GET /jobs/{job_id}.

    The agent makes several LLM calls, so for slow local models this keeps
    the HTTP request short, the same way repository indexing works.
    """

    _get_owned_repository(db, data.repository_id, current_user)

    from app.tasks.agentic_rag import agentic_answer_task

    task = agentic_answer_task.delay(
        repository_id=data.repository_id,
        query=data.query,
        max_steps=data.max_steps,
    )

    return AgenticJobResponse(
        job_id=task.id,
        status="queued",
    )
