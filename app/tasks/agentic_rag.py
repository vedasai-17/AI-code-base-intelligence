from app.core.celery_app import celery_app
from app.core.database import SessionLocal


@celery_app.task(
    bind=True,
    name="agentic_answer",
)
def agentic_answer_task(
    self,
    repository_id: int,
    query: str,
    max_steps: int | None = None,
):
    from app.services.agent import AgenticRAGService

    db = SessionLocal()

    try:
        self.update_state(
            state="PROGRESS",
            meta={"stage": "agent_running"},
        )

        return AgenticRAGService().answer(
            db=db,
            repository_id=repository_id,
            query=query,
            max_steps=max_steps,
        )

    finally:
        db.close()
