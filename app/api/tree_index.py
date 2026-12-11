from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.core.database import get_db
from app.models.repository import Repository
from app.models.user import User
from app.schemas.tree_index import TreeIndexRequest, TreeIndexResponse
from app.services.tree_index import TreeIndexService


router = APIRouter(
    prefix="/tree-index",
    tags=["Vectorless Tree Index"],
)

service = TreeIndexService()


@router.post(
    "/build",
    response_model=TreeIndexResponse,
)
def build_tree_index(
    data: TreeIndexRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    repository = db.get(
        Repository,
        data.repository_id,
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

    try:
        nodes_created = service.build_repository(
            db=db,
            repository_id=data.repository_id,
            summary_mode=data.summary_mode,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    return TreeIndexResponse(
        repository_id=data.repository_id,
        nodes_created=nodes_created,
    )
