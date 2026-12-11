from typing import Literal

from pydantic import BaseModel


class TreeIndexRequest(BaseModel):
    repository_id: int
    summary_mode: Literal["structural", "llm"] | None = None


class TreeIndexResponse(BaseModel):
    repository_id: int
    nodes_created: int
