from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


class CodeNode(Base):
    """One node of the vectorless repository tree.

    The tree mirrors how a developer navigates a codebase:

        repository -> directory -> file -> class -> method
                                       \\-> function

    Every node carries a short summary. Vectorless retrieval walks this
    tree from the root instead of comparing embedding vectors.
    """

    __tablename__ = "code_nodes"

    id: Mapped[int] = mapped_column(primary_key=True)

    repository_id: Mapped[int] = mapped_column(
        ForeignKey("repositories.id", ondelete="CASCADE"),
        index=True,
    )

    parent_id: Mapped[int | None] = mapped_column(
        ForeignKey("code_nodes.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )

    code_file_id: Mapped[int | None] = mapped_column(
        ForeignKey("code_files.id", ondelete="CASCADE"),
        nullable=True,
    )

    node_type: Mapped[str] = mapped_column(
        String(50),
        index=True,
    )

    name: Mapped[str] = mapped_column(String(500))

    path: Mapped[str] = mapped_column(String(1000))

    start_line: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )

    end_line: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )

    depth: Mapped[int] = mapped_column(Integer, default=0)

    summary: Mapped[str] = mapped_column(Text, default="")

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
    )

    children = relationship(
        "CodeNode",
        back_populates="parent",
        cascade="all, delete-orphan",
    )

    parent = relationship(
        "CodeNode",
        back_populates="children",
        remote_side=[id],
    )
