from pathlib import PurePosixPath
from types import SimpleNamespace

import pytest

from app.models.code_file import CodeFile
from app.services.ingestion import IngestionService, is_test_file
from app.services.vector_store import DELETE_BATCH_SIZE, VectorStoreService


@pytest.mark.parametrize(
    "path",
    ["tests/helpers.py", "src/__tests__/a.js", "app/test_auth.py", "conftest.py", "pkg/run_test.go", "ui/App.test.tsx"],
)
def test_test_files_are_recognised(path):
    assert is_test_file(PurePosixPath(path))


@pytest.mark.parametrize("path", ["app/latest.py", "app/testing.py", "app/contest.py", "app/inspector.py", "test.py"])
def test_normal_files_are_kept(path):
    assert not is_test_file(PurePosixPath(path))


def test_ingestion_skips_test_files(db, repository, tmp_path):
    for name in ["app/auth.py", "tests/test_auth.py", "app/test_login.py"]:
        file = tmp_path / name
        file.parent.mkdir(exist_ok=True)
        file.write_text("x = 1\n")

    count = IngestionService().ingest_repository(db, repository.id, repository.owner_id, str(tmp_path))

    paths = [row.path.replace("\\", "/") for row in db.query(CodeFile).filter_by(repository_id=repository.id)]
    assert (count, paths) == (1, ["app/auth.py"])


class FakeIndex:
    def __init__(self, ids):
        self.ids, self.delete_sizes = set(ids), []

    def list(self, namespace):
        yield SimpleNamespace(vectors=[SimpleNamespace(id=i) for i in sorted(self.ids)])

    def upsert(self, vectors, namespace):
        self.ids |= {v["id"] for v in vectors}

    def delete(self, ids, namespace):
        self.ids -= set(ids)
        self.delete_sizes.append(len(ids))


def test_reindexing_removes_old_vectors():
    store = object.__new__(VectorStoreService)
    store.index = FakeIndex(["chunk-new"] + [f"chunk-{i}" for i in range(DELETE_BATCH_SIZE + 5)])

    store.replace_chunks(repository_id=1, vectors=[{"id": "chunk-new"}, {"id": "chunk-newer"}])

    assert store.index.ids == {"chunk-new", "chunk-newer"}
    assert store.index.delete_sizes == [DELETE_BATCH_SIZE, 5]
