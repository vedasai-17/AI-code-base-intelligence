"""Shared test setup.

Tests run without Postgres, Redis, Pinecone or Ollama: settings get safe
defaults and DB-backed tests use an in-memory SQLite database.
"""

import importlib.util
import os
import sys
import types

os.environ.setdefault("DATABASE_URL", "sqlite://")
os.environ.setdefault("PINECONE_API_KEY", "test-key")
os.environ.setdefault("JWT_SECRET_KEY", "test-secret-key-for-unit-tests-only")


def _stub_if_missing(module_name: str, attributes: list[str]) -> None:
    """Let unit tests import the app without the heavy AI dependencies.

    ``app/services/__init__.py`` imports the embedding and Pinecone modules,
    which need sentence-transformers/torch and pinecone. Unit tests never call
    them, so when they are not installed a placeholder module is used. When
    they ARE installed (e.g. in Docker) the real packages are used.
    """

    if importlib.util.find_spec(module_name) is not None:
        return

    module = types.ModuleType(module_name)

    for name in attributes:
        setattr(module, name, type(name, (), {}))

    sys.modules[module_name] = module


_stub_if_missing("sentence_transformers", ["SentenceTransformer", "CrossEncoder"])
_stub_if_missing("pinecone", ["Pinecone", "ServerlessSpec"])

import pytest  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from app.core.database import Base  # noqa: E402
from app.models import CodeFile, Repository, User  # noqa: E402


SECURITY_PY = '''"""JWT and password helpers."""
from jose import jwt
from passlib.context import CryptContext


def hash_password(password):
    """Hash a password with bcrypt."""
    return password_context.hash(password)


def verify_password(password, password_hash):
    """Check a password against its bcrypt hash."""
    return password_context.verify(password, password_hash)


def create_access_token(user_id):
    """Create a signed JWT access token with an expiry."""
    return jwt.encode({"sub": str(user_id)}, "secret")


def decode_access_token(token):
    """Decode and validate a JWT access token."""
    return jwt.decode(token, "secret")
'''

AUTH_SERVICE_PY = '''"""Login and registration."""
from app.core.security import create_access_token, verify_password


class AuthService:
    """Authenticate users and issue tokens."""

    def login(self, db, email, password):
        """Validate credentials and return an access token."""
        user = self.users.get_by_email(db, email)
        if not verify_password(password, user.password_hash):
            raise ValueError("Invalid credentials")
        return create_access_token(user.id)
'''

HYBRID_PY = '''"""Hybrid retrieval."""


def reciprocal_rank_fusion(semantic, lexical):
    """Combine semantic and BM25 rankings with RRF."""
    scores = {}
    for rank, item in enumerate(semantic):
        scores[item] = scores.get(item, 0) + 1 / (60 + rank)
    return scores
'''

CACHE_PY = '''"""Redis cache for RAG responses."""


class CacheService:
    """Store answers in Redis with a TTL."""

    def get_json(self, key):
        """Read a cached JSON value."""
        return self.redis.get(key)
'''

SAMPLE_FILES = {
    "app/core/security.py": SECURITY_PY,
    "app/services/auth.py": AUTH_SERVICE_PY,
    "app/services/hybrid_search.py": HYBRID_PY,
    "app/services/cache.py": CACHE_PY,
    "README.md": "# Demo repo\nA tiny repository used in tests.\n",
}


@pytest.fixture()
def db():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()

    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture()
def repository(db):
    user = User(email="dev@example.com", password_hash="x")
    db.add(user)
    db.flush()

    repo = Repository(name="demo", owner_id=user.id)
    db.add(repo)
    db.flush()

    for path, content in SAMPLE_FILES.items():
        db.add(
            CodeFile(
                path=path,
                language=path.rsplit(".", 1)[-1],
                content=content,
                repository_id=repo.id,
            )
        )

    db.commit()

    return repo
