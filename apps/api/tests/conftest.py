"""Shared pytest fixtures for API integration tests (in-memory SQLite + fake adapters)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from api.db import Base, get_db
from api.main import create_app
from api.modules.auth.email import get_email_sender
from api.modules.auth.oauth import OAuthUserInfo, get_oauth_client


@dataclass
class FakeEmailSender:
    """In-memory email capture for verification and password reset tests."""

    verification_tokens: dict[str, str] = field(default_factory=dict)
    reset_tokens: dict[str, str] = field(default_factory=dict)

    def send_verification_email(self, *, to_email: str, token: str) -> None:
        self.verification_tokens[to_email] = token

    def send_password_reset_email(self, *, to_email: str, token: str) -> None:
        self.reset_tokens[to_email] = token


class FakeOAuthClient:
    """Deterministic OAuth client for Google and GitHub callback tests."""

    def build_authorization_url(self, *, provider: str, state: str) -> str:
        return f"https://oauth.example.test/{provider}?state={state}"

    def exchange_code(self, *, provider: str, code: str) -> OAuthUserInfo:
        return OAuthUserInfo(
            provider=provider,
            provider_user_id=f"{provider}-{code}",
            email=f"{provider}-{code}@example.com",
            display_name=f"{provider.title()} User",
            email_verified=True,
        )


@pytest.fixture()
def db_session() -> Iterator[Session]:
    """Yield an isolated in-memory SQLite session per test."""
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    session = factory()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


@pytest.fixture()
def fake_email() -> FakeEmailSender:
    """Return an in-memory email sender capturing tokens."""
    return FakeEmailSender()


@pytest.fixture()
def client(db_session: Session, fake_email: FakeEmailSender) -> Iterator[TestClient]:
    """FastAPI TestClient wired to the isolated test DB and fake email/OAuth adapters."""
    app = create_app()

    def _override_db() -> Iterator[Session]:
        yield db_session

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_email_sender] = lambda: fake_email
    app.dependency_overrides[get_oauth_client] = lambda: FakeOAuthClient()

    with TestClient(app) as test_client:
        yield test_client
