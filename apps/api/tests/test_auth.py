"""Tests for P1-04 (register, verify, Argon2id, reset, OAuth) and P1-05 (JWT + refresh)."""

from __future__ import annotations

from datetime import timedelta

import jwt
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.config import get_settings
from api.db import as_utc, utcnow
from api.modules.auth.models import (
    EmailVerificationToken,
    OrgMembership,
    OrgRole,
    PasswordResetToken,
    User,
)
from api.modules.auth.security import hash_token

from .conftest import FakeEmailSender


def _register_user(
    client: TestClient,
    *,
    email: str = "alice@example.com",
    password: str = "StrongPass123!",
    display_name: str = "Alice",
) -> dict[str, object]:
    resp = client.post(
        "/v1/auth/register",
        json={"email": email, "password": password, "display_name": display_name},
    )
    assert resp.status_code == 201
    return dict(resp.json())


def test_register_creates_argon2id_hash_personal_org_and_verifies_email(
    client: TestClient,
    db_session: Session,
    fake_email: FakeEmailSender,
) -> None:
    data = _register_user(client)
    user_data = data["user"]
    assert isinstance(user_data, dict)
    assert user_data["email_verified"] is False
    assert data["expires_in"] <= 900

    # Argon2id stored in DB
    user = db_session.scalar(select(User).where(User.email == "alice@example.com"))
    assert user is not None
    assert user.password_hash is not None
    assert user.password_hash.startswith("$argon2id$")

    # Personal org + Owner membership created automatically
    default_org_id = str(data["default_org_id"])
    membership = db_session.scalar(
        select(OrgMembership).where(
            OrgMembership.user_id == user.id,
            OrgMembership.org_id == default_org_id,
        )
    )
    assert membership is not None
    assert membership.role == OrgRole.OWNER.value

    # Duplicate email returns 409
    dup = client.post(
        "/v1/auth/register",
        json={"email": "alice@example.com", "password": "StrongPass123!", "display_name": "Alice"},
    )
    assert dup.status_code == 409

    # Verify email single-use flow
    raw_token = fake_email.verification_tokens["alice@example.com"]
    verify_resp = client.post("/v1/auth/verify-email", json={"token": raw_token})
    assert verify_resp.status_code == 200
    assert verify_resp.json()["email_verified"] is True

    # Replay of verification token is rejected
    replay_resp = client.post("/v1/auth/verify-email", json={"token": raw_token})
    assert replay_resp.status_code == 400


def test_expired_email_verification_token_rejected(
    client: TestClient,
    db_session: Session,
    fake_email: FakeEmailSender,
) -> None:
    _register_user(client, email="exp@example.com")
    raw_token = fake_email.verification_tokens["exp@example.com"]
    row = db_session.scalar(
        select(EmailVerificationToken).where(
            EmailVerificationToken.token_hash == hash_token(raw_token)
        )
    )
    assert row is not None
    row.expires_at = utcnow() - timedelta(minutes=1)
    db_session.commit()

    resp = client.post("/v1/auth/verify-email", json={"token": raw_token})
    assert resp.status_code == 400


def test_login_refresh_rotation_reuse_detection_and_logout(client: TestClient) -> None:
    _register_user(client, email="bob@example.com", password="SecretPassword9!")
    client.cookies.clear()

    bad = client.post(
        "/v1/auth/login",
        json={"email": "bob@example.com", "password": "wrong-password"},
    )
    assert bad.status_code == 401

    login_resp = client.post(
        "/v1/auth/login",
        json={"email": "bob@example.com", "password": "SecretPassword9!"},
    )
    assert login_resp.status_code == 200
    body = login_resp.json()
    settings = get_settings()
    claims = jwt.decode(
        body["access_token"],
        settings.auth_jwt_secret,
        algorithms=[settings.auth_jwt_algorithm],
    )
    assert claims["exp"] - claims["iat"] <= 900

    # Refresh cookie must be HttpOnly
    set_cookie = login_resp.headers.get("set-cookie", "")
    assert "HttpOnly" in set_cookie
    old_cookie = client.cookies.get(settings.auth_refresh_cookie_name)
    assert old_cookie is not None

    # Rotate refresh token
    refresh_resp = client.post("/v1/auth/refresh")
    assert refresh_resp.status_code == 200
    new_cookie = client.cookies.get(settings.auth_refresh_cookie_name)
    assert new_cookie is not None
    assert new_cookie != old_cookie

    # Reuse of rotated (old) refresh token revokes the entire session family
    client.cookies.clear()
    client.cookies.set(settings.auth_refresh_cookie_name, old_cookie)
    reuse_resp = client.post("/v1/auth/refresh")
    assert reuse_resp.status_code == 401

    # Even the previously valid rotated cookie is now revoked
    client.cookies.clear()
    client.cookies.set(settings.auth_refresh_cookie_name, new_cookie)
    after_reuse_resp = client.post("/v1/auth/refresh")
    assert after_reuse_resp.status_code == 401

    # Fresh login + logout revokes refresh token
    client.cookies.clear()
    login_again = client.post(
        "/v1/auth/login",
        json={"email": "bob@example.com", "password": "SecretPassword9!"},
    )
    assert login_again.status_code == 200
    active_cookie = client.cookies.get(settings.auth_refresh_cookie_name)
    assert active_cookie is not None

    logout_resp = client.post("/v1/auth/logout")
    assert logout_resp.status_code == 204

    client.cookies.clear()
    client.cookies.set(settings.auth_refresh_cookie_name, active_cookie)
    post_logout_refresh = client.post("/v1/auth/refresh")
    assert post_logout_refresh.status_code == 401


def test_password_reset_single_use_and_lte_60_min_and_revokes_sessions(
    client: TestClient,
    db_session: Session,
    fake_email: FakeEmailSender,
) -> None:
    _register_user(client, email="carol@example.com", password="OldPassword123!")
    saved_cookie = client.cookies.get(get_settings().auth_refresh_cookie_name)
    assert saved_cookie is not None

    reset_req = client.post("/v1/auth/password/reset", json={"email": "carol@example.com"})
    assert reset_req.status_code == 202

    raw_reset = fake_email.reset_tokens["carol@example.com"]
    reset_row = db_session.scalar(
        select(PasswordResetToken).where(PasswordResetToken.token_hash == hash_token(raw_reset))
    )
    assert reset_row is not None
    lifetime = as_utc(reset_row.expires_at) - as_utc(reset_row.created_at)
    assert lifetime <= timedelta(minutes=60)

    confirm_resp = client.post(
        "/v1/auth/password/reset/confirm",
        json={"token": raw_reset, "new_password": "NewPassword456!"},
    )
    assert confirm_resp.status_code == 204

    # Single-use: second confirmation fails
    replay_resp = client.post(
        "/v1/auth/password/reset/confirm",
        json={"token": raw_reset, "new_password": "AnotherPassword789!"},
    )
    assert replay_resp.status_code == 400

    # Prior refresh cookie was revoked by password reset
    client.cookies.clear()
    client.cookies.set(get_settings().auth_refresh_cookie_name, saved_cookie)
    assert client.post("/v1/auth/refresh").status_code == 401

    # Old password fails, new password succeeds
    assert (
        client.post(
            "/v1/auth/login",
            json={"email": "carol@example.com", "password": "OldPassword123!"},
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/v1/auth/login",
            json={"email": "carol@example.com", "password": "NewPassword456!"},
        ).status_code
        == 200
    )


def test_google_and_github_oauth_flows(client: TestClient) -> None:
    for provider in ("google", "github"):
        start_resp = client.get(f"/v1/auth/oauth/{provider}/start")
        assert start_resp.status_code == 200
        start_data = start_resp.json()
        assert provider in start_data["authorization_url"]

        callback_resp = client.get(
            f"/v1/auth/oauth/{provider}/callback",
            params={"code": "code123", "state": start_data["state"]},
        )
        assert callback_resp.status_code == 200
        body = callback_resp.json()
        assert body["user"]["email"] == f"{provider}-code123@example.com"
        assert body["user"]["email_verified"] is True

        # Invalid state rejected
        bad_state = client.get(
            f"/v1/auth/oauth/{provider}/callback",
            params={"code": "code123", "state": "tampered"},
        )
        assert bad_state.status_code == 400
