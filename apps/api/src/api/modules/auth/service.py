"""Internal helpers for auth token issuance and personal organization setup."""

from __future__ import annotations

import re
from datetime import timedelta

from fastapi import Response
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from api.config import Settings
from api.db import new_id, utcnow
from api.modules.auth.models import (
    Organization,
    OrgMembership,
    OrgRole,
    RefreshToken,
    User,
)
from api.modules.auth.schemas import AuthTokenResponse, UserOut
from api.modules.auth.security import (
    create_access_token,
    generate_opaque_token,
    hash_token,
)


def to_user_out(user: User) -> UserOut:
    """Convert a User ORM row to a public UserOut schema."""
    return UserOut(
        id=user.id,
        email=user.email,
        display_name=user.display_name,
        email_verified=user.email_verified_at is not None,
        created_at=user.created_at,
    )


def build_unique_slug(db: Session, name: str) -> str:
    """Create a unique URL-safe organization slug."""
    base = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-") or "org"
    candidate = base[:120]
    if db.scalar(select(Organization.id).where(Organization.slug == candidate)) is None:
        return candidate
    suffix = new_id().split("-")[0]
    return f"{candidate[:110]}-{suffix}"


def create_personal_org_for_user(db: Session, user: User) -> Organization:
    """Create the user's personal organization and Owner membership."""
    org_name = f"{user.display_name}'s Workspace"[:120]
    org = Organization(
        id=new_id(),
        name=org_name,
        slug=build_unique_slug(db, org_name),
        is_personal=True,
    )
    db.add(org)
    db.flush()
    membership = OrgMembership(
        id=new_id(),
        org_id=org.id,
        user_id=user.id,
        role=OrgRole.OWNER.value,
    )
    db.add(membership)
    db.flush()
    return org


def get_default_org_id(db: Session, user_id: str) -> str:
    """Return the user's personal org ID or first org membership ID."""
    personal_id = db.scalar(
        select(Organization.id)
        .join(OrgMembership, OrgMembership.org_id == Organization.id)
        .where(OrgMembership.user_id == user_id, Organization.is_personal.is_(True))
    )
    if personal_id is not None:
        return personal_id
    first_id = db.scalar(
        select(OrgMembership.org_id)
        .where(OrgMembership.user_id == user_id)
        .order_by(OrgMembership.created_at.asc())
    )
    return first_id or ""


def set_refresh_cookie(
    *,
    response: Response,
    raw_refresh_token: str,
    settings: Settings,
) -> None:
    """Set the rotating refresh token in an HttpOnly cookie."""
    response.set_cookie(
        key=settings.auth_refresh_cookie_name,
        value=raw_refresh_token,
        max_age=settings.auth_refresh_token_ttl_days * 86400,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",
        path=f"{settings.api_prefix}/auth",
    )


def clear_refresh_cookie(*, response: Response, settings: Settings) -> None:
    """Clear the HttpOnly refresh cookie."""
    response.delete_cookie(
        key=settings.auth_refresh_cookie_name,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",
        path=f"{settings.api_prefix}/auth",
    )


def issue_auth_tokens(
    *,
    db: Session,
    user: User,
    settings: Settings,
    response: Response,
    family_id: str | None = None,
) -> tuple[AuthTokenResponse, RefreshToken]:
    """Mint an access JWT and a persisted rotating refresh token."""
    raw_refresh = generate_opaque_token()
    refresh_row = RefreshToken(
        id=new_id(),
        user_id=user.id,
        family_id=family_id or new_id(),
        token_hash=hash_token(raw_refresh),
        expires_at=utcnow() + timedelta(days=settings.auth_refresh_token_ttl_days),
    )
    db.add(refresh_row)
    db.flush()

    set_refresh_cookie(response=response, raw_refresh_token=raw_refresh, settings=settings)

    access_token, expires_in = create_access_token(
        user_id=user.id,
        email=user.email,
        settings=settings,
    )
    default_org_id = get_default_org_id(db, user.id)
    payload = AuthTokenResponse(
        access_token=access_token,
        expires_in=expires_in,
        user=to_user_out(user),
        default_org_id=default_org_id,
    )
    return payload, refresh_row


def revoke_refresh_family(db: Session, family_id: str) -> None:
    """Revoke every refresh token in a rotation family (used on logout or reuse detection)."""
    db.execute(
        update(RefreshToken)
        .where(RefreshToken.family_id == family_id, RefreshToken.revoked_at.is_(None))
        .values(revoked_at=utcnow())
    )


def revoke_all_user_refresh_tokens(db: Session, user_id: str) -> None:
    """Revoke all active refresh tokens belonging to a user (e.g. after password reset)."""
    db.execute(
        update(RefreshToken)
        .where(RefreshToken.user_id == user_id, RefreshToken.revoked_at.is_(None))
        .values(revoked_at=utcnow())
    )
