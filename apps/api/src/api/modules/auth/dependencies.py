"""Authentication and org-scoped RBAC FastAPI dependencies."""

from __future__ import annotations

from collections.abc import Callable

from fastapi import Depends, Header, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.config import Settings, get_settings
from api.db import get_db
from api.modules.auth.models import Organization, OrgMembership, OrgRole, User
from api.modules.auth.security import decode_access_token

_bearer_scheme = HTTPBearer(auto_error=False)


class CurrentPrincipal(BaseModel):
    """Authenticated user bound to a verified organization and role."""

    user_id: str
    email: str
    org_id: str
    role: OrgRole


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> User:
    """Validate Bearer JWT and return the active User."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing bearer token.",
        )
    payload = decode_access_token(credentials.credentials, settings)
    user_id = str(payload["sub"])
    user = db.get(User, user_id)
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account is inactive or missing.",
        )
    return user


def get_current_principal(
    user: User = Depends(get_current_user),
    x_org_id: str | None = Header(default=None, alias="X-Org-Id"),
    db: Session = Depends(get_db),
) -> CurrentPrincipal:
    """Resolve and authorize the caller's target organization (X-Org-Id or personal org)."""
    if x_org_id is not None:
        membership = db.scalar(
            select(OrgMembership).where(
                OrgMembership.org_id == x_org_id,
                OrgMembership.user_id == user.id,
            )
        )
        if membership is None:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to this organization.",
            )
        return CurrentPrincipal(
            user_id=user.id,
            email=user.email,
            org_id=membership.org_id,
            role=OrgRole(membership.role),
        )

    personal = db.scalar(
        select(OrgMembership)
        .join(Organization, Organization.id == OrgMembership.org_id)
        .where(OrgMembership.user_id == user.id, Organization.is_personal.is_(True))
    )
    membership = personal or db.scalar(
        select(OrgMembership)
        .where(OrgMembership.user_id == user.id)
        .order_by(OrgMembership.created_at.asc())
    )
    if membership is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="No organization membership found for user.",
        )
    return CurrentPrincipal(
        user_id=user.id,
        email=user.email,
        org_id=membership.org_id,
        role=OrgRole(membership.role),
    )


def require_role(*allowed_roles: OrgRole) -> Callable[[CurrentPrincipal], CurrentPrincipal]:
    """Return a FastAPI dependency enforcing membership role in the active org."""
    allowed = frozenset(allowed_roles)

    def _dependency(
        principal: CurrentPrincipal = Depends(get_current_principal),
    ) -> CurrentPrincipal:
        if principal.role not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient role permissions in this organization.",
            )
        return principal

    return _dependency
