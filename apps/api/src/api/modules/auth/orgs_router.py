"""Organization and RBAC membership management endpoints (P1-06)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.db import get_db, new_id
from api.modules.auth.dependencies import get_current_user
from api.modules.auth.models import Organization, OrgMembership, OrgRole, User
from api.modules.auth.schemas import (
    OrgCreateRequest,
    OrgMemberAddRequest,
    OrgMemberOut,
    OrgOut,
)
from api.modules.auth.service import build_unique_slug

router = APIRouter(prefix="/orgs", tags=["orgs"])


def _require_org_membership(
    db: Session,
    *,
    org_id: str,
    user_id: str,
    allowed_roles: frozenset[OrgRole] | None = None,
) -> OrgMembership:
    membership = db.scalar(
        select(OrgMembership).where(
            OrgMembership.org_id == org_id,
            OrgMembership.user_id == user_id,
        )
    )
    if membership is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have access to this organization.",
        )
    if allowed_roles is not None and OrgRole(membership.role) not in allowed_roles:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Insufficient role permissions in this organization.",
        )
    return membership


@router.get("", response_model=list[OrgOut])
def list_orgs(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[OrgOut]:
    """List organizations the current user belongs to."""
    rows = db.execute(
        select(Organization, OrgMembership.role)
        .join(OrgMembership, OrgMembership.org_id == Organization.id)
        .where(OrgMembership.user_id == user.id)
        .order_by(Organization.created_at.asc())
    ).all()
    return [
        OrgOut(
            id=org.id,
            name=org.name,
            slug=org.slug,
            is_personal=org.is_personal,
            role=OrgRole(role),
            created_at=org.created_at,
        )
        for org, role in rows
    ]


@router.post("", response_model=OrgOut, status_code=status.HTTP_201_CREATED)
def create_org(
    payload: OrgCreateRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> OrgOut:
    """Create a shared organization with the caller as Owner."""
    org_name = payload.name.strip()
    org = Organization(
        id=new_id(),
        name=org_name,
        slug=build_unique_slug(db, org_name),
        is_personal=False,
    )
    db.add(org)
    db.flush()

    db.add(
        OrgMembership(
            id=new_id(),
            org_id=org.id,
            user_id=user.id,
            role=OrgRole.OWNER.value,
        )
    )
    db.commit()
    db.refresh(org)
    return OrgOut(
        id=org.id,
        name=org.name,
        slug=org.slug,
        is_personal=org.is_personal,
        role=OrgRole.OWNER,
        created_at=org.created_at,
    )


@router.get("/{org_id}/members", response_model=list[OrgMemberOut])
def list_org_members(
    org_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[OrgMemberOut]:
    """List members of an organization (requires membership in org_id)."""
    _require_org_membership(db, org_id=org_id, user_id=user.id)
    rows = db.execute(
        select(OrgMembership, User)
        .join(User, User.id == OrgMembership.user_id)
        .where(OrgMembership.org_id == org_id)
        .order_by(OrgMembership.created_at.asc())
    ).all()
    return [
        OrgMemberOut(
            user_id=member_user.id,
            email=member_user.email,
            display_name=member_user.display_name,
            role=OrgRole(membership.role),
            created_at=membership.created_at,
        )
        for membership, member_user in rows
    ]


@router.post("/{org_id}/members", response_model=OrgMemberOut)
def upsert_org_member(
    org_id: str,
    payload: OrgMemberAddRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> OrgMemberOut:
    """Add or update an organization member (Owner/Admin only)."""
    caller_membership = _require_org_membership(
        db,
        org_id=org_id,
        user_id=user.id,
        allowed_roles=frozenset({OrgRole.OWNER, OrgRole.ADMIN}),
    )
    caller_role = OrgRole(caller_membership.role)

    target_email = payload.email.strip().lower()
    target_user = db.scalar(select(User).where(User.email == target_email))
    if target_user is None or not target_user.is_active:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Target user not found.",
        )

    existing = db.scalar(
        select(OrgMembership).where(
            OrgMembership.org_id == org_id,
            OrgMembership.user_id == target_user.id,
        )
    )
    if payload.role == OrgRole.OWNER and caller_role != OrgRole.OWNER:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only an Owner can grant the Owner role.",
        )
    if (
        existing is not None
        and OrgRole(existing.role) == OrgRole.OWNER
        and caller_role != OrgRole.OWNER
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only an Owner can modify another Owner's membership.",
        )

    if existing is None:
        existing = OrgMembership(
            id=new_id(),
            org_id=org_id,
            user_id=target_user.id,
            role=payload.role.value,
        )
        db.add(existing)
    else:
        existing.role = payload.role.value

    db.commit()
    db.refresh(existing)
    return OrgMemberOut(
        user_id=target_user.id,
        email=target_user.email,
        display_name=target_user.display_name,
        role=OrgRole(existing.role),
        created_at=existing.created_at,
    )
