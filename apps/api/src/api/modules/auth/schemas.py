"""Pydantic v2 schemas for authentication, organizations, and memberships."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, EmailStr, Field

from api.modules.auth.models import OrgRole


class RegisterRequest(BaseModel):
    """User registration request payload."""

    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    display_name: str = Field(min_length=1, max_length=120)


class LoginRequest(BaseModel):
    """Email/password login request payload."""

    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class VerifyEmailRequest(BaseModel):
    """Email verification token submission."""

    token: str = Field(min_length=10, max_length=256)


class PasswordResetRequest(BaseModel):
    """Initiate a password reset email."""

    email: EmailStr


class PasswordResetConfirmRequest(BaseModel):
    """Complete a password reset using a single-use token."""

    token: str = Field(min_length=10, max_length=256)
    new_password: str = Field(min_length=8, max_length=128)


class UserOut(BaseModel):
    """Public user representation."""

    id: str
    email: str
    display_name: str
    email_verified: bool
    created_at: datetime


class OrgMembershipOut(BaseModel):
    """Organization summary with the caller's role."""

    org_id: str
    org_name: str
    org_slug: str
    is_personal: bool
    role: OrgRole


class AuthTokenResponse(BaseModel):
    """Short-lived access JWT response (refresh token is set in an HttpOnly cookie)."""

    access_token: str
    token_type: str = "bearer"  # noqa: S105
    expires_in: int
    user: UserOut
    default_org_id: str


class MeResponse(BaseModel):
    """Authenticated user profile and organization memberships."""

    user: UserOut
    orgs: list[OrgMembershipOut]


class OAuthStartResponse(BaseModel):
    """OAuth redirect metadata."""

    authorization_url: str
    state: str


class OrgCreateRequest(BaseModel):
    """Create a new shared organization."""

    name: str = Field(min_length=1, max_length=120)


class OrgOut(BaseModel):
    """Organization response."""

    id: str
    name: str
    slug: str
    is_personal: bool
    role: OrgRole
    created_at: datetime


class OrgMemberAddRequest(BaseModel):
    """Add or update an organization member's role."""

    email: EmailStr
    role: OrgRole


class OrgMemberOut(BaseModel):
    """Organization member summary."""

    user_id: str
    email: str
    display_name: str
    role: OrgRole
    created_at: datetime
