"""Authentication endpoints: register, verify email, login, refresh, logout, reset, OAuth."""

from __future__ import annotations

from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.config import Settings, get_settings
from api.db import as_utc, get_db, new_id, utcnow
from api.modules.auth.dependencies import get_current_user
from api.modules.auth.email import EmailSender, get_email_sender
from api.modules.auth.models import (
    EmailVerificationToken,
    OAuthAccount,
    Organization,
    OrgMembership,
    OrgRole,
    PasswordResetToken,
    RefreshToken,
    User,
)
from api.modules.auth.oauth import (
    SUPPORTED_OAUTH_PROVIDERS,
    OAuthClient,
    get_oauth_client,
)
from api.modules.auth.schemas import (
    AuthTokenResponse,
    LoginRequest,
    MeResponse,
    OAuthStartResponse,
    OrgMembershipOut,
    PasswordResetConfirmRequest,
    PasswordResetRequest,
    RegisterRequest,
    UserOut,
    VerifyEmailRequest,
)
from api.modules.auth.security import (
    create_oauth_state,
    generate_opaque_token,
    hash_password,
    hash_token,
    verify_oauth_state,
    verify_password,
)
from api.modules.auth.service import (
    clear_refresh_cookie,
    create_personal_org_for_user,
    get_default_org_id,
    issue_auth_tokens,
    revoke_all_user_refresh_tokens,
    revoke_refresh_family,
    to_user_out,
)
from api.modules.jobs.audit import record_audit_event

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register", response_model=AuthTokenResponse, status_code=status.HTTP_201_CREATED)
def register(
    payload: RegisterRequest,
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    email_sender: EmailSender = Depends(get_email_sender),
) -> AuthTokenResponse:
    """Register a user, create a personal org, queue email verification, and issue tokens."""
    normalized_email = payload.email.strip().lower()
    if db.scalar(select(User.id).where(User.email == normalized_email)) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    user = User(
        id=new_id(),
        email=normalized_email,
        password_hash=hash_password(payload.password),
        display_name=payload.display_name.strip(),
        is_active=True,
    )
    db.add(user)
    db.flush()

    create_personal_org_for_user(db, user)

    raw_verify_token = generate_opaque_token()
    db.add(
        EmailVerificationToken(
            id=new_id(),
            user_id=user.id,
            token_hash=hash_token(raw_verify_token),
            expires_at=utcnow() + timedelta(hours=24),
        )
    )
    email_sender.send_verification_email(to_email=user.email, token=raw_verify_token)

    auth_response, _ = issue_auth_tokens(
        db=db,
        user=user,
        settings=settings,
        response=response,
    )
    record_audit_event(
        db,
        org_id=auth_response.default_org_id,
        actor_user_id=user.id,
        action="auth.register",
        resource_type="user",
        resource_id=user.id,
    )
    db.commit()
    return auth_response


@router.post("/verify-email", response_model=UserOut)
def verify_email(
    payload: VerifyEmailRequest,
    db: Session = Depends(get_db),
) -> UserOut:
    """Verify a user's email address using a single-use token."""
    token_row = db.scalar(
        select(EmailVerificationToken).where(
            EmailVerificationToken.token_hash == hash_token(payload.token)
        )
    )
    now = utcnow()
    if token_row is None or token_row.used_at is not None or as_utc(token_row.expires_at) <= now:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or expired verification token.",
        )

    user = db.get(User, token_row.user_id)
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="User account not found.",
        )

    token_row.used_at = now
    if user.email_verified_at is None:
        user.email_verified_at = now
    db.commit()
    return to_user_out(user)


@router.post("/login", response_model=AuthTokenResponse)
def login(
    payload: LoginRequest,
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AuthTokenResponse:
    """Authenticate with email and password, issuing an access JWT and refresh cookie."""
    normalized_email = payload.email.strip().lower()
    user = db.scalar(select(User).where(User.email == normalized_email))
    if (
        user is None
        or not user.is_active
        or user.password_hash is None
        or not verify_password(payload.password, user.password_hash)
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    auth_response, _ = issue_auth_tokens(
        db=db,
        user=user,
        settings=settings,
        response=response,
    )
    record_audit_event(
        db,
        org_id=auth_response.default_org_id,
        actor_user_id=user.id,
        action="auth.login",
        resource_type="user",
        resource_id=user.id,
    )
    db.commit()
    return auth_response


@router.post("/refresh", response_model=AuthTokenResponse)
def refresh(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AuthTokenResponse:
    """Rotate the HttpOnly refresh cookie and mint a fresh access JWT."""
    raw_refresh = request.cookies.get(settings.auth_refresh_cookie_name)
    if not raw_refresh:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing refresh token cookie.",
        )

    token_row = db.scalar(
        select(RefreshToken).where(RefreshToken.token_hash == hash_token(raw_refresh))
    )
    if token_row is None:
        clear_refresh_cookie(response=response, settings=settings)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid refresh token.",
        )

    now = utcnow()
    if token_row.revoked_at is not None:
        # Refresh token reuse detected: revoke entire rotation family.
        revoke_refresh_family(db, token_row.family_id)
        db.commit()
        clear_refresh_cookie(response=response, settings=settings)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token reuse detected; session revoked.",
        )

    if as_utc(token_row.expires_at) <= now:
        token_row.revoked_at = now
        db.commit()
        clear_refresh_cookie(response=response, settings=settings)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token expired.",
        )

    user = db.get(User, token_row.user_id)
    if user is None or not user.is_active:
        revoke_refresh_family(db, token_row.family_id)
        db.commit()
        clear_refresh_cookie(response=response, settings=settings)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account is inactive or missing.",
        )

    auth_response, new_row = issue_auth_tokens(
        db=db,
        user=user,
        settings=settings,
        response=response,
        family_id=token_row.family_id,
    )
    token_row.revoked_at = now
    token_row.replaced_by_id = new_row.id
    db.commit()
    return auth_response


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> None:
    """Revoke the active refresh token family and clear the refresh cookie."""
    raw_refresh = request.cookies.get(settings.auth_refresh_cookie_name)
    if raw_refresh:
        token_row = db.scalar(
            select(RefreshToken).where(RefreshToken.token_hash == hash_token(raw_refresh))
        )
        if token_row is not None:
            revoke_refresh_family(db, token_row.family_id)
            record_audit_event(
                db,
                org_id=get_default_org_id(db, token_row.user_id) or None,
                actor_user_id=token_row.user_id,
                action="auth.logout",
                resource_type="user",
                resource_id=token_row.user_id,
            )
            db.commit()
    clear_refresh_cookie(response=response, settings=settings)


@router.post("/password/reset", status_code=status.HTTP_202_ACCEPTED)
def request_password_reset(
    payload: PasswordResetRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    email_sender: EmailSender = Depends(get_email_sender),
) -> dict[str, str]:
    """Issue a single-use password reset token (<= 60 min) without leaking email existence."""
    normalized_email = payload.email.strip().lower()
    user = db.scalar(select(User).where(User.email == normalized_email))
    if user is not None and user.is_active:
        raw_reset_token = generate_opaque_token()
        db.add(
            PasswordResetToken(
                id=new_id(),
                user_id=user.id,
                token_hash=hash_token(raw_reset_token),
                expires_at=utcnow() + timedelta(minutes=settings.auth_password_reset_ttl_minutes),
            )
        )
        db.commit()
        email_sender.send_password_reset_email(to_email=user.email, token=raw_reset_token)
    return {"status": "accepted"}


@router.post("/password/reset/confirm", status_code=status.HTTP_204_NO_CONTENT)
def confirm_password_reset(
    payload: PasswordResetConfirmRequest,
    db: Session = Depends(get_db),
) -> None:
    """Consume a single-use password reset token, update password, and revoke sessions."""
    token_row = db.scalar(
        select(PasswordResetToken).where(PasswordResetToken.token_hash == hash_token(payload.token))
    )
    now = utcnow()
    if token_row is None or token_row.used_at is not None or as_utc(token_row.expires_at) <= now:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or expired password reset token.",
        )

    user = db.get(User, token_row.user_id)
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="User account not found.",
        )

    token_row.used_at = now
    user.password_hash = hash_password(payload.new_password)
    revoke_all_user_refresh_tokens(db, user.id)
    db.commit()


@router.get("/oauth/{provider}/start", response_model=OAuthStartResponse)
def oauth_start(
    provider: str,
    settings: Settings = Depends(get_settings),
    oauth_client: OAuthClient = Depends(get_oauth_client),
) -> OAuthStartResponse:
    """Start Google or GitHub OAuth flow and return signed CSRF state."""
    if provider not in SUPPORTED_OAUTH_PROVIDERS:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unsupported OAuth provider: {provider}",
        )
    state = create_oauth_state(provider=provider, settings=settings)
    url = oauth_client.build_authorization_url(provider=provider, state=state)
    return OAuthStartResponse(authorization_url=url, state=state)


@router.get("/oauth/{provider}/callback", response_model=AuthTokenResponse)
def oauth_callback(
    provider: str,
    code: str,
    state: str,
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    oauth_client: OAuthClient = Depends(get_oauth_client),
) -> AuthTokenResponse:
    """Handle Google/GitHub OAuth callback, linking or provisioning the user account."""
    if provider not in SUPPORTED_OAUTH_PROVIDERS:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unsupported OAuth provider: {provider}",
        )
    if not verify_oauth_state(state=state, expected_provider=provider, settings=settings):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or expired OAuth state.",
        )

    info = oauth_client.exchange_code(provider=provider, code=code)
    normalized_email = info.email.strip().lower()

    oauth_row = db.scalar(
        select(OAuthAccount).where(
            OAuthAccount.provider == provider,
            OAuthAccount.provider_user_id == info.provider_user_id,
        )
    )
    if oauth_row is not None:
        user = db.get(User, oauth_row.user_id)
        if user is None or not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Linked user account is inactive.",
            )
    else:
        user = db.scalar(select(User).where(User.email == normalized_email))
        if user is None:
            user = User(
                id=new_id(),
                email=normalized_email,
                password_hash=None,
                display_name=info.display_name.strip()[:120] or normalized_email.split("@")[0],
                email_verified_at=utcnow() if info.email_verified else None,
                is_active=True,
            )
            db.add(user)
            db.flush()
            create_personal_org_for_user(db, user)
        elif not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="User account is inactive.",
            )
        elif info.email_verified and user.email_verified_at is None:
            user.email_verified_at = utcnow()

        db.add(
            OAuthAccount(
                id=new_id(),
                user_id=user.id,
                provider=provider,
                provider_user_id=info.provider_user_id,
                email=normalized_email,
            )
        )
        db.flush()

    auth_response, _ = issue_auth_tokens(
        db=db,
        user=user,
        settings=settings,
        response=response,
    )
    db.commit()
    return auth_response


@router.get("/me", response_model=MeResponse)
def get_me(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MeResponse:
    """Return the authenticated user and all organizations they belong to."""
    rows = db.execute(
        select(Organization, OrgMembership.role)
        .join(OrgMembership, OrgMembership.org_id == Organization.id)
        .where(OrgMembership.user_id == user.id)
        .order_by(Organization.created_at.asc())
    ).all()
    orgs = [
        OrgMembershipOut(
            org_id=org.id,
            org_name=org.name,
            org_slug=org.slug,
            is_personal=org.is_personal,
            role=OrgRole(role),
        )
        for org, role in rows
    ]
    return MeResponse(user=to_user_out(user), orgs=orgs)
