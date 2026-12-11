"""Google and GitHub OAuth 2.0 client interfaces and HTTP adapter."""

from __future__ import annotations

from typing import Protocol
from urllib.parse import urlencode

import httpx
from fastapi import Depends, HTTPException, status
from pydantic import BaseModel

from api.config import Settings, get_settings

SUPPORTED_OAUTH_PROVIDERS = frozenset({"google", "github"})


class OAuthUserInfo(BaseModel):
    """Normalized identity returned by an OAuth provider."""

    provider: str
    provider_user_id: str
    email: str
    display_name: str
    email_verified: bool = True


class OAuthClient(Protocol):
    """OAuth provider client protocol (mockable in unit/integration tests)."""

    def build_authorization_url(self, *, provider: str, state: str) -> str:
        """Return the external provider authorization URL."""

    def exchange_code(self, *, provider: str, code: str) -> OAuthUserInfo:
        """Exchange an authorization code for verified user identity info."""


class HttpOAuthClient:
    """HTTP OAuth 2.0 adapter for Google and GitHub."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def build_authorization_url(self, *, provider: str, state: str) -> str:
        if provider == "google":
            if not self._settings.oauth_google_client_id:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Google OAuth is not configured.",
                )
            query = urlencode(
                {
                    "client_id": self._settings.oauth_google_client_id,
                    "redirect_uri": self._settings.oauth_google_redirect_uri,
                    "response_type": "code",
                    "scope": "openid email profile",
                    "state": state,
                }
            )
            return f"https://accounts.google.com/o/oauth2/v2/auth?{query}"

        if provider == "github":
            if not self._settings.oauth_github_client_id:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="GitHub OAuth is not configured.",
                )
            query = urlencode(
                {
                    "client_id": self._settings.oauth_github_client_id,
                    "redirect_uri": self._settings.oauth_github_redirect_uri,
                    "scope": "read:user user:email",
                    "state": state,
                }
            )
            return f"https://github.com/login/oauth/authorize?{query}"

        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unsupported OAuth provider: {provider}",
        )

    def exchange_code(self, *, provider: str, code: str) -> OAuthUserInfo:
        if provider == "google":
            return self._exchange_google(code)
        if provider == "github":
            return self._exchange_github(code)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unsupported OAuth provider: {provider}",
        )

    def _exchange_google(self, code: str) -> OAuthUserInfo:
        if (
            not self._settings.oauth_google_client_id
            or not self._settings.oauth_google_client_secret
        ):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Google OAuth is not configured.",
            )
        with httpx.Client(timeout=10.0) as client:
            token_resp = client.post(
                "https://oauth2.googleapis.com/token",
                data={
                    "code": code,
                    "client_id": self._settings.oauth_google_client_id,
                    "client_secret": self._settings.oauth_google_client_secret,
                    "redirect_uri": self._settings.oauth_google_redirect_uri,
                    "grant_type": "authorization_code",
                },
            )
            if token_resp.status_code != 200:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Failed to exchange Google OAuth code.",
                )
            access_token = token_resp.json().get("access_token")
            profile_resp = client.get(
                "https://openidconnect.googleapis.com/v1/userinfo",
                headers={"Authorization": f"Bearer {access_token}"},
            )
            if profile_resp.status_code != 200:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Failed to fetch Google user profile.",
                )
            profile = profile_resp.json()

        email = str(profile.get("email", "")).strip().lower()
        sub = str(profile.get("sub", "")).strip()
        if not email or not sub:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Google profile missing required email or subject.",
            )
        return OAuthUserInfo(
            provider="google",
            provider_user_id=sub,
            email=email,
            display_name=str(profile.get("name") or email.split("@")[0]),
            email_verified=bool(profile.get("email_verified", False)),
        )

    def _exchange_github(self, code: str) -> OAuthUserInfo:
        if (
            not self._settings.oauth_github_client_id
            or not self._settings.oauth_github_client_secret
        ):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="GitHub OAuth is not configured.",
            )
        with httpx.Client(timeout=10.0) as client:
            token_resp = client.post(
                "https://github.com/login/oauth/access_token",
                headers={"Accept": "application/json"},
                data={
                    "client_id": self._settings.oauth_github_client_id,
                    "client_secret": self._settings.oauth_github_client_secret,
                    "redirect_uri": self._settings.oauth_github_redirect_uri,
                    "code": code,
                },
            )
            if token_resp.status_code != 200:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Failed to exchange GitHub OAuth code.",
                )
            access_token = token_resp.json().get("access_token")
            auth_headers = {
                "Authorization": f"Bearer {access_token}",
                "Accept": "application/vnd.github+json",
            }
            user_resp = client.get("https://api.github.com/user", headers=auth_headers)
            if user_resp.status_code != 200:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Failed to fetch GitHub user profile.",
                )
            profile = user_resp.json()
            email = profile.get("email")
            email_verified = False
            if not email:
                emails_resp = client.get("https://api.github.com/user/emails", headers=auth_headers)
                if emails_resp.status_code == 200:
                    for item in emails_resp.json():
                        if item.get("primary") and item.get("verified"):
                            email = item.get("email")
                            email_verified = True
                            break
            else:
                email_verified = True

        normalized_email = str(email or "").strip().lower()
        provider_id = str(profile.get("id", "")).strip()
        if not normalized_email or not provider_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="GitHub profile missing required verified email or user id.",
            )
        return OAuthUserInfo(
            provider="github",
            provider_user_id=provider_id,
            email=normalized_email,
            display_name=str(
                profile.get("name") or profile.get("login") or normalized_email.split("@")[0]
            ),
            email_verified=email_verified,
        )


def get_oauth_client(settings: Settings = Depends(get_settings)) -> OAuthClient:
    """FastAPI dependency returning the OAuth client."""
    return HttpOAuthClient(settings)
