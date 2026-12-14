"""Application configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the FastAPI control plane."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    environment: str = "development"
    api_prefix: str = "/v1"
    database_url: str = (
        "postgresql+psycopg://ai3d_dev:ai3d_dev_password_change_me@localhost:5432/ai3d_platform"
    )
    redis_url: str = "redis://localhost:6379/0"
    s3_endpoint_url: str = "http://localhost:9000"
    s3_public_endpoint_url: str = "http://localhost:9000"
    s3_access_key_id: str = "minioadmin"
    s3_secret_access_key: str = ""
    s3_region: str = "us-east-1"
    s3_bucket: str = "ai3d-assets"

    # Upload, storage & ClamAV (P1-08 / P1-11 / P1-12)
    upload_max_bytes: int = 500 * 1024 * 1024
    upload_part_size_bytes: int = 10 * 1024 * 1024
    upload_presign_ttl_seconds: int = 900
    download_presign_ttl_seconds: int = 900
    clamav_host: str = "clamav"
    clamav_port: int = 3310
    clamav_enabled: bool = True
    otel_service_name: str = "ai3d-api"
    otel_exporter_otlp_endpoint: str = ""
    sentry_dsn: str = ""

    # Auth & tokens (P1-04 / P1-05)
    auth_jwt_secret: str = Field(
        default="dev-only-insecure-jwt-secret-change-in-prod",
    )
    auth_jwt_algorithm: str = "HS256"
    auth_access_token_ttl_seconds: int = 900
    auth_refresh_token_ttl_days: int = 14
    auth_password_reset_ttl_minutes: int = 30
    auth_refresh_cookie_name: str = "ai3d_refresh_token"
    auth_cookie_secure: bool = False

    # OAuth providers (P1-04)
    oauth_google_client_id: str = ""
    oauth_google_client_secret: str = ""
    oauth_google_redirect_uri: str = "http://localhost:8000/v1/auth/oauth/google/callback"
    oauth_github_client_id: str = ""
    oauth_github_client_secret: str = ""
    oauth_github_redirect_uri: str = "http://localhost:8000/v1/auth/oauth/github/callback"

    # CORS
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000"])

    # Phase 3 Rigging Rollout & Eligibility Gate (P3-27, P3-28)
    rig_rollout_mode: str = "shadow"
    rig_eligibility_min_humanoid_conf: float = 0.75
    rig_eligibility_min_readiness_score: int = 70
    rig_eligibility_min_repairable_score: int = 40

    @field_validator("auth_access_token_ttl_seconds")
    @classmethod
    def _validate_access_ttl(cls, value: int) -> int:
        if not 60 <= value <= 900:
            raise ValueError("auth_access_token_ttl_seconds must be between 60 and 900")
        return value

    @field_validator("auth_password_reset_ttl_minutes")
    @classmethod
    def _validate_reset_ttl(cls, value: int) -> int:
        if not 5 <= value <= 60:
            raise ValueError("auth_password_reset_ttl_minutes must be between 5 and 60")
        return value

    @field_validator("download_presign_ttl_seconds")
    @classmethod
    def _validate_download_ttl(cls, value: int) -> int:
        if not 60 <= value <= 900:
            raise ValueError("download_presign_ttl_seconds must be between 60 and 900")
        return value

    @property
    def cookie_secure(self) -> bool:
        """Use Secure cookies outside local development and test environments."""
        return self.auth_cookie_secure or self.environment not in {"development", "test"}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
