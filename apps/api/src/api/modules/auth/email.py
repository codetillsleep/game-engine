"""Transactional email sender interface for verification and password reset."""

from __future__ import annotations

import logging
from typing import Protocol

logger = logging.getLogger(__name__)


class EmailSender(Protocol):
    """Email delivery interface (replaced with provider adapter in production)."""

    def send_verification_email(self, *, to_email: str, token: str) -> None:
        """Send an email verification token."""

    def send_password_reset_email(self, *, to_email: str, token: str) -> None:
        """Send a single-use password reset token."""


class LoggingEmailSender:
    """Development email sender that records delivery events without exposing secrets."""

    def send_verification_email(self, *, to_email: str, token: str) -> None:
        _ = token
        logger.info("Verification email queued for %s", to_email)

    def send_password_reset_email(self, *, to_email: str, token: str) -> None:
        _ = token
        logger.info("Password reset email queued for %s", to_email)


_DEFAULT_SENDER = LoggingEmailSender()


def get_email_sender() -> EmailSender:
    """FastAPI dependency returning the configured EmailSender."""
    return _DEFAULT_SENDER
