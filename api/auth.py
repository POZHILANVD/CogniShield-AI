"""Small, stateless cookie authentication for the single-user research stack."""

import base64
import binascii
from collections import defaultdict, deque
from dataclasses import dataclass
import hashlib
import hmac
import json
import os
import threading
import time
from typing import Optional

COOKIE_NAME = "cognishield_session"
DEFAULT_SESSION_TTL = 8 * 60 * 60
DEFAULT_ALLOWED_ORIGINS = (
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "https://localhost",
    "https://127.0.0.1",
)


class AuthConfigurationError(ValueError):
    """Raised when authentication is configured with unsafe values."""


@dataclass(frozen=True)
class AuthSettings:
    username: str
    password: str
    secret: bytes
    session_ttl: int
    secure_cookie: bool


def load_auth_settings() -> Optional[AuthSettings]:
    username = os.getenv("COGNISHIELD_AUTH_USERNAME", "").strip()
    password = os.getenv("COGNISHIELD_AUTH_PASSWORD", "")
    secret_value = os.getenv("COGNISHIELD_AUTH_SECRET", "")
    if not username or not password or not secret_value:
        return None
    if len(password) < 12:
        raise AuthConfigurationError(
            "COGNISHIELD_AUTH_PASSWORD must be at least 12 characters."
        )

    secret = secret_value.encode("utf-8")
    if len(secret) < 32:
        raise AuthConfigurationError(
            "COGNISHIELD_AUTH_SECRET must contain at least 32 bytes."
        )

    try:
        session_ttl = int(os.getenv("COGNISHIELD_SESSION_TTL_SECONDS", str(DEFAULT_SESSION_TTL)))
    except ValueError as exc:
        raise AuthConfigurationError(
            "COGNISHIELD_SESSION_TTL_SECONDS must be an integer."
        ) from exc
    if not 60 <= session_ttl <= 24 * 60 * 60:
        raise AuthConfigurationError(
            "COGNISHIELD_SESSION_TTL_SECONDS must be between 60 and 86400."
        )

    secure_cookie = os.getenv("COGNISHIELD_COOKIE_SECURE", "false").strip().lower()
    if secure_cookie not in {"true", "false"}:
        raise AuthConfigurationError(
            "COGNISHIELD_COOKIE_SECURE must be true or false."
        )
    return AuthSettings(
        username=username,
        password=password,
        secret=secret,
        session_ttl=session_ttl,
        secure_cookie=secure_cookie == "true",
    )


def allowed_origins() -> frozenset[str]:
    configured = os.getenv("COGNISHIELD_ALLOWED_ORIGINS")
    values = configured.split(",") if configured else DEFAULT_ALLOWED_ORIGINS
    return frozenset(value.strip().rstrip("/") for value in values if value.strip())


def is_allowed_origin(origin: str) -> bool:
    return origin.rstrip("/") in allowed_origins()


def verify_credentials(username: str, password: str, settings: AuthSettings) -> bool:
    username_ok = hmac.compare_digest(
        username.encode("utf-8"), settings.username.encode("utf-8")
    )
    password_ok = hmac.compare_digest(
        password.encode("utf-8"), settings.password.encode("utf-8")
    )
    return username_ok and password_ok


def _b64url_encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _b64url_decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def create_session_token(
    username: str, secret: bytes, ttl_seconds: int, now: Optional[int] = None
) -> str:
    issued_at = int(time.time()) if now is None else now
    payload = json.dumps(
        {"sub": username, "iat": issued_at, "exp": issued_at + ttl_seconds},
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    encoded_payload = _b64url_encode(payload)
    signature = hmac.new(
        secret, encoded_payload.encode("ascii"), hashlib.sha256
    ).digest()
    return f"{encoded_payload}.{_b64url_encode(signature)}"


def verify_session_token(
    token: Optional[str], secret: bytes, now: Optional[int] = None
) -> Optional[str]:
    if not token:
        return None
    try:
        encoded_payload, encoded_signature = token.split(".", 1)
        expected_signature = hmac.new(
            secret, encoded_payload.encode("ascii"), hashlib.sha256
        ).digest()
        supplied_signature = _b64url_decode(encoded_signature)
        if not hmac.compare_digest(expected_signature, supplied_signature):
            return None
        payload = json.loads(_b64url_decode(encoded_payload))
        current_time = int(time.time()) if now is None else now
        username = payload["sub"]
        issued_at = payload["iat"]
        expires_at = payload["exp"]
        if (
            not isinstance(username, str)
            or not username
            or isinstance(issued_at, bool)
            or not isinstance(issued_at, int)
            or isinstance(expires_at, bool)
            or not isinstance(expires_at, int)
            or issued_at > current_time + 30
            or expires_at <= current_time
        ):
            return None
        return username
    except (
        ValueError,
        TypeError,
        KeyError,
        UnicodeDecodeError,
        binascii.Error,
        json.JSONDecodeError,
    ):
        return None


class LoginRateLimiter:
    """Bounded per-IP login failure window for the single-process API."""

    def __init__(self, maximum_attempts: int = 5, window_seconds: int = 60) -> None:
        self.maximum_attempts = maximum_attempts
        self.window_seconds = window_seconds
        self._failures: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _trim(self, address: str, now: float) -> deque[float]:
        failures = self._failures[address]
        while failures and now - failures[0] >= self.window_seconds:
            failures.popleft()
        return failures

    def is_limited(self, address: str, now: Optional[float] = None) -> bool:
        current_time = time.monotonic() if now is None else now
        with self._lock:
            failures = self._trim(address, current_time)
            if not failures:
                self._failures.pop(address, None)
            return len(failures) >= self.maximum_attempts

    def record_failure(self, address: str, now: Optional[float] = None) -> None:
        current_time = time.monotonic() if now is None else now
        with self._lock:
            self._trim(address, current_time).append(current_time)
            if len(self._failures) > 1024:
                expired = [
                    key
                    for key, failures in self._failures.items()
                    if not self._trim(key, current_time)
                ]
                for key in expired:
                    self._failures.pop(key, None)

    def reset(self, address: str) -> None:
        with self._lock:
            self._failures.pop(address, None)