# -*- coding: utf-8 -*-
"""Zero-dependency authentication and security helpers for Aliyun FC handlers."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from typing import Any, Dict, Optional, Tuple


PBKDF2_ITERATIONS = 260_000
PBKDF2_PREFIX = "pbkdf2_sha256"
ACCESS_TOKEN_TTL_SECONDS = int(os.environ.get("JWT_ACCESS_TTL_SECONDS", "3600"))
REFRESH_TOKEN_TTL_SECONDS = int(os.environ.get("JWT_REFRESH_TTL_SECONDS", "2592000"))

_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.\-\u4e00-\u9fff]{2,32}$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode((data + padding).encode("ascii"))


def get_jwt_secret() -> bytes:
    secret = os.environ.get("JWT_SECRET", "").strip()
    if len(secret) < 32:
        raise RuntimeError("Server configuration error: JWT_SECRET must be at least 32 characters")
    return secret.encode("utf-8")


def hash_password(password: str, *, iterations: int = PBKDF2_ITERATIONS) -> str:
    if not isinstance(password, str) or len(password) < 8 or len(password) > 128:
        raise ValueError("密码长度需在 8 到 128 个字符之间")
    salt = secrets.token_bytes(16)
    derived = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"{PBKDF2_PREFIX}${iterations}${_b64url_encode(salt)}${_b64url_encode(derived)}"


def verify_password(password: str, stored_value: str) -> Tuple[bool, bool]:
    """Verify password against stored PBKDF2 hash.

    Returns (is_valid, needs_rehash). Plaintext fallback is disabled by default
    unless ALLOW_LEGACY_PLAINTEXT_MIGRATION=true is explicitly set.
    """
    if not password or not stored_value:
        return False, False
    parts = stored_value.split("$")
    if len(parts) == 4 and parts[0] == PBKDF2_PREFIX:
        try:
            iterations = int(parts[1])
            salt = _b64url_decode(parts[2])
            expected = _b64url_decode(parts[3])
            derived = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
            valid = hmac.compare_digest(derived, expected)
            return valid, (valid and iterations < PBKDF2_ITERATIONS)
        except Exception:
            return False, False

    allow_legacy = os.environ.get("ALLOW_LEGACY_PLAINTEXT_MIGRATION", "false").lower() == "true"
    if allow_legacy:
        valid = hmac.compare_digest(password.encode("utf-8"), str(stored_value).encode("utf-8"))
        return valid, valid
    return False, False


def issue_jwt(subject: str, *, token_type: str = "access", ttl_seconds: Optional[int] = None) -> str:
    now = int(time.time())
    ttl = ttl_seconds if ttl_seconds is not None else (
        ACCESS_TOKEN_TTL_SECONDS if token_type == "access" else REFRESH_TOKEN_TTL_SECONDS
    )
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": subject,
        "typ": token_type,
        "iat": now,
        "exp": now + ttl,
        "jti": secrets.token_hex(16),
    }
    signing_input = (
        f"{_b64url_encode(json.dumps(header, separators=(',', ':')).encode('utf-8'))}."
        f"{_b64url_encode(json.dumps(payload, separators=(',', ':')).encode('utf-8'))}"
    )
    signature = hmac.new(get_jwt_secret(), signing_input.encode("ascii"), hashlib.sha256).digest()
    return f"{signing_input}.{_b64url_encode(signature)}"


def verify_jwt(token: str, *, expected_type: str = "access") -> Dict[str, Any]:
    if not token or not isinstance(token, str):
        raise ValueError("Missing token")
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Malformed token")
    header_b64, payload_b64, sig_b64 = parts
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(get_jwt_secret(), signing_input, hashlib.sha256).digest()
    actual_sig = _b64url_decode(sig_b64)
    if not hmac.compare_digest(expected_sig, actual_sig):
        raise ValueError("Invalid token signature")
    header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
    if header.get("alg") != "HS256":
        raise ValueError("Unsupported JWT algorithm")
    payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    now = int(time.time())
    exp = payload.get("exp")
    if not isinstance(exp, int) or now >= exp:
        raise ValueError("Token expired")
    if payload.get("typ") != expected_type:
        raise ValueError("Invalid token type")
    subject = payload.get("sub")
    if not isinstance(subject, str) or not subject:
        raise ValueError("Invalid token subject")
    return payload


def extract_bearer_token(payload: Dict[str, Any]) -> Optional[str]:
    headers = payload.get("headers") or {}
    if not isinstance(headers, dict):
        return None
    for key, value in headers.items():
        if str(key).lower() == "authorization" and isinstance(value, str):
            parts = value.strip().split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer":
                return parts[1].strip()
    return None


def authenticate_request(payload: Dict[str, Any]) -> str:
    token = extract_bearer_token(payload)
    if not token:
        raise PermissionError("Missing Authorization bearer token")
    try:
        claims = verify_jwt(token, expected_type="access")
    except ValueError as exc:
        raise PermissionError(str(exc)) from exc
    return str(claims["sub"])


def parse_event_payload(event: Any) -> Dict[str, Any]:
    if isinstance(event, dict):
        return event
    if isinstance(event, (bytes, bytearray)):
        return json.loads(event.decode("utf-8"))
    if isinstance(event, str):
        return json.loads(event)
    raise ValueError("Unsupported event payload")


def parse_json_body(payload: Dict[str, Any]) -> Dict[str, Any]:
    body_raw = payload.get("body")
    if body_raw is None:
        return payload if not any(k in payload for k in ("headers", "queryParameters", "queryStringParameters")) else {}
    if isinstance(body_raw, dict):
        return body_raw
    if payload.get("isBase64Encoded", False):
        body_raw = base64.b64decode(body_raw).decode("utf-8")
    if not body_raw:
        return {}
    parsed = json.loads(body_raw)
    if not isinstance(parsed, dict):
        raise ValueError("Request body must be a JSON object")
    return parsed


def validate_username(username: Any) -> str:
    if not isinstance(username, str) or not _USERNAME_RE.match(username.strip()):
        raise ValueError("用户名格式不合法（需为 2-32 位字母、数字、下划线或中文）")
    return username.strip()


def validate_email(email: Any) -> str:
    if not isinstance(email, str) or not _EMAIL_RE.match(email.strip()) or len(email.strip()) > 120:
        raise ValueError("邮箱格式不合法")
    return email.strip().lower()


def validate_avatar_url(url: Any) -> str:
    if url is None or url == "":
        return ""
    if not isinstance(url, str):
        raise ValueError("头像地址格式不合法")
    trimmed = url.strip()
    if len(trimmed) > 512 or not trimmed.startswith("https://"):
        raise ValueError("头像地址必须为合法的 HTTPS 链接")
    return trimmed


def build_json_response(status_code: int, body_dict: Dict[str, Any]) -> Dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    allowed_origin = os.environ.get("CORS_ALLOWED_ORIGIN", "").strip()
    if allowed_origin:
        headers["Access-Control-Allow-Origin"] = allowed_origin
    return {
        "isBase64Encoded": False,
        "statusCode": int(status_code),
        "headers": headers,
        "body": json.dumps(body_dict, ensure_ascii=False),
    }
