"""File-based user store with salted password hashing.

This is intentionally simple (a JSON file of users) — appropriate for a local,
single-machine interview-prep assistant. Passwords are never stored in plain
text: we use PBKDF2-HMAC-SHA256 with a per-user random salt.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timezone

from ..config import get_settings

_PBKDF2_ROUNDS = 200_000
_lock = threading.Lock()


class AuthError(Exception):
    """Raised for authentication / registration failures."""


@dataclass
class UserProfile:
    """Public (non-secret) user profile data."""

    username: str
    full_name: str = ""
    email: str = ""
    target_role: str = ""
    created_at: str = ""


def _hash_password(password: str, salt: bytes) -> str:
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ROUNDS)
    return dk.hex()


class UserStore:
    """A JSON-backed user store."""

    def __init__(self, path):
        self.path = path
        if not self.path.exists():
            self._write({})

    # ----- persistence -----
    def _read(self) -> dict:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, FileNotFoundError):
            return {}

    def _write(self, data: dict) -> None:
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    # ----- public API -----
    def register(
        self,
        username: str,
        password: str,
        full_name: str = "",
        email: str = "",
        target_role: str = "",
    ) -> UserProfile:
        username = (username or "").strip().lower()
        if not username or not password:
            raise AuthError("Username and password are required.")
        if len(password) < 4:
            raise AuthError("Password must be at least 4 characters.")

        with _lock:
            users = self._read()
            if username in users:
                raise AuthError(f"User '{username}' already exists.")
            salt = os.urandom(16)
            users[username] = {
                "salt": salt.hex(),
                "password_hash": _hash_password(password, salt),
                "full_name": full_name.strip(),
                "email": email.strip(),
                "target_role": target_role.strip(),
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            self._write(users)
        return self._profile(username, users[username])

    def authenticate(self, username: str, password: str) -> UserProfile:
        username = (username or "").strip().lower()
        users = self._read()
        record = users.get(username)
        if not record:
            raise AuthError("Invalid username or password.")
        salt = bytes.fromhex(record["salt"])
        if _hash_password(password, salt) != record["password_hash"]:
            raise AuthError("Invalid username or password.")
        return self._profile(username, record)

    def update_profile(self, username: str, **fields) -> UserProfile:
        username = username.strip().lower()
        with _lock:
            users = self._read()
            if username not in users:
                raise AuthError("User not found.")
            for key in ("full_name", "email", "target_role"):
                if key in fields and fields[key] is not None:
                    users[username][key] = str(fields[key]).strip()
            self._write(users)
        return self._profile(username, users[username])

    @staticmethod
    def _profile(username: str, record: dict) -> UserProfile:
        return UserProfile(
            username=username,
            full_name=record.get("full_name", ""),
            email=record.get("email", ""),
            target_role=record.get("target_role", ""),
            created_at=record.get("created_at", ""),
        )


def get_user_store() -> UserStore:
    """Return a UserStore backed by the configured users directory."""
    settings = get_settings()
    return UserStore(settings.users_path / "users.json")
