"""File-based user store with salted password hashing and a rich profile.

Intentionally simple (a JSON file of users) — appropriate for a local,
single-machine assistant. Passwords are never stored in plain text: we use
PBKDF2-HMAC-SHA256 with a per-user random salt.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone

from ..config import get_settings

_PBKDF2_ROUNDS = 200_000
_lock = threading.Lock()

# Profile fields editable after registration (everything except credentials).
_PROFILE_FIELDS = (
    "full_name", "email", "target_role", "experience_level",
    "preferred_language", "goal",
)


class AuthError(Exception):
    """Raised for authentication / registration failures."""


@dataclass
class UserProfile:
    """Public (non-secret) user profile data."""

    username: str
    full_name: str = ""
    email: str = ""
    target_role: str = ""
    experience_level: str = ""
    preferred_language: str = ""
    goal: str = ""
    interests: list[str] = field(default_factory=list)
    profile_complete: bool = False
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

    def _read(self) -> dict:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, FileNotFoundError):
            return {}

    def _write(self, data: dict) -> None:
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def register(
        self, username: str, password: str, full_name: str = "", email: str = "", target_role: str = ""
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
                "experience_level": "",
                "preferred_language": "",
                "goal": "",
                "interests": [],
                "profile_complete": False,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            self._write(users)
        return self._profile(username, users[username])

    def authenticate(self, username: str, password: str) -> UserProfile:
        username = (username or "").strip().lower()
        record = self._read().get(username)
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
            rec = users[username]
            for key in _PROFILE_FIELDS:
                if key in fields and fields[key] is not None:
                    rec[key] = str(fields[key]).strip()
            if "interests" in fields and fields["interests"] is not None:
                rec["interests"] = [str(x).strip() for x in fields["interests"] if str(x).strip()]
            if "profile_complete" in fields:
                rec["profile_complete"] = bool(fields["profile_complete"])
            self._write(users)
        return self._profile(username, users[username])

    @staticmethod
    def _profile(username: str, record: dict) -> UserProfile:
        return UserProfile(
            username=username,
            full_name=record.get("full_name", ""),
            email=record.get("email", ""),
            target_role=record.get("target_role", ""),
            experience_level=record.get("experience_level", ""),
            preferred_language=record.get("preferred_language", ""),
            goal=record.get("goal", ""),
            interests=record.get("interests", []) or [],
            profile_complete=record.get("profile_complete", False),
            created_at=record.get("created_at", ""),
        )


def get_user_store() -> UserStore:
    return UserStore(get_settings().users_path / "users.json")
