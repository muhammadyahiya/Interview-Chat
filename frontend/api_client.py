"""Thin HTTP client for the backend API."""
from __future__ import annotations

import os

import requests

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")


class ApiError(Exception):
    pass


class Api:
    def __init__(self, token: str | None = None, timeout: int = 600):
        self.token, self.timeout = token, timeout

    def _req(self, method: str, path: str, **kw):
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        try:
            r = requests.request(method, BACKEND_URL + path, headers=headers, timeout=self.timeout, **kw)
        except requests.RequestException as exc:
            raise ApiError(f"Backend unreachable at {BACKEND_URL}: {exc}") from exc
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise ApiError(str(detail))
        return r

    def get(self, path, **kw):
        return self._req("GET", path, **kw).json()

    def post(self, path, body=None, **kw):
        return self._req("POST", path, json=body, **kw).json()

    def put(self, path, body=None):
        return self._req("PUT", path, json=body).json()

    def delete(self, path):
        return self._req("DELETE", path).json()

    def post_bytes(self, path, body) -> bytes:
        return self._req("POST", path, json=body).content

    def upload(self, path, name: str, data: bytes):
        return self._req("POST", path, files={"file": (name, data, "application/pdf")}).json()
