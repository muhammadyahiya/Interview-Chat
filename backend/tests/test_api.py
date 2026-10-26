"""End-to-end API tests with dummy data (LLM calls stubbed)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from interview_chatbot.api import app as api


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "run_interview", lambda role, resume, **kw: {"resume": "r", "skills": "s", "hr_questions": "h", "questions": "q"})
    monkeypatch.setattr(api, "run_evaluation", lambda q, a, s=None: "good")
    return TestClient(api.app)


def _auth(c, name="jane"):
    r = c.post("/auth/register", json={"username": name, "password": "pw1234", "full_name": "Jane"})
    assert r.status_code == 200
    return {"Authorization": f"Bearer {r.json()['token']}"}


def test_auth_required_and_login(client):
    assert client.get("/history").status_code == 401
    assert client.get("/history", headers={"Authorization": "Bearer x.y"}).status_code == 401
    _auth(client)
    assert client.post("/auth/login", json={"username": "jane", "password": "bad"}).status_code == 401
    assert client.post("/auth/login", json={"username": "jane", "password": "pw1234"}).status_code == 200


def test_resume_and_interview(client):
    h = _auth(client)
    assert client.post("/interview", json={"role": "Dev"}, headers=h).status_code == 400
    r = client.put("/resume", json={"text": "Python and PostgreSQL dev"}, headers=h)
    assert set(r.json()["detected_skills"]) == {"python", "sql"}
    assert client.post("/interview", json={"role": "Dev"}, headers=h).json()["questions"] == "q"
    assert client.post("/evaluate", json={"question": "q", "answer": "a"}, headers=h).json()["feedback"] == "good"


def test_learning_cycle_over_http(client):
    h = _auth(client)
    client.put("/resume", json={"text": "Python SQL"}, headers=h)
    q = client.post("/quiz/start", json={"mode": "diagnostic", "per_skill": 4}, headers=h).json()
    assert all("answer" not in x for x in q["questions"])
    wrong = {x["id"]: 99 for x in q["questions"]}
    res = client.post("/quiz/submit", json={"question_ids": [x["id"] for x in q["questions"]], "answers": wrong}, headers=h).json()
    assert res["results"]["python"]["correct"] == 0
    assert client.post("/quiz/start", json={"mode": "retest"}, headers=h).status_code == 400
    plan = client.get("/learning", headers=h).json()["plan"]
    assert {p["skill"] for p in plan} == {"python", "sql"}
    for p in plan:
        for r in p["resources"]:
            client.post("/learning/complete", json={"resource_id": r["id"]}, headers=h)
    retest = client.post("/quiz/start", json={"mode": "retest"}, headers=h)
    assert retest.status_code == 200
    assert client.get("/history", headers=h).json()["improvement"]["python"]["attempts"] == 1


def test_coding_and_user_isolation(client):
    h = _auth(client)
    code = "def is_palindrome(s):\n    t=[c.lower() for c in s if c.isalnum()]\n    return t==t[::-1]\n"
    assert client.post("/challenges/c_palindrome/run", json={"code": code}, headers=h).json()["passed"] == 3
    assert client.post("/challenges/nope/run", json={"code": ""}, headers=h).status_code == 404
    assert len(client.get("/history", headers=h).json()["attempts"]) == 1
    h2 = _auth(client, "bob")
    assert client.get("/history", headers=h2).json()["attempts"] == []


def test_report_and_bad_url(client):
    h = _auth(client)
    r = client.post("/report", json={"sections": {"A": "text"}}, headers=h)
    assert r.content.startswith(b"%PDF")
    assert client.post("/learning/resources", json={"skill": "sql", "url": "ftp://x"}, headers=h).status_code == 400
