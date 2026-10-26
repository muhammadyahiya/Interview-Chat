"""FastAPI backend exposing every feature of the interview chatbot over HTTP.

Run:  uvicorn interview_chatbot.api.app:app --port 8000
Auth: ``POST /auth/login`` returns a bearer token (HMAC-signed, expiring).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import os
import time
from dataclasses import asdict

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from ..auth import AuthError, get_user_store
from ..crew import run_evaluation, run_interview, run_match, run_research
from ..llm import check_ollama_health
from ..prep import (
    CHALLENGES,
    PASS_THRESHOLD,
    QUESTIONS,
    SKILLS,
    ProgressStore,
    build_quiz,
    detect_skills,
    grade_quiz,
    improvement,
    learning_plan,
    retest_skills,
    run_challenge,
)
from ..skills import get_skill_registry
from ..tools import web_search
from ..tools.web_search_tool import format_results
from ..utils import build_report_pdf, extract_text_from_pdf

TOKEN_TTL = 12 * 3600
_SECRET = (os.getenv("SECRET_KEY") or "dev-insecure-secret-change-me").encode()

app = FastAPI(title="Interview Prep API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o for o in os.getenv("CORS_ORIGINS", "http://localhost:8501").split(",") if o],
    allow_methods=["*"],
    allow_headers=["*"],
)
_bearer = HTTPBearer(auto_error=False)


# ----------------------------- auth tokens ----------------------------- #
def _sign(payload: bytes) -> str:
    return hmac.new(_SECRET, payload, hashlib.sha256).hexdigest()


def make_token(username: str) -> str:
    body = base64.urlsafe_b64encode(json.dumps({"u": username, "exp": time.time() + TOKEN_TTL}).encode())
    return f"{body.decode()}.{_sign(body)}"


def current_user(creds: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> str:
    try:
        body, sig = creds.credentials.rsplit(".", 1)  # type: ignore[union-attr]
        if not hmac.compare_digest(sig, _sign(body.encode())):
            raise ValueError
        data = json.loads(base64.urlsafe_b64decode(body))
        if data["exp"] < time.time():
            raise ValueError
        return data["u"]
    except Exception:  # noqa: BLE001
        raise HTTPException(401, "Invalid or missing token") from None


def _progress(user: str) -> ProgressStore:
    return ProgressStore(user)


# ------------------------------- schemas ------------------------------- #
class Register(BaseModel):
    username: str
    password: str
    full_name: str = ""
    email: str = ""
    target_role: str = ""


class Login(BaseModel):
    username: str
    password: str


class InterviewReq(BaseModel):
    role: str
    resume: str | None = None
    skills: list[str] = []
    use_research: bool = False


class EvalReq(BaseModel):
    question: str
    answer: str
    skills: list[str] = []


class MatchReq(BaseModel):
    job_description: str
    resume: str | None = None
    skills: list[str] = []


class ResearchReq(BaseModel):
    topic: str
    deep: bool = False
    skills: list[str] = []


class ReportReq(BaseModel):
    title: str = "Interview Preparation Report"
    sections: dict[str, str]


class ResumeReq(BaseModel):
    text: str


class SkillReq(BaseModel):
    name: str
    description: str = ""
    instructions: str


class QuizStart(BaseModel):
    mode: str = "diagnostic"  # diagnostic | custom | retest
    skills: list[str] = []
    per_skill: int = 2


class QuizSubmit(BaseModel):
    question_ids: list[str]
    answers: dict[str, int]


class CodeRun(BaseModel):
    code: str


class Complete(BaseModel):
    resource_id: str
    done: bool = True


class CustomResource(BaseModel):
    skill: str
    title: str = ""
    url: str


def _auth_response(profile) -> dict:
    return {"token": make_token(profile.username), "user": asdict(profile)}


# ------------------------------- routes -------------------------------- #
@app.get("/health")
def health() -> dict:
    ok, msg = check_ollama_health()
    return {"api": "ok", "llm_ok": ok, "llm_message": msg}


@app.post("/auth/register")
def register(r: Register) -> dict:
    try:
        return _auth_response(get_user_store().register(r.username, r.password, r.full_name, r.email, r.target_role))
    except AuthError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/auth/login")
def login(r: Login) -> dict:
    try:
        return _auth_response(get_user_store().authenticate(r.username, r.password))
    except AuthError as exc:
        raise HTTPException(401, str(exc)) from exc


@app.get("/resume")
def get_resume(user: str = Depends(current_user)) -> dict:
    text = _progress(user).load_resume()
    return {"text": text, "detected_skills": detect_skills(text)}


@app.put("/resume")
def put_resume(r: ResumeReq, user: str = Depends(current_user)) -> dict:
    _progress(user).save_resume(r.text.strip())
    return {"chars": len(r.text.strip()), "detected_skills": detect_skills(r.text)}


@app.post("/resume/upload")
async def upload_resume(file: UploadFile = File(...), user: str = Depends(current_user)) -> dict:
    data = await file.read()
    if len(data) > 10_000_000:
        raise HTTPException(413, "File too large (10MB max)")
    try:
        text = extract_text_from_pdf(io.BytesIO(data))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"Could not read PDF: {exc}") from exc
    _progress(user).save_resume(text)
    return {"chars": len(text), "detected_skills": detect_skills(text)}


def _resume_or_400(user: str, provided: str | None) -> str:
    text = (provided or "").strip() or _progress(user).load_resume()
    if not text:
        raise HTTPException(400, "No resume available. Upload or paste one first.")
    return text


@app.post("/interview")
def interview(r: InterviewReq, user: str = Depends(current_user)) -> dict:
    return run_interview(r.role, _resume_or_400(user, r.resume), selected_skills=r.skills, use_research=r.use_research)


@app.post("/evaluate")
def evaluate(r: EvalReq, user: str = Depends(current_user)) -> dict:
    return {"feedback": run_evaluation(r.question, r.answer, r.skills)}


@app.post("/match")
def match(r: MatchReq, user: str = Depends(current_user)) -> dict:
    return {"analysis": run_match(_resume_or_400(user, r.resume), r.job_description, r.skills)}


@app.post("/research")
def research(r: ResearchReq, user: str = Depends(current_user)) -> dict:
    if r.deep:
        return {"markdown": run_research(r.topic, r.skills)}
    return {"markdown": format_results(r.topic, web_search(r.topic))}


@app.post("/report")
def report(r: ReportReq, user: str = Depends(current_user)) -> Response:
    return Response(build_report_pdf(r.title, r.sections), media_type="application/pdf")


@app.get("/skills")
def list_skills(user: str = Depends(current_user)) -> list[dict]:
    return [{"slug": s.slug, "name": s.name, "description": s.description} for s in get_skill_registry().list_skills()]


@app.post("/skills")
def add_skill(r: SkillReq, user: str = Depends(current_user)) -> dict:
    try:
        s = get_skill_registry().add_skill(r.name, r.description, r.instructions)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"slug": s.slug, "name": s.name}


@app.delete("/skills/{slug}")
def delete_skill(slug: str, user: str = Depends(current_user)) -> dict:
    return {"deleted": get_skill_registry().delete_skill(slug)}


# ------------------------- prep: quiz / coding / learning ------------------------- #
@app.get("/prep/skills")
def prep_skills() -> dict:
    return {k: v["name"] for k, v in SKILLS.items()}


@app.post("/quiz/start")
def quiz_start(r: QuizStart, user: str = Depends(current_user)) -> dict:
    store = _progress(user)
    if r.mode == "retest":
        skills = retest_skills(store)
        if not skills:
            raise HTTPException(400, "No re-test unlocked. Complete your learning items first.")
    elif r.mode == "custom":
        skills = [s for s in r.skills if s in SKILLS]
    else:
        skills = detect_skills(store.load_resume()) or list(SKILLS)
    if not skills:
        raise HTTPException(400, "No valid skills selected.")
    quiz = build_quiz(skills, max(1, min(r.per_skill, 4)), seen=store.seen_question_ids())
    # never leak answers to the client
    return {
        "skills": skills,
        "questions": [{"id": q["id"], "skill": q["skill"], "q": q["q"], "options": q["options"]} for q in quiz],
    }


@app.post("/quiz/submit")
def quiz_submit(r: QuizSubmit, user: str = Depends(current_user)) -> dict:
    bank = {q["id"]: q for q in QUESTIONS}
    quiz = [bank[i] for i in r.question_ids if i in bank]
    if not quiz:
        raise HTTPException(400, "Unknown questions.")
    graded = grade_quiz(quiz, r.answers)
    _progress(user).record_attempt("quiz", graded["results"], {"question_ids": [q["id"] for q in quiz]})
    return {
        "results": {s: {"correct": c, "total": t} for s, (c, t) in graded["results"].items()},
        "review": graded["review"],
        "pass_threshold": PASS_THRESHOLD,
    }


@app.get("/challenges")
def challenges(user: str = Depends(current_user)) -> list[dict]:
    return [{k: c[k] for k in ("id", "skill", "title", "prompt", "starter")} for c in CHALLENGES]


@app.post("/challenges/{cid}/run")
def challenge_run(cid: str, r: CodeRun, user: str = Depends(current_user)) -> dict:
    ch = next((c for c in CHALLENGES if c["id"] == cid), None)
    if not ch:
        raise HTTPException(404, "Unknown challenge")
    res = run_challenge(r.code, ch)
    _progress(user).record_attempt("coding", {ch["skill"]: (res["passed"], res["total"])}, {"challenge_id": cid})
    return res


@app.get("/learning")
def learning(user: str = Depends(current_user)) -> dict:
    return {"plan": learning_plan(_progress(user)), "pass_threshold": PASS_THRESHOLD}


@app.post("/learning/complete")
def learning_complete(r: Complete, user: str = Depends(current_user)) -> dict:
    _progress(user).set_completed(r.resource_id, r.done)
    return {"ok": True}


@app.post("/learning/resources")
def learning_add(r: CustomResource, user: str = Depends(current_user)) -> dict:
    try:
        return _progress(user).add_custom_resource(r.skill, r.title, r.url)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/history")
def history(user: str = Depends(current_user)) -> dict:
    store = _progress(user)
    return {"attempts": store.attempts(), "improvement": improvement(store)}
