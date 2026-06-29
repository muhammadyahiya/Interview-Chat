"""Streamlit UI for the Interview Chatbot.

Run with:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure the package under src/ is importable when run via `streamlit run`.
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import streamlit as st  # noqa: E402

from interview_chatbot.auth import AuthError, get_user_store  # noqa: E402
from interview_chatbot.crew import (  # noqa: E402
    run_evaluation,
    run_interview,
    run_match,
    run_research,
)
from interview_chatbot.llm import check_ollama_health  # noqa: E402
from interview_chatbot.skills import get_skill_registry  # noqa: E402
from interview_chatbot.tools import deep_research, web_search  # noqa: E402
from interview_chatbot.tools.web_search_tool import format_results  # noqa: E402
from interview_chatbot.utils import build_report_pdf, extract_text_from_pdf  # noqa: E402

st.set_page_config(page_title="AI Interview Chatbot", page_icon="🤖", layout="wide")


# --------------------------------------------------------------------------- #
# Session state helpers
# --------------------------------------------------------------------------- #
def _init_state() -> None:
    st.session_state.setdefault("user", None)
    st.session_state.setdefault("resume_text", "")
    st.session_state.setdefault("interview_result", None)


def _selected_skill_slugs() -> list[str]:
    return st.session_state.get("selected_skills", [])


# --------------------------------------------------------------------------- #
# Authentication screen
# --------------------------------------------------------------------------- #
def render_login() -> None:
    st.title("🤖 AI Interview Chatbot")
    st.caption("Agentic interview preparation powered by a local Ollama model.")

    store = get_user_store()
    login_tab, register_tab = st.tabs(["🔑 Login", "📝 Register"])

    with login_tab:
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login")
        if submitted:
            try:
                profile = store.authenticate(username, password)
                st.session_state["user"] = profile.__dict__
                st.success(f"Welcome back, {profile.full_name or profile.username}!")
                st.rerun()
            except AuthError as exc:
                st.error(str(exc))

    with register_tab:
        with st.form("register_form"):
            r_username = st.text_input("Username ")
            r_password = st.text_input("Password ", type="password")
            r_fullname = st.text_input("Full name")
            r_email = st.text_input("Email")
            r_role = st.text_input("Target role (e.g. Senior Python Developer)")
            r_submit = st.form_submit_button("Create account")
        if r_submit:
            try:
                profile = store.register(
                    r_username, r_password, r_fullname, r_email, r_role
                )
                st.session_state["user"] = profile.__dict__
                st.success("Account created! You are now logged in.")
                st.rerun()
            except AuthError as exc:
                st.error(str(exc))


# --------------------------------------------------------------------------- #
# Sidebar (status, profile, skills, resume)
# --------------------------------------------------------------------------- #
def render_sidebar() -> None:
    user = st.session_state["user"]
    with st.sidebar:
        st.header(f"👤 {user.get('full_name') or user['username']}")
        if user.get("email"):
            st.caption(user["email"])

        ok, msg = check_ollama_health()
        (st.success if ok else st.error)(msg)

        st.divider()
        st.subheader("📄 Resume")
        uploaded = st.file_uploader("Upload resume (PDF)", type=["pdf"])
        if uploaded is not None:
            st.session_state["resume_text"] = extract_text_from_pdf(uploaded)
            st.success(f"Loaded {len(st.session_state['resume_text'])} characters.")
        pasted = st.text_area("…or paste resume text", height=120)
        if pasted.strip():
            st.session_state["resume_text"] = pasted.strip()
        if st.session_state["resume_text"]:
            st.caption("✅ Resume ready.")

        st.divider()
        st.subheader("🧩 Skills")
        registry = get_skill_registry()
        skills = registry.list_skills()
        st.multiselect(
            "Apply skills to agents",
            options=[s.slug for s in skills],
            format_func=lambda slug: next((s.name for s in skills if s.slug == slug), slug),
            key="selected_skills",
        )
        with st.expander("➕ Add / manage skills"):
            with st.form("add_skill_form", clear_on_submit=True):
                s_name = st.text_input("Skill name")
                s_desc = st.text_input("Short description")
                s_instr = st.text_area("Instructions for the agent")
                if st.form_submit_button("Save skill"):
                    try:
                        registry.add_skill(s_name, s_desc, s_instr)
                        st.success(f"Saved skill '{s_name}'.")
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))
            for s in skills:
                cols = st.columns([4, 1])
                cols[0].markdown(f"**{s.name}** — {s.description or '_no description_'}")
                if cols[1].button("🗑", key=f"del_{s.slug}"):
                    registry.delete_skill(s.slug)
                    st.rerun()

        st.divider()
        if st.button("Logout"):
            st.session_state["user"] = None
            st.rerun()


# --------------------------------------------------------------------------- #
# Feature tabs
# --------------------------------------------------------------------------- #
def render_interview_tab() -> None:
    st.subheader("🎯 Generate Interview Prep")
    user = st.session_state["user"]
    role = st.text_input("Target role", value=user.get("target_role", ""))
    use_research = st.checkbox("Augment with live web research (slower)", value=False)

    if st.button("🚀 Generate interview", type="primary"):
        if not role or not st.session_state["resume_text"]:
            st.warning("Please provide a target role and upload/paste a resume.")
        else:
            with st.spinner("Agents are analysing the resume and crafting questions…"):
                result = run_interview(
                    role,
                    st.session_state["resume_text"],
                    selected_skills=_selected_skill_slugs(),
                    use_research=use_research,
                )
            st.session_state["interview_result"] = result

    result = st.session_state.get("interview_result")
    if result:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### 📋 Resume Analysis")
            st.write(result["resume"])
        with c2:
            st.markdown("#### 🛠 Skills")
            st.write(result["skills"])
        st.markdown("#### 💬 HR / Behavioural Questions")
        st.write(result["hr_questions"])
        st.markdown("#### 🧠 Technical Questions")
        st.write(result["questions"])

        pdf = build_report_pdf(
            "Interview Preparation Report",
            {
                "Resume Analysis": result["resume"],
                "Skills": result["skills"],
                "HR / Behavioural Questions": result["hr_questions"],
                "Technical Questions": result["questions"],
            },
        )
        st.download_button(
            "📄 Download report (PDF)",
            data=pdf,
            file_name="interview_report.pdf",
            mime="application/pdf",
        )


def render_mock_tab() -> None:
    st.subheader("🎤 Mock Interview & Answer Evaluation")
    result = st.session_state.get("interview_result")
    default_q = ""
    if result and result.get("questions"):
        default_q = result["questions"]
    question = st.text_area("Question(s)", value=default_q, height=120)
    answer = st.text_area("Your answer", height=160)
    if st.button("✅ Evaluate answer"):
        if not question.strip() or not answer.strip():
            st.warning("Provide both a question and your answer.")
        else:
            with st.spinner("Evaluating…"):
                feedback = run_evaluation(question, answer, _selected_skill_slugs())
            st.markdown("#### Feedback")
            st.success(feedback)


def render_match_tab() -> None:
    st.subheader("📊 Resume ↔ Job Description Match")
    jd = st.text_area("Paste the job description", height=200)
    if st.button("🔍 Analyse match"):
        if not st.session_state["resume_text"] or not jd.strip():
            st.warning("Upload a resume and paste a job description.")
        else:
            with st.spinner("Comparing resume to job description…"):
                analysis = run_match(st.session_state["resume_text"], jd, _selected_skill_slugs())
            st.markdown("#### Match Analysis")
            st.write(analysis)


def render_research_tab() -> None:
    st.subheader("🔬 Web Search & Deep Research")
    mode = st.radio("Mode", ["Quick web search", "Deep research (agent)"], horizontal=True)
    topic = st.text_input("Topic or question")
    if st.button("Run"):
        if not topic.strip():
            st.warning("Enter a topic to research.")
        elif mode == "Quick web search":
            with st.spinner("Searching the web…"):
                results = web_search(topic)
            st.markdown(format_results(topic, results))
        else:
            with st.spinner("Running multi-step deep research…"):
                briefing = run_research(topic, _selected_skill_slugs())
            st.markdown(briefing)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    _init_state()
    if not st.session_state["user"]:
        render_login()
        return

    render_sidebar()
    st.title("🤖 AI Interview Chatbot")
    tabs = st.tabs(
        ["🎯 Interview", "🎤 Mock Interview", "📊 JD Match", "🔬 Research"]
    )
    with tabs[0]:
        render_interview_tab()
    with tabs[1]:
        render_mock_tab()
    with tabs[2]:
        render_match_tab()
    with tabs[3]:
        render_research_tab()


main()
