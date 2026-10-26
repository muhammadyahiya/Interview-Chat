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
from interview_chatbot.prep import (  # noqa: E402
    CHALLENGES,
    PASS_THRESHOLD,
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


def _progress() -> ProgressStore:
    return ProgressStore(st.session_state["user"]["username"])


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
        store = _progress()
        if not st.session_state["resume_text"]:
            st.session_state["resume_text"] = store.load_resume()
        uploaded = st.file_uploader("Upload resume (PDF)", type=["pdf"])
        if uploaded is not None:
            st.session_state["resume_text"] = extract_text_from_pdf(uploaded)
            store.save_resume(st.session_state["resume_text"])
            st.success(f"Loaded {len(st.session_state['resume_text'])} characters.")
        pasted = st.text_area("…or paste resume text", height=120)
        if pasted.strip() and pasted.strip() != st.session_state["resume_text"]:
            st.session_state["resume_text"] = pasted.strip()
            store.save_resume(pasted.strip())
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
            for k in ("user", "resume_text", "quiz", "quiz_result", "interview_result"):
                st.session_state.pop(k, None)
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


def _skill_name(slug: str) -> str:
    return SKILLS.get(slug, {}).get("name", slug)


def render_assessment_tab() -> None:
    st.subheader("📝 Skill Assessment & Re-test")
    store = _progress()
    unlocked = retest_skills(store)
    detected = detect_skills(st.session_state["resume_text"])
    mode_opts = ["Diagnostic (resume skills)", "Custom skills"] + (["Re-test (after learning)"] if unlocked else [])
    mode = st.radio("Mode", mode_opts, horizontal=True)
    if mode.startswith("Re-test"):
        skills = unlocked
        st.info("Unlocked after completing the learning items: " + ", ".join(_skill_name(s) for s in skills))
    elif mode.startswith("Custom"):
        skills = st.multiselect("Skills", list(SKILLS), format_func=_skill_name)
    else:
        skills = detected or list(SKILLS)
        st.caption("Skills from your resume: " + (", ".join(_skill_name(s) for s in detected) or "none detected — using all"))
    per_skill = st.slider("Questions per skill", 1, 4, 2)

    if st.button("▶ Start assessment", type="primary", disabled=not skills):
        st.session_state["quiz"] = build_quiz(skills, per_skill, seen=store.seen_question_ids())
        st.session_state["quiz_result"] = None

    quiz = st.session_state.get("quiz")
    if quiz:
        with st.form("quiz_form"):
            answers = {}
            for i, q in enumerate(quiz, 1):
                choice = st.radio(f"{i}. [{_skill_name(q['skill'])}] {q['q']}", q["options"], index=None, key=f"ans_{q['id']}")
                answers[q["id"]] = q["options"].index(choice) if choice is not None else -1
            submitted = st.form_submit_button("Submit")
        if submitted:
            graded = grade_quiz(quiz, answers)
            store.record_attempt("quiz", graded["results"], {"question_ids": [q["id"] for q in quiz]})
            st.session_state["quiz_result"] = graded
            st.session_state["quiz"] = None
            st.rerun()

    graded = st.session_state.get("quiz_result")
    if graded:
        for skill, (c, t) in graded["results"].items():
            pct = 100 * c / t
            (st.success if pct >= PASS_THRESHOLD else st.warning)(f"{_skill_name(skill)}: {c}/{t} ({pct:.0f}%)")
        with st.expander("Answer review"):
            for r in graded["review"]:
                st.markdown(f"{'✅' if r['correct'] else '❌'} **{r['id']}** — {r['right_answer']}. _{r['explain']}_")
        st.info("Check the 📚 Learning Path tab for recommended next steps.")


@st.dialog("💻 Coding window", width="large")
def _coding_window(challenge: dict) -> None:
    st.markdown(f"**{challenge['title']}** — {_skill_name(challenge['skill'])}")
    st.write(challenge["prompt"])
    code = st.text_area("Your solution (Python)", value=challenge["starter"], height=260, key=f"code_{challenge['id']}")
    if st.button("▶ Run & evaluate", type="primary"):
        res = run_challenge(code, challenge)
        _progress().record_attempt("coding", {challenge["skill"]: (res["passed"], res["total"])},
                                   {"challenge_id": challenge["id"]})
        if res["error"]:
            st.error(res["error"])
        (st.success if res["passed"] == res["total"] else st.warning)(f"Passed {res['passed']}/{res['total']} tests")
        for i, c in enumerate(res["cases"], 1):
            st.markdown(f"{'✅' if c['passed'] else '❌'} Test {i}: input `{c['args']}` expected `{c['expected']}` got `{c['got']}` {c.get('error', '')}")


def render_coding_tab() -> None:
    st.subheader("💻 Coding Lab")
    st.caption("Opens an editor window; code runs in a local sandboxed subprocess (5s limit).")
    for ch in CHALLENGES:
        cols = st.columns([4, 1])
        cols[0].markdown(f"**{ch['title']}** · {_skill_name(ch['skill'])}")
        if cols[1].button("Launch", key=f"launch_{ch['id']}"):
            _coding_window(ch)


def render_learning_tab() -> None:
    st.subheader("📚 Learning Path")
    store = _progress()
    plan = learning_plan(store)
    if not plan:
        st.info("No weak areas yet. Take an assessment or coding challenge first!")
    for p in plan:
        st.markdown(f"### {p['name']} — {p['score']:.0f}% (target {PASS_THRESHOLD}%)")
        for r in p["resources"]:
            cols = st.columns([5, 1])
            if r["kind"] == "url":
                cols[0].markdown(f"🔗 [{r['title']}]({r['url']}) · ~{r['minutes']} min")
            else:
                with cols[0].expander(f"⚡ Byte: {r['title']} (~{r['minutes']} min)"):
                    st.write(r["body"])
            done = cols[1].checkbox("Done", value=r["done"], key=f"done_{r['id']}")
            if done != r["done"]:
                store.set_completed(r["id"], done)
                st.rerun()
        st.success("✅ Re-test unlocked — go to the Assessment tab.") if p["retest_ready"] else st.caption(
            "Complete all items to unlock the re-test."
        )
        with st.expander("➕ Add your own learning URL"):
            with st.form(f"url_{p['skill']}", clear_on_submit=True):
                title, url = st.text_input("Title"), st.text_input("URL (https://…)")
                if st.form_submit_button("Add"):
                    try:
                        store.add_custom_resource(p["skill"], title, url)
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))


def render_history_tab() -> None:
    st.subheader("📈 History & Progress")
    store = _progress()
    attempts = store.attempts()
    if not attempts:
        st.info("No attempts yet.")
        return
    for skill, v in improvement(store).items():
        st.markdown(f"**{_skill_name(skill)}**: {v['first']:.0f}% → {v['latest']:.0f}% ({v['delta']:+.0f}) · {v['attempts']} attempt(s) {'✅' if v['passed'] else '⚠️'}")
    st.line_chart({"score": [a["score"] for a in attempts]})
    st.dataframe(
        [{"when": a["ts"][:16].replace("T", " "), "type": a["kind"], "score %": a["score"],
          "skills": ", ".join(_skill_name(s) for s in a["skills"])} for a in reversed(attempts)],
        use_container_width=True,
    )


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
        ["🎯 Interview", "🎤 Mock Interview", "📊 JD Match", "🔬 Research",
         "📝 Assessment", "💻 Coding Lab", "📚 Learning Path", "📈 History"]
    )
    with tabs[0]:
        render_interview_tab()
    with tabs[1]:
        render_mock_tab()
    with tabs[2]:
        render_match_tab()
    with tabs[3]:
        render_research_tab()
    with tabs[4]:
        render_assessment_tab()
    with tabs[5]:
        render_coding_tab()
    with tabs[6]:
        render_learning_tab()
    with tabs[7]:
        render_history_tab()


main()
