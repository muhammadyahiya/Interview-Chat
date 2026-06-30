"""Streamlit UI — LangChain + LangGraph interview chatbot.

Features: profile onboarding, a metrics dashboard, parallel interview prep,
phased mock interview with difficulty levels and coding, an in-browser
split-screen coding interview, topic selection, JD match, web/deep research,
user skills, learning path, voice mode (STT/TTS), and two-tier memory.

Run with:  uv run streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from interview_chatbot_lg.auth import AuthError, get_user_store  # noqa: E402
from interview_chatbot_lg.llm import check_llm_health  # noqa: E402
from interview_chatbot_lg.memory import SessionMemory  # noqa: E402
from interview_chatbot_lg.service import (  # noqa: E402
    DIFFICULTY_LEVELS,
    INTERVIEW_TYPES,
    dashboard_metrics,
    evaluate_code,
    evaluate_mock_batch,
    generate_coding_problems,
    generate_mock_questions,
    get_learning_path,
    get_saved_resume,
    overall_mock_feedback,
    persist_resume,
    recent_activity,
    run_interview,
    run_match,
    run_research,
    search_learning_resources,
)
from interview_chatbot_lg.memory import extract_score  # noqa: E402
from interview_chatbot_lg.skills import get_skill_registry  # noqa: E402
from interview_chatbot_lg.tools.web_search import format_results, web_search  # noqa: E402
from interview_chatbot_lg.topics import (  # noqa: E402
    CODING_LANGUAGES,
    EXPERIENCE_LEVELS,
    PRESET_TOPICS,
)
from interview_chatbot_lg.utils import build_report_pdf, extract_text_from_pdf  # noqa: E402

st.set_page_config(page_title="AI Interview Chatbot", page_icon="🤖", layout="wide")


# --------------------------------------------------------------------------- #
# State helpers
# --------------------------------------------------------------------------- #
def _init() -> None:
    st.session_state.setdefault("user", None)
    st.session_state.setdefault("resume_text", "")
    st.session_state.setdefault("interview_result", None)
    st.session_state.setdefault("mock_questions", [])
    st.session_state.setdefault("mock_idx", 0)
    st.session_state.setdefault("mock_transcript", [])
    st.session_state.setdefault("coding_problems", [])
    st.session_state.setdefault("session_memory", SessionMemory())
    st.session_state.setdefault("mock_level", "Medium")


def _user() -> dict:
    return st.session_state["user"]


def _username() -> str:
    return _user()["username"]


def _skills() -> list[str]:
    return st.session_state.get("selected_skills", [])


def _topic() -> str:
    return st.session_state.get("topic") or _user().get("target_role") or "Software Engineer"


def _mem() -> SessionMemory:
    return st.session_state["session_memory"]


def _code_editor(value: str, mode: str, key: str, height: int = 430) -> str:
    """In-browser code editor (streamlit-ace) with a text_area fallback."""
    try:
        from streamlit_ace import st_ace

        return st_ace(
            value=value, language=mode, theme="dracula", height=height, key=key,
            font_size=14, keybinding="vscode", auto_update=False, min_lines=18,
            placeholder="Write your solution here, then press Ctrl+Enter to sync.",
        )
    except Exception:  # noqa: BLE001 - graceful fallback if component unavailable
        return st.text_area("Code", value=value, height=height, key=key)


# --------------------------------------------------------------------------- #
# Auth + onboarding
# --------------------------------------------------------------------------- #
def render_login() -> None:
    st.title("🤖 AI Interview Chatbot")
    st.caption("LangChain + LangGraph · local Ollama (llama3.2) · parallel agents")
    login_tab, register_tab = st.tabs(["🔑 Login", "📝 Register"])
    store = get_user_store()

    with login_tab:
        with st.form("login"):
            u = st.text_input("Username")
            p = st.text_input("Password", type="password")
            if st.form_submit_button("Login", use_container_width=True):
                try:
                    st.session_state["user"] = store.authenticate(u, p).__dict__
                    st.rerun()
                except AuthError as e:
                    st.error(str(e))

    with register_tab:
        with st.form("register"):
            u = st.text_input("Username ")
            p = st.text_input("Password ", type="password")
            if st.form_submit_button("Create account", use_container_width=True):
                try:
                    st.session_state["user"] = store.register(u, p).__dict__
                    st.rerun()
                except AuthError as e:
                    st.error(str(e))


def render_onboarding() -> None:
    user = _user()
    st.title("👋 Welcome — let's set up your profile")
    st.caption("This personalises your interviews. You can change it anytime.")
    with st.form("onboarding"):
        full_name = st.text_input("Full name", value=user.get("full_name", ""))
        email = st.text_input("Email", value=user.get("email", ""))
        target_role = st.selectbox(
            "Primary target role / topic", PRESET_TOPICS,
            index=PRESET_TOPICS.index(user["target_role"]) if user.get("target_role") in PRESET_TOPICS else 0,
        )
        experience = st.selectbox("Experience level", EXPERIENCE_LEVELS)
        preferred_lang = st.selectbox("Preferred coding language", list(CODING_LANGUAGES))
        interests = st.multiselect("Topics you want to practise", PRESET_TOPICS, default=[target_role])
        goal = st.text_area("Your goal (optional)", placeholder="e.g. Land a senior AI engineering role in 3 months")
        if st.form_submit_button("✅ Save profile & continue", use_container_width=True):
            if not full_name.strip():
                st.error("Please enter your name.")
            else:
                store = get_user_store()
                profile = store.update_profile(
                    user["username"], full_name=full_name, email=email,
                    target_role=target_role, experience_level=experience,
                    preferred_language=preferred_lang, goal=goal,
                    interests=interests, profile_complete=True,
                )
                st.session_state["user"] = profile.__dict__
                st.session_state["topic"] = target_role
                st.success("Profile saved!")
                st.rerun()


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def render_sidebar() -> None:
    user = _user()
    with st.sidebar:
        st.header(f"👤 {user.get('full_name') or user['username']}")
        meta = " · ".join(x for x in [user.get("experience_level"), user.get("email")] if x)
        if meta:
            st.caption(meta)

        ok, msg = check_llm_health()
        (st.success if ok else st.warning)(msg)

        st.divider()
        st.subheader("🎯 Interview Topic")
        options = list(dict.fromkeys(PRESET_TOPICS + ([user["target_role"]] if user.get("target_role") else [])))
        default_topic = st.session_state.get("topic") or user.get("target_role") or options[0]
        chosen = st.selectbox("Choose a topic", options, index=options.index(default_topic) if default_topic in options else 0)
        custom = st.text_input("…or a custom topic", value="")
        st.session_state["topic"] = custom.strip() or chosen
        st.caption(f"Active topic: **{st.session_state['topic']}**")

        st.divider()
        st.subheader("📄 Resume")
        # Auto-load saved resume on first render
        if not st.session_state["resume_text"] and not st.session_state.get("_resume_loaded"):
            saved = get_saved_resume(_username())
            if saved:
                st.session_state["resume_text"] = saved
                st.session_state["_resume_loaded"] = True
        up = st.file_uploader("Upload resume (PDF)", type=["pdf"])
        if up is not None:
            text = extract_text_from_pdf(up)
            st.session_state["resume_text"] = text
            persist_resume(_username(), text)
            st.success(f"Loaded & saved {len(text)} chars.")
        pasted = st.text_area("…or paste resume text", height=90)
        if pasted.strip():
            st.session_state["resume_text"] = pasted.strip()
            persist_resume(_username(), pasted.strip())
        if st.session_state["resume_text"]:
            st.caption("✅ Resume ready (saved to your account).")

        st.divider()
        st.subheader("🧩 Skills")
        reg = get_skill_registry()
        skills = reg.list_skills()
        st.multiselect(
            "Apply skills", options=[s.slug for s in skills],
            format_func=lambda slug: next((s.name for s in skills if s.slug == slug), slug),
            key="selected_skills",
        )
        with st.expander("➕ Add / manage skills"):
            with st.form("add_skill", clear_on_submit=True):
                n = st.text_input("Skill name")
                d = st.text_input("Description")
                ins = st.text_area("Instructions")
                if st.form_submit_button("Save"):
                    try:
                        reg.add_skill(n, d, ins)
                        st.rerun()
                    except ValueError as e:
                        st.error(str(e))
            for s in skills:
                c = st.columns([4, 1])
                c[0].markdown(f"**{s.name}**")
                if c[1].button("🗑", key=f"del_{s.slug}"):
                    reg.delete_skill(s.slug)
                    st.rerun()

        st.divider()
        if st.button("Logout", use_container_width=True):
            for k in ("user", "interview_result", "mock_questions", "mock_transcript", "coding_problems"):
                st.session_state[k] = None if k in ("user", "interview_result") else []
            st.rerun()


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
def tab_dashboard() -> None:
    st.subheader("📊 Your Interview Dashboard")
    m = dashboard_metrics(_username())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total activities", m["total_activities"])
    c2.metric("Avg score", f"{m['avg_score']}/10" if m["avg_score"] is not None else "—")
    c3.metric("Best score", f"{m['best_score']}/10" if m["best_score"] is not None else "—")
    c4.metric("Scored sessions", m["scored_count"])

    if m["timeline"]:
        st.markdown("##### 📈 Score trend")
        df = pd.DataFrame(m["timeline"])
        df["ts"] = pd.to_datetime(df["ts"])
        df = df.set_index("ts")[["score"]]
        st.line_chart(df, height=240)

    cols = st.columns(2)
    with cols[0]:
        if m["counts_by_kind"]:
            st.markdown("##### Activity by type")
            st.bar_chart(pd.Series(m["counts_by_kind"]).rename("count"), height=220)
    with cols[1]:
        if m["counts_by_topic"]:
            st.markdown("##### Activity by topic")
            st.bar_chart(pd.Series(m["counts_by_topic"]).rename("count"), height=220)

    st.markdown("##### 🕑 Recent activity")
    activity = recent_activity(_username(), limit=15)
    if activity:
        rows = [
            {
                "When": datetime.fromisoformat(a["ts"]).strftime("%Y-%m-%d %H:%M"),
                "Type": a["kind"], "Topic": a.get("topic", ""),
                "Score": a.get("score"), "Summary": a.get("summary", ""),
            }
            for a in activity
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("No activity yet — run an interview, mock, or coding session to populate your dashboard.")

    if _mem().events:
        with st.expander("🧠 This session (short-term memory)"):
            st.code(_mem().transcript(limit=20) or "(empty)")


def tab_interview() -> None:
    st.subheader("🎯 Interview Prep (parallel graph)")
    st.caption(f"Topic: **{_topic()}**")
    if st.button("🚀 Generate", type="primary"):
        if not st.session_state["resume_text"]:
            st.warning("Upload or paste a resume in the sidebar first.")
        else:
            with st.spinner("Running parallel graph (analysis → skills ‖ HR ‖ technical)…"):
                res = run_interview(_topic(), st.session_state["resume_text"], _skills(), username=_username())
            st.session_state["interview_result"] = res
            _mem().add("interview", f"Generated prep for {_topic()}")

    res = st.session_state.get("interview_result")
    if res:
        a, b = st.columns(2)
        a.markdown("#### 📋 Analysis")
        a.markdown(res["analysis"])
        b.markdown("#### 🛠 Skills")
        b.markdown(res["skills"])
        st.markdown("#### 💬 HR / Behavioural Questions")
        st.markdown(res["hr_questions"])
        st.markdown("#### 🧠 Technical Questions")
        st.markdown(res["technical_questions"])
        pdf = build_report_pdf("Interview Preparation Report", {
            "Topic": _topic(), "Resume Analysis": res["analysis"], "Skills": res["skills"],
            "HR / Behavioural Questions": res["hr_questions"], "Technical Questions": res["technical_questions"],
        })
        st.download_button("📄 Download report (PDF)", pdf, "interview_report.pdf", "application/pdf")


# --------------------------------------------------------------------------- #
# Voice widget for mock interview
# --------------------------------------------------------------------------- #
def _voice_answer_widget(idx: int, question: str, voice_on: bool) -> None:
    """Render TTS (read question) + STT (record answer) controls for a question."""
    if not voice_on:
        return
    from interview_chatbot_lg.speech import synthesize, transcribe

    st.markdown("---")
    tts_col, stt_col = st.columns(2)

    with tts_col:
        st.markdown("##### 🔊 Listen")
        if st.button("Read question aloud", key=f"tts_{idx}", use_container_width=True, type="secondary"):
            with st.spinner("Generating speech…"):
                audio = synthesize(question)
            if audio:
                st.session_state[f"tts_audio_{idx}"] = audio
                st.session_state[f"tts_play_{idx}"] = True
            else:
                st.warning("Text-to-speech unavailable.")
        saved = st.session_state.get(f"tts_audio_{idx}")
        if saved:
            # Autoplay right after generation; replays available via the player.
            autoplay = st.session_state.pop(f"tts_play_{idx}", False)
            st.audio(saved[0], format=saved[1], autoplay=autoplay)

    with stt_col:
        st.markdown("##### 🎙️ Speak Your Answer")
        try:
            from streamlit_mic_recorder import mic_recorder
        except Exception:  # noqa: BLE001
            st.info("Install `streamlit-mic-recorder` for voice input.")
            return
        rec = mic_recorder(
            start_prompt="⏺ Start Recording",
            stop_prompt="⏹ Stop & transcribe",
            just_once=False,
            use_container_width=True,
            format="wav",
            key=f"mic_{idx}",
        )
        if rec and rec.get("bytes") and st.session_state.get(f"mic_seen_{idx}") != rec.get("id"):
            st.session_state[f"mic_seen_{idx}"] = rec.get("id")
            with st.spinner("Transcribing with Whisper…"):
                text = transcribe(rec["bytes"])
            if text:
                existing = st.session_state.get(f"ans_{idx}", "")
                st.session_state[f"ans_{idx}"] = (existing + " " + text).strip()
                st.toast(f"Transcribed: {text[:60]}…" if len(text) > 60 else f"Transcribed: {text}", icon="✅")
                st.rerun()
            else:
                st.warning("Couldn't hear that clearly — try again, speak closer to the mic, or type your answer.")
        st.caption("Tip: speak clearly; the recorder trims silence automatically.")
    st.markdown("---")


# --------------------------------------------------------------------------- #
# Mock interview tab
# --------------------------------------------------------------------------- #
def tab_mock() -> None:
    st.subheader("🎤 Mock Interview")
    from interview_chatbot_lg.speech import stt_available, tts_available

    # Controls: interview type, difficulty, voice
    row1 = st.columns([2, 1, 1, 1])
    row1[0].caption(f"Topic: **{_topic()}**")

    itype_label = row1[1].selectbox(
        "Interview type", list(INTERVIEW_TYPES.keys()),
        key="mock_itype_sel",
    )
    itype = INTERVIEW_TYPES[itype_label]

    level = row1[2].selectbox(
        "Difficulty", list(DIFFICULTY_LEVELS.keys()),
        index=list(DIFFICULTY_LEVELS.keys()).index(st.session_state.get("mock_level", "Medium")),
        key="mock_level_sel",
    )
    st.session_state["mock_level"] = level
    cfg = DIFFICULTY_LEVELS[level]

    # Show what the user will get
    if itype == "coding":
        row1[2].caption(f"{cfg['total']} coding problems")
    elif itype == "hr":
        row1[2].caption(f"{cfg['total']} HR/behavioural Qs")
    elif itype == "technical":
        row1[2].caption(f"{cfg['total'] - cfg['coding']} technical + {cfg['coding']} coding")
    else:
        row1[2].caption(f"{cfg['total']} Qs ({cfg['coding']} coding)")

    voice_on = row1[3].toggle("🎙️ Voice", key="mock_voice_mode",
                               help="Read questions aloud and answer by speaking.")
    if voice_on:
        if not (stt_available() or tts_available()):
            st.info("Voice backends unavailable. Install faster-whisper for offline STT.")
        elif not st.session_state.get("_stt_warm"):
            # Load the Whisper model once up-front so the first answer transcribes fast.
            from interview_chatbot_lg.speech import warm_up_stt
            with st.spinner("Loading speech recogniser (one-time)…"):
                warm_up_stt()
            st.session_state["_stt_warm"] = True

    if st.button("Start / restart mock interview", type="primary"):
        if not st.session_state["resume_text"]:
            st.warning("Upload or paste a resume first.")
        else:
            with st.spinner(f"Preparing unique {itype_label} questions ({level}) from your resume…"):
                st.session_state["mock_questions"] = generate_mock_questions(
                    _topic(), st.session_state["resume_text"], _skills(),
                    level=level, username=_username(), interview_type=itype,
                )
            st.session_state["mock_idx"] = 0
            st.session_state["mock_transcript"] = []
            st.session_state["mock_evaluated"] = False
            st.session_state["mock_overall"] = None
            st.session_state["mock_resources"] = None
            st.rerun()

    questions = st.session_state["mock_questions"]
    idx = st.session_state["mock_idx"]

    if questions and idx < len(questions):
        st.caption("💡 Answers are evaluated all at once at the end — just answer and move on.")
        q = questions[idx]
        st.progress(idx / len(questions), text=f"Question {idx + 1} of {len(questions)}")
        phase_badge = q["phase"]
        q_type = q.get("type", "interview")
        is_last = idx + 1 >= len(questions)
        next_label = "Finish & evaluate all ✅" if is_last else "Save & next ▶️"

        if q_type == "coding":
            st.markdown(f"**[{phase_badge} — Python]**")
            st.markdown(q["question"])
            _voice_answer_widget(idx, q.get("title", q["question"][:200]), voice_on)

            left, right = st.columns(2)
            with left:
                st.markdown("##### ✍️ Your Python solution")
                code = _code_editor("", "python", key=f"mock_code_{idx}", height=300)
            with right:
                st.markdown("##### 🧪 Quick run (optional)")
                if st.button("▶️ Run code", key=f"run_mock_{idx}"):
                    if code and code.strip():
                        from interview_chatbot_lg.tools.coding import run_python
                        st.markdown(run_python(code).as_markdown())
                    else:
                        st.info("Write some code first.")

            if st.button(next_label, key=f"sub_mock_{idx}", type="primary"):
                st.session_state["mock_transcript"].append({
                    "phase": phase_badge, "question": q["question"], "type": "coding",
                    "title": q.get("title", ""), "problem": q.get("statement", q["question"]),
                    "code": code or "", "answer": f"```python\n{code or ''}\n```",
                })
                _mem().add("mock_coding", f"Answered: {q.get('title', 'coding problem')}")
                st.session_state["mock_idx"] += 1
                st.rerun()
        else:
            st.markdown(f"**[{phase_badge}] {q['question']}**")
            _voice_answer_widget(idx, q["question"], voice_on)
            answer = st.text_area(
                "Your answer (type, or use the mic above)", key=f"ans_{idx}", height=140
            )
            if st.button(next_label, key=f"sub_{idx}", type="primary"):
                st.session_state["mock_transcript"].append(
                    {"phase": q["phase"], "question": q["question"], "answer": answer, "type": "interview"}
                )
                _mem().add("mock_answer", f"{q['question'][:60]}")
                st.session_state["mock_idx"] += 1
                st.rerun()

    elif questions and idx >= len(questions):
        st.success("Mock interview complete! 🎉")

        # Batch-evaluate everything in one pass, once.
        if not st.session_state.get("mock_evaluated"):
            n = len(st.session_state["mock_transcript"])
            if st.button(f"📊 Evaluate all {n} answers & build report", type="primary"):
                with st.spinner(f"Evaluating all {n} answers in parallel…"):
                    st.session_state["mock_transcript"] = evaluate_mock_batch(
                        st.session_state["mock_transcript"], _skills(),
                        topic=_topic(), username=_username(),
                    )
                with st.spinner("Summarising performance…"):
                    st.session_state["mock_overall"] = overall_mock_feedback(
                        _topic(), st.session_state["mock_transcript"], _skills(), username=_username()
                    )
                with st.spinner("Finding learning resources for weak areas…"):
                    st.session_state["mock_resources"] = get_learning_path(
                        _topic(), st.session_state["mock_transcript"]
                    )
                st.session_state["mock_evaluated"] = True
                st.rerun()

        if st.session_state.get("mock_evaluated"):
            overall = st.session_state.get("mock_overall")
            if overall:
                st.markdown("#### 📊 Overall Feedback")
                st.markdown(overall)

            st.markdown("#### 📝 Per-question Results")
            for i, t in enumerate(st.session_state["mock_transcript"], 1):
                score = extract_score(t.get("feedback", ""))
                score_label = f" — **{score}/10**" if score is not None else ""
                badge = "🟢" if score and score >= 7 else "🟡" if score and score >= 5 else "🔴" if score else "⚪"
                with st.expander(f"{badge} {i}. [{t['phase']}] {t['question'][:80]}{score_label}"):
                    st.markdown(f"**Your answer:** {t.get('answer', '')}")
                    if t.get("run"):
                        st.markdown(f"**Run output:** {t['run']}")
                    st.markdown("---")
                    st.markdown(t.get("feedback", "_(not evaluated)_"))

            resources = st.session_state.get("mock_resources")
            if resources:
                st.markdown("#### 📚 Learning Path — Recommended Resources")
                st.caption("Resources for questions you scored below 7/10:")
                for res in resources:
                    st.markdown(f"- **{res['title']}**\n  {res['snippet']}\n  🔗 [{res['url']}]({res['url']})")


def tab_coding() -> None:
    st.subheader("💻 Coding Interview")
    top = st.columns([2, 1, 1])
    with top[0]:
        st.caption(f"Topic: **{_topic()}**")
    with top[1]:
        default_lang = _user().get("preferred_language") or "Python"
        lang_display = st.selectbox(
            "Language", list(CODING_LANGUAGES),
            index=list(CODING_LANGUAGES).index(default_lang) if default_lang in CODING_LANGUAGES else 0,
        )
    with top[2]:
        n = st.selectbox("Problems", [1, 2], index=1)

    mode = CODING_LANGUAGES[lang_display]

    if st.button("🎲 Generate coding problems", type="primary"):
        with st.spinner("Generating problems…"):
            problems = generate_coding_problems(_topic(), lang_display, count=n, selected_skills=_skills())
        st.session_state["coding_problems"] = [{"title": p.title, "statement": p.statement} for p in problems]
        _mem().add("coding", f"Generated {len(problems)} {lang_display} problems for {_topic()}")

    problems = st.session_state["coding_problems"]
    if not problems:
        st.info("Pick a language and generate problems to begin.")
        return

    titles = [f"{i + 1}. {p['title']}" for i, p in enumerate(problems)]
    sel = st.radio("Select a problem", titles, horizontal=True)
    prob = problems[titles.index(sel)]

    left, right = st.columns(2)
    with left:
        st.markdown(f"#### {prob['title']}")
        st.markdown(prob["statement"])
        st.markdown("##### ✍️ Your solution")
        code = _code_editor("", mode, key=f"editor_{sel}")
        run_col, eval_col = st.columns(2)
        do_run = run_col.button("▶️ Run", disabled=(lang_display != "Python"),
                                help="Execution available for Python." if lang_display != "Python" else None)
        do_eval = eval_col.button("✅ Evaluate", type="primary")

    with right:
        st.markdown("#### 🧪 Results")
        problem_text = f"{prob['title']}\n{prob['statement']}"
        if do_run and code:
            from interview_chatbot_lg.tools.coding import run_python

            res = run_python(code)
            st.markdown("##### Run output")
            st.markdown(res.as_markdown())
        if do_eval:
            if not code or not code.strip():
                st.warning("Write some code first.")
            else:
                with st.spinner("Running & evaluating your solution…"):
                    result = evaluate_code(
                        problem_text, lang_display, code, _skills(),
                        topic=_topic(), username=_username(),
                    )
                if lang_display == "Python":
                    st.markdown("##### Run output")
                    st.markdown(result["run"])
                st.markdown("##### Evaluation")
                st.markdown(result["evaluation"])

                score = result.get("score")
                if score is not None and score < 7.0:
                    st.markdown("##### 📚 Learning Resources")
                    with st.spinner("Finding relevant tutorials…"):
                        resources = search_learning_resources(
                            _topic(), [f"{prob['title']} {lang_display} coding"], limit=3
                        )
                    for r in resources:
                        st.markdown(f"- **{r['title']}**\n  {r['snippet']}\n  🔗 [{r['url']}]({r['url']})")

                _mem().add("coding", f"Evaluated solution to '{prob['title']}'")


def tab_match() -> None:
    st.subheader("📊 Resume ↔ Job Description Match")
    jd = st.text_area("Paste the job description", height=200)
    if st.button("🔍 Analyse match"):
        if not st.session_state["resume_text"] or not jd.strip():
            st.warning("Provide a resume and a job description.")
        else:
            with st.spinner("Comparing…"):
                st.markdown(run_match(st.session_state["resume_text"], jd, _skills(), username=_username()))


def tab_research() -> None:
    st.subheader("🔬 Web Search & Deep Research (LangGraph)")
    mode = st.radio("Mode", ["Quick web search", "Deep research (graph)"], horizontal=True)
    topic = st.text_input("Topic or question", value=_topic())
    if st.button("Run"):
        if not topic.strip():
            st.warning("Enter a topic.")
        elif mode == "Quick web search":
            with st.spinner("Searching…"):
                st.markdown(format_results(topic, web_search(topic)))
        else:
            with st.spinner("Planning → parallel search → synthesis…"):
                st.markdown(run_research(topic, username=_username()))


# --------------------------------------------------------------------------- #
def main() -> None:
    _init()
    if not st.session_state["user"]:
        render_login()
        return
    if not _user().get("profile_complete"):
        render_onboarding()
        return

    render_sidebar()
    st.title("🤖 AI Interview Chatbot")
    tabs = st.tabs(
        ["📊 Dashboard", "🎯 Interview", "🎤 Mock", "💻 Coding", "📊 JD Match", "🔬 Research"]
    )
    with tabs[0]:
        tab_dashboard()
    with tabs[1]:
        tab_interview()
    with tabs[2]:
        tab_mock()
    with tabs[3]:
        tab_coding()
    with tabs[4]:
        tab_match()
    with tabs[5]:
        tab_research()


main()
