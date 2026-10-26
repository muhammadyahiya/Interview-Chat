"""Streamlit frontend. Talks to the backend over HTTP (BACKEND_URL)."""
from __future__ import annotations

import streamlit as st

from api_client import Api, ApiError

st.set_page_config(page_title="AI Interview Prep", page_icon="🤖", layout="wide")


def api() -> Api:
    return Api(st.session_state.get("token"))


def safe(fn, *a, **kw):
    """Call the API, showing errors in the UI. Returns None on failure."""
    try:
        return fn(*a, **kw)
    except ApiError as exc:
        st.error(str(exc))
        return None


def skill_name(slug: str) -> str:
    return st.session_state.get("prep_skills", {}).get(slug, slug)


# ------------------------------ login ------------------------------ #
def render_login() -> None:
    st.title("🤖 AI Interview Prep")
    login_tab, reg_tab = st.tabs(["🔑 Login", "📝 Register"])
    with login_tab, st.form("login"):
        u, p = st.text_input("Username"), st.text_input("Password", type="password")
        if st.form_submit_button("Login"):
            res = safe(Api().post, "/auth/login", {"username": u, "password": p})
            if res:
                st.session_state.update(token=res["token"], user=res["user"])
                st.rerun()
    with reg_tab, st.form("register"):
        f = {
            "username": st.text_input("Username "),
            "password": st.text_input("Password ", type="password"),
            "full_name": st.text_input("Full name"),
            "email": st.text_input("Email"),
            "target_role": st.text_input("Target role"),
        }
        if st.form_submit_button("Create account"):
            res = safe(Api().post, "/auth/register", f)
            if res:
                st.session_state.update(token=res["token"], user=res["user"])
                st.rerun()


# ------------------------------ sidebar ------------------------------ #
def render_sidebar() -> None:
    user = st.session_state["user"]
    with st.sidebar:
        st.header(f"👤 {user.get('full_name') or user['username']}")
        h = safe(api().get, "/health")
        if h:
            (st.success if h["llm_ok"] else st.error)(h["llm_message"])

        st.subheader("📄 Resume")
        if "resume" not in st.session_state:
            r = safe(api().get, "/resume")
            st.session_state["resume"] = r["text"] if r else ""
        up = st.file_uploader("Upload resume (PDF)", type=["pdf"])
        if up is not None and st.session_state.get("uploaded") != up.file_id:
            res = safe(api().upload, "/resume/upload", up.name, up.getvalue())
            if res:
                st.session_state["uploaded"] = up.file_id
                st.session_state["resume"] = safe(api().get, "/resume")["text"]
                st.success(f"Loaded {res['chars']} characters.")
        pasted = st.text_area("…or paste resume text", height=120)
        if st.button("Save pasted resume") and pasted.strip():
            if safe(api().put, "/resume", {"text": pasted}):
                st.session_state["resume"] = pasted.strip()
        if st.session_state["resume"]:
            st.caption("✅ Resume ready.")

        st.subheader("🧩 Agent skills")
        skills = safe(api().get, "/skills") or []
        st.multiselect("Apply skills", [s["slug"] for s in skills], key="selected_skills",
                       format_func=lambda s: next((x["name"] for x in skills if x["slug"] == s), s))
        with st.expander("➕ Add / manage"):
            with st.form("add_skill", clear_on_submit=True):
                n, d, i = st.text_input("Name"), st.text_input("Description"), st.text_area("Instructions")
                if st.form_submit_button("Save") and safe(api().post, "/skills", {"name": n, "description": d, "instructions": i}):
                    st.rerun()
            for s in skills:
                c = st.columns([4, 1])
                c[0].markdown(f"**{s['name']}**")
                if c[1].button("🗑", key=f"del_{s['slug']}"):
                    safe(api().delete, f"/skills/{s['slug']}")
                    st.rerun()
        if st.button("Logout"):
            st.session_state.clear()
            st.rerun()


# ------------------------------ AI tabs ------------------------------ #
def tab_interview() -> None:
    role = st.text_input("Target role", value=st.session_state["user"].get("target_role", ""))
    research = st.checkbox("Augment with live web research (slower)")
    if st.button("🚀 Generate interview", type="primary"):
        if not role or not st.session_state["resume"]:
            st.warning("Provide a target role and a resume.")
        else:
            with st.spinner("Agents are working…"):
                res = safe(api().post, "/interview", {"role": role, "skills": st.session_state.get("selected_skills", []), "use_research": research})
            if res:
                st.session_state["interview"] = res
    res = st.session_state.get("interview")
    if res:
        c1, c2 = st.columns(2)
        c1.markdown("#### 📋 Resume Analysis"); c1.write(res["resume"])
        c2.markdown("#### 🛠 Skills"); c2.write(res["skills"])
        st.markdown("#### 💬 HR Questions"); st.write(res["hr_questions"])
        st.markdown("#### 🧠 Technical Questions"); st.write(res["questions"])
        pdf = safe(api().post_bytes, "/report", {"sections": {
            "Resume Analysis": res["resume"], "Skills": res["skills"],
            "HR Questions": res["hr_questions"], "Technical Questions": res["questions"]}})
        if pdf:
            st.download_button("📄 Download report (PDF)", pdf, "interview_report.pdf", "application/pdf")


def tab_mock() -> None:
    res = st.session_state.get("interview") or {}
    q = st.text_area("Question(s)", value=res.get("questions", ""), height=120)
    a = st.text_area("Your answer", height=160)
    if st.button("✅ Evaluate answer"):
        if not q.strip() or not a.strip():
            st.warning("Provide a question and an answer.")
        else:
            with st.spinner("Evaluating…"):
                r = safe(api().post, "/evaluate", {"question": q, "answer": a, "skills": st.session_state.get("selected_skills", [])})
            if r:
                st.success(r["feedback"])


def tab_match() -> None:
    jd = st.text_area("Paste the job description", height=200)
    if st.button("🔍 Analyse match"):
        with st.spinner("Comparing…"):
            r = safe(api().post, "/match", {"job_description": jd, "skills": st.session_state.get("selected_skills", [])})
        if r:
            st.write(r["analysis"])


def tab_research() -> None:
    deep = st.radio("Mode", ["Quick web search", "Deep research (agent)"], horizontal=True).startswith("Deep")
    topic = st.text_input("Topic")
    if st.button("Run") and topic.strip():
        with st.spinner("Researching…"):
            r = safe(api().post, "/research", {"topic": topic, "deep": deep, "skills": st.session_state.get("selected_skills", [])})
        if r:
            st.markdown(r["markdown"])


# ------------------------------ prep tabs ------------------------------ #
def tab_assessment() -> None:
    plan = (safe(api().get, "/learning") or {}).get("plan", [])
    unlocked = [p["skill"] for p in plan if p["retest_ready"]]
    modes = {"Diagnostic (resume skills)": "diagnostic", "Custom skills": "custom"}
    if unlocked:
        modes["Re-test (after learning)"] = "retest"
    label = st.radio("Mode", list(modes), horizontal=True)
    custom = st.multiselect("Skills", list(st.session_state["prep_skills"]), format_func=skill_name) if modes[label] == "custom" else []
    per = st.slider("Questions per skill", 1, 4, 2)
    if st.button("▶ Start assessment", type="primary"):
        q = safe(api().post, "/quiz/start", {"mode": modes[label], "skills": custom, "per_skill": per})
        if q:
            st.session_state.update(quiz=q["questions"], quiz_result=None)
    quiz = st.session_state.get("quiz")
    if quiz:
        with st.form("quiz_form"):
            answers = {}
            for i, q in enumerate(quiz, 1):
                c = st.radio(f"{i}. [{skill_name(q['skill'])}] {q['q']}", q["options"], index=None, key=f"a_{q['id']}")
                answers[q["id"]] = q["options"].index(c) if c is not None else -1
            if st.form_submit_button("Submit"):
                r = safe(api().post, "/quiz/submit", {"question_ids": [q["id"] for q in quiz], "answers": answers})
                if r:
                    st.session_state.update(quiz=None, quiz_result=r)
                    st.rerun()
    res = st.session_state.get("quiz_result")
    if res:
        for s, v in res["results"].items():
            pct = 100 * v["correct"] / v["total"]
            (st.success if pct >= res["pass_threshold"] else st.warning)(f"{skill_name(s)}: {v['correct']}/{v['total']} ({pct:.0f}%)")
        with st.expander("Answer review"):
            for r in res["review"]:
                st.markdown(f"{'✅' if r['correct'] else '❌'} {r['right_answer']} — _{r['explain']}_")
        st.info("See 📚 Learning Path for next steps.")


@st.dialog("💻 Coding window", width="large")
def coding_window(ch: dict) -> None:
    st.markdown(f"**{ch['title']}** — {skill_name(ch['skill'])}")
    st.write(ch["prompt"])
    code = st.text_area("Your solution (Python)", value=ch["starter"], height=260, key=f"code_{ch['id']}")
    if st.button("▶ Run & evaluate", type="primary"):
        res = safe(api().post, f"/challenges/{ch['id']}/run", {"code": code})
        if res:
            if res["error"]:
                st.error(res["error"])
            (st.success if res["passed"] == res["total"] else st.warning)(f"Passed {res['passed']}/{res['total']} tests")
            for i, c in enumerate(res["cases"], 1):
                st.markdown(f"{'✅' if c['passed'] else '❌'} Test {i}: `{c['args']}` expected `{c['expected']}` got `{c['got']}` {c.get('error', '')}")


def tab_coding() -> None:
    st.caption("Launch opens an editor window; code runs in a sandboxed subprocess on the backend (5s limit).")
    for ch in safe(api().get, "/challenges") or []:
        c = st.columns([4, 1])
        c[0].markdown(f"**{ch['title']}** · {skill_name(ch['skill'])}")
        if c[1].button("Launch", key=f"l_{ch['id']}"):
            coding_window(ch)


def tab_learning() -> None:
    data = safe(api().get, "/learning") or {"plan": [], "pass_threshold": 70}
    if not data["plan"]:
        st.info("No weak areas yet. Take an assessment or coding challenge first!")
    for p in data["plan"]:
        st.markdown(f"### {p['name']} — {p['score']:.0f}% (target {data['pass_threshold']}%)")
        for r in p["resources"]:
            c = st.columns([5, 1])
            if r["kind"] == "url":
                c[0].markdown(f"🔗 [{r['title']}]({r['url']}) · ~{r['minutes']} min")
            else:
                with c[0].expander(f"⚡ Byte: {r['title']} (~{r['minutes']} min)"):
                    st.write(r["body"])
            done = c[1].checkbox("Done", value=r["done"], key=f"d_{r['id']}")
            if done != r["done"]:
                safe(api().post, "/learning/complete", {"resource_id": r["id"], "done": done})
                st.rerun()
        if p["retest_ready"]:
            st.success("✅ Re-test unlocked — go to Assessment.")
        with st.expander("➕ Add your own learning URL"), st.form(f"u_{p['skill']}", clear_on_submit=True):
            t, u = st.text_input("Title"), st.text_input("URL (https://…)")
            if st.form_submit_button("Add") and safe(api().post, "/learning/resources", {"skill": p["skill"], "title": t, "url": u}):
                st.rerun()


def tab_history() -> None:
    h = safe(api().get, "/history")
    if not h or not h["attempts"]:
        st.info("No attempts yet.")
        return
    for s, v in h["improvement"].items():
        st.markdown(f"**{skill_name(s)}**: {v['first']:.0f}% → {v['latest']:.0f}% ({v['delta']:+.0f}) · {v['attempts']} attempt(s) {'✅' if v['passed'] else '⚠️'}")
    st.line_chart({"score": [a["score"] for a in h["attempts"]]})
    st.dataframe([{"when": a["ts"][:16].replace("T", " "), "type": a["kind"], "score %": a["score"],
                   "skills": ", ".join(skill_name(s) for s in a["skills"])} for a in reversed(h["attempts"])], use_container_width=True)


def main() -> None:
    if not st.session_state.get("token"):
        render_login()
        return
    if "prep_skills" not in st.session_state:
        st.session_state["prep_skills"] = safe(Api().get, "/prep/skills") or {}
    render_sidebar()
    st.title("🤖 AI Interview Prep")
    names = ["🎯 Interview", "🎤 Mock Interview", "📊 JD Match", "🔬 Research", "📝 Assessment", "💻 Coding Lab", "📚 Learning Path", "📈 History"]
    fns = [tab_interview, tab_mock, tab_match, tab_research, tab_assessment, tab_coding, tab_learning, tab_history]
    for tab, fn in zip(st.tabs(names), fns):
        with tab:
            fn()


main()
