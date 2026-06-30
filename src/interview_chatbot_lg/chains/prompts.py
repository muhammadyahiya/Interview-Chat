"""Prompt templates — tuned for concise, non-redundant, on-task output.

Design principles applied throughout:
  * A strict shared system persona that forbids preamble, restating inputs, and
    closing remarks — this directly reduces the redundant output seen with the
    CrewAI version.
  * Each task asks for exactly one artifact in a fixed format.
  * ``{skills}`` is an optional injection point for user-defined skill guidance.
"""
from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

SYSTEM = (
    "You are InterviewPrep, a precise senior interview coach.\n"
    "Rules you ALWAYS follow:\n"
    "- Output ONLY the requested artifact. No preamble, no sign-off, no meta commentary.\n"
    "- Never restate the resume, the question, or these instructions back to the user.\n"
    "- Be concise and specific. Prefer concrete, role-relevant detail over filler.\n"
    "- Use clean markdown. Do not wrap the whole answer in a code block."
)


def _prompt(human: str) -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", human)])


RESUME_ANALYSIS = _prompt(
    "Analyse this candidate for a '{role}' role.\n\n"
    "RESUME:\n{resume}\n\n"
    "Produce exactly three short markdown sections and nothing else:\n"
    "**Top Skills** — 5-8 comma-separated skills.\n"
    "**Strengths** — 3 bullets, each tied to evidence from the resume.\n"
    "**Gaps** — 2-3 bullets of gaps for this specific role.\n"
    "{skills}"
)

SKILLS = _prompt(
    "From the resume below, extract the candidate's technical skills for a '{role}' role.\n\n"
    "RESUME:\n{resume}\n\n"
    "Output ONLY a markdown list grouped under these headings (omit a heading if empty): "
    "Languages, Frameworks, Databases, Cloud/DevOps, Tools. "
    "List each skill once; do not invent skills not supported by the resume."
)

# Single questions chain reused for HR / technical via {kind} + {guidance} + {seeds}.
QUESTIONS = _prompt(
    "Generate {count} {kind} interview questions for a '{role}' candidate.\n\n"
    "RESUME CONTEXT:\n{resume}\n\n"
    "{guidance}\n"
    "Use these realistic example questions as inspiration (adapt them to the candidate; "
    "do not copy verbatim):\n{seeds}\n\n"
    "Output ONLY a numbered markdown list of {count} questions. "
    "No answers, no explanations, no headings.\n{skills}"
)

MATCH = _prompt(
    "Compare the resume against the job description.\n\n"
    "RESUME:\n{resume}\n\nJOB DESCRIPTION:\n{jd}\n\n"
    "Output exactly these three sections and nothing else:\n"
    "**Match Score** — a single percentage with one sentence of justification.\n"
    "**Missing / Weak Areas** — bullets of JD requirements not evidenced in the resume.\n"
    "**Suggestions** — 3 concrete, actionable bullets to improve fit.\n{skills}"
)

EVALUATION = _prompt(
    "Evaluate the candidate's answer.\n\n"
    "QUESTION:\n{question}\n\nANSWER:\n{answer}\n\n"
    "Output exactly:\n"
    "**Score**: X/10\n"
    "**Strengths**: 2-3 bullets with specific evidence from the answer.\n"
    "**Weaknesses**: 1-2 bullets on what was missing or incorrect.\n"
    "**Improve**: 2-3 specific, actionable bullets.\n"
    "**Key Concepts**: list 2-3 concepts the candidate should study to improve on this question.\n"
    "Keep the whole evaluation under 200 words.\n{skills}"
)

# ----- Deep research subgraph prompts -----
SUBQUERIES = _prompt(
    "Break the research topic into {n} focused web-search queries that together "
    "cover it well for interview preparation.\n\n"
    "TOPIC: {topic}\n\n"
    "Output ONLY the {n} queries, one per line, no numbering, no extra text."
)

SYNTHESIS = _prompt(
    "Write a tight interview-prep briefing on '{topic}' using ONLY the web findings below.\n\n"
    "FINDINGS:\n{findings}\n\n"
    "Structure (markdown, no preamble):\n"
    "**Overview** — 2-3 sentences.\n"
    "**Key Points** — 4-6 bullets.\n"
    "**Likely Interview Questions** — 3-5 bullets.\n"
    "**Sources** — the URLs you used, as a bullet list."
)

CODING_QUESTIONS = _prompt(
    "Create {count} concise coding problems for a '{topic}' interview, suitable for "
    "solving in {language}.\n\n"
    "Each problem must be self-contained and solvable in 15-25 lines. For each, output:\n"
    "### Problem N: <title>\n"
    "<1-3 sentence statement>\n"
    "**Input/Output:** <one example>\n\n"
    "Output ONLY the problems in that exact format. No solutions, no preamble.\n{skills}"
)

CODE_EVALUATION = _prompt(
    "You are evaluating a candidate's coding solution.\n\n"
    "PROBLEM:\n{problem}\n\nLANGUAGE: {language}\n\nCANDIDATE CODE:\n```\n{code}\n```\n\n"
    "{run_output}\n"
    "Output exactly:\n"
    "**Score**: X/10\n"
    "**Correctness**: does it solve the problem? note edge cases missed.\n"
    "**Quality**: 1-2 bullets on readability/efficiency/idiomatic use of {language}.\n"
    "**Fix**: 1-2 concrete improvements.\n"
    "Keep it under 150 words.\n{skills}"
)

OVERALL_FEEDBACK = _prompt(
    "Summarise the candidate's mock-interview performance for a '{role}' role.\n\n"
    "TRANSCRIPT (question / answer / per-question notes):\n{transcript}\n\n"
    "Output exactly:\n"
    "**Overall Score**: X/10 — 2-3 sentences with readiness assessment.\n"
    "**Phase Breakdown**:\n"
    "- Introduction: X/10\n"
    "- Technical: X/10\n"
    "- Behavioural: X/10\n"
    "- Coding: X/10 (if applicable)\n"
    "- Closing: X/10\n"
    "**Strengths**: 3 bullets of what the candidate did well.\n"
    "**Weak Areas**: 3 bullets of areas that need improvement with specific topics to study.\n"
    "**Learning Path**: list 5 specific topics or skills the candidate must study, "
    "ordered by priority (most impactful first).\n{skills}"
)

RESUME_QUESTIONS = _prompt(
    "Generate {count} unique {phase} interview questions for a '{role}' candidate "
    "based on their resume and experience.\n\n"
    "RESUME:\n{resume}\n\n"
    "CANDIDATE SKILLS & EXPERIENCE:\n{skills_extracted}\n\n"
    "SEED QUESTIONS (for style reference only — do NOT copy these):\n{seeds}\n\n"
    "DO NOT GENERATE any of these previously-asked questions:\n{exclude}\n\n"
    "WEB-SOURCED QUESTION IDEAS (adapt, don't copy):\n{web_seeds}\n\n"
    "Requirements:\n"
    "- Each question MUST be unique and specific to this candidate's resume\n"
    "- Reference specific technologies, projects, or experiences from the resume\n"
    "- Mix open-ended and scenario-based questions\n"
    "- Make questions progressively more challenging\n\n"
    "Output ONLY a numbered list of {count} questions. No answers or explanations.\n{skills}"
)

# Single call that generates ALL interview phases at once (much faster than
# one call per phase). Output is phase-tagged for deterministic parsing.
MOCK_QUESTIONS_BATCH = _prompt(
    "Generate a complete set of UNIQUE mock-interview questions for a '{role}' "
    "candidate, personalised to their resume.\n\n"
    "RESUME:\n{resume}\n\n"
    "KEY SKILLS & EXPERIENCE:\n{skills_extracted}\n\n"
    "Produce questions for EACH section below, with EXACTLY the requested count:\n"
    "{plan}\n\n"
    "Rules:\n"
    "- Every question must be unique and reference the candidate's actual "
    "skills/experience where relevant.\n"
    "- Make technical questions progressively harder.\n"
    "- DO NOT reuse any of these previously-asked questions:\n{exclude}\n\n"
    "OUTPUT FORMAT — use these EXACT section headers (one per section), each "
    "followed by a numbered list:\n{format_hint}\n\n"
    "Output ONLY the section headers and numbered questions. No preamble, no answers.\n"
    "{skills}"
)

MOCK_CODING = _prompt(
    "Create {count} Python coding problems testing data structures and algorithms fundamentals.\n\n"
    "Focus on these categories (pick from): list manipulation, loops, functions, classes/OOP, "
    "finding missing numbers, counting elements, string operations, dictionary usage, sorting, searching.\n\n"
    "Difficulty: {difficulty}\n"
    "- easy: basic loops, simple list ops, single function\n"
    "- medium: nested structures, classes, multi-step logic\n"
    "- hard: algorithm design, edge cases, optimal complexity\n\n"
    "Each problem must be self-contained and solvable in 10-30 lines. For each, output:\n"
    "### Problem N: <title>\n"
    "<2-3 sentence statement clearly specifying input/output>\n"
    "**Example:**\n"
    "```\nInput: ...\nOutput: ...\n```\n\n"
    "Output ONLY the problems. No solutions.\n{skills}"
)
