"""Preset interview topics and supported coding languages."""
from __future__ import annotations

# Preset topics users can pick (they can also type a custom one).
PRESET_TOPICS: list[str] = [
    "Python Developer",
    "AI Engineering",
    "Claude / LLM Architect",
    "DevOps Engineer",
    "Data Engineering",
    "Machine Learning Engineer",
    "Backend Engineer",
    "Frontend Engineer",
    "Full-Stack Engineer",
    "Cloud Architect (AWS)",
    "Cybersecurity Analyst",
    "Data Scientist",
]

# Languages for the in-browser coding editor. Maps a display name to the Ace
# editor mode id used by streamlit-ace.
CODING_LANGUAGES: dict[str, str] = {
    "Python": "python",
    "JavaScript": "javascript",
    "TypeScript": "typescript",
    "Java": "java",
    "C++": "c_cpp",
    "C#": "csharp",
    "Go": "golang",
    "Rust": "rust",
    "Ruby": "ruby",
    "PHP": "php",
    "SQL": "sql",
    "Kotlin": "kotlin",
}

EXPERIENCE_LEVELS = ["Student / Intern", "Junior (0-2 yrs)", "Mid (2-5 yrs)", "Senior (5-10 yrs)", "Lead / Staff (10+ yrs)"]
