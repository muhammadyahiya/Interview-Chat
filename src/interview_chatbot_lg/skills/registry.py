"""Skill registry — lets users add reusable instruction "skills".

A *skill* is a markdown file with simple frontmatter stored under ``SKILLS_DIR``::

    ---
    name: star-method
    description: Coach answers using the STAR storytelling framework.
    ---
    When answering behavioural questions, structure the response as
    Situation, Task, Action, Result...

Skill instructions are injected into prompts (see :meth:`combined_instructions`)
and can optionally be exposed to tool-calling agents via a LangChain tool.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from ..config import get_settings

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.DOTALL)


def _slugify(name: str) -> str:
    return _SLUG_RE.sub("-", name.strip().lower()).strip("-") or "skill"


@dataclass
class Skill:
    name: str
    description: str
    instructions: str
    slug: str = ""

    def __post_init__(self):
        if not self.slug:
            self.slug = _slugify(self.name)

    def to_markdown(self) -> str:
        return (
            f"---\nname: {self.name}\ndescription: {self.description}\n---\n"
            f"{self.instructions.strip()}\n"
        )


def _parse_skill_file(path: Path) -> Skill | None:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return None
    match = _FRONTMATTER_RE.match(raw)
    if not match:
        return Skill(name=path.stem, description="", instructions=raw, slug=path.stem)
    meta_block, body = match.groups()
    meta: dict[str, str] = {}
    for line in meta_block.splitlines():
        if ":" in line:
            key, _, value = line.partition(":")
            meta[key.strip().lower()] = value.strip()
    return Skill(
        name=meta.get("name", path.stem),
        description=meta.get("description", ""),
        instructions=body.strip(),
        slug=path.stem,
    )


_DEFAULT_SKILLS = [
    Skill(
        name="STAR Method Coaching",
        description="Coach behavioural answers using the STAR framework.",
        instructions=(
            "When evaluating behavioural answers, reward the STAR structure "
            "(Situation, Task, Action, Result), specific quantified outcomes, and a "
            "clear personal contribution. Flag answers that are vague or omit results."
        ),
    ),
    Skill(
        name="System Design Focus",
        description="Emphasise scalability and trade-offs for senior technical roles.",
        instructions=(
            "For senior/technical roles, include at least one system-design question. "
            "Probe scalability, data modelling, trade-offs, bottlenecks, and how the "
            "candidate would monitor and evolve the system."
        ),
    ),
]


class SkillRegistry:
    """Filesystem-backed collection of user skills."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        if not any(self.directory.glob("*.md")):
            self._seed_defaults()

    def _seed_defaults(self) -> None:
        for skill in _DEFAULT_SKILLS:
            self.add_skill(skill.name, skill.description, skill.instructions)

    def _path_for(self, slug: str) -> Path:
        return self.directory / f"{slug}.md"

    def list_skills(self) -> list[Skill]:
        out = []
        for path in sorted(self.directory.glob("*.md")):
            skill = _parse_skill_file(path)
            if skill:
                out.append(skill)
        return out

    def get_skill(self, slug: str) -> Skill | None:
        path = self._path_for(_slugify(slug))
        if path.exists():
            return _parse_skill_file(path)
        for skill in self.list_skills():
            if skill.name.lower() == slug.lower() or skill.slug == slug:
                return skill
        return None

    def add_skill(self, name: str, description: str, instructions: str) -> Skill:
        if not name.strip() or not instructions.strip():
            raise ValueError("Skill name and instructions are required.")
        skill = Skill(name=name.strip(), description=description.strip(), instructions=instructions)
        self._path_for(skill.slug).write_text(skill.to_markdown(), encoding="utf-8")
        return skill

    def delete_skill(self, slug: str) -> bool:
        path = self._path_for(_slugify(slug))
        if path.exists():
            path.unlink()
            return True
        return False

    def combined_instructions(self, slugs: list[str] | None = None) -> str:
        """Concatenate instructions for the given skills (or all if None)."""
        skills = self.list_skills()
        if slugs is not None:
            wanted = {_slugify(s) for s in slugs}
            skills = [s for s in skills if s.slug in wanted]
        if not skills:
            return ""
        blocks = [f"- {s.name}: {s.instructions}" for s in skills]
        return "Additionally apply these user-defined coaching skills:\n" + "\n".join(blocks)


def get_skill_registry() -> SkillRegistry:
    return SkillRegistry(get_settings().skills_path)


def make_skill_lookup_tool(registry: SkillRegistry | None = None):
    """Expose skill lookup as a LangChain tool (for tool-calling agents)."""
    from langchain_core.tools import tool

    reg = registry or get_skill_registry()

    @tool
    def skill_lookup(skill_name: str) -> str:
        """Look up detailed instructions for a named coaching skill by name or slug."""
        skill = reg.get_skill(skill_name)
        if not skill:
            available = ", ".join(s.name for s in reg.list_skills())
            return f"Skill '{skill_name}' not found. Available: {available}"
        return f"# {skill.name}\n{skill.description}\n\n{skill.instructions}"

    return skill_lookup
