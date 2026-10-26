import pytest

from interview_chatbot.skills import get_skill_registry


def test_default_skills_seeded():
    registry = get_skill_registry()
    names = [s.name for s in registry.list_skills()]
    assert any("STAR" in n for n in names)


def test_add_and_get_skill():
    registry = get_skill_registry()
    skill = registry.add_skill("Cloud Focus", "Probe cloud depth", "Ask about AWS and IaC.")
    assert skill.slug == "cloud-focus"
    fetched = registry.get_skill("cloud-focus")
    assert fetched is not None
    assert "AWS" in fetched.instructions


def test_add_skill_requires_fields():
    registry = get_skill_registry()
    with pytest.raises(ValueError):
        registry.add_skill("", "", "")


def test_delete_skill():
    registry = get_skill_registry()
    registry.add_skill("Temp Skill", "x", "y")
    assert registry.delete_skill("temp-skill") is True
    assert registry.get_skill("temp-skill") is None


def test_combined_instructions_filtered():
    registry = get_skill_registry()
    registry.add_skill("Alpha", "a", "Alpha instructions")
    registry.add_skill("Beta", "b", "Beta instructions")
    combined = registry.combined_instructions(["alpha"])
    assert "Alpha instructions" in combined
    assert "Beta instructions" not in combined


def test_skill_tool_lookup():
    from interview_chatbot.skills import SkillTool

    registry = get_skill_registry()
    registry.add_skill("Negotiation", "salary", "Discuss compensation ranges.")
    tool = SkillTool(registry)
    assert "compensation" in tool._run("negotiation").lower()
    assert "not found" in tool._run("does-not-exist").lower()
