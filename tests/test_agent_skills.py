"""The agent skills are in .agents/skills, and .claude/skills leads there."""

import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parents[1]
SKILLS, CLAUDE = REPO / ".agents/skills", REPO / ".claude/skills"


def _files(root):
  return {p.relative_to(root): p.read_text() for p in root.rglob("*") if p.is_file()}


def test_claude_reads_the_same_skills():
  skills, claude = _files(SKILLS), _files(CLAUDE)
  assert skills
  assert skills.keys() == claude.keys()
  for path in skills:
    assert skills[path] == claude[path], path


def test_frontmatter():
  for skill in SKILLS.glob("*/SKILL.md"):
    text = skill.read_text()
    m = re.match(r"---\nname: ([a-z0-9_-]{1,64})\ndescription: >-\n((?:  .*\n)+)---\n", text)
    assert m, skill
    assert m.group(1) == skill.parent.name
    assert len(" ".join(m.group(2).split())) <= 1024
    assert len(text.splitlines()) < 500
