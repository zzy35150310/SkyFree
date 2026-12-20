"""Agent skill registry: discovers SKILL.md files under <repo>/skills.

SKILL.md format:
    ---
    name: video-editor
    title: 视频剪辑
    description: ...
    triggers: 视频, 剪, 剪辑
    tools:
      - scripts/video_edit.py
    ---
    <markdown body: instructions for the model>
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SKILLS_DIR = REPO_ROOT / "skills"


@dataclass
class Skill:
    name: str
    title: str = ""
    description: str = ""
    triggers: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    body: str = ""
    path: Path | None = None

    def matches(self, text: str) -> bool:
        lower = (text or "").lower()
        return any(t.lower() in lower for t in self.triggers if t)

    def to_prompt(self) -> str:
        header = f"# Skill: {self.title or self.name}\n{self.description}\n\n"
        return header + self.body


def _parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines()
    meta: dict[str, Any] = {}
    end = None
    key: str | None = None
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            end = i
            break
        if line.startswith((" ", "\t")) and line.strip().startswith("- ") and key:
            meta.setdefault(key, [])
            if isinstance(meta[key], list):
                meta[key].append(line.strip()[2:].strip())
            continue
        if ":" in line:
            k, v = line.split(":", 1)
            key = k.strip()
            value = v.strip()
            if value:
                meta[key] = value
            else:
                meta[key] = []
    body = "\n".join(lines[end + 1:]).strip() if end is not None else text
    return meta, body


def _as_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str):
        return [v.strip() for v in value.replace("，", ",").split(",") if v.strip()]
    return []


def load_skill_file(path: str | Path) -> Skill:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    meta, body = _parse_frontmatter(text)
    return Skill(
        name=str(meta.get("name") or p.parent.name),
        title=str(meta.get("title") or ""),
        description=str(meta.get("description") or ""),
        triggers=_as_list(meta.get("triggers")),
        tools=_as_list(meta.get("tools")),
        body=body,
        path=p,
    )


def discover_skills(skills_dir: str | Path | None = None) -> list[Skill]:
    root = Path(skills_dir) if skills_dir else DEFAULT_SKILLS_DIR
    if not root.is_dir():
        return []
    skills: list[Skill] = []
    for md in sorted(root.glob("*/SKILL.md")):
        try:
            skills.append(load_skill_file(md))
        except Exception:
            continue
    return skills


def find_skill(text: str, skills_dir: str | Path | None = None) -> Skill | None:
    for skill in discover_skills(skills_dir):
        if skill.matches(text):
            return skill
    return None


def load_skill(name: str, skills_dir: str | Path | None = None) -> Skill | None:
    for skill in discover_skills(skills_dir):
        if skill.name == name:
            return skill
    return None
