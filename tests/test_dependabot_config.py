"""Regression checks for .github/dependabot.yml (text-parsed; no YAML dependency)."""

from collections import Counter
from pathlib import Path

CONFIG = Path(__file__).resolve().parent.parent / ".github" / "dependabot.yml"


def _blocks() -> list[dict[str, str]]:
    blocks: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for raw in CONFIG.read_text().splitlines():
        line = raw.split("#", 1)[0].rstrip()
        stripped = line.strip()
        if stripped.startswith("- package-ecosystem:"):
            current = {"text": ""}
            current["package-ecosystem"] = stripped.split(":", 1)[1].strip()
            blocks.append(current)
        elif current is not None:
            current["text"] += line + "\n"
            for key in ("directory", "target-branch", "interval"):
                if stripped.startswith(key + ":"):
                    current[key] = stripped.split(":", 1)[1].strip().strip("\"'")
    return blocks


def test_unique_ecosystem_directory_branch_triples() -> None:
    blocks = _blocks()
    triples = Counter(
        (b["package-ecosystem"], b.get("directory"), b.get("target-branch"))
        for b in blocks
    )
    assert triples
    assert all(n == 1 for n in triples.values()), triples


def test_pip_and_actions_have_grouped_weekly_updates() -> None:
    by_eco = {b["package-ecosystem"]: b for b in _blocks()}
    assert set(by_eco) == {"pip", "github-actions"}
    for block in by_eco.values():
        assert block["directory"] == "/"
        assert "target-branch" not in block
        assert block["interval"] == "weekly"
        text = block["text"]
        assert "groups:" in text
        assert "- major" in text
        assert "- minor" in text and "- patch" in text
        assert "ignore:" not in text
