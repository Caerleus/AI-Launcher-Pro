"""The agent guide must stay in step with the code: every action is described, and the header is valid."""
import re
from pathlib import Path

SKILL = Path(__file__).resolve().parent.parent / "docs" / "skills" / "use-ai-node" / "SKILL.md"


def test_every_action_is_in_the_guide(make_service):
    text = SKILL.read_text(encoding="utf-8")
    missing = [name for name in make_service().actions() if f"`{name}(" not in text]
    assert not missing, f"add to {SKILL.name}: {', '.join(missing)}"


def test_header_is_valid():
    text = SKILL.read_text(encoding="utf-8")
    m = re.match(r"---\nname: ([a-z0-9-]+)\ndescription: (.+)\n---\n", text)
    assert m and m.group(1) == "use-ai-node"
    assert ":" not in m.group(2)                 # same rule as the orchestrator's skill checker: no colon in the description


def test_levels_in_the_guide_match_the_code(make_service):
    from ainode.permissions import Level
    svc = make_service()
    level1 = {n for n, f in svc.actions().items() if svc.level_of(f) is Level.PRESET}
    row = next(line for line in SKILL.read_text(encoding="utf-8").splitlines() if line.startswith("| 1 preset"))
    assert level1 == set(re.findall(r"`(\w+)`", row.split("|")[2]))      # the "Actions" column
