"""Every node action has a control in the page, or is listed here as still to build (docs/ui-parity.md)."""
import re
from pathlib import Path

PAGE = Path(__file__).resolve().parents[1] / "src" / "ainode" / "web" / "index.html"

# Actions the page does not name yet, with the group that adds them.
TO_BUILD: dict[str, str] = {
    "model_load_preview": "2d: the engine and model card",
    "model_load_start": "2d: the engine and model card (and UI_ACTIONS, once the page names it)",
}

# Actions the page deliberately does not have, with the reason (docs/ui-parity.md, shell row).
EXCEPTIONS = {
    "shell_run": "the page switches the shell on and off, but does not run commands: that stays with the AI",
}


def test_every_action_is_in_the_page_or_listed_to_build(make_service):
    html = PAGE.read_text(encoding="utf-8")
    actions = set(make_service().actions())
    # a control or a call names the action in quotes; a word in a message does not count
    missing = {a for a in actions if not re.search(rf"[\"']{a}[\"']", html)}
    listed = set(TO_BUILD) | set(EXCEPTIONS)
    assert missing == listed, f"not in the page and not listed, or listed but already in the page: {missing ^ listed}"


def test_the_page_writes_exactly_the_ui_actions(make_service):
    # the other direction: every change the page can send goes through /ui/act, and every /ui/act action is one the page names
    from ainode.permissions import Level
    from ainode.server import UI_ACTIONS
    html = PAGE.read_text(encoding="utf-8")
    service = make_service()
    levels = {name: service.level_of(fn) for name, fn in service.actions().items()}
    named = {a for a in levels if re.search(rf"[\"']{a}[\"']", html)}
    changes = {a for a, lv in levels.items() if lv is not Level.READ and a not in EXCEPTIONS}
    assert named & changes == set(UI_ACTIONS) & changes, f"named by the page but not in UI_ACTIONS, or the reverse: {(named & changes) ^ (set(UI_ACTIONS) & changes)}"
    assert set(UI_ACTIONS) <= named, f"in UI_ACTIONS but the page never names it: {set(UI_ACTIONS) - named}"
