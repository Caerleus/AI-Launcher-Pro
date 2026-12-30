"""Level 3, the free shell: off by default, needs a token and the typed word, can end by itself, is audited in full."""
from datetime import datetime, timedelta

import pytest

from ainode import cli, shellaccess
from ainode.config import ConfigError, load_config
from ainode.executor import CommandResult
from ainode.permissions import Level, is_allowed
from ainode.service import BadArguments, PermissionDenied
from ainode.config import Mode

from conftest import FakeExecutor, prepare_presets, write_config
from test_server import client_for  # noqa: F401  (fixture)

TOKEN = "s3cret"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture(autouse=True)
def _folders(tmp_path):
    prepare_presets(tmp_path)


def shell_node(tmp_path, **kw):
    kw.setdefault("shell_access", True)
    kw.setdefault("shell_risk_accepted", "2026-11-20 10:00 node_user")
    kw.setdefault("mode", "operational")
    return kw


# ── the switch ────────────────────────────────────────────────────────────────────────────────────
def test_it_is_off_by_default(tmp_path):
    cfg = load_config(write_config(tmp_path))
    assert cfg.shell_access is False and cfg.shell_state() == "off"


def test_it_is_refused_without_a_token(tmp_path):
    with pytest.raises(ConfigError, match="shell_access: true is refused without a token"):
        load_config(write_config(tmp_path, **shell_node(tmp_path)))


def test_it_is_refused_without_the_recorded_acceptance(tmp_path):
    from ainode.config import hash_token
    with pytest.raises(ConfigError, match="ainode shell --enable"):
        load_config(write_config(tmp_path, shell_access=True, token_sha256=hash_token(TOKEN)))


def test_a_bad_end_time_is_refused(tmp_path):
    with pytest.raises(ConfigError, match="shell_access_until"):
        load_config(write_config(tmp_path, shell_access_until="tomorrow-ish"))


def test_the_level_needs_operational_mode_and_the_switch():
    assert is_allowed(Level.SHELL, Mode.OPERATIONAL, shell_on=True)
    assert not is_allowed(Level.SHELL, Mode.OPERATIONAL) and not is_allowed(Level.SHELL, Mode.READ_ONLY, shell_on=True)
    assert not is_allowed(Level.SHELL, Mode.OPERATIONAL, recipes_enabled=True)          # recipes do not open it


def test_the_end_time_is_checked_at_every_call():
    from ainode.config import NodeConfig
    base = datetime(2026, 11, 20, 12, 0).astimezone()
    cfg = NodeConfig.__new__(NodeConfig)                               # only the shell settings matter here
    for name, value in (("shell_access", True), ("shell_until", base + timedelta(hours=2)), ("shell_risk_accepted", "2026-11-20 11:59 owner")):
        object.__setattr__(cfg, name, value)
    state = cfg.shell_state
    assert state(base) == "on" and state(base + timedelta(hours=2)) == "expired"


# ── shell_run ─────────────────────────────────────────────────────────────────────────────────────
def test_shell_run_runs_the_line_in_bash_and_returns_the_output(tmp_path, client_for):
    ex = FakeExecutor(handler=lambda argv: CommandResult(argv, 0, "hello\n", "") if argv[0] == "bash" else None)
    svc, c = client_for(executor=ex, token=TOKEN, **shell_node(tmp_path))
    out = svc.dispatch("shell_run", {"command": "echo hello | tr a-z A-Z"}, "test")
    assert out["exit_code"] == 0 and out["stdout"] == "hello\n" and not out["truncated"]
    assert ("bash", "-c", "echo hello | tr a-z A-Z") in ex.calls


def test_the_audit_holds_the_whole_command_and_then_the_exit_code(tmp_path, client_for):
    ex = FakeExecutor(handler=lambda argv: CommandResult(argv, 3, "", "boom") if argv[0] == "bash" else None)
    svc, c = client_for(executor=ex, token=TOKEN, **shell_node(tmp_path))
    svc.dispatch("shell_run", {"command": "ls /nope"}, "mcp")
    lines = svc.audit.tail(50)
    mine = [x for x in lines if x["action"].startswith("shell_run")]
    assert [x["action"] for x in mine] == ["shell_run", "shell_run.result"]
    assert mine[0]["args"]["command"] == "ls /nope" and mine[1]["args"]["exit_code"] == 3 and mine[1]["ok"] is False


def test_long_output_is_cut_and_says_so(tmp_path, client_for):
    ex = FakeExecutor(handler=lambda argv: CommandResult(argv, 0, "x" * 30000, "") if argv[0] == "bash" else None)
    svc, c = client_for(executor=ex, token=TOKEN, **shell_node(tmp_path))
    out = svc.dispatch("shell_run", {"command": "yes | head -c 30000"}, "test")
    assert len(out["stdout"]) == 20000 and out["truncated"] is True


def test_the_timeout_is_capped(tmp_path, client_for):
    seen = {}
    class Ex(FakeExecutor):
        def run(self, argv, timeout=30.0):
            seen["t"] = timeout
            return CommandResult(tuple(argv), 0, "", "")
    svc, c = client_for(executor=Ex(), token=TOKEN, **shell_node(tmp_path))
    svc.dispatch("shell_run", {"command": "sleep 1", "timeout_seconds": 99999}, "test")
    assert seen["t"] == 600


def test_an_empty_command_is_refused(tmp_path, client_for):
    svc, c = client_for(token=TOKEN, **shell_node(tmp_path))
    with pytest.raises(Exception, match="non-empty"):
        svc.dispatch("shell_run", {"command": "   "}, "test")


def test_off_it_says_how_to_turn_it_on_and_runs_nothing(tmp_path, client_for):
    ex = FakeExecutor()
    svc, c = client_for(executor=ex, token=TOKEN, mode="operational")
    with pytest.raises(PermissionDenied, match="ainode shell --enable"):
        svc.dispatch("shell_run", {"command": "id"}, "test")
    assert not ex.calls and c.post("/api/shell_run", json={"command": "id"}, headers=AUTH).status_code == 403


def test_after_the_end_time_it_is_refused_with_that_reason(tmp_path, client_for):
    past = (datetime.now().astimezone() - timedelta(minutes=5)).isoformat()
    ex = FakeExecutor()
    svc, c = client_for(executor=ex, token=TOKEN, **shell_node(tmp_path, shell_access_until=past))
    with pytest.raises(PermissionDenied, match="shell access ended"):
        svc.dispatch("shell_run", {"command": "id"}, "test")
    assert not ex.calls


def test_the_page_may_not_run_it(tmp_path, client_for):
    from ainode.server import UI_ACTIONS
    assert "shell_run" not in UI_ACTIONS


def test_node_info_says_what_state_it_is_in(tmp_path, client_for):
    svc, c = client_for(token=TOKEN, **shell_node(tmp_path, shell_access_until=(datetime.now().astimezone() + timedelta(hours=1)).isoformat()))
    s = svc.dispatch("node_info", {}, "test")["shell"]
    assert s["state"] == "on" and s["accepted"].endswith("node_user") and 55 <= s["minutes_left"] <= 60
    off, _ = client_for(token=TOKEN)
    off_shell = off.dispatch("node_info", {}, "test")["shell"]
    assert off_shell["state"] == "off" and "SHELL ACCESS FOR AN AI" in off_shell["risks"]          # the page shows the risks before the owner types ACCETTO


# ── ainode shell ──────────────────────────────────────────────────────────────────────────────────
def make_config(tmp_path, token=True):
    p = tmp_path / "c.yaml"
    p.write_text("# my node\nname: n\nbind: 127.0.0.1\nport: 8741\nmode: operational\n" + ("token_sha256: abc\n" if token else ""))
    return p


def test_enable_needs_the_exact_word_typed_at_a_terminal(tmp_path, monkeypatch, capsys):
    p = make_config(tmp_path)
    monkeypatch.setattr(cli, "_is_terminal", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt="": "accetto")                 # lower case does not count
    assert cli.main(["shell", "--enable", "--config", str(p)]) == 1
    assert "shell_access" not in p.read_text() and "cancelled" in capsys.readouterr().out
    monkeypatch.setattr("builtins.input", lambda prompt="": "ACCETTO")
    assert cli.main(["shell", "--enable", "--config", str(p)]) == 0
    text = p.read_text()
    assert text.startswith("# my node\n") and "shell_access: true" in text and "shell_risk_accepted:" in text and "shell_access_until" not in text


def test_enable_cannot_be_fed_from_a_script(tmp_path, monkeypatch, capsys):
    p = make_config(tmp_path)
    monkeypatch.setattr(cli, "_is_terminal", lambda: False)
    assert cli.main(["shell", "--enable", "--config", str(p)]) == 1
    assert "shell_access" not in p.read_text() and "person at a terminal" in capsys.readouterr().err


def test_enable_without_a_token_is_refused(tmp_path, monkeypatch, capsys):
    p = make_config(tmp_path, token=False)
    monkeypatch.setattr(cli, "_is_terminal", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt="": "ACCETTO")
    assert cli.main(["shell", "--enable", "--config", str(p)]) == 1
    assert "no token" in capsys.readouterr().err and "shell_access" not in p.read_text()


def test_enable_with_an_end_time_writes_it_and_the_config_loads(tmp_path, monkeypatch):
    p = make_config(tmp_path)
    monkeypatch.setattr(cli, "_is_terminal", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt="": "ACCETTO")
    assert cli.main(["shell", "--enable", "--until", "4h", "--config", str(p)]) == 0
    from ainode.config import hash_token
    p.write_text(p.read_text().replace("token_sha256: abc", f"token_sha256: {hash_token(TOKEN)}"))
    cfg = load_config(p)
    assert cfg.shell_state() == "on" and timedelta(hours=3, minutes=55) < cfg.shell_until - datetime.now().astimezone() < timedelta(hours=4, minutes=1)


def test_enabling_twice_leaves_one_set_of_lines_and_disable_removes_them(tmp_path, monkeypatch):
    p = make_config(tmp_path)
    monkeypatch.setattr(cli, "_is_terminal", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt="": "ACCETTO")
    cli.main(["shell", "--enable", "--until", "1h", "--config", str(p)])
    cli.main(["shell", "--enable", "--config", str(p)])
    assert p.read_text().count("shell_access:") == 1 and "shell_access_until" not in p.read_text()
    assert cli.main(["shell", "--disable", "--config", str(p)]) == 0
    assert "shell_" not in p.read_text() and p.read_text().startswith("# my node")


@pytest.mark.parametrize("text,ok", [("90m", True), ("4h", True), ("2d", True), ("0h", False), ("soon", False), ("2001-01-01T00:00", False)])
def test_until_forms(text, ok):
    if ok:
        assert shellaccess.parse_until(text) > datetime.now().astimezone()
    else:
        with pytest.raises(shellaccess.ShellAccessError):
            shellaccess.parse_until(text)


def test_the_risks_text_names_the_word_and_the_way_out():
    assert shellaccess.ACCEPT_WORD in shellaccess.RISKS and "ainode shell --disable" in shellaccess.RISKS and "token" in shellaccess.RISKS


# ── turning it off from the page (shell_off): at once, and kept after a restart ──────────────────
def test_shell_off_takes_effect_at_once_and_stays_off_after_a_restart(tmp_path, client_for):
    svc, _ = client_for(executor=FakeExecutor(), token=TOKEN, **shell_node(tmp_path))
    assert svc.config.shell_state() == "on"
    assert svc.dispatch("shell_off", {}, "ui")["shell"]["state"] == "off"
    assert svc.config.shell_state() == "off"
    with pytest.raises(PermissionDenied, match="ainode shell --enable"):
        svc.dispatch("shell_run", {"command": "id"}, "test")
    assert load_config(svc.config.config_file).shell_access is False


def test_the_page_turns_shell_off_with_the_token_and_the_header(tmp_path, client_for):
    _, c = client_for(executor=FakeExecutor(), token=TOKEN, ui_control=True, **shell_node(tmp_path))
    r = c.post("/ui/act", json={"action": "shell_off", "args": {}}, headers={**AUTH, "X-AINode-UI": "1"})
    assert r.status_code == 200 and r.json()["result"]["shell"]["state"] == "off"


def test_shell_off_is_refused_by_the_page_when_ui_control_is_off(tmp_path, client_for):
    _, c = client_for(executor=FakeExecutor(), token=TOKEN, **shell_node(tmp_path))
    r = c.post("/ui/act", json={"action": "shell_off", "args": {}}, headers={**AUTH, "X-AINode-UI": "1"})
    assert r.status_code == 403 and "ui_control" in r.json()["error"]


# ── turning it on from the page (shell_on): the page only, the typed word, a trusted browser ──────
def test_an_ai_cannot_turn_shell_access_on_over_mcp_or_rest(tmp_path, client_for):
    svc, c = client_for(executor=FakeExecutor(), token=TOKEN, mode="operational")
    with pytest.raises(PermissionDenied, match="from the node's page only"):
        svc.dispatch("shell_on", {"word": "ACCETTO"}, "mcp")
    assert c.post("/api/shell_on", json={"word": "ACCETTO"}, headers=AUTH).status_code == 403
    assert svc.config.shell_state() == "off"


@pytest.mark.parametrize("extra", [{}, {"lan_trust": ["127.0.0.0/8"]}])
def test_the_header_of_the_page_does_not_make_a_rest_call_the_page(tmp_path, client_for, monkeypatch, extra):
    # anyone can write a header: only /ui/act, which looks at the registered browser, speaks for the page
    from ainode import service
    monkeypatch.setattr(service.update_mod, "apply", lambda *a, **k: pytest.fail("the update must not start"))
    svc, c = client_for(executor=FakeExecutor(), token=TOKEN, mode="operational", **extra)
    for action, args in (("shell_on", {"word": "ACCETTO"}), ("update_apply", {})):
        assert c.post(f"/api/{action}", json=args, headers={**AUTH, "X-AINode-UI": "1"}).status_code == 403
        assert c.post("/ui/register", json={"name": "laptop"}, headers=AUTH).status_code == 200       # not even from a registered browser: that door is /ui/act
        assert c.post(f"/api/{action}", json=args, headers={**AUTH, "X-AINode-UI": "1"}).status_code == 403
    assert svc.config.shell_state() == "off"
    assert [r["source"] for r in svc.audit.tail(20) if r["action"] == "shell_on"] == ["rest", "rest"]


def test_the_page_needs_the_exact_word(tmp_path, client_for):
    svc, _ = client_for(executor=FakeExecutor(), token=TOKEN, mode="operational")
    with pytest.raises(BadArguments, match="ACCETTO"):
        svc.dispatch("shell_on", {"word": "accetto"}, "ui")
    assert svc.config.shell_state() == "off"


def test_turned_on_from_the_page_it_works_at_once_and_loads_after_a_restart(tmp_path, client_for):
    ex = FakeExecutor()
    svc, _ = client_for(executor=ex, token=TOKEN, mode="operational")
    result = svc.dispatch("shell_on", {"word": "ACCETTO", "until": "4h"}, "ui")
    assert result["shell"]["state"] == "on" and svc.config.shell_state() == "on"
    assert svc.dispatch("shell_run", {"command": "id"}, "test") is not None
    cfg = load_config(svc.config.config_file)
    assert cfg.shell_access is True and cfg.shell_until is not None and cfg.shell_risk_accepted.endswith(" page")


def test_the_page_turns_it_on_only_for_a_browser_the_owner_registered(tmp_path, client_for):
    _, c = client_for(executor=FakeExecutor(), token=TOKEN, ui_control=True, mode="operational")
    body = {"action": "shell_on", "args": {"word": "ACCETTO"}}
    r = c.post("/ui/act", json=body, headers={**AUTH, "X-AINode-UI": "1"})
    assert r.status_code == 403 and "a token alone is not enough" in r.json()["error"]
    assert c.post("/ui/register", json={"name": "laptop"}, headers=AUTH).status_code == 200     # the browser now holds the cookie
    r = c.post("/ui/act", json=body, headers={"X-AINode-UI": "1"})
    assert r.status_code == 200 and r.json()["result"]["shell"]["state"] == "on"


def test_the_risks_are_sent_while_the_shell_is_not_on(tmp_path):
    cfg = load_config(write_config(tmp_path, token_sha256="a" * 64))
    assert "SHELL ACCESS FOR AN AI" in shellaccess.describe(cfg)["risks"]
    on = load_config(write_config(tmp_path, token_sha256="a" * 64, **shell_node(tmp_path)))
    assert "risks" not in shellaccess.describe(on)


def test_a_registered_browser_that_also_sends_the_token_may_turn_the_shell_on(tmp_path, client_for):
    # the page sends the token with every call once it has been entered: the browser's cookie must still count as the owner's browser
    _, c = client_for(executor=FakeExecutor(), token=TOKEN, ui_control=True, mode="operational")
    assert c.post("/ui/register", json={"name": "laptop"}, headers=AUTH).status_code == 200
    r = c.post("/ui/act", json={"action": "shell_on", "args": {"word": "ACCETTO"}}, headers={**AUTH, "X-AINode-UI": "1"})
    assert r.status_code == 200, r.text
    assert r.json()["result"]["shell"]["state"] == "on"
