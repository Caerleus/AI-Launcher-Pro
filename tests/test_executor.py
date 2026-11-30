import pytest

from ainode.executor import CommandError, SubprocessExecutor


def test_runs_a_list_without_a_shell():
    r = SubprocessExecutor().run(["echo", "hello; echo injected"])
    assert r.ok and r.stdout.strip() == "hello; echo injected"      # the ';' is data, not shell syntax


@pytest.mark.parametrize("bad", ["ls -l", b"ls", [], ["ls", 5], ["ls", "a\x00b"]])
def test_rejects_anything_but_a_list_of_text(bad):
    with pytest.raises(CommandError):
        SubprocessExecutor().run(bad)


def test_missing_command_is_a_result_not_a_crash():
    r = SubprocessExecutor().run(["definitely-not-a-command-xyz"])
    assert r.returncode == 127 and "not found" in r.stderr


def test_timeout_is_a_result():
    r = SubprocessExecutor().run(["sleep", "5"], timeout=0.2)
    assert r.returncode == 124
