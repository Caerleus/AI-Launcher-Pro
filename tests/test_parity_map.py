"""Every command of the old flux_ctl.sh has an equivalent action in the node."""
from conftest import FakeExecutor

OLD_COMMAND_TO_ACTION = {
    "stato": "node_status", "carica": "preset_load_start", "ferma": "preset_stop", "log": "preset_log",
    "sistema": "node_system", "gpu": "node_gpu", "contenitori": "node_containers", "immagini": "node_images",
    "porte": "node_ports", "processi": "node_processes", "spegni": "node_shutdown", "annulla": "node_shutdown_cancel",
}


def test_every_old_command_has_an_action(make_service):
    actions = make_service().actions()
    assert not [a for a in OLD_COMMAND_TO_ACTION.values() if a not in actions]


def test_read_only_old_commands_stay_available_in_read_only_mode(make_service):
    svc = make_service(FakeExecutor(), mode="read_only")
    for old in ("stato", "sistema", "gpu", "contenitori", "immagini", "porte", "processi"):
        svc.dispatch(OLD_COMMAND_TO_ACTION[old], {}, "test")
    svc.dispatch("preset_log", {"preset": "example-model"}, "test")
