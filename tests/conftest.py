from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from ainode.audit import AuditLog
from ainode.config import hash_token, load_config
from ainode.executor import CommandResult, check_argv
from ainode.presets import load_presets
from ainode.profiles import load_profiles
from ainode.service import NodeService

REPO = Path(__file__).resolve().parent.parent
EXAMPLES = REPO / "examples"      # the repo's example files; tests never read the live presets/ and profiles/ folders
PORT = 8700


class FakeExecutor:
    """Stands in for the real command runner: records every call, answers from a table, fails loudly otherwise."""

    def __init__(self, results: dict | None = None, handler=None):
        self.calls: list[tuple[str, ...]] = []
        self.results = {tuple(k): v for k, v in (results or {}).items()}
        self.handler = handler            # optional: argv -> CommandResult | None (None = fall back to the table)
        self.images: set[str] | None = None            # None = every image exists; a set = only these ones (docker image inspect)
        self.image_error: str | None = None            # a message here makes `docker image inspect` fail for another reason (daemon down...)

    def run(self, argv, timeout: float = 30.0) -> CommandResult:
        argv = check_argv(argv)
        self.calls.append(argv)
        if argv[:3] == ("docker", "image", "inspect"):
            image = argv[-1]
            if self.image_error:
                return CommandResult(argv, 1, "", self.image_error)
            if self.images is not None and image not in self.images:
                return CommandResult(argv, 1, "", f"Error response from daemon: No such image: {image}")
            return ok(argv, "sha256:0123456789abcdef\n")
        if self.handler and (r := self.handler(argv)) is not None:
            return r
        if argv[:2] == ("docker", "images"):                              # the tagged images on this machine: the ones in `images`, none when it is None
            return ok(argv, "".join(f"{name} abc123def456\n" for name in sorted(self.images or ())))
        return self.results.get(argv, CommandResult(argv, 127, "", "not faked in this test"))


def ok(argv, out: str = "") -> CommandResult:
    return CommandResult(tuple(argv), 0, out, "")


GPUS = {"0": ["/dev/dri/card1", "/dev/dri/renderD128"], "1": ["/dev/dri/card2", "/dev/dri/renderD129"]}


def prepare_presets(tmp_path: Path) -> Path:
    """The example preset, pointed at a temporary model folder that really contains the (empty) model file."""
    models, presets = tmp_path / "models", tmp_path / "presets"
    models.mkdir(exist_ok=True)
    presets.mkdir(exist_ok=True)
    data = yaml.safe_load((EXAMPLES / "presets" / "example-model.yaml").read_text(encoding="utf-8"))
    data["folders"] = [str(models)]
    (models / data["file"]).write_bytes(b"")
    (presets / "example-model.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    return presets


def write_config(tmp_path: Path, **overrides) -> Path:
    data = {"name": "test-node", "bind": "127.0.0.1", "port": PORT, "mode": "operational", "gpus": GPUS,
            "presets_dir": str(prepare_presets(tmp_path)), "audit_log": str(tmp_path / "audit.jsonl"),
            "health_interval_seconds": 0}
    data.update(overrides)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({k: v for k, v in data.items() if v is not None}), encoding="utf-8")
    return path


GPUS3 = {**GPUS, "2": ["/dev/dri/card3", "/dev/dri/renderD130"]}


class FakeDocker(FakeExecutor):
    """A docker that remembers which containers exist and what devices they hold."""

    def __init__(self, fail_run: set[str] = frozenset(), prefix: str = "ainode-"):
        super().__init__(handler=self.docker)
        self.running: dict[str, str] = {}
        self.labels: dict[str, str] = {}
        self.fail_run, self.prefix = set(fail_run), prefix

    def docker(self, argv):
        a = list(argv)
        if a[:2] == ["docker", "version"]:
            return ok(argv, "27.0\n")
        if a[:2] == ["docker", "ps"]:
            return ok(argv, "\n".join(self.running))
        if a[:2] == ["docker", "inspect"]:
            if "Labels" in " ".join(a):
                return ok(argv, "\n".join(f"/{n}|{self.labels.get(n, '')}" for n in self.running if n in a))
            return ok(argv, "\n".join(f"/{n}|running|{d}" for n, d in self.running.items() if n in a))
        if a[:2] == ["docker", "run"]:
            name = next(x for x in a if x.startswith("--name=")).split("=", 1)[1]
            if name in self.fail_run:
                return CommandResult(tuple(a), 125, "", "docker: no space left on device")
            devices = " ".join(a[i + 1].split(":")[0] for i, x in enumerate(a) if x == "--device")
            self.running[name] = devices + " "
            self.labels[name] = next((a[i + 1].split("=", 1)[1] for i, x in enumerate(a) if x == "--label"), "")
            return ok(argv, "id")
        if a[:3] == ["docker", "rm", "-f"]:
            self.running.pop(a[3], None)
            return ok(argv)
        if a[:2] == ["docker", "logs"]:
            return ok(argv, "loading...")
        return None

    def runs(self):
        return [next(x for x in c if x.startswith("--name=")).split("=", 1)[1] for c in self.calls if c[:2] == ("docker", "run")]


def add_preset(tmp_path, pid, port, gpus=("0", "1", "both"), **extra):
    models = tmp_path / "models"
    data = {"id": pid, "file": f"{pid}.gguf", "folders": [str(models)], "image": "llama:test", "port": port, "context": 8192,
            "gpus": {g: {} for g in gpus}, **extra}
    (models / data["file"]).write_bytes(b"")
    (tmp_path / "presets" / f"{pid}.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")


def add_profile(tmp_path, pid, steps, **extra):
    d = tmp_path / "profiles"
    d.mkdir(exist_ok=True)
    (d / f"{pid}.yaml").write_text(yaml.safe_dump({"id": pid, "description": "test profile", "steps": steps, **extra}), encoding="utf-8")


@pytest.fixture(autouse=True)
def hermetic_machine(tmp_path_factory, monkeypatch):
    """No test may read the machine it runs on. `ainode doctor` looks at /proc, /sys and /dev/... by default; here its defaults point at an empty folder,
    so a result never depends on whether the tests run on a laptop, an AMD node, an NVIDIA box or a CI runner (a test that wants a machine builds one)."""
    import inspect

    from ainode import cli
    empty = tmp_path_factory.mktemp("empty-machine")
    names = list(inspect.signature(cli.run_doctor).parameters)
    defaults = list(cli.run_doctor.__defaults__)
    offset = len(names) - len(defaults)
    for key, value in (("sys_root", empty / "sys"), ("proc_root", empty / "proc"), ("host_root", empty / "host")):
        defaults[names.index(key) - offset] = value
    monkeypatch.setattr(cli.run_doctor, "__defaults__", tuple(defaults))
    return empty


@pytest.fixture
def make_service(tmp_path, hermetic_machine):
    def make(executor: FakeExecutor | None = None, token: str | None = None, health=lambda host, port: True, wol_sender=None, http_reader=None, http_poster=None, **overrides) -> NodeService:
        if token:
            overrides["token_sha256"] = hash_token(token)
        cfg = load_config(write_config(tmp_path, **overrides))
        presets = load_presets(cfg.presets_dir)
        # the service reads /proc, /sys and /dev through these folders: empty ones unless a test builds a machine in them
        return NodeService(cfg, presets, executor or FakeExecutor(), AuditLog(cfg.audit_log, archive_dir=cfg.archive_dir),
                           health_probe=health, sleep=lambda s: None, profiles=load_profiles(cfg.profiles_dir, presets, cfg),
                           proc_root=hermetic_machine / "proc", sys_root=hermetic_machine / "sys", dev_root=hermetic_machine / "dev", host_root=hermetic_machine / "host",
                           **({"wol_sender": wol_sender} if wol_sender else {}), **({"http_reader": http_reader} if http_reader else {}), **({"http_poster": http_poster} if http_poster else {}))
    return make
