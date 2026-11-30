"""Parity with the example launch script.

Runs the example launch script (tests/fixtures/example_launch.sh) with a fake `docker` that records its arguments, then checks that the node
builds EXACTLY the same `docker run` command for every model and GPU choice. Presets come from the importer, so the importer is
covered too.
"""
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from ainode import importer
from ainode.audit import AuditLog
from ainode.config import load_config
from ainode.presets import load_presets
from ainode.service import NodeService

from conftest import FakeExecutor, write_config

SCRIPT = Path(__file__).parent / "fixtures" / "example_launch.sh"
FAKE_DOCKER = '#!/usr/bin/env python3\nimport json, os, sys\nopen(os.environ["DOCKER_LOG"], "a").write(json.dumps(sys.argv[1:]) + "\\n")\n'


@pytest.fixture
def world(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    text = SCRIPT.read_text(encoding="utf-8")
    text = re.sub(r"^CARTELLE=\(.*\)", f"CARTELLE=({models})", text, flags=re.M)       # look for model files in the temporary folder
    script = tmp_path / "example_launch.sh"
    script.write_text(text, encoding="utf-8")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "docker").write_text(FAKE_DOCKER)
    (bindir / "docker").chmod(0o755)
    parsed = importer.parse_script(text)
    for preset in parsed["presets"].values():
        (models / preset["file"]).write_bytes(b"")
    presets_dir = tmp_path / "presets"
    importer.write_presets(parsed, presets_dir)
    cfg = load_config(write_config(tmp_path, presets_dir=str(presets_dir), gpus=parsed["gpu_devices"],
                                   container_prefix="node-", publish="all"))              # same names and port publishing as the script
    svc = NodeService(cfg, load_presets(cfg.presets_dir), FakeExecutor(), AuditLog(cfg.audit_log))

    def run_script(model: str, gpu: str, ctx: str | None = None) -> list[str]:
        log = tmp_path / "docker.log"
        log.unlink(missing_ok=True)
        env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "DOCKER_LOG": str(log)}
        if ctx:
            env["CTX"] = ctx
        subprocess.run(["bash", str(script), model, gpu], env=env, check=True, capture_output=True, timeout=30)
        calls = [json.loads(line) for line in log.read_text().splitlines()]
        return next(c for c in calls if c[0] == "run")

    return svc, parsed, run_script


def test_every_model_and_gpu_choice_builds_the_same_command(world):
    svc, parsed, run_script = world
    assert set(parsed["presets"]) == {"alpha", "beta", "gamma", "delta", "epsilon", "zeta"}
    checked = 0
    for model in parsed["presets"]:
        for gpu in ("0", "1", "both"):
            expected = run_script(model, gpu)
            plan = svc.launcher.plan(model, gpu)
            assert list(plan.argv[1:]) == expected, f"{model} on {gpu}"
            checked += 1
    assert checked == 18


def test_context_override_matches_the_ctx_variable(world):
    svc, _, run_script = world
    assert list(svc.launcher.plan("alpha", "0", 65536).argv[1:]) == run_script("alpha", "0", ctx="65536")


def test_imported_values_are_the_ones_in_the_script(world):
    _, parsed, _ = world
    gamma = parsed["presets"]["gamma"]
    assert (gamma["port"], gamma["context"], gamma["cache"]) == (8085, 65536, {"k": "q8_0", "v": "q8_0"})
    assert gamma["gpus"]["both"] == {"context": 131072, "cache": {"k": "f16", "v": "f16"}}
    assert parsed["presets"]["delta"]["args"] == [] and parsed["presets"]["alpha"]["args"][:2] == ["--spec-type", "draft-mtp"]
    assert parsed["gpu_devices"] == {"0": ["/dev/dri/card1", "/dev/dri/renderD128"], "1": ["/dev/dri/card2", "/dev/dri/renderD129"]}
