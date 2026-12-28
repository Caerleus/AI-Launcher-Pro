"""Recipes: built-in, optional machine set-up in two phases (permission level 2).

A recipe is code in this file, never data a client can supply: an id, a description, read-only checks ("what is already done") and a
function that turns validated parameters into an ordered list of steps. Every step is a fixed argument list plus an optional verify command;
no free text from a client ever reaches a command. `plan()` shows the exact commands and returns a `plan_id` and a hash, valid for ten minutes;
`apply` runs exactly that plan: it refuses an unknown, expired or changed plan, stops at the first failed step, never retries, and writes
every step to the audit log.

Recipes without root run their steps through the node's executor: `image_pull`, and the detection part of `amd_gpu_access`.
Recipes that need root (`docker_install`, `docker_group`, `nvidia_container_toolkit`, `wol_enable`, the group step of `amd_gpu_access`) never run
a command as root from here: the node calls ONE program, the root helper `/usr/local/sbin/ainode-recipe <recipe id>` (helper/ainode-recipe in the
checkout, installed by `install.sh --with-recipes`), through a sudo rule that lists the recipe ids. The helper has its own copy of the table below
and cannot import anything from here; tests make sure both give the same commands.
"""
from __future__ import annotations

import hashlib
import json
import getpass
import os
import re
import secrets
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .audit import AuditLog
from .config import HF_REPO, NodeConfig
from .executor import Executor
from . import models as models_mod

HELPER_PATH = "/usr/local/sbin/ainode-recipe"
PLAN_TTL_SECONDS = 600
MAX_PLANS = 50
OUTPUT_TAIL = 1500                      # characters of a step's output kept in the result
_IMAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/:-]{0,127}")


class RecipeError(Exception):
    """The plan cannot be made or run; the message says why. `kind` maps to the door's error: bad | unknown | refused | busy."""

    def __init__(self, message: str, kind: str = "bad"):
        super().__init__(message)
        self.kind = kind


@dataclass(frozen=True)
class Step:
    description: str
    argv: tuple[str, ...]
    verify: tuple[str, ...] | None = None        # a command that must succeed after the step ...
    timeout: float = 120.0
    stdin: str | None = None                     # fixed text given to the command (for example the content of a file `tee` writes)
    expect: tuple[str, ...] = ()                 # ... and whose output (on one line, a space at each end) must contain all of these
    exact_lines: tuple[tuple[str, int], ...] = ()    # ... and in which exactly n lines start with each prefix (a key file with exactly one `pub:` record)

    def as_dict(self, n: int, root: bool = False) -> dict:
        d = {"step": n, "description": self.description, "argv": list(self.argv), "verify": list(self.verify) if self.verify else None}
        if self.stdin is not None:
            d["stdin"] = self.stdin
        if self.expect:
            d["verify_expects"] = list(self.expect)
        if self.exact_lines:
            d["verify_exact_lines"] = [list(x) for x in self.exact_lines]
        if root:
            d["runs_as"] = "root, through the helper " + HELPER_PATH
        return d


@dataclass(frozen=True)
class Draft:
    """What a recipe says about the machine for one set of parameters."""
    steps: tuple[Step, ...] = ()
    already_done: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()                # what is absent and what to do about it (the recipe cannot fix it)
    changes: tuple[str, ...] = ()
    reversible: bool = True
    undo: str | None = None
    after: tuple[str, ...] = ()                  # what the human must do once it has been applied


@dataclass(frozen=True)
class Recipe:
    id: str
    description: str
    params: dict[str, str]                       # parameter name -> what it is (all are required, all are validated)
    draft: Callable[["Context", dict], Draft]
    validate: Callable[["Context", dict], dict]
    root: bool = False                           # its steps run as root, through the helper


@dataclass
class Context:
    config: NodeConfig
    executor: Executor
    proc_root: Path = Path("/proc")
    sys_root: Path = Path("/sys")
    os_release: Path = Path("/etc/os-release")
    helper: str = HELPER_PATH
    user_name: str | None = None                 # the user the node runs as (None: ask the system)
    host_root: Path = Path("/")                  # where "/dev/kfd", "/dev/dri" are looked for (a folder of its own in tests)
    presets: dict = field(default_factory=dict)  # the node's presets: the model folders the owner listed, and which model each one uses
    profiles: dict = field(default_factory=dict) # the node's profiles: a model chosen directly in one is in use too

    def user(self) -> str:
        if self.user_name:
            return self.user_name
        try:
            import pwd                                         # POSIX only; the recipe engine is Linux-only anyway
        except ImportError:
            return getpass.getuser()
        return pwd.getpwuid(os.getuid()).pw_name

    def exists(self, path: str) -> bool:
        return (self.host_root / path.lstrip("/")).exists()

    def ok(self, argv: list[str]) -> bool:
        return self.executor.run(argv).ok


# ── image_pull ────────────────────────────────────────────────────────────────────────────────────
def _image_params(ctx: Context, params: dict) -> dict:
    unknown = sorted(set(params) - {"image"})
    if unknown:
        raise RecipeError(f"image_pull takes only 'image' (got: {', '.join(map(str, unknown))})")
    image = params.get("image")
    if not isinstance(image, str) or not _IMAGE.fullmatch(image):
        raise RecipeError("image_pull needs 'image': an image name such as llama-cpp-rocm63:v2")
    if image not in ctx.config.recipe_images:
        allowed = ", ".join(ctx.config.recipe_images) or "none: the owner has not listed any in recipe_images"
        raise RecipeError(f"image '{image}' is not in this node's recipe_images allow-list (allowed: {allowed})", "refused")
    return {"image": image}


def _image_draft(ctx: Context, p: dict) -> Draft:
    image = p["image"]
    present = ctx.ok(["docker", "image", "inspect", "--format", "{{.Id}}", image])
    return Draft(
        steps=(Step(f"pull the image {image}", ("docker", "pull", image), ("docker", "image", "inspect", "--format", "{{.Id}}", image), timeout=1800.0),),
        already_done=(f"image {image} is already on this machine (pulling again only updates it)",) if present else (),
        changes=(f"downloads {image} into Docker's image store",), reversible=True, undo=f"docker rmi {image}")


# ── model_trash ───────────────────────────────────────────────────────────────────────────────────
def _trash_params(ctx: Context, params: dict) -> dict:
    unknown = sorted(set(params) - {"folder", "file"})
    if unknown:
        raise RecipeError(f"model_trash takes only 'folder' and 'file' (got: {', '.join(map(str, unknown))})")
    folder, file = params.get("folder"), params.get("file")
    if not isinstance(folder, str) or not isinstance(file, str) or not models_mod.MODEL_FILE.fullmatch(file):
        raise RecipeError("model_trash needs 'folder' (one of the model folders of the presets, as node_models shows it) and 'file' (the file name, a .gguf, no directories)")
    found = models_mod.scan(ctx.presets, ctx.profiles)
    row = next((m for m in found["models"] if m["folder"] == folder and m["file"] == file), None)
    if row is None:
        folders = ", ".join(f["path"] for f in found["folders"]) or "none: no preset lists a folder"
        raise RecipeError(f"'{file}' is not a model file in '{folder}' (the folders of the presets: {folders}; see node_models)", "refused")
    if row["used_by"]:
        raise RecipeError(f"'{file}' is used by {', '.join(row['used_by'])}: change or remove that first, this recipe only sets aside a file no preset and no profile uses", "refused")
    return {"folder": folder, "file": file}


def _trash_draft(ctx: Context, p: dict) -> Draft:
    folder, file = p["folder"], p["file"]
    row = next(m for m in models_mod.scan(ctx.presets, ctx.profiles)["models"] if m["folder"] == folder and m["file"] == file)
    names = row.get("files") or [file]
    trash = f"{folder}/{models_mod.TRASH_DIR}"
    clash = [n for n in names if Path(trash, n).exists()]
    if clash:
        return Draft(missing=(f"{trash} already has {', '.join(clash)}: empty it by hand first, the recipe never overwrites",))
    steps = [Step(f"make the folder {trash}", ("mkdir", "-p", trash), ("test", "-d", trash))]
    steps += [Step(f"move {n} into {trash} (the same disk: a rename, nothing is copied)", ("mv", "-n", "--", f"{folder}/{n}", f"{trash}/{n}"), ("test", "!", "-e", f"{folder}/{n}"))
              for n in names]
    return Draft(steps=tuple(steps),
                 changes=(f"moves {', '.join(names)} ({row['size_gb']} GB) into {trash}; nothing is deleted and the space is not freed yet",),
                 reversible=True, undo=" && ".join(f"mv {trash}/{n} {folder}/{n}" for n in names),
                 after=(f"when you are sure, delete {trash} by hand: the node never deletes a file",))


# ── model_copy_ssh ────────────────────────────────────────────────────────────────────────────────
_SHA256 = re.compile(r"[0-9a-f]{64}")
_LISTING = re.compile(r"^[-l][rwxsStT-]{9}\s+([\d,.]+)\s+\d{4}/\d\d/\d\d\s+\d\d:\d\d:\d\d\s+(.+)$")


def ssh_command(src) -> str:
    """The text rsync -e runs: the owner's key and pinned host key only, never a question, never a password, never a new host key accepted on its own."""
    return (f"ssh -i {src.key_file} -o BatchMode=yes -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile={src.known_hosts_file} "
            f"-o ConnectTimeout=15 -o ServerAliveInterval=30 -p {src.port}")


def parse_listing(text: str, name: str) -> int | None:
    """The size in bytes of `name` in the output of `rsync --list-only` for one file; None when it is not there as a regular file."""
    for line in text.splitlines():
        m = _LISTING.match(line.strip())
        if m and m.group(2) == name and line.lstrip().startswith("-"):
            try:
                return int(m.group(1).replace(",", "").replace(".", ""))
            except ValueError:
                return None
    return None


def _ssh_params(ctx: Context, params: dict) -> dict:
    unknown = sorted(set(params) - {"source", "folder", "file", "sha256"})
    if unknown:
        raise RecipeError(f"model_copy_ssh takes only 'source', 'folder', 'file' and the optional 'sha256' (got: {', '.join(map(str, unknown))})")
    source, folder, file, sha = params.get("source"), params.get("folder"), params.get("file"), params.get("sha256") or ""
    if not all(isinstance(x, str) for x in (source, folder, file, sha)) or not models_mod.MODEL_FILE.fullmatch(file or ""):
        raise RecipeError("model_copy_ssh needs 'source' (a name from this node's ssh_sources), 'folder' (one of the model folders of the presets, as node_models shows it) "
                          "and 'file' (the .gguf file name on the other machine, no directories); 'sha256' is optional")
    if sha and not _SHA256.fullmatch(sha):
        raise RecipeError("sha256 must be 64 lowercase hexadecimal characters (the hash on the model's page)")
    if not any(s.name == source for s in ctx.config.ssh_sources):
        allowed = ", ".join(s.name for s in ctx.config.ssh_sources) or "none: the owner has not listed any in ssh_sources"
        raise RecipeError(f"'{source}' is not in this node's ssh_sources (allowed: {allowed})", "refused")
    if models_mod.folder_of(ctx.presets, folder) is None:
        folders = ", ".join(f["path"] for f in models_mod.scan(ctx.presets)["folders"]) or "none: no preset lists a folder"
        raise RecipeError(f"'{folder}' is not a model folder of the presets (the folders: {folders}; see node_models)", "refused")
    return {"source": source, "folder": folder, "file": file, "sha256": sha}


def _ssh_draft(ctx: Context, p: dict) -> Draft:
    src = next(s for s in ctx.config.ssh_sources if s.name == p["source"])
    folder, file, sha = p["folder"], p["file"], p["sha256"]
    final, part = Path(folder) / file, Path(folder) / (file + models_mod.PART_SUFFIX)
    remote = f"{src.user}@{src.address}:{src.remote_dir.rstrip('/')}/{file}"
    missing, done = [], []
    if final.exists():
        return Draft(missing=(f"{final} already exists: the recipe never overwrites a model file",))
    for what, path in (("the ssh key", src.key_file), ("the file of pinned host keys", src.known_hosts_file)):
        if not path.is_file():
            missing.append(f"{what} of '{src.name}' ({path}) does not exist: the owner makes it; the node never creates a key")
    for tool in ("rsync", "ssh"):
        if not ctx.ok([tool, "-V" if tool == "ssh" else "--version"]):
            missing.append(f"{tool} is not installed on this machine")
    if missing:
        return Draft(missing=tuple(missing))
    listing = ctx.executor.run(["rsync", "--list-only", "-e", ssh_command(src), remote], timeout=60.0)
    size = parse_listing(listing.stdout, file) if listing.ok else None
    if size is None:
        why = (listing.stderr.strip().splitlines() or [f"exit code {listing.returncode}"])[-1] if not listing.ok else f"'{file}' is not a regular file in {src.remote_dir} there"
        return Draft(missing=(f"cannot read {file} on '{src.name}' ({src.user}@{src.address}): {why}",))
    have = part.stat().st_size if part.is_file() else 0
    if have > size:
        return Draft(missing=(f"{part} is larger ({have} bytes) than the file on '{src.name}' ({size} bytes): it is not a part of this file; set it aside by hand",))
    if have:
        done.append(f"{part.name} already holds {have} of {size} bytes: the transfer continues from there")
    try:
        free = shutil.disk_usage(folder).free
    except OSError:
        return Draft(missing=(f"cannot read the free space of {folder}",))
    if free < size - have:
        return Draft(missing=(f"not enough free space in {folder}: {size - have} bytes are still needed, {free} are free",))
    steps = [Step(f"copy {file} ({size} bytes) from {src.user}@{src.address} into {part.name} (rsync over ssh, resumable; rsync checks the whole file when it ends)",
                  ("rsync", "-t", "--partial", "--inplace", "--no-motd", "--chmod=F644", "-e", ssh_command(src), remote, str(part)),
                  ("stat", "-c", "%s", str(part)), timeout=12 * 3600.0, expect=(f" {size} ",))]
    if sha:
        steps.append(Step("check the SHA-256 of the copy against the one you gave", ("sh", "-c", 'printf "%s  %s\\n" "$0" "$1" | sha256sum --check --status', sha, str(part)), timeout=3 * 3600.0))
    steps.append(Step(f"rename {part.name} to {file} (only now does the model exist under its name; an existing file is never replaced)", ("mv", "-n", "--", str(part), str(final)),
                      ("test", "-f", str(final))))
    return Draft(steps=tuple(steps), already_done=tuple(done),
                 changes=(f"copies {file} ({round(size / 1e9, 2)} GB) from {src.user}@{src.address} into {folder}; nothing on the other machine is changed",
                          "the transfer can be stopped and planned again: it continues from the .part file",
                          "integrity: rsync verifies the whole file at the end of the transfer" + ("; the SHA-256 you gave is checked too" if sha else "; give 'sha256' to also check it against the model's page")),
                 reversible=True, undo=f"model_trash(folder='{folder}', file='{file}') sets it aside again; the owner deletes _to_delete by hand",
                 after=(f"write a preset that uses {file}, or run model_checksum to see its SHA-256",))


# ── model_pull ────────────────────────────────────────────────────────────────────────────────────
HUB = "https://huggingface.co"
_COMMIT = re.compile(r"[0-9a-f]{40}")


def _pull_params(ctx: Context, params: dict) -> dict:
    unknown = sorted(set(params) - {"repo", "folder", "file"})
    if unknown:
        raise RecipeError(f"model_pull takes only 'repo', 'folder' and 'file' (got: {', '.join(map(str, unknown))})")
    repo, folder, file = params.get("repo"), params.get("folder"), params.get("file")
    if not all(isinstance(x, str) for x in (repo, folder, file)) or not HF_REPO.fullmatch(repo or "") or not models_mod.MODEL_FILE.fullmatch(file or ""):
        raise RecipeError("model_pull needs 'repo' (a Hugging Face repo written owner/name), 'folder' (one of the model folders of the presets, as node_models shows it) "
                          "and 'file' (the .gguf file name at the top of that repo, no directories)")
    if repo not in ctx.config.hf_repos:
        allowed = ", ".join(ctx.config.hf_repos) or "none: the owner has not listed any in hf_repos"
        raise RecipeError(f"repo '{repo}' is not in this node's hf_repos allow-list (allowed: {allowed})", "refused")
    if models_mod.folder_of(ctx.presets, folder) is None:
        folders = ", ".join(f["path"] for f in models_mod.scan(ctx.presets)["folders"]) or "none: no preset lists a folder"
        raise RecipeError(f"'{folder}' is not a model folder of the presets (the folders: {folders}; see node_models)", "refused")
    return {"repo": repo, "folder": folder, "file": file}


def _pull_draft(ctx: Context, p: dict) -> Draft:
    repo, folder, file = p["repo"], p["folder"], p["file"]
    final = Path(folder) / file
    if final.exists():
        return Draft(missing=(f"{final} already exists: the recipe never overwrites a model file",))
    missing, cfg = [], []
    if not ctx.ok(["curl", "--version"]):
        missing.append("curl is not installed on this machine")
    token = ctx.config.hf_token_file
    if token is not None:
        if not token.is_file():
            missing.append(f"hf_token_file ({token}) does not exist: the owner writes it (a curl config file with one line: header = \"Authorization: Bearer hf_...\"), mode 600")
        elif token.stat().st_mode & 0o077:
            missing.append(f"hf_token_file ({token}) can be read by other users: chmod 600 it")
        else:
            cfg = ["--config", str(token)]
    if missing:
        return Draft(missing=tuple(missing))
    reach = f"if this node cannot reach {HUB}, get the file another way: model_copy_ssh from another machine, or copy it by hand and check it with model_checksum"
    info = ctx.executor.run(["curl", "-fsS", "-m", "30", *cfg, f"{HUB}/api/models/{repo}?blobs=true"], timeout=45.0)
    if not info.ok:
        why = (info.stderr.strip().splitlines() or [f"exit code {info.returncode}"])[-1]
        return Draft(missing=(f"cannot read the repo '{repo}' on the Hub: {why} ({reach}; a restricted repo also needs hf_token_file)",))
    try:
        data = json.loads(info.stdout)
        commit = data["sha"]
        sib = next((s for s in data.get("siblings", []) if s.get("rfilename") == file), None)
    except (ValueError, KeyError, TypeError, AttributeError):
        return Draft(missing=(f"the Hub's answer for '{repo}' was not what was expected ({reach})",))
    if not isinstance(commit, str) or not _COMMIT.fullmatch(commit):
        return Draft(missing=(f"the Hub gave no commit for '{repo}': the file cannot be pinned, so nothing is downloaded",))
    if sib is None:
        return Draft(missing=(f"'{file}' is not a file at the top of '{repo}' (this recipe takes a file name, not a path inside a folder of the repo)",))
    lfs = sib.get("lfs") if isinstance(sib.get("lfs"), dict) else {}
    sha, size = lfs.get("sha256"), lfs.get("size", sib.get("size"))
    if not isinstance(sha, str) or not _SHA256.fullmatch(sha) or isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        return Draft(missing=(f"the Hub gives no SHA-256 or no size for '{file}': this recipe never downloads a file it cannot check",))
    return _download_draft(folder, file, size, sha, ["curl", "-fL", "--retry", "3", "--retry-delay", "10", "--connect-timeout", "20", "-C", "-", *cfg], f"{HUB}/{repo}/resolve/{commit}/{file}",
                           f"{repo} at commit {commit[:12]}", "the Hub", (f"downloads {file} ({round(size / 1e9, 2)} GB) from {HUB}/{repo} into {folder}; the commit {commit} is pinned, so the file cannot change under the plan",))


def _download_draft(folder: str, file: str, size: int, sha: str, curl: list[str], url: str, source: str, who: str, changes: tuple[str, ...]) -> Draft:
    """The part every download shares (Hugging Face, a neighbour's door): into `<file>.part`, resumable, the whole file's SHA-256 checked, renamed last, never overwriting."""
    final, part = Path(folder) / file, Path(folder) / (file + models_mod.PART_SUFFIX)
    have = part.stat().st_size if part.is_file() else 0
    if have > size:
        return Draft(missing=(f"{part} is larger ({have} bytes) than {file} on {who} ({size} bytes): it is not a part of this file; set it aside by hand",))
    try:
        free = shutil.disk_usage(folder).free
    except OSError:
        return Draft(missing=(f"cannot read the free space of {folder}",))
    if free < size - have:
        return Draft(missing=(f"not enough free space in {folder}: {size - have} bytes are still needed, {free} are free",))
    steps, done = [], []
    if have:
        done.append(f"{part.name} already holds {have} of {size} bytes" + (": the download is complete, only the check and the rename are left" if have == size else ": the download continues from there"))
    if have < size:
        steps.append(Step(f"download {file} ({size} bytes) from {source} into {part.name} (curl, resumable)", (*curl, "-o", str(part), url),
                          ("stat", "-c", "%s", str(part)), timeout=12 * 3600.0, expect=(f" {size} ",)))
    steps.append(Step(f"check the SHA-256 of the download against the one {who} states ({sha[:12]}...)", ("sh", "-c", 'printf "%s  %s\\n" "$0" "$1" | sha256sum --check --status', sha, str(part)),
                      timeout=3 * 3600.0))
    steps.append(Step(f"rename {part.name} to {file} (only now does the model exist under its name; an existing file is never replaced)", ("mv", "-n", "--", str(part), str(final)),
                      ("test", "-f", str(final))))
    return Draft(steps=tuple(steps), already_done=tuple(done),
                 changes=(*changes, "the download can be stopped and planned again: it continues from the .part file", f"integrity: the SHA-256 {who} states ({sha}) is checked before the rename"),
                 reversible=True, undo=f"model_trash(folder='{folder}', file='{file}') sets it aside again; the owner deletes _to_delete by hand",
                 after=(f"write a preset that uses {file}",))


# ── model_copy (the neighbour node's own door) ─────────────────────────────────────────────────────
def _copy_params(ctx: Context, params: dict) -> dict:
    unknown = sorted(set(params) - {"peer", "folder", "file"})
    if unknown:
        raise RecipeError(f"model_copy takes only 'peer', 'folder' and 'file' (got: {', '.join(map(str, unknown))})")
    peer, folder, file = params.get("peer"), params.get("folder"), params.get("file")
    if not all(isinstance(x, str) for x in (peer, folder, file)) or not models_mod.MODEL_FILE.fullmatch(file or ""):
        raise RecipeError("model_copy needs 'peer' (a name from this node's share_peers), 'folder' (one of the model folders of the presets, as node_models shows it) "
                          "and 'file' (the .gguf file name on the other node, as its share listing shows it)")
    if not any(x.name == peer for x in ctx.config.share_peers):
        allowed = ", ".join(x.name for x in ctx.config.share_peers) or "none: the owner has not listed any in share_peers"
        raise RecipeError(f"'{peer}' is not in this node's share_peers (allowed: {allowed})", "refused")
    if models_mod.folder_of(ctx.presets, folder) is None:
        folders = ", ".join(f["path"] for f in models_mod.scan(ctx.presets)["folders"]) or "none: no preset lists a folder"
        raise RecipeError(f"'{folder}' is not a model folder of the presets (the folders: {folders}; see node_models)", "refused")
    return {"peer": peer, "folder": folder, "file": file}


def _copy_draft(ctx: Context, p: dict) -> Draft:
    peer = next(x for x in ctx.config.share_peers if x.name == p["peer"])
    folder, file = p["folder"], p["file"]
    final = Path(folder) / file
    if final.exists():
        return Draft(missing=(f"{final} already exists: the recipe never overwrites a model file",))
    missing = []
    if not ctx.ok(["curl", "--version"]):
        missing.append("curl is not installed on this machine")
    if not peer.token_file.is_file():
        missing.append(f"the token file of '{peer.name}' ({peer.token_file}) does not exist: the owner writes it, a curl config file (mode 600) with one line: "
                       "header = \"Authorization: Bearer <the share token of that node>\" (ainode token --write config.yaml --share, on that node)")
    elif peer.token_file.stat().st_mode & 0o077:
        missing.append(f"the token file of '{peer.name}' ({peer.token_file}) can be read by other users: chmod 600 it")
    if missing:
        return Draft(missing=tuple(missing))
    base = f"{'https' if peer.tls else 'http'}://{peer.address if ':' not in peer.address else '[' + peer.address + ']'}:{peer.port}"
    cfg = ["--config", str(peer.token_file)]
    info = ctx.executor.run(["curl", "-fsS", "-m", "30", *cfg, f"{base}/share/models"], timeout=45.0)
    other = "the other node needs model_share: true and its share token, or use model_copy_ssh, model_pull, or copy the file by hand and check it with model_checksum"
    if not info.ok:
        why = (info.stderr.strip().splitlines() or [f"exit code {info.returncode}"])[-1]
        return Draft(missing=(f"cannot read the share listing of '{peer.name}' ({base}): {why} ({other})",))
    try:
        row = next((f for f in json.loads(info.stdout)["files"] if f.get("file") == file), None)
    except (ValueError, KeyError, TypeError, AttributeError):
        return Draft(missing=(f"'{peer.name}' did not answer with a share listing ({other})",))
    if row is None:
        return Draft(missing=(f"'{file}' is not among the files '{peer.name}' shares (see its node_models; the door offers the .gguf files directly inside its preset folders)",))
    size, sha = row.get("size_bytes"), row.get("sha256")
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        return Draft(missing=(f"'{peer.name}' gave no size for '{file}'",))
    if not isinstance(sha, str) or not _SHA256.fullmatch(sha):
        return Draft(missing=(f"'{peer.name}' has not hashed '{file}' yet, and this recipe never copies a file it cannot check: run model_checksum for it on '{peer.name}' (the result is kept), then plan again",))
    return _download_draft(folder, file, size, sha, ["curl", "-fL", "--retry", "3", "--retry-delay", "10", "--connect-timeout", "20", "-C", "-", *cfg], f"{base}/share/models/{file}",
                           f"node '{peer.name}' ({peer.address})", f"'{peer.name}'", (f"copies {file} ({round(size / 1e9, 2)} GB) from the node '{peer.name}' ({base}) into {folder}; nothing on the other node is changed",))


# ── amd_gpu_access (detection only) ───────────────────────────────────────────────────────────────
def _no_params(name: str) -> Callable[[Context, dict], dict]:
    def check(ctx: Context, params: dict) -> dict:
        if params:
            raise RecipeError(f"{name} takes no parameters (got: {', '.join(map(str, params))})")
        return {}
    return check


def _amd_draft(ctx: Context, p: dict) -> Draft:
    done, missing, groups_missing = [], [], False
    try:
        modules = (ctx.proc_root / "modules").read_text()
    except OSError:
        modules = None
    if modules is None:
        missing.append("could not read /proc/modules: it is not known whether the amdgpu kernel driver is loaded")
    elif re.search(r"^amdgpu\s", modules, re.M):
        done.append("the amdgpu kernel driver is loaded")
    else:
        missing.append("the amdgpu kernel driver is not loaded: install the kernel / ROCm packages of your distribution (see AMD's ROCm install guide) and reboot. "
                       "This recipe never installs drivers or kernels")
    if ctx.exists("/dev/kfd"):
        done.append("/dev/kfd exists (the ROCm compute interface)")
    else:
        missing.append("/dev/kfd does not exist: the ROCm host driver (amdgpu with KFD) is missing or too old; install ROCm's driver packages for your distribution")
    dri = ctx.host_root / "dev" / "dri"
    render = sorted("/dev/dri/" + p.name for p in dri.glob("renderD*")) if dri.is_dir() else []
    if render:
        done.append(f"render nodes present: {', '.join(render)}")
    else:
        missing.append("no /dev/dri/renderD* device: no GPU is exposed to this machine")
    groups = ctx.executor.run(["id", "-nG"])
    have = set(groups.stdout.split()) if groups.ok else set()
    user = ctx.executor.run(["id", "-un"]).stdout.strip() if groups.ok else ""
    if not groups.ok:
        missing.append("could not read the groups of the node's user (id -nG failed)")
    elif {"video", "render"} <= have:
        done.append(f"the node's user ({user}) is in the groups video and render")
    else:
        absent = sorted({"video", "render"} - have)
        missing.append(f"the node's user ({user}) is not in the group(s) {', '.join(absent)}: the steps below add {user} to video and render (then restart the service); "
                       f"by hand: sudo usermod -aG video,render {user}")
        groups_missing = True
    if ctx.config.unread(ctx.sys_root):
        smi = None
        done.append("rocm-smi not run: it would read the card named in gpu_no_read")
    else:
        smi = ctx.executor.run(["rocm-smi", "--showid"])
    if smi is None:
        pass
    elif smi.ok:
        done.append("rocm-smi runs")
    else:
        missing.append("rocm-smi does not run: ROCm's tools are not installed (the node can still start models, but it cannot read the card's memory)")
    if groups_missing:                                                  # the one thing this recipe can fix, as root through the helper
        not_ready = root_not_ready(ctx, "amd_gpu_access")
        if not_ready:
            missing.append(not_ready)
        else:
            return Draft(steps=tuple(root_amd_gpu_access(NodeFacts(ctx))), already_done=tuple(done), missing=tuple(missing),
                         changes=(f"adds {ctx.user()} to the groups video and render",), reversible=True, undo=f"sudo gpasswd -d {ctx.user()} video; sudo gpasswd -d {ctx.user()} render",
                         after=("restart the ainode service (sudo systemctl restart ainode): a running process does not get new groups",))
    return Draft(already_done=tuple(done), missing=tuple(missing), changes=(), reversible=True)


# ── recipes that need root: the same table as helper/ainode-recipe ────────────────────────────────
ONE_KEY = (("pub:", 1),)      # exactly one public key in the key file (one `pub:` line of gpg --show-keys --with-colons)
DOCKER_KEY_FPR = "9DC858229FC7DD38854AE2D88D81803C0EBFCD88"
NVIDIA_KEY_FPR = "C95B321B61E88C1809C4F759DDCAE044F796ECB0"
APT = "/usr/bin/apt-get"
_USER = re.compile(r"^[a-z_][a-z0-9_-]{0,31}$")
_IFACE = re.compile(r"^[a-z][a-z0-9]{0,14}$")


class Refusal(Exception):
    """This recipe cannot work on this machine; the message says why."""


def parse_os_release(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, _, value = line.partition("=")
            out[key.strip()] = value.strip().strip('"').strip("'")
    return out


def wired_interfaces(sys_root: Path | str = "/sys") -> list[str]:
    """Physical wired ethernet interfaces: a device behind them, not wireless, the Ethernet type (1)."""
    base = Path(sys_root) / "class/net"
    try:
        names = sorted(p.name for p in base.iterdir())
    except OSError:
        return []
    out = []
    for name in names:
        d = base / name
        if not _IFACE.match(name) or name == "lo" or name.startswith("ww") or not (d / "device").exists() or (d / "wireless").exists() or (d / "phy80211").exists():
            continue
        try:
            if (d / "type").read_text().strip() != "1":
                continue
        except OSError:
            continue
        out.append(name)
    return out


class NodeFacts:
    """The same facts the helper reads, read here without root (the helper reads them again when it runs)."""

    def __init__(self, ctx: Context):
        self.ctx = ctx

    def os_release(self) -> dict:
        try:
            return parse_os_release(self.ctx.os_release.read_text())
        except OSError:
            raise Refusal("cannot read /etc/os-release: the distribution is unknown") from None

    def arch(self) -> str:
        r = self.ctx.executor.run(["/usr/bin/dpkg", "--print-architecture"])
        if not r.ok:
            raise Refusal("cannot ask dpkg for the architecture: this recipe is for Debian and Ubuntu only")
        return r.stdout.strip()

    def user(self) -> str:
        name = self.ctx.user()
        if not _USER.match(name) or name == "root":
            raise Refusal(f"the node runs as '{name}': recipes act for a normal, unprivileged user only")
        return name

    def interfaces(self) -> list[str]:
        """The wired interfaces that support Wake-on-LAN. ethtool shows that to root only, so the node asks the root helper (`--wol-interfaces`)."""
        candidates = wired_interfaces(self.ctx.sys_root)
        if not candidates:
            return []
        r = self.ctx.executor.run(["sudo", "-n", self.ctx.helper, "--wol-interfaces"])
        event = None
        for line in r.stdout.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
        if not r.ok or not isinstance(event, dict) or event.get("event") != "wol_interfaces" or not isinstance(event.get("interfaces"), list):
            why = (r.stderr.strip().splitlines() or [f"exit code {r.returncode}"])[-1]
            raise Refusal(f"could not ask the root helper which interface supports Wake-on-LAN: {why}")
        return [n for n in candidates if n in event["interfaces"]]


def _docker_repo(facts) -> tuple[str, str, str]:
    osr = facts.os_release()
    distro = osr.get("ID", "")
    if distro not in ("debian", "ubuntu"):
        raise Refusal(f"docker_install supports Debian and Ubuntu only (this is '{distro or 'unknown'}'); install Docker by hand from https://docs.docker.com/engine/install/")
    codename = osr.get("UBUNTU_CODENAME") or osr.get("VERSION_CODENAME") or ""
    if not re.fullmatch(r"[a-z]{3,20}", codename):
        raise Refusal("the distribution release name (VERSION_CODENAME) is missing from /etc/os-release")
    arch = facts.arch()
    if arch not in ("amd64", "arm64"):
        raise Refusal(f"docker_install supports amd64 and arm64 only (this is '{arch}')")
    return distro, codename, arch


def root_docker_install(facts) -> list[Step]:
    distro, codename, arch = _docker_repo(facts)
    sources = ("Types: deb\n"
               f"URIs: https://download.docker.com/linux/{distro}\n"
               f"Suites: {codename}\n"
               "Components: stable\n"
               f"Architectures: {arch}\n"
               "Signed-By: /etc/apt/keyrings/docker.asc\n")
    return [
        Step("refresh the package lists", (APT, "update"), timeout=900),
        Step("install the tools needed to fetch the repository key", (APT, "install", "-y", "--no-remove", "ca-certificates", "curl", "gnupg"), timeout=1800),
        Step("create /etc/apt/keyrings", ("/usr/bin/install", "-m", "0755", "-d", "/etc/apt/keyrings")),
        Step("download Docker's repository key (https) and check its fingerprint",
             ("/usr/bin/curl", "-fsSL", "--proto", "=https", "--tlsv1.2", f"https://download.docker.com/linux/{distro}/gpg", "-o", "/etc/apt/keyrings/docker.asc"),
             ("/usr/bin/gpg", "--show-keys", "--with-colons", "/etc/apt/keyrings/docker.asc"), 120.0, expect=(DOCKER_KEY_FPR,), exact_lines=ONE_KEY),
        Step("make the key readable by apt", ("/usr/bin/chmod", "a+r", "/etc/apt/keyrings/docker.asc")),
        Step(f"add Docker's official {distro} repository ({codename}, {arch})", ("/usr/bin/tee", "/etc/apt/sources.list.d/docker.sources"), stdin=sources),
        Step("refresh the package lists again", (APT, "update"), timeout=900),
        Step("install Docker Engine", (APT, "install", "-y", "--no-remove", "docker-ce", "docker-ce-cli", "containerd.io", "docker-buildx-plugin", "docker-compose-plugin"),
             ("/usr/bin/docker", "--version"), 1800.0, expect=("Docker version",)),
        Step("start Docker now and at every boot", ("/usr/bin/systemctl", "enable", "--now", "docker.service"),
             ("/usr/bin/systemctl", "is-active", "docker.service"), expect=(" active ",)),
    ]


def root_docker_group(facts) -> list[Step]:
    user = facts.user()
    return [Step(f"add {user} to the docker group", ("/usr/sbin/usermod", "-aG", "docker", user), ("/usr/bin/id", "-nG", user), expect=(" docker ",))]


def root_nvidia_container_toolkit(facts) -> list[Step]:
    sources = ("Types: deb\n"
               "URIs: https://nvidia.github.io/libnvidia-container/stable/deb/$(ARCH)\n"
               "Suites: /\n"
               "Signed-By: /usr/share/keyrings/nvidia-container-toolkit.asc\n")
    return [
        Step("refresh the package lists", (APT, "update"), timeout=900),
        Step("install the tools needed to fetch the repository key", (APT, "install", "-y", "--no-remove", "ca-certificates", "curl", "gnupg"), timeout=1800),
        Step("create /usr/share/keyrings", ("/usr/bin/install", "-m", "0755", "-d", "/usr/share/keyrings")),
        Step("download NVIDIA's repository key (https) and check its fingerprint",
             ("/usr/bin/curl", "-fsSL", "--proto", "=https", "--tlsv1.2", "https://nvidia.github.io/libnvidia-container/gpgkey", "-o", "/usr/share/keyrings/nvidia-container-toolkit.asc"),
             ("/usr/bin/gpg", "--show-keys", "--with-colons", "/usr/share/keyrings/nvidia-container-toolkit.asc"), 120.0, expect=(NVIDIA_KEY_FPR,), exact_lines=ONE_KEY),
        Step("make the key readable by apt", ("/usr/bin/chmod", "a+r", "/usr/share/keyrings/nvidia-container-toolkit.asc")),
        Step("add NVIDIA's container toolkit repository", ("/usr/bin/tee", "/etc/apt/sources.list.d/nvidia-container-toolkit.sources"), stdin=sources),
        Step("refresh the package lists again", (APT, "update"), timeout=900),
        Step("install nvidia-container-toolkit", (APT, "install", "-y", "--no-remove", "nvidia-container-toolkit"),
             ("/usr/bin/nvidia-ctk", "--version"), 1800.0, expect=("version",)),
        Step("register the nvidia runtime in Docker's configuration", ("/usr/bin/nvidia-ctk", "runtime", "configure", "--runtime=docker")),
        Step("restart Docker (running containers stop)", ("/usr/bin/systemctl", "restart", "docker.service"),
             ("/usr/bin/systemctl", "is-active", "docker.service"), 300.0, expect=(" active ",)),
        Step("create /etc/cdi", ("/usr/bin/install", "-m", "0755", "-d", "/etc/cdi")),
        Step("write the CDI specification for the installed NVIDIA driver", ("/usr/bin/nvidia-ctk", "cdi", "generate", "--output=/etc/cdi/nvidia.yaml"),
             ("/usr/bin/test", "-s", "/etc/cdi/nvidia.yaml")),
    ]


def root_amd_gpu_access(facts) -> list[Step]:
    user = facts.user()
    return [Step(f"add {user} to the groups video and render", ("/usr/sbin/usermod", "-aG", "video,render", user),
                 ("/usr/bin/id", "-nG", user), expect=(" video ", " render "))]


WOL_UNIT = ("[Unit]\n"
            "Description=Enable Wake-on-LAN (magic packet) on %i\n"
            "After=network.target\n"
            "\n"
            "[Service]\n"
            "Type=oneshot\n"
            "ExecStart=/usr/sbin/ethtool -s %i wol g\n"
            "\n"
            "[Install]\n"
            "WantedBy=multi-user.target\n")


def root_wol_enable(facts) -> list[Step]:
    interfaces = facts.interfaces()
    if not interfaces:
        raise Refusal("no wired network interface that supports Wake-on-LAN (a magic packet, `g` in `Supports Wake-on`) was found; "
                      "cellular modems (wwan0) and wireless cards are never offered")
    steps = [Step("write the unit that turns Wake-on-LAN on at every boot", ("/usr/bin/tee", "/etc/systemd/system/ainode-wol@.service"), stdin=WOL_UNIT),
             Step("reload systemd", ("/usr/bin/systemctl", "daemon-reload"))]
    for name in interfaces:
        steps.append(Step(f"enable Wake-on-LAN on {name} now and at every boot", ("/usr/bin/systemctl", "enable", "--now", f"ainode-wol@{name}.service"),
                          ("/usr/sbin/ethtool", name), expect=("Wake-on: g ",)))
    return steps


ROOT_STEPS: dict[str, Callable] = {"docker_install": root_docker_install, "docker_group": root_docker_group,
                                   "nvidia_container_toolkit": root_nvidia_container_toolkit, "amd_gpu_access": root_amd_gpu_access, "wol_enable": root_wol_enable}


def helper_problems(path: str = HELPER_PATH, owner_uid: int = 0, stop_at: str = "/") -> list[str]:
    """Why the root helper should not be trusted (empty list = it is installed the way the helper itself demands)."""
    p = Path(path)
    if not p.is_file():
        return [f"the root helper {path} is not installed (run install.sh --with-recipes)"]
    problems, current, stop = [], p.resolve(), Path(stop_at).resolve()
    while True:
        st = current.stat()
        if st.st_uid != owner_uid:
            problems.append(f"{current} is not owned by root")
        if st.st_mode & 0o022:
            problems.append(f"{current} is writable by its group or by others")
        if current == stop or current == current.parent:
            return problems
        current = current.parent


def root_not_ready(ctx: Context, recipe_id: str) -> str | None:
    """None when the node may call the helper for this recipe, else why not."""
    problems = helper_problems(ctx.helper)
    if problems:
        return "; ".join(problems)
    for argument in (recipe_id, *(("--wol-interfaces",) if recipe_id == "wol_enable" else ())):
        if not ctx.executor.run(["sudo", "-n", "-l", ctx.helper, argument]).ok:
            return f"sudo does not allow this user to run '{ctx.helper} {argument}' (install.sh --with-recipes writes that rule)"
    return None


def _root_draft(recipe_id: str, state: Callable, changes: tuple[str, ...], after: tuple[str, ...] = (), undo: str | None = None) -> Callable[[Context, dict], Draft]:
    """A draft for a recipe whose steps run through the helper. `state(ctx)` looks at the machine (read-only commands) and returns
    (already_done, notes, blockers, finished): blockers or `finished` mean there is nothing to apply; notes are shown with the steps."""
    def draft(ctx: Context, params: dict) -> Draft:
        done, notes, blockers, finished = state(ctx)
        if blockers:
            return Draft(already_done=done, missing=notes + blockers)
        if finished:
            return Draft(already_done=done, missing=notes)
        try:
            steps = ROOT_STEPS[recipe_id](NodeFacts(ctx))
        except Refusal as e:
            return Draft(already_done=done, missing=notes + (str(e),))
        not_ready = root_not_ready(ctx, recipe_id)
        if not_ready:
            return Draft(already_done=done, missing=notes + (not_ready,))
        return Draft(steps=tuple(steps), already_done=done, missing=notes, changes=changes, reversible=bool(undo), undo=undo, after=after)
    return draft


def _docker_works(ctx: Context) -> bool:
    return ctx.executor.run(["docker", "--version"]).ok


def _in_groups(ctx: Context, *groups: str) -> bool:
    r = ctx.executor.run(["id", "-nG", ctx.user()])
    return r.ok and set(groups) <= set(r.stdout.split())


def _state_docker_install(ctx: Context):
    if _docker_works(ctx):
        return (("Docker is already installed",), (), (), True)
    conflicts = [p for p in ("docker.io", "docker-doc", "docker-compose", "docker-compose-v2", "podman-docker", "containerd", "runc")
                 if ctx.executor.run(["dpkg-query", "-W", "-f", "${Status}", p]).stdout.startswith("install ok installed")]
    if conflicts:
        return ((), (), (f"the distribution's package(s) {', '.join(conflicts)} are installed and conflict with Docker's own: remove them first "
                         f"(sudo apt-get remove {' '.join(conflicts)}); this recipe never removes software",), False)
    return ((), (), (), False)


def _state_docker_group(ctx: Context):
    if not ctx.executor.run(["getent", "group", "docker"]).ok:
        return ((), (), ("there is no 'docker' group: Docker is not installed (run the recipe docker_install first)",), False)
    if _in_groups(ctx, "docker"):
        return ((f"{ctx.user()} is already in the docker group",), (), (), True)
    return ((), (), (), False)


def _state_nvidia(ctx: Context):
    if not _docker_works(ctx):
        return ((), (), ("Docker is not installed (run the recipe docker_install first)",), False)
    if ctx.executor.run(["nvidia-ctk", "--version"]).ok:
        return (("nvidia-container-toolkit is already installed",), (), (), True)
    notes = ()
    if not ctx.executor.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"]).ok:
        notes = ("nvidia-smi does not run: the NVIDIA driver is not installed or not loaded. This recipe never installs drivers; "
                 "its last step (the CDI specification) needs the driver and will fail without it",)
    return ((), notes, (), False)


def _state_wol(ctx: Context):
    not_ready = root_not_ready(ctx, "wol_enable")                 # say that first: nothing below works without the helper
    if not_ready:
        return ((), (), (not_ready,), False)
    try:
        interfaces = NodeFacts(ctx).interfaces()
    except Refusal as e:
        return ((), (), (str(e),), False)
    enabled = [i for i in interfaces if ctx.executor.run(["systemctl", "is-enabled", f"ainode-wol@{i}.service"]).ok]
    return (tuple(f"Wake-on-LAN is already set up on {i}" for i in enabled), (), (), bool(interfaces) and len(enabled) == len(interfaces))



RECIPES: dict[str, Recipe] = {
    "image_pull": Recipe("image_pull", "Download a Docker image that the owner listed in recipe_images (docker pull).",
                         {"image": "an image name from this node's recipe_images allow-list"}, _image_draft, _image_params),
    "model_trash": Recipe("model_trash", "Set aside a model file that no preset and no profile uses: it is MOVED into a _to_delete folder inside the same model folder (a rename, nothing is copied or deleted). "
                          "The owner deletes that folder by hand when sure.",
                          {"folder": "one of the model folders of the presets (as node_models shows it)", "file": "the name of a .gguf file in it that no preset and no profile uses"}, _trash_draft, _trash_params),
    "model_copy_ssh": Recipe("model_copy_ssh", "Copy a model file into one of the model folders from a machine the owner listed in ssh_sources (rsync over ssh with the owner's key and pinned host key). "
                             "It is written as <name>.gguf.part, checked, and renamed only at the end; an existing file is never overwritten; a stopped copy continues.",
                             {"source": "a name from this node's ssh_sources", "folder": "one of the model folders of the presets (as node_models shows it)",
                              "file": "the .gguf file name on the other machine (in the source's remote_dir)", "sha256": "optional: the SHA-256 from the model's page, checked after the copy"},
                             _ssh_draft, _ssh_params),
    "model_pull": Recipe("model_pull", "Download a model file from a Hugging Face repo the owner listed in hf_repos into one of the model folders (curl). The Hub's commit is pinned, the file is written as "
                         "<name>.gguf.part, checked against the SHA-256 the Hub states, and renamed only at the end; an existing file is never overwritten; a stopped download continues.",
                         {"repo": "a repo from this node's hf_repos allow-list, written owner/name", "folder": "one of the model folders of the presets (as node_models shows it)",
                          "file": "the .gguf file name at the top of the repo"}, _pull_draft, _pull_params),
    "model_copy": Recipe("model_copy", "Copy a model file into one of the model folders from another node's own door (the node listed in share_peers has model_share: true; its share token is read from a curl config file). "
                         "The other node's SHA-256 is part of the plan; the file is written as <name>.gguf.part, checked, and renamed only at the end; an existing file is never overwritten; a stopped copy continues.",
                         {"peer": "a name from this node's share_peers", "folder": "one of the model folders of the presets (as node_models shows it)",
                          "file": "the .gguf file name on the other node (as its share listing shows it)"}, _copy_draft, _copy_params),
    "amd_gpu_access": Recipe("amd_gpu_access", "Check that the AMD ROCm host side is in place (driver, /dev/kfd, render nodes, groups, rocm-smi) and explain what is missing. "
                             "It can add the node's user to the video and render groups (as root, through the helper); it never installs a driver or a kernel.",
                             {}, _amd_draft, _no_params("amd_gpu_access"), root=True),
    "docker_install": Recipe("docker_install", "Install Docker Engine from Docker's official repository (Debian and Ubuntu only; as root, through the helper).", {},
                             _root_draft("docker_install", _state_docker_install,
                                         ("adds Docker's apt repository and signing key, installs docker-ce, docker-ce-cli, containerd.io and the buildx and compose plugins, starts Docker at boot",),
                                         ("add the node's user to the docker group with the recipe docker_group, then restart the ainode service",),
                                         "sudo apt-get purge docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin; remove /etc/apt/sources.list.d/docker.sources"),
                             _no_params("docker_install"), root=True),
    "docker_group": Recipe("docker_group", "Add the node's user to the docker group so the node can start containers (as root, through the helper).", {},
                           _root_draft("docker_group", _state_docker_group, ("adds the node's user to the docker group (root-equivalent on this machine: members of docker can start any container)",),
                                       ("restart the ainode service (sudo systemctl restart ainode): a running process does not get new groups",), "sudo gpasswd -d <user> docker"),
                           _no_params("docker_group"), root=True),
    "nvidia_container_toolkit": Recipe("nvidia_container_toolkit", "Install NVIDIA's container toolkit, register its runtime in Docker and write the CDI specification (as root, through the helper). "
                                       "The NVIDIA driver itself is never installed.", {},
                                       _root_draft("nvidia_container_toolkit", _state_nvidia,
                                                   ("adds NVIDIA's apt repository and key, installs nvidia-container-toolkit, edits /etc/docker/daemon.json (nvidia runtime), "
                                                    "RESTARTS DOCKER (every running container, including loaded models, stops), writes /etc/cdi/nvidia.yaml",),
                                                   ("load the model again; use nvidia_mode: gpus (runtime) or cdi in config.yaml",),
                                                   "sudo apt-get purge nvidia-container-toolkit; remove /etc/apt/sources.list.d/nvidia-container-toolkit.sources and /etc/cdi/nvidia.yaml; "
                                                   "undo the runtime entry in /etc/docker/daemon.json"),
                                       _no_params("nvidia_container_toolkit"), root=True),
    "wol_enable": Recipe("wol_enable", "Turn Wake-on-LAN on for the wired network interface(s) that support it, now and at every boot (ethtool plus a systemd unit; as root, through the helper). ethtool must be installed; cellular modems and wireless cards are never touched.", {},
                         _root_draft("wol_enable", _state_wol,
                                     ("writes /etc/systemd/system/ainode-wol@.service and enables ainode-wol@<interface> for each wired interface whose card supports waking on a magic packet (ethtool must already be installed)",),
                                     ("also enable Wake-on-LAN in the BIOS/UEFI; it works on the wired port only, and not on every laptop",),
                                     "sudo systemctl disable --now ainode-wol@<interface>.service; remove /etc/systemd/system/ainode-wol@.service"),
                         _no_params("wol_enable"), root=True),
}


# ── plans ─────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Plan:
    plan_id: str
    recipe: str
    params: dict
    digest: str
    created: float
    expires: float
    draft: Draft


def digest_of(recipe: str, params: dict, steps: tuple[Step, ...]) -> str:
    body = {"recipe": recipe, "params": params, "steps": [{"argv": list(s.argv), "stdin": s.stdin, "verify": list(s.verify) if s.verify else None, "expect": list(s.expect),
                                                                                                "exact_lines": [list(x) for x in s.exact_lines]} for s in steps]}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class RecipeEngine:
    def __init__(self, config: NodeConfig, executor: Executor, audit: AuditLog, proc_root: Path | str = "/proc",
                 clock: Callable[[], float] = time.time, sys_root: Path | str = "/sys", host_root: Path | str = "/", presets: dict | None = None,
                 profiles: dict | None = None):
        self.config, self.executor, self.audit, self._clock = config, executor, audit, clock
        self._ctx = Context(config, executor, Path(proc_root), Path(sys_root), host_root=Path(host_root), presets=presets if presets is not None else {},
                            profiles=profiles if profiles is not None else {})      # the node's own dicts, not copies: what is added later is seen
        self._plans: dict[str, Plan] = {}
        self._lock = threading.Lock()              # plans table
        self._run_lock = threading.Lock()          # one recipe at a time

    def catalog(self) -> list[dict]:
        return [{"id": r.id, "description": r.description, "params": dict(r.params), "enabled": self.config.recipes_enabled, "needs_root_helper": r.root}
                for r in RECIPES.values()]

    def busy(self) -> bool:
        return self._run_lock.locked()

    def _recipe(self, recipe_id: str) -> Recipe:
        r = RECIPES.get(recipe_id)
        if r is None:
            raise RecipeError(f"unknown recipe '{recipe_id}' (available: {', '.join(RECIPES)})", "unknown")
        return r

    def plan(self, recipe_id: str, params: dict | None = None) -> dict:
        if not self.config.recipes_enabled:
            raise RecipeError("recipes are off on this node: the owner sets recipes_enabled: true in config.yaml (a token is required)", "refused")
        recipe = self._recipe(recipe_id)
        clean = recipe.validate(self._ctx, dict(params or {}))
        draft = recipe.draft(self._ctx, clean)
        now = self._clock()
        plan = Plan(secrets.token_hex(8), recipe_id, clean, digest_of(recipe_id, clean, draft.steps), now, now + PLAN_TTL_SECONDS, draft)
        with self._lock:
            for old in [k for k, p in self._plans.items() if p.expires < now]:
                del self._plans[old]
            self._plans[plan.plan_id] = plan
            for old in list(self._plans)[:-MAX_PLANS]:
                del self._plans[old]
        return {"plan_id": plan.plan_id, "recipe": recipe_id, "params": clean, "hash": plan.digest, "expires_in_seconds": PLAN_TTL_SECONDS,
                "applicable": bool(draft.steps), "reversible": draft.reversible, "undo": draft.undo,
                "already_done": list(draft.already_done), "missing": list(draft.missing), "would_change": list(draft.changes),
                "steps": [s.as_dict(i, recipe.root) for i, s in enumerate(draft.steps, 1)], "after_apply": list(draft.after),
                "note": "Show the steps to the human and apply only after they approve. recipe_apply(plan_id) runs exactly these steps, "
                        "stops at the first failure and never retries." if draft.steps else "Nothing to apply: this recipe only reports."}

    def take(self, plan_id: str) -> Plan:
        """The plan to run, removed from the table (a plan runs once). Refuses an unknown, expired or changed one."""
        if self.busy():
            raise RecipeError("another recipe is running", "busy")
        with self._lock:
            plan = self._plans.pop(plan_id, None)
        if plan is None:
            raise RecipeError(f"unknown plan '{plan_id}': it was already applied, it expired, or the node restarted; make a new plan", "unknown")
        if self._clock() > plan.expires:
            raise RecipeError(f"plan '{plan_id}' expired (plans last {PLAN_TTL_SECONDS // 60} minutes); make a new plan", "refused")
        if not plan.draft.steps:
            raise RecipeError(f"plan '{plan_id}' has no steps: '{plan.recipe}' only reports", "bad")
        recipe = self._recipe(plan.recipe)
        recipe.validate(self._ctx, dict(plan.params))               # the allow-list may have changed since the plan was shown
        now = recipe.draft(self._ctx, plan.params)                  # and so may the machine
        if digest_of(plan.recipe, plan.params, now.steps) != plan.digest:
            raise RecipeError(f"plan '{plan_id}' no longer matches what would run now (the configuration or the machine changed); make a new plan", "refused")
        return plan

    def run(self, plan: Plan, progress: Callable[[str], None], job_id: str) -> dict:
        """Run the steps of an approved plan; the result says what happened to each. Raises RecipeFailed (with that result) at the first failure."""
        if not self._run_lock.acquire(blocking=False):
            raise RecipeError("another recipe is running", "busy")
        try:
            if RECIPES[plan.recipe].root:
                return self._run_root(plan, progress, job_id)
            return self._run_direct(plan, progress, job_id)
        finally:
            self._run_lock.release()

    def _audit_step(self, plan: Plan, job_id: str, i: int, step: Step, error: str | None) -> None:
        self.audit.record(source="recipe", action=f"recipe_apply.{job_id}.step{i}", args={"recipe": plan.recipe, "plan_id": plan.plan_id, "step": i, "argv": list(step.argv)},
                          ok=not error, error=error)

    def _run_direct(self, plan: Plan, progress: Callable[[str], None], job_id: str) -> dict:
        steps = plan.draft.steps
        results = [{**s.as_dict(i), "status": "not_run"} for i, s in enumerate(steps, 1)]
        for i, step in enumerate(steps, 1):
            progress(f"step {i}/{len(steps)}: {step.description}")
            r = self.executor.run(list(step.argv), timeout=step.timeout)
            out = (r.stdout + r.stderr).strip()
            entry = results[i - 1]
            entry.update(exit_code=r.returncode, output=out[-OUTPUT_TAIL:])
            error = None if r.ok else (r.stderr.strip().splitlines() or [f"exit code {r.returncode}"])[-1]
            if r.ok and step.verify:
                v = self.executor.run(list(step.verify), timeout=step.timeout)
                seen = " " + " ".join((v.stdout + v.stderr).split()) + " "
                entry["verified"] = (v.ok and all(e in seen for e in step.expect)
                                     and all(sum(1 for ln in (v.stdout + v.stderr).splitlines() if ln.startswith(p)) == n for p, n in step.exact_lines))
                if not entry["verified"]:
                    error = f"the step ran but its check failed ({' '.join(step.verify)}: {(v.stderr.strip().splitlines() or [f'exit code {v.returncode}'])[-1]})"
            entry["status"] = "failed" if error else "ok"
            if error:
                entry["error"] = error
            self._audit_step(plan, job_id, i, step, error)
            if error:
                raise RecipeFailed(f"step {i}/{len(steps)} failed: {error}", {"recipe": plan.recipe, "ok": False, "steps": results})
        return {"recipe": plan.recipe, "ok": True, "steps": results}

    def _run_root(self, plan: Plan, progress: Callable[[str], None], job_id: str) -> dict:
        """One call: `sudo -n /usr/local/sbin/ainode-recipe <id>`. The helper runs its own table and reports each step as a JSON line; the node
        checks that every step it reports is the one in the plan the human approved."""
        steps = plan.draft.steps
        results = [{**s.as_dict(i, True), "status": "not_run"} for i, s in enumerate(steps, 1)]
        progress(f"running {plan.recipe} through the root helper ({len(steps)} steps; the result comes when it ends)")
        total = sum(s.timeout * (2 if s.verify else 1) for s in steps) + 60
        r = self.executor.run(["sudo", "-n", self._ctx.helper, plan.recipe], timeout=total)
        events = []
        for line in r.stdout.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict):
                events.append(event)
        failure = None
        for e in (e for e in events if e.get("event") == "step"):
            n = e.get("n")
            if not isinstance(n, int) or not 1 <= n <= len(steps):
                failure = f"the root helper reported a step ({n!r}) that is not in the plan"
                break
            step, entry = steps[n - 1], results[n - 1]
            error = e.get("error")
            if e.get("argv") != list(step.argv):
                error = "the root helper ran a different command than the plan showed: " + " ".join(map(str, e.get("argv") or []))
            entry.update(exit_code=e.get("exit"), output=str(e.get("output") or "")[-OUTPUT_TAIL:], verified=e.get("verified"), status="failed" if error else "ok")
            if error:
                entry["error"] = str(error)
                failure = failure or f"step {n}/{len(steps)} failed: {error}"
            self._audit_step(plan, job_id, n, step, str(error) if error else None)
            if error:
                break
        done_ok = any(e.get("event") == "done" and e.get("ok") is True for e in events)
        if failure is None and not (done_ok and all(x["status"] == "ok" for x in results)):
            why = (r.stderr.strip().splitlines() or [f"exit code {r.returncode}"])[-1]
            failure = (f"the root helper did not finish the plan: {why}" if not any(x["status"] != "not_run" for x in results)
                       else f"the root helper stopped before the end of the plan: {why}")
        if failure:
            raise RecipeFailed(failure, {"recipe": plan.recipe, "ok": False, "steps": results})
        return {"recipe": plan.recipe, "ok": True, "steps": results, "after_apply": list(plan.draft.after)}


class RecipeFailed(Exception):
    def __init__(self, message: str, result: dict):
        super().__init__(message)
        self.result = result
