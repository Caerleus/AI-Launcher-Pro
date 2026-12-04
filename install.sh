#!/usr/bin/env bash
# install.sh - installs AI-Launcher-Pro on a plain Debian/Ubuntu server and starts it as a systemd service.
#
#   sudo ./install.sh                  install (idempotent: running it twice changes nothing the second time)
#   ./install.sh --dry-run             print every action, change nothing (no root needed)
#   sudo ./install.sh --uninstall      remove what the installer put outside the checkout (service, sudoers file) and the venv
#
# Options: --yes  --name NAME  --bind IPV4  --port PORT  --no-token  --with-docker  --with-recipes  --with-restart-rule  --with-smart-rule  --with-fans  --user NAME  --root DIR  --help
#
# What it does, in order: checks (Python >= 3.11 with venv, Docker, the user, the address and the port); creates a venv in the checkout and
# runs `pip install -e .`; writes config.yaml (private IPv4 address, mode: read_only, network: private); makes the token (ainode token --write)
# unless --no-token; writes the GPUs found into config.yaml (ainode hardware --write, a managed block: run the installer again after a hardware change); installs a sudoers drop-in with ONLY the exact shutdown, cancel and suspend commands the node runs, checked with visudo; adds the user to the docker group
# if that group exists; installs the systemd unit; runs `ainode doctor`; starts the service if doctor found no failure; waits for /health.
#
# --with-recipes also installs the root helper /usr/local/sbin/ainode-recipe (root:root, 0755; a copy of helper/ainode-recipe) and one more sudoers line that
# allows exactly its recipe ids. The recipes stay OFF until you set recipes_enabled: true (and a token) in config.yaml.
# --with-restart-rule adds /etc/sudoers.d/ainode-restart: ONE line that lets the node's user run exactly `systemctl restart ainode.service` without a password, so an
# assistant with shell access (ainode shell --enable) can update the node and restart it without any general sudo. Off by default; a first install in a terminal asks after shell access.
# --with-smart-rule adds /etc/sudoers.d/ainode-smart: one line per whole disk that lets the node's user run exactly `smartctl -H /dev/<disk>` without a password, so node_storage can
# give the SMART verdict. Needs smartctl (package smartmontools) already installed; no wildcard, no other smartctl option. Off by default.
# --with-fans installs the fan daemon from fans/: /usr/local/sbin/ainode-fans (root:root, 0755), the unit ainode-fans.service and, only when it does not exist yet, /etc/ainode-fans.toml
# (an example: edit it, it is never rewritten). It does NOT enable or start the daemon: first `sudo ainode-fans probe` (each fan output at 100 %, one at a time) and `ainode-fans check`.
# The node only reads the daemon's state (node_fans). Off by default.
# It never installs Docker, drivers or packages by itself (the recipes do that, later, when the node asks and a person approved) and it never runs the node as root: the service runs as
# the user who called sudo (or --user). It never prints the token.

set -euo pipefail

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$SELF_DIR"
DRY=0
UNINSTALL=0
YES=0
NO_TOKEN=0
WITH_DOCKER=0
WITH_RECIPES=0
WITH_RESTART_RULE=0
WITH_SMART_RULE=0
WITH_FANS=0
NAME=""
NAME_GIVEN=0                # 1 when --name was passed: then nobody is asked at the end
CONFIG_NEW=0                # 1 when this run wrote config.yaml (a first install)
BIND=""
PORT=8700
SVC_USER=""

# Locations that tests (and unusual systems) can move; they are not options for normal use.
SYSTEMD_DIR="${AINODE_SYSTEMD_DIR:-/etc/systemd/system}"
SUDOERS_DIR="${AINODE_SUDOERS_DIR:-/etc/sudoers.d}"
SYSTEMD_RUNTIME="${AINODE_SYSTEMD_RUNTIME_DIR:-/run/systemd/system}"
DRI_DIR="${AINODE_DRI_DIR:-/dev/dri}"
DOCKER="${AINODE_DOCKER:-docker}"
PY="${AINODE_PYTHON:-python3}"
HEALTH_TRIES="${AINODE_HEALTH_TRIES:-20}"
HELPER_DIR="${AINODE_HELPER_DIR:-/usr/local/sbin}"
FANS_CONF="${AINODE_FANS_CONF:-/etc/ainode-fans.toml}"
ROOT_UID="${AINODE_ROOT_UID:-0}"
CHECK_TOP="${AINODE_CHECK_TOP:-/}"      # how far up the safety check of the helper walks (tests; the real default is the root directory)
UNIT_NAME="ainode.service"
# The recipes the root helper knows (a test keeps this list equal to the helper's own table). Each one gets its own sudoers entry: no wildcard.
RECIPE_IDS="docker_install docker_group nvidia_container_toolkit amd_gpu_access wol_enable"
MARKER="Managed by AI-Launcher-Pro install.sh"
# The exact message node_shutdown passes to shutdown (SHUTDOWN_MESSAGE in src/ainode/service.py; a test keeps the two equal).
SHUTDOWN_MESSAGE="Shutdown-requested-by-ainode"

usage() {
  sed -n '2,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

# ── output ────────────────────────────────────────────────────────────────────────────────────────
plan() { printf 'PLAN  %s\n' "$*"; }
did() { printf 'DONE  %s\n' "$*"; }
skip() { printf 'SKIP  %s\n' "$*"; }
note() { printf 'NOTE  %s\n' "$*"; }
warn() { printf 'WARN  %s\n' "$*" >&2; }
die() {
  printf 'ERROR %s\n' "$*" >&2
  exit 1
}

# do_step "what" cmd args...   -> prints the plan in --dry-run, otherwise runs the command and says DONE
do_step() {
  local what="$1"
  shift
  if [ "$DRY" = 1 ]; then
    plan "$what"
  else
    "$@"
    did "$what"
  fi
}

# ── arguments ─────────────────────────────────────────────────────────────────────────────────────
need_value() {
  [ "$2" -ge 2 ] || die "$1 needs a value (see --help)"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --uninstall) UNINSTALL=1 ;;
    --yes | -y) YES=1 ;;
    --no-token) NO_TOKEN=1 ;;
    --with-docker) WITH_DOCKER=1 ;;
    --with-recipes) WITH_RECIPES=1 ;;
    --with-restart-rule) WITH_RESTART_RULE=1 ;;
    --with-smart-rule) WITH_SMART_RULE=1 ;;
    --with-fans) WITH_FANS=1 ;;
    --name) need_value "$1" $#; NAME="$2"; NAME_GIVEN=1; shift ;;
    --bind) need_value "$1" $#; BIND="$2"; shift ;;
    --port) need_value "$1" $#; PORT="$2"; shift ;;
    --user) need_value "$1" $#; SVC_USER="$2"; shift ;;
    --root) need_value "$1" $#; ROOT="$(cd "$2" && pwd)"; shift ;;
    -h | --help) usage; exit 0 ;;
    *) die "unknown option '$1' (see --help)" ;;
  esac
  shift
done

VENV="$ROOT/.venv"
CONFIG="$ROOT/config.yaml"
TOKEN_FILE="$ROOT/token.txt"
STATE_FILE="$ROOT/.ainode-installer"
UNIT_FILE="$SYSTEMD_DIR/$UNIT_NAME"
SUDOERS_FILE="$SUDOERS_DIR/ainode"
RESTART_FILE="$SUDOERS_DIR/ainode-restart"
SMART_FILE="$SUDOERS_DIR/ainode-smart"
HELPER_FILE="$HELPER_DIR/ainode-recipe"
HELPER_SRC="$ROOT/helper/ainode-recipe"
FANS_BIN="$HELPER_DIR/ainode-fans"
FANS_UNIT="$SYSTEMD_DIR/ainode-fans.service"
FANS_SRC="$ROOT/fans"

# ── small helpers ─────────────────────────────────────────────────────────────────────────────────
is_private_ipv4() {
  "$PY" - "$1" <<'PYEOF'
import ipaddress, sys
try:
    a = ipaddress.ip_address(sys.argv[1])
except ValueError:
    sys.exit(1)
nets = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
ok = a.version == 4 and not a.is_unspecified and (a.is_loopback or any(a in ipaddress.ip_network(n) for n in nets))
sys.exit(0 if ok else 1)
PYEOF
}

port_is_free() {
  "$PY" - "$1" "$2" <<'PYEOF'
import errno, socket, sys
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    s.bind((sys.argv[1], int(sys.argv[2])))
except OSError as e:
    sys.exit(1 if e.errno == errno.EADDRINUSE else 2)
sys.exit(0)
PYEOF
}

as_user() {
  runuser -u "$SVC_USER" -- "$@"
}

service_active() {
  command -v systemctl >/dev/null 2>&1 && systemctl is-active --quiet "$UNIT_NAME" 2>/dev/null
}

service_enabled() {
  command -v systemctl >/dev/null 2>&1 && systemctl is-enabled --quiet "$UNIT_NAME" 2>/dev/null
}

has_marker() {
  [ -f "$1" ] && grep -q "$MARKER" "$1"
}

state_get() {
  if [ -f "$STATE_FILE" ]; then sed -n "s/^$1=//p" "$STATE_FILE" | head -n 1; fi
}

state_set() {
  local tmp
  tmp="$(mktemp)"
  {
    if [ -f "$STATE_FILE" ]; then grep -v "^$1=" "$STATE_FILE" || true; fi
    printf '%s=%s\n' "$1" "$2"
  } >"$tmp"
  cat "$tmp" >"$STATE_FILE"
  rm -f "$tmp"
  chown "$SVC_USER" "$STATE_FILE"
}

write_if_different() {   # write_if_different FILE MODE CONTENT -> returns 0 when it wrote, 1 when it was already identical
  local file="$1" mode="$2" content="$3" tmp
  tmp="$(mktemp)"
  printf '%s\n' "$content" >"$tmp"
  if [ -f "$file" ] && cmp -s "$tmp" "$file"; then
    rm -f "$tmp"
    return 1
  fi
  cat "$tmp" >"$file"
  rm -f "$tmp"
  chmod "$mode" "$file"
  chown root:root "$file"
  return 0
}

# ── 0. who runs the node ──────────────────────────────────────────────────────────────────────────
if [ -z "$SVC_USER" ]; then
  SVC_USER="${SUDO_USER:-$(id -un)}"
fi
[ "$SVC_USER" != "root" ] || die "the node must never run as root: run this with sudo from your normal account, or pass --user NAME"
getent passwd "$SVC_USER" >/dev/null || die "the user '$SVC_USER' does not exist"
[ -f "$ROOT/pyproject.toml" ] || die "$ROOT is not a checkout of AI-Launcher-Pro (no pyproject.toml); use --root"

if [ "$DRY" = 0 ] && [ "$(id -u)" -ne 0 ]; then
  die "this needs root for the sudoers file, the systemd unit and the docker group: run 'sudo ./install.sh' (or --dry-run to see the plan without root)"
fi
[ "$DRY" = 0 ] || note "dry run: nothing will be changed, this is the plan"

# ── uninstall ─────────────────────────────────────────────────────────────────────────────────────
if [ "$UNINSTALL" = 1 ]; then
  if has_marker "$UNIT_FILE"; then
    do_step "stop and disable $UNIT_NAME" systemctl disable --now "$UNIT_NAME" || true
    do_step "remove $UNIT_FILE" rm -f "$UNIT_FILE"
    if [ "$DRY" = 0 ]; then systemctl daemon-reload; fi
  else
    skip "no $UNIT_FILE installed by this script"
  fi
  if has_marker "$SUDOERS_FILE"; then
    do_step "remove $SUDOERS_FILE" rm -f "$SUDOERS_FILE"
  else
    skip "no $SUDOERS_FILE installed by this script"
  fi
  if has_marker "$RESTART_FILE"; then
    do_step "remove $RESTART_FILE" rm -f "$RESTART_FILE"
  else
    skip "no $RESTART_FILE installed by this script"
  fi
  if has_marker "$SMART_FILE"; then
    do_step "remove $SMART_FILE" rm -f "$SMART_FILE"
  else
    skip "no $SMART_FILE installed by this script"
  fi
  if has_marker "$HELPER_FILE"; then
    do_step "remove the root helper $HELPER_FILE" rm -f "$HELPER_FILE"
  else
    skip "no root helper $HELPER_FILE installed by this script"
  fi
  if has_marker "$FANS_UNIT"; then
    do_step "stop and disable ainode-fans.service (the daemon gives every fan back to the board first)" systemctl disable --now ainode-fans.service || true
    do_step "remove $FANS_UNIT" rm -f "$FANS_UNIT"
    if [ "$DRY" = 0 ]; then systemctl daemon-reload; fi
  else
    skip "no $FANS_UNIT installed by this script"
  fi
  if has_marker "$FANS_BIN"; then
    do_step "remove the fan daemon $FANS_BIN" rm -f "$FANS_BIN"
  else
    skip "no fan daemon $FANS_BIN installed by this script"
  fi
  [ ! -e "$FANS_CONF" ] || note "$FANS_CONF is yours and stays (remove it by hand if you do not want it)"
  added="$(state_get docker_group_added)"
  if [ -n "$added" ]; then
    do_step "remove '$added' from the docker group (the installer had added them)" gpasswd -d "$added" docker
    if [ "$DRY" = 0 ]; then state_set docker_group_added ""; fi
  else
    skip "the installer did not change docker group membership"
  fi
  if [ -f "$VENV/.installed-by-ainode-install" ] && [ "$(basename "$VENV")" = ".venv" ]; then
    do_step "remove the virtual environment $VENV" rm -rf "$VENV"
  else
    skip "no virtual environment created by this script at $VENV"
  fi
  note "kept: config.yaml, $TOKEN_FILE, audit.jsonl, presets/ and profiles/ in $ROOT (delete them by hand if you want them gone)"
  exit 0
fi

# ── 1. checks ─────────────────────────────────────────────────────────────────────────────────────
if [ -r /etc/os-release ] && ! grep -qiE '^(ID|ID_LIKE)=.*(debian|ubuntu)' /etc/os-release; then
  warn "this system does not look like Debian or Ubuntu; the script is made for those"
fi

command -v "$PY" >/dev/null 2>&1 || die "python3 was not found (install it with: sudo apt install python3 python3-venv)"
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' ||
  die "Python 3.11 or newer is needed (found: $("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])'))"
"$PY" -c 'import venv, ensurepip' 2>/dev/null || die "the Python venv module is missing (install it with: sudo apt install python3-venv)"

if command -v "$DOCKER" >/dev/null 2>&1; then
  skip "Docker found: $("$DOCKER" --version 2>/dev/null || echo "$DOCKER")"
else
  warn "Docker was not found. The node installs anyway, but it cannot load models until Docker is installed (this script never installs it)."
fi
if [ "$WITH_DOCKER" = 1 ]; then
  note "--with-docker only shows the plan: this script does not install Docker. The recipe 'docker_install' is planned."
  note "Until then install Docker Engine from the official instructions (https://docs.docker.com/engine/install/ubuntu/ or .../debian/), then run this script again to add '$SVC_USER' to the docker group."
fi

if [ -n "$SVC_USER" ] && [ "$DRY" = 0 ] && ! as_user test -w "$ROOT"; then
  die "the user '$SVC_USER' cannot write in $ROOT (was the checkout made with sudo?); fix the ownership first"
fi

if ! [[ "$PORT" =~ ^[0-9]+$ ]] || [ "$PORT" -lt 1024 ] || [ "$PORT" -gt 65535 ]; then
  die "--port must be a number between 1024 and 65535"
fi
if [ -n "$NAME" ]; then
  [[ "$NAME" =~ ^[A-Za-z0-9._-]{1,64}$ ]] || die "--name may only contain letters, digits, '.', '_' and '-' (at most 64 characters)"
else
  # the proposal for a new node: ai-node-<machine name> (an existing config keeps its own name)
  host="$(hostname -s 2>/dev/null || echo node)"
  host="$(printf '%s' "$host" | tr -c 'A-Za-z0-9._-' '-')"
  case "$host" in ai-node-*) NAME="$host" ;; *) NAME="ai-node-$host" ;; esac
  NAME="${NAME:0:64}"
fi

# the address the node listens on: the one given, or the first private IPv4 address of this machine
if [ -n "$BIND" ]; then
  is_private_ipv4 "$BIND" || die "--bind $BIND is not a private IPv4 address (10.x, 172.16-31.x, 192.168.x or 127.x). The default network mode is 'private'; see docs/architecture.md for 'network: any'"
elif [ -f "$CONFIG" ]; then
  BIND="$(sed -n 's/^bind:[[:space:]]*"\{0,1\}\([^"# ]*\).*/\1/p' "$CONFIG" | head -n 1)"
  [ -n "$BIND" ] || die "could not read 'bind' from the existing $CONFIG"
else
  candidates=""
  if command -v ip >/dev/null 2>&1; then
    candidates="$(ip -4 -o addr show scope global 2>/dev/null | awk '{print $4}' | cut -d/ -f1)"
  fi
  if [ -z "$candidates" ]; then
    candidates="$(hostname -I 2>/dev/null | tr ' ' '\n')"
  fi
  for c in $candidates; do
    if is_private_ipv4 "$c"; then BIND="$c"; break; fi
  done
  [ -n "$BIND" ] || die "no private IPv4 address found on this machine; give one with --bind"
  if [ "$YES" = 0 ] && [ "$DRY" = 0 ]; then
    [ -t 0 ] || die "found the address $BIND but there is no terminal to confirm it: pass --yes or --bind"
    read -r -p "Listen on $BIND:$PORT? [Y/n] " answer
    case "$answer" in "" | y | Y | yes) ;; *) die "cancelled: give the address you want with --bind" ;; esac
  fi
  note "listening on $BIND (the first private IPv4 address found; change it with --bind)"
fi

if service_active; then
  skip "the service is already running: not testing whether port $PORT is free"
elif [ -f "$CONFIG" ]; then
  : # the port is the one already in the config; ainode doctor checks it below
else
  port_rc=0
  port_is_free "$BIND" "$PORT" || port_rc=$?
  [ "$port_rc" -ne 1 ] || die "$BIND:$PORT is already in use by another program: choose another port with --port"
  [ "$port_rc" -eq 0 ] || die "$BIND is not an address of this machine (or cannot be used): check it with 'ip -4 addr' and pass --bind"
fi

# ── 2. virtual environment and the package ───────────────────────────────────────────────────────
if [ -x "$VENV/bin/python" ] && "$VENV/bin/python" -c 'import ainode' 2>/dev/null; then
  skip "virtual environment with ainode already in $VENV"
else
  if [ ! -x "$VENV/bin/python" ]; then
    do_step "create the virtual environment $VENV" as_user "$PY" -m venv "$VENV"
  fi
  if [ -d "$ROOT/wheels" ]; then       # an offline bundle (scripts/build_linux_bundle.py): everything comes from its wheels folder, no internet needed
    do_step "pip install the build tools from $ROOT/wheels (offline)" as_user "$VENV/bin/pip" install --quiet --no-index --find-links "$ROOT/wheels" setuptools wheel
    do_step "pip install -e $ROOT from $ROOT/wheels (offline, inside the virtual environment)" \
      as_user "$VENV/bin/pip" install --quiet --no-index --find-links "$ROOT/wheels" --no-build-isolation -e "$ROOT"
  else
    do_step "pip install -e $ROOT (inside the virtual environment)" as_user "$VENV/bin/pip" install --quiet -e "$ROOT"
  fi
  if [ "$DRY" = 0 ]; then as_user touch "$VENV/.installed-by-ainode-install"; fi
fi

# ── 3. configuration ──────────────────────────────────────────────────────────────────────────────
gpu_hint() {
  local d found=0
  for d in "$DRI_DIR"/card* "$DRI_DIR"/renderD*; do
    if [ -e "$d" ]; then
      printf '#   %s\n' "$d"
      found=1
    fi
  done
  if [ "$found" = 0 ]; then printf '#   (none found in %s)\n' "$DRI_DIR"; fi
}

if [ -f "$CONFIG" ]; then
  skip "$CONFIG already exists: left unchanged (edit it by hand; flags --name/--bind/--port do not rewrite it)"
else
  config_text="# AI-Launcher-Pro node configuration, written by install.sh. Edit by hand; restart the service after a change:
#   sudo systemctl restart $UNIT_NAME
name: \"$NAME\"
bind: $BIND                 # the one private IPv4 address the node listens on
port: $PORT
mode: read_only             # read_only: look only. Change to operational (by hand) to allow loading models and shutdown.
network: private
presets_dir: presets
profiles_dir: profiles
audit_log: audit.jsonl

# GPUs: map each card number to the device files a model container gets, for example
# gpus:
#   \"0\": [/dev/dri/card1, /dev/dri/renderD128]
# device files found on this machine:
$(gpu_hint)
# Model presets go in presets/ ('ainode import-presets /path/to/flux_model.sh' or copy examples/presets/example-model.yaml)."
  if [ "$DRY" = 1 ]; then
    plan "write $CONFIG (name $NAME, bind $BIND, port $PORT, mode read_only, network private)"
  else
    printf '%s\n' "$config_text" >"$CONFIG"
    CONFIG_NEW=1
    chown "$SVC_USER" "$CONFIG"
    chmod 0644 "$CONFIG"
    did "write $CONFIG (name $NAME, bind $BIND, port $PORT, mode read_only, network private)"
  fi
fi

# ── 4. token ──────────────────────────────────────────────────────────────────────────────────────
make_token() {   # the output is dropped on purpose: it must never reach the screen or a log
  as_user "$VENV/bin/ainode" token --write "$CONFIG" >/dev/null
}

if [ "$NO_TOKEN" = 1 ]; then
  skip "--no-token: the node will run WITHOUT a token (anyone on the LAN can call it)"
elif [ -f "$CONFIG" ] && grep -q '^token_sha256:' "$CONFIG"; then
  skip "a token is already configured: not changing it"
else
  do_step "make the token: ainode token --write $CONFIG (the token goes to $TOKEN_FILE, mode 600; it is not printed)" \
    make_token
fi

# ── 4b. the GPUs this machine has, written into config.yaml (ainode hardware --write): run this installer again after a hardware change ──
make_hardware() {
  as_user "$VENV/bin/ainode" hardware --write --config "$CONFIG"
}
do_step "write the GPUs this machine has into $CONFIG (ainode hardware --write: a block between the hardware markers; the rest is kept, a backup is made)" \
  make_hardware

# ── 5a. the root helper (only with --with-recipes, or when an earlier run installed it) ───────────
HELPER_ON=0
if [ "$WITH_RECIPES" = 1 ] || has_marker "$HELPER_FILE"; then HELPER_ON=1; fi

path_is_safe_for_root() {   # path_is_safe_for_root PATH -> 0 when PATH and every directory above it belong to ROOT_UID and are not writable by group or others
  "$PY" - "$1" "$ROOT_UID" "$CHECK_TOP" <<'PYEOF'
import os, sys
path, uid, top = os.path.realpath(sys.argv[1]), int(sys.argv[2]), os.path.realpath(sys.argv[3])
while True:
    st = os.stat(path)
    if st.st_uid != uid or st.st_mode & 0o022:
        sys.exit(1)
    if path == top or path == os.path.dirname(path):
        sys.exit(0)
    path = os.path.dirname(path)
PYEOF
}

if [ "$HELPER_ON" = 1 ]; then
  [ -f "$HELPER_SRC" ] || die "the root helper source $HELPER_SRC is missing from the checkout"
  grep -q "$MARKER" "$HELPER_SRC" || die "$HELPER_SRC does not carry the marker line of this installer: not installing it"
  [ "$NO_TOKEN" = 0 ] || warn "--with-recipes with --no-token: the node refuses recipes_enabled: true without a token, so recipes cannot be used until you make one"
  if [ -f "$HELPER_FILE" ] && cmp -s "$HELPER_SRC" "$HELPER_FILE" && [ "$(stat -c %a "$HELPER_FILE")" = "755" ] && path_is_safe_for_root "$HELPER_FILE"; then
    skip "the root helper $HELPER_FILE is already in place"
  elif [ "$DRY" = 1 ]; then
    plan "copy helper/ainode-recipe to $HELPER_FILE (root:root, mode 0755) and check that it and every directory above it belong to root and are not writable by others"
  else
    [ ! -e "$HELPER_FILE" ] || has_marker "$HELPER_FILE" || die "$HELPER_FILE exists and was not written by this script: not touching it"
    mkdir -p "$HELPER_DIR"
    path_is_safe_for_root "$HELPER_DIR" || die "$HELPER_DIR (or a directory above it) is not owned by root or is writable by others: the root helper would not be safe there"
    tmp_helper="$(mktemp "$HELPER_DIR/.ainode-recipe.XXXXXX")"
    cat "$HELPER_SRC" >"$tmp_helper"
    chmod 0755 "$tmp_helper"
    chown root:root "$tmp_helper"
    mv -f "$tmp_helper" "$HELPER_FILE"
    if ! path_is_safe_for_root "$HELPER_FILE" || [ "$(stat -c %a "$HELPER_FILE")" != "755" ]; then
      die "$HELPER_FILE is not root-owned with mode 0755 after copying: remove it and look at the permissions of $HELPER_DIR"
    fi
    did "install the root helper $HELPER_FILE (root:root, mode 0755); recipes stay OFF until recipes_enabled: true is set in $CONFIG"
  fi
fi

# ── 5b. sudoers: shutdown, cancel and suspend, and the helper's recipe ids ──────────────────────────
sudoers_text="# $MARKER
# The only commands the node may run as root, with exactly the arguments it passes (node_shutdown, node_shutdown_cancel, node_suspend). No wildcard.
$SVC_USER ALL=(root) NOPASSWD: /usr/sbin/shutdown -h +1 $SHUTDOWN_MESSAGE, /usr/sbin/shutdown -c, /usr/bin/systemctl suspend"
if [ "$HELPER_ON" = 1 ]; then
  helper_rules=""
  for recipe in $RECIPE_IDS; do helper_rules="$helper_rules${helper_rules:+, }$HELPER_FILE $recipe"; done
  helper_rules="$helper_rules, $HELPER_FILE --wol-interfaces"       # the one read-only question the node asks (ethtool shows Wake-on to root only)
  sudoers_text="$sudoers_text
# The root helper, one recipe id at a time, and its read-only --wol-interfaces question (it takes nothing else and knows nothing else). No wildcard.
$SVC_USER ALL=(root) NOPASSWD: $helper_rules"
fi
if [ -f "$SUDOERS_FILE" ] && [ "$(cat "$SUDOERS_FILE")" = "$sudoers_text" ]; then
  skip "$SUDOERS_FILE is already in place"
elif [ "$DRY" = 1 ]; then
  plan "check the sudoers lines with visudo -c, then write $SUDOERS_FILE (mode 0440): only /usr/sbin/shutdown -h +1 $SHUTDOWN_MESSAGE, /usr/sbin/shutdown -c and /usr/bin/systemctl suspend for $SVC_USER$([ "$HELPER_ON" = 1 ] && printf ', and the recipe ids %s of the root helper' "$RECIPE_IDS")"
else
  [ ! -e "$SUDOERS_FILE" ] || has_marker "$SUDOERS_FILE" || die "$SUDOERS_FILE exists and was not written by this script: not touching it"
  tmp_sudoers="$(mktemp)"
  printf '%s\n' "$sudoers_text" >"$tmp_sudoers"
  chmod 0440 "$tmp_sudoers"
  visudo -c -f "$tmp_sudoers" >/dev/null || { rm -f "$tmp_sudoers"; die "visudo rejected the sudoers lines; nothing was installed"; }
  mkdir -p "$SUDOERS_DIR"
  cat "$tmp_sudoers" >"$SUDOERS_FILE"
  rm -f "$tmp_sudoers"
  chmod 0440 "$SUDOERS_FILE"
  chown root:root "$SUDOERS_FILE"
  did "write $SUDOERS_FILE (visudo -c passed): only the three exact commands (shutdown, cancel, suspend) for $SVC_USER$([ "$HELPER_ON" = 1 ] && printf ', and the recipe ids %s of the root helper' "$RECIPE_IDS")"
fi

# ── 5b2. the restart rule: only `systemctl restart ainode.service`, off unless asked ────────────────
write_restart_rule() {
  local bin text tmp
  bin="$(readlink -f "$(command -v systemctl 2>/dev/null || echo /usr/bin/systemctl)")"
  text="# $MARKER
# The one command an assistant with shell access may run as root: restart this node's service after an update. No other systemctl command, no wildcard.
$SVC_USER ALL=(root) NOPASSWD: $bin restart $UNIT_NAME"
  if [ -f "$RESTART_FILE" ] && [ "$(cat "$RESTART_FILE")" = "$text" ]; then
    skip "$RESTART_FILE is already in place"
  elif [ "$DRY" = 1 ]; then
    plan "check the line with visudo -c, then write $RESTART_FILE (mode 0440): only $bin restart $UNIT_NAME for $SVC_USER"
  else
    [ ! -e "$RESTART_FILE" ] || has_marker "$RESTART_FILE" || die "$RESTART_FILE exists and was not written by this script: not touching it"
    tmp="$(mktemp)"
    printf '%s\n' "$text" >"$tmp"
    chmod 0440 "$tmp"
    visudo -c -f "$tmp" >/dev/null || { rm -f "$tmp"; die "visudo rejected the restart rule; nothing was installed"; }
    mkdir -p "$SUDOERS_DIR"
    cat "$tmp" >"$RESTART_FILE"
    rm -f "$tmp"
    chmod 0440 "$RESTART_FILE"
    chown root:root "$RESTART_FILE"
    did "write $RESTART_FILE (visudo -c passed): only '$bin restart $UNIT_NAME' for $SVC_USER"
  fi
}
if [ "$WITH_RESTART_RULE" = 1 ] || has_marker "$RESTART_FILE"; then write_restart_rule; fi

# ── 5b3. the SMART rule: only `smartctl -H /dev/<disk>`, one line per whole disk, off unless asked ───
write_smart_rule() {
  local bin text tmp disks d
  bin="$(command -v smartctl 2>/dev/null || true)"
  [ -n "$bin" ] || die "--with-smart-rule needs smartctl: install the package smartmontools first (nothing was written)"
  bin="$(readlink -f "$bin")"
  disks="$(lsblk -dn -e7 -o NAME,TYPE 2>/dev/null | awk '$2 == "disk" && $1 ~ /^[A-Za-z0-9]+$/ {print $1}')"
  [ -n "$disks" ] || die "lsblk found no disk: nothing was written"
  text="# $MARKER
# What an assistant may run as root to read the SMART verdict: -H, on each whole disk named here. No other option, no wildcard. Run this script again after adding a disk."
  for d in $disks; do text="$text
$SVC_USER ALL=(root) NOPASSWD: $bin -H /dev/$d"; done
  if [ -f "$SMART_FILE" ] && [ "$(cat "$SMART_FILE")" = "$text" ]; then
    skip "$SMART_FILE is already in place"
  elif [ "$DRY" = 1 ]; then
    plan "check the lines with visudo -c, then write $SMART_FILE (mode 0440): only $bin -H on ${disks//$'\n'/ } for $SVC_USER"
  else
    [ ! -e "$SMART_FILE" ] || has_marker "$SMART_FILE" || die "$SMART_FILE exists and was not written by this script: not touching it"
    tmp="$(mktemp)"
    printf '%s\n' "$text" >"$tmp"
    chmod 0440 "$tmp"
    visudo -c -f "$tmp" >/dev/null || { rm -f "$tmp"; die "visudo rejected the SMART rule; nothing was installed"; }
    mkdir -p "$SUDOERS_DIR"
    cat "$tmp" >"$SMART_FILE"
    rm -f "$tmp"
    chmod 0440 "$SMART_FILE"
    chown root:root "$SMART_FILE"
    did "write $SMART_FILE (visudo -c passed): only '$bin -H' on ${disks//$'\n'/ } for $SVC_USER"
  fi
}
if [ "$WITH_SMART_RULE" = 1 ] || has_marker "$SMART_FILE"; then write_smart_rule; fi

# ── 5b2. the fan daemon (only with --with-fans, or when an earlier run installed it) ──────────────
# Root runs it, so every file it runs from belongs to root and sits where only root can write; the node's user can write the checkout, so nothing runs from there.
install_root_file() {   # install_root_file SRC DEST MODE LABEL -> a root:root copy of SRC at DEST, refusing a foreign file and an unsafe directory
  local src="$1" dest="$2" mode="$3" label="$4" dir tmp_file
  dir="$(dirname "$dest")"
  [ -f "$src" ] || die "$label: the source $src is missing from the checkout"
  grep -q "$MARKER" "$src" || die "$src does not carry the marker line of this installer: not installing it"
  if [ -f "$dest" ] && cmp -s "$src" "$dest" && [ "$(stat -c %a "$dest")" = "$mode" ] && path_is_safe_for_root "$dest"; then
    skip "$label $dest is already in place"
  elif [ "$DRY" = 1 ]; then
    plan "copy ${src#"$ROOT"/} to $dest (root:root, mode 0$mode) and check that it and every directory above it belong to root and are not writable by others"
  else
    [ ! -e "$dest" ] || has_marker "$dest" || die "$dest exists and was not written by this script: not touching it"
    mkdir -p "$dir"
    path_is_safe_for_root "$dir" || die "$dir (or a directory above it) is not owned by root or is writable by others: $label would not be safe there"
    tmp_file="$(mktemp "$dir/.ainode-fans.XXXXXX")"
    cat "$src" >"$tmp_file"
    chmod "0$mode" "$tmp_file"
    chown root:root "$tmp_file"
    mv -f "$tmp_file" "$dest"
    if ! path_is_safe_for_root "$dest" || [ "$(stat -c %a "$dest")" != "$mode" ]; then
      die "$dest is not root-owned with mode 0$mode after copying: remove it and look at the permissions of $dir"
    fi
    did "install $label $dest (root:root, mode 0$mode)"
  fi
}

install_fans() {
  install_root_file "$FANS_SRC/ainode-fans" "$FANS_BIN" 755 "the fan daemon"
  install_root_file "$FANS_SRC/ainode-fans.service" "$FANS_UNIT" 644 "the fan unit"
  if [ -e "$FANS_CONF" ]; then
    skip "$FANS_CONF already exists: it is yours, not rewritten"
  else
    install_root_file "$FANS_SRC/ainode-fans.toml.example" "$FANS_CONF" 644 "the fan configuration (an example)"
  fi
  if [ "$DRY" = 0 ] && [ -d "$SYSTEMD_RUNTIME" ]; then systemctl daemon-reload; fi
  note "the fan daemon is installed but NOT started: run 'sudo ainode-fans probe' (each fan output at 100 %), edit $FANS_CONF, check it with 'sudo ainode-fans check', then 'sudo systemctl enable --now ainode-fans'"
}
FANS_ON=0
if [ "$WITH_FANS" = 1 ] || has_marker "$FANS_BIN"; then FANS_ON=1; install_fans; fi

# ── 5c. does sudo itself accept the rule? ─────────────────────────────────────────────────────────
# Found on NODE_A (Ubuntu 26.04): the file was exactly right and install.sh said "already in place", yet node_shutdown failed with "interactive authentication
# is required". That is the wording of sudo-rs, the Rust sudo newer Ubuntu releases ship, which can read a rule differently. Ask sudo; it runs nothing.
# Only against the real /etc/sudoers.d: with another directory (tests) sudo would read a different file and the answer would mean nothing.
if [ "$DRY" != 1 ] && [ "$SUDOERS_DIR" = /etc/sudoers.d ] && command -v sudo >/dev/null 2>&1; then
  if sudo -n -l -U "$SVC_USER" /usr/sbin/shutdown -h +1 "$SHUTDOWN_MESSAGE" >/dev/null 2>&1; then
    skip "sudo allows '$SVC_USER' to run the shutdown command without a password"
  else
    warn "sudo does not allow '$SVC_USER' to run /usr/sbin/shutdown -h +1 without a password, although $SUDOERS_FILE is in place: node_shutdown will fail. $(sudo --version 2>/dev/null | grep -qi 'sudo-rs' && printf 'This machine uses sudo-rs; compare "readlink -f /usr/sbin/shutdown" with the path in the rule. ')Check with: sudo -l -U $SVC_USER"
  fi
fi

# ── 6. docker group ───────────────────────────────────────────────────────────────────────────────
if ! getent group docker >/dev/null 2>&1; then
  warn "there is no 'docker' group yet (Docker is not installed): run this script again after installing Docker to give '$SVC_USER' access"
elif id -nG "$SVC_USER" | tr ' ' '\n' | grep -qx docker; then
  skip "'$SVC_USER' is already in the docker group"
else
  do_step "add '$SVC_USER' to the docker group (this lets the node start model containers)" usermod -aG docker "$SVC_USER"
  if [ "$DRY" = 0 ]; then state_set docker_group_added "$SVC_USER"; fi
fi

# ── 7. systemd unit ───────────────────────────────────────────────────────────────────────────────
unit_text="# $MARKER
[Unit]
Description=AI-Launcher-Pro node ($NAME)
After=network-online.target docker.service
Wants=network-online.target

[Service]
Type=simple
User=$SVC_USER
WorkingDirectory=$ROOT
ExecStart=$VENV/bin/ainode serve --config $CONFIG
Restart=on-failure
RestartSec=5
# NoNewPrivileges is deliberately NOT set: node_shutdown needs the sudo rule installed above.
PrivateTmp=true

[Install]
WantedBy=multi-user.target"
UNIT_CHANGED=0
if [ ! -d "$SYSTEMD_RUNTIME" ]; then
  warn "systemd does not seem to be running here: not installing the service (start it by hand: $VENV/bin/ainode serve --config $CONFIG)"
  SYSTEMD=0
else
  SYSTEMD=1
  if [ -f "$UNIT_FILE" ] && [ "$(cat "$UNIT_FILE")" = "$unit_text" ]; then
    skip "$UNIT_FILE is already in place"
  elif [ "$DRY" = 1 ]; then
    plan "write $UNIT_FILE (runs as $SVC_USER, not as root) and run systemctl daemon-reload"
    UNIT_CHANGED=1
  else
    [ ! -e "$UNIT_FILE" ] || has_marker "$UNIT_FILE" || die "$UNIT_FILE exists and was not written by this script: not touching it"
    mkdir -p "$SYSTEMD_DIR"
    write_if_different "$UNIT_FILE" 0644 "$unit_text" || true
    systemctl daemon-reload
    UNIT_CHANGED=1
    did "write $UNIT_FILE (runs as $SVC_USER, not as root) and run systemctl daemon-reload"
  fi
fi

# ── 8. doctor, then start ─────────────────────────────────────────────────────────────────────────
DOCTOR_ARGS=(doctor --config "$CONFIG")
if service_active; then DOCTOR_ARGS+=(--no-port-check); fi
if [ "$DRY" = 1 ]; then
  plan "run: ainode ${DOCTOR_ARGS[*]} (warnings are shown; a failure stops the start)"
else
  doctor_rc=0
  doctor_out="$(as_user "$VENV/bin/ainode" "${DOCTOR_ARGS[@]}" 2>&1)" || doctor_rc=$?
  printf '%s\n' "$doctor_out" | sed 's/^/      /'
  if [ "$doctor_rc" -ne 0 ]; then
    die "ainode doctor reported failures (above): the service was not started. Fix them and run this script again."
  fi
  did "ainode doctor found no failure"
fi

if [ "$SYSTEMD" = 1 ]; then
  if [ "$UNIT_CHANGED" = 0 ] && service_enabled && service_active; then
    skip "$UNIT_NAME is already enabled and running"
  elif [ "$DRY" = 1 ]; then
    plan "systemctl enable $UNIT_NAME, then start it (restart if it was running with an older unit), then wait for /health"
  else
    systemctl enable "$UNIT_NAME" >/dev/null 2>&1
    if service_active; then systemctl restart "$UNIT_NAME"; else systemctl start "$UNIT_NAME"; fi
    did "enable and start $UNIT_NAME"
    healthy=0
    for try in $(seq 1 "$HEALTH_TRIES"); do
      if "$PY" - "$BIND" "$PORT" <<'PYEOF'
import sys, urllib.request
try:
    urllib.request.urlopen(f"http://{sys.argv[1]}:{sys.argv[2]}/health", timeout=2)
except Exception:
    sys.exit(1)
PYEOF
      then healthy=1; break; fi
      if [ "$try" -lt "$HEALTH_TRIES" ]; then sleep 1; fi
    done
    if [ "$healthy" = 1 ]; then did "the node answers on http://$BIND:$PORT/health"; else warn "the node did not answer /health in $HEALTH_TRIES tries (1 s apart): see 'journalctl -u $UNIT_NAME -n 50'"; fi
  fi
fi

# ── 9. what to do next ────────────────────────────────────────────────────────────────────────────
if [ "$DRY" = 1 ]; then
  plan "on a first install in a terminal, propose the node name $NAME and let the person change it, and ask whether to turn shell access for an AI on (off by default; ainode shell --enable asks for ACCETTO), then whether it may restart the service without a password; print the node name, the page URL (/ui), the node URL, the MCP URL, the token file path (never the token), the MAC and broadcast address and the Claude Desktop hint"
  exit 0
fi
# the name: proposed (ai-node-<machine name>) and changeable, asked only in a terminal on a first install without --name and without --yes
if [ "$CONFIG_NEW" = 1 ] && [ "$NAME_GIVEN" = 0 ] && [ "$YES" = 0 ] && [ -t 0 ]; then
  printf '\nName for this node [%s] (Enter keeps it; letters, digits, . _ - only): ' "$NAME"
  answer=""
  read -r answer || answer=""
  if [ -n "$answer" ] && [ "$answer" != "$NAME" ]; then
    if [[ "$answer" =~ ^[A-Za-z0-9._-]{1,64}$ ]]; then
      as_user sed -i "s/^name:.*/name: \"$answer\"/" "$CONFIG"           # as the service user, so the file keeps its owner
      NAME="$answer"
      if [ "$SYSTEMD" = 1 ] && service_active; then systemctl restart "$UNIT_NAME"; fi
      did "rename the node to $NAME ($CONFIG, service restarted)"
    else
      warn "'$answer' is not a valid name: kept $NAME"
    fi
  fi
fi
# shell access for an AI: OFF unless a person turns it on. Asked only in a terminal on a first install; `ainode shell --enable` itself shows the risks and wants ACCETTO typed
if [ "$CONFIG_NEW" = 1 ] && [ "$YES" = 0 ] && [ -t 0 ] && grep -q '^token_sha256:' "$CONFIG"; then
  printf '\nLet an AI assistant run commands on this machine (shell access)? It is OFF by default and it is risky: turning it on shows the risks and asks you to type ACCETTO. Turn it on now? [y/N] '
  answer=""
  read -r answer || answer=""
  if [ "$answer" = y ] || [ "$answer" = Y ]; then
    if as_user "$VENV/bin/ainode" shell --enable --config "$CONFIG"; then
      if [ "$SYSTEMD" = 1 ] && service_active; then systemctl restart "$UNIT_NAME"; fi
      did "turn on shell access ($CONFIG, service restarted)"
      if [ ! -e "$RESTART_FILE" ]; then
        printf '\nAlso let it restart this node'"'"'s service without a password (only: systemctl restart %s, nothing else), so it can update the node by itself? [y/N] ' "$UNIT_NAME"
        answer=""
        read -r answer || answer=""
        if [ "$answer" = y ] || [ "$answer" = Y ]; then write_restart_rule; fi
      fi
    else
      warn "shell access was not turned on. To do it later: $VENV/bin/ainode shell --enable --config $CONFIG"
    fi
  fi
fi
SCHEME=http
if grep -q '^tls_cert:' "$CONFIG"; then SCHEME=https; fi
printf '\nAI-Launcher-Pro is installed.\n'
printf '  node name:       %s (to change it later: edit name: in %s and restart the service)\n' "$NAME" "$CONFIG"
if grep -q '^shell_access: true' "$CONFIG"; then
  printf '  shell access:    ON (an AI with the token can run commands here; turn it off: %s/bin/ainode shell --disable --config %s)\n' "$VENV" "$CONFIG"
else
  printf '  shell access:    off (to let an AI run commands on this machine: %s/bin/ainode shell --enable --config %s)\n' "$VENV" "$CONFIG"
fi
printf '  open the page:   %s://%s:%s/ui   <- the node'"'"'s control room, in a browser on this network\n' "$SCHEME" "$BIND" "$PORT"
if [ "$NO_TOKEN" = 0 ] && grep -q '^token_sha256:' "$CONFIG"; then
  printf '                   the page asks for the token once: cat %s\n' "$TOKEN_FILE"
fi
printf '  node URL:        http://%s:%s\n' "$BIND" "$PORT"
printf '  MCP URL:         http://%s:%s/mcp\n' "$BIND" "$PORT"
if [ "$NO_TOKEN" = 1 ] || ! grep -q '^token_sha256:' "$CONFIG"; then
  printf '  token:           none (anyone on the LAN can call this node; run: %s/bin/ainode token --write %s)\n' "$VENV" "$CONFIG"
else
  printf '  token file:      %s (mode 600; the token itself is never printed)\n' "$TOKEN_FILE"
fi
NODE_MODE="$(sed -n 's/^mode:[[:space:]]*\([a-z_]*\).*/\1/p' "$CONFIG" | head -n 1)"          # what the config says now, not what a new install would write
if [ "$NODE_MODE" = operational ]; then
  printf '  mode:            operational (this config can load models and shut the machine down)\n'
else
  printf '  mode:            %s (look only). Edit %s, set mode: operational and restart the service to load models.\n' "${NODE_MODE:-read_only}" "$CONFIG"
fi
printf '  identity (to wake this machine from another one on the LAN):\n'
as_user "$VENV/bin/ainode" identity --config "$CONFIG" 2>/dev/null | sed 's/^/      /' || printf '      (could not read the network interfaces)\n'
printf '  Claude Desktop:  python scripts/build_mcpb.py, then install dist/ai-node.mcpb and set the MCP URL above (see clients/claude-desktop/README.md)\n'
if [ "$HELPER_ON" = 1 ]; then
  printf '  root helper:     %s (recipes stay OFF: set recipes_enabled: true in %s, which needs a token; the recipes only run when a person approves a plan)\n' "$HELPER_FILE" "$CONFIG"
fi
if [ "$FANS_ON" = 1 ]; then
  printf '  fan daemon:      %s installed, NOT started (probe the fans, edit %s, then systemctl enable --now ainode-fans; the node page shows a Fans card once it runs)\n' "$FANS_BIN" "$FANS_CONF"
fi
printf '  next steps:      add presets to %s/presets and the GPU device files to %s, then: %s/bin/ainode doctor --config %s\n' "$ROOT" "$CONFIG" "$VENV" "$CONFIG"
