# Parity with the NODE_B scripts (`flux_ctl.sh` + `flux_model.sh`)

The node must do at least what the old scripts do, with the same results. This table is checked by tests:
`tests/test_parity_map.py` (every old command has an action) and `tests/test_parity_flux_model.py`
(the real `flux_model.sh` is executed with a fake `docker`, and the node must build exactly the same `docker run`
command for every model and every GPU choice).

| Old command | Action | Level | Notes |
|---|---|---|---|
| `stato` | `node_status` | read | containers with GPU, port and state; video memory per GPU; temperatures and fans (a fan at 0 RPM is reported in `alarms`, unless its card is cooler than `fan_stop_ok_below_c` (zero-RPM mode) or the owner listed it in `sensors_ignore`; then `ignored` names it) |
| `carica <model> <0\|1\|both> [ctx]` | `preset_load_start(preset, gpu, context)` + `job_result(job_id)` | preset | removes containers on the requested GPUs, starts the model, waits for `/health` = 200 |
| `ferma <model>` | `preset_stop(preset)` | preset | |
| `log <model>` | `preset_log(preset, lines)` | read | |
| `sistema` | `node_system` | read | uptime, memory, disk |
| `gpu` | `node_gpu` | read | `rocm-smi` use, memory, temperature, power |
| `contenitori` | `node_containers` | read | every Docker container |
| `immagini` | `node_images` | read | |
| `porte` | `node_ports` | read | `ss -ltn` |
| `processi` | `node_processes` | read | 15 busiest processes |
| `spegni` | `node_shutdown` | preset | stops the node's containers, then `shutdown -h +1` |
| `annulla` | `node_shutdown_cancel` | preset | `shutdown -c` |

The node calls `/usr/sbin/shutdown -h +1 Shutdown-requested-by-ainode` and `/usr/sbin/shutdown -c`; `install.sh` allows exactly those two (the old script's line had a trailing `*`):

    node_user ALL=(root) NOPASSWD: /usr/sbin/shutdown -h +1 Shutdown-requested-by-ainode, /usr/sbin/shutdown -c

`power: systemd` in the node's config is the alternative with no sudo at all: `node_shutdown` still waits one minute, counted by the node, then runs `systemctl poweroff` as the node's user; `node_shutdown_cancel` stops it in that minute. `node_suspend` runs `systemctl suspend`. This needs a polkit rule that lets the user power off and suspend the machine, and `doctor` does not check that rule. The default stays `power: sudo`. Used on the NODE_C relay, which must not have sudo for its own power.

## Differences, on purpose
- **A model that never answers is removed** (the old script left the half-started container running). The wait is `load_timeout_seconds` (180 by default, like 90 x 2 s).
- **The Docker image is checked first** (`docker image inspect`, once per distinct image, for every step of a profile before the first step starts). A missing image is refused at once with "Nothing was changed"; nothing is freed for a model that could not start.
- **Published port**: by default only on the node's own address (`model_bind`, see `architecture.md`; loopback when `network: any`); `publish: all` gives the old behaviour (every interface) on private networks only, and `ainode doctor` warns about it because the model servers have no authentication (it fails for a public or wildcard `model_bind`).
- **Context**: a client may pass a context only within the preset's limit (`context_max`, or the largest value listed in the preset).
- **Job instead of a long SSH call**: `preset_load_start` returns at once; follow it with `job_result`.
- **Wake-on-LAN** stays outside the node (a powered-off machine cannot wake itself): the orchestrator sends it, using the MAC reported by `node_inventory`.

## Moving the presets over
    ainode import-presets /path/to/flux_model.sh --out presets
It writes one YAML per model into `presets/` (the node's live folder, ignored by git) and prints the `gpus:` block for `config.yaml`. After that the YAML files are the source of truth.
Use `container_prefix: flux-` while both systems run side by side.

## Manual check of `install.sh` on a fresh Ubuntu Server VM
The automated tests run the script against stub commands; these things only a real machine proves. Tick them on a clean Ubuntu Server 22.04/24.04 (no Docker needed for the first pass).
1. `./install.sh --dry-run` as a normal user: the plan is printed, nothing changes (`git status` clean, no `.venv`, no `/etc/sudoers.d/ainode`, no unit).
2. `sudo ./install.sh --yes`: ends with the node URL, MCP URL, token file path (no token on screen), MAC and broadcast. `systemctl status ainode` is active, `ps -o user= -C ainode` is your user.
3. `curl http://<ip>:8700/health` answers from the VM and from another machine on the LAN; it does not answer on a public address.
4. `sudo cat /etc/sudoers.d/ainode` has the one line with the two exact shutdown commands (no `*`); `sudo visudo -c` is clean; `sudo -l -U <you>` lists only those two commands; `sudo -l -U <you> /usr/sbin/shutdown -r now` and `... -h +1 anything else` are refused. A node installed with the older wildcard line gets the exact line when `install.sh` runs again.
5. `sudo ./install.sh --yes` again: every step says SKIP, the service is not restarted, `config.yaml` and the token file are unchanged (`sha256sum`).
6. Docker missing: a warning, not an error. Install Docker by hand, run the script again: it adds you to the `docker` group (log out and in, `sudo systemctl restart ainode`) and `ainode doctor` has no docker warning.
7. Reboot: the service is up without a login. Stop Docker: `ainode doctor` warns, the node keeps answering.
8. In `read_only`, `node_shutdown` is refused; after `mode: operational` + restart, `node_shutdown` schedules the shutdown and `node_shutdown_cancel` cancels it (check `shutdown --show` or the console message); `sudo -n /usr/sbin/shutdown -r now` is refused.
9. `sudo ./install.sh --uninstall`: service, unit, sudoers file, venv removed; `config.yaml`, `token.txt`, `audit.jsonl`, presets and profiles are still there. A second `--uninstall` is harmless.

## Manual check of the GPU backends on real hardware
The suite fakes `docker`, `nvidia-smi` and sysfs; none of it proves a real card works. For each backend you own, on a machine with Docker and an image built for it:
1. `ainode doctor --config config.yaml`: the `gpu <backend> ...` lines are `ok` (or a warning that says what to install). Nothing about GPUs may make it fail.
2. `curl` or MCP `node_gpu`: your card appears with its `backend`, memory (`total_mb` plausible), and temperature/load/power where the driver gives them; the others are `available: false` with a reason, not an error.
3. Load one small preset on that card (`preset_load_start`), follow `job_result` until ready, then `curl http://<model address>:<port>/health` answers 200. Check the container is on the card: nvidia `nvidia-smi` shows the process; amd/intel/vulkan `radeontop` / `intel_gpu_top` / the engine log shows the device.
4. `docker inspect` of the container: nvidia has `--gpus`/CDI and the label `ainode.gpus`, no `/dev/dri` device; vulkan/intel have their render node and the groups `video` and `render`; rocm has `/dev/kfd` and `video` (and `render` only with `rocm_render_group: true`).
5. NVIDIA: try both `nvidia_mode: gpus` (needs nvidia-container-toolkit, `docker info` lists `nvidia`) and `nvidia_mode: cdi` (`nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`). With two cards also try `both` (the `--gpus "device=0,1"` quoting).
6. Two models on two cards of different backends: loading the second must not stop the first; loading on a busy card stops only the container that holds it.
7. `preset_stop`: the container is gone and the card is free again.
8. Unplug-style failures: stop the driver tool (`mv /usr/bin/nvidia-smi ...`): `node_gpu` marks only those cards unavailable, `ainode doctor` warns.

## Manual check of the Claude Desktop extension with a token (needs the real app)
Install `dist/ai-node.mcpb` (version 1.1.0) on the machine that runs Claude Desktop, on a node that has a token.
1. Put the node address and the token in the extension's settings. The extension starts and the node's tools appear (quit the app completely after a node update, see the extension README).
2. `ps aux | grep mcp-remote` and `cat /proc/$(pgrep -f mcp-remote | head -1)/cmdline | tr '\0' ' '` show the `Authorization: Bearer <token>` argument (a known trade-off: the token is visible in the process list of this computer).
3. `grep -rl "<the token>" ~/.config/Claude/logs` prints nothing. If it prints a file, remove the extension and its saved setting.
4. With the token field left empty, on a node WITHOUT a token: the tools appear (this is what shows how the app substitutes an empty optional field). On a node WITH a token and an empty field: the node answers 401 and the app shows no tools.

## Manual check of the recipe engine (8a) on a real machine
1. Set `token_sha256` (`ainode token --write config.yaml`), `recipes_enabled: true`, `recipe_images: [<an image you can pull>]`, `mode: operational`, restart. `ainode doctor` shows `recipes: on`.
2. `recipe_plan` for `image_pull` with that image: the step is `docker pull <image>` and its check; nothing was pulled. With an image that is not in the list: refused with the list. Without a token the call is `401`.
3. Wait 11 minutes and try `recipe_apply`: "expired". Make a new plan, apply it: `job_result` shows the pull's output and `verified: true`; `docker image ls` has the image. The same `plan_id` again: "already applied". `audit_tail` has the plan, the apply, the step (with its argv) and the job.
4. Pull a name that does not exist in the registry (add it to `recipe_images` first): the job fails with the daemon's message and nothing else ran.
5. `amd_gpu_access` on the AMD node: `already_done` lists the driver, `/dev/kfd`, render nodes, groups and `rocm-smi`; on a machine without the driver `missing` explains what to install. `recipe_apply` on it is refused ("only reports"). Nothing is installed.
6. With `recipes_enabled: false`: `recipe_list` works (`enabled: false`), `recipe_plan` and `recipe_apply` answer 403 "recipes are off".
Not covered by the tests: a real `docker pull` (network, registry, disk) and the real `/proc/modules`, `/dev/kfd` and group lookups.

## Manual check of the root helper and the root recipes (8b) on a fresh Debian/Ubuntu machine
Run these on a disposable VM (the recipes install Docker, the NVIDIA toolkit and a systemd unit). The tests fake `apt`, `systemctl`, `ethtool` and `nvidia-ctk`; **what was checked for real in the sandbox**: the helper copied to `/usr/local/sbin` as root, real `sudo` allowing exactly the listed recipe ids (and refusing an unknown id, an extra argument and `--show`), a real run as an unprivileged user through sudo (`docker_group`: `usermod`, `id -nG`, the JSON lines), a real failure (`amd_gpu_access` on a machine without a `render` group), Docker's key fingerprint and its deb822 sources file with real `apt-get update` and a simulated `apt-get install --no-remove` of the five Docker packages on Ubuntu 24.04/amd64. **Not checked**: a complete real `docker_install`, the NVIDIA recipe (its network address was not reachable from the sandbox: the key URL, its fingerprint and the `$(ARCH)` repository line are from NVIDIA's documentation), `wol_enable`, Debian, arm64, syslog.
1. `sudo ./install.sh --with-recipes --yes`: the helper exists (`ls -l /usr/local/sbin/ainode-recipe`: root root, 755, and `/usr/local` and `/usr/local/sbin` not writable by others), `sudo cat /etc/sudoers.d/ainode` has the two lines (shutdown; the helper with each recipe id spelled out). `sudo visudo -c` is clean. A second run changes nothing.
2. Without `recipes_enabled` the recipes answer 403. Set `recipes_enabled: true` (with the token), restart. `ainode doctor` shows `recipe helper: ok ... sudo allows its 5 recipes`.
3. As the node's user: `sudo -n /usr/local/sbin/ainode-recipe nope`, `... docker_install extra`, `... --show docker_install` and `sudo -n /usr/local/sbin/ainode-recipe` are all refused by sudo; `/usr/local/sbin/ainode-recipe --show docker_install` (no sudo) prints the plan.
4. `chmod g+w /usr/local/sbin/ainode-recipe` as root, then `sudo -n ... docker_group`: the helper refuses ("writable by its group or by others"); `doctor` warns; `recipe_plan` offers no steps. Fix the mode.
5. `docker_install` on a machine without Docker: `recipe_plan` shows nine steps, with the sources file content; after approval `recipe_apply` and `job_result`: every step `ok`, `docker --version` works, `systemctl is-active docker`. On Fedora, Mint, armhf or with `docker.io` installed the plan refuses with a message and no steps. `/etc/apt/sources.list.d/docker.sources` and `/etc/apt/keyrings/docker.asc` exist; `apt-cache policy docker-ce` shows Docker's repository.
6. `docker_group`, then restart the service: the node can start containers (`docker ps` works for it). `audit_tail` has the plan, the apply, every step with its argv and the job; `journalctl -t ainode-recipe` (or `/var/log/auth.log`) has the helper's own lines.
7. `nvidia_container_toolkit` on a machine with an NVIDIA GPU and driver: **read the plan first, it restarts Docker**. After it, `docker info` lists the `nvidia` runtime, `/etc/cdi/nvidia.yaml` exists, and a model loads with `nvidia_mode: gpus` and with `cdi`. Without a driver the last step fails and the plan warned about it.
8. `wol_enable` on a wired machine (install ethtool first): `sudo /usr/local/sbin/ainode-recipe --wol-interfaces` lists only the wired interface(s) whose `sudo ethtool <if>` shows `Supports Wake-on:` with a `g` (not `wlan0`, and **not a cellular modem such as `wwan0`** — on a laptop with a modem check that it is absent from the plan); `systemctl is-enabled ainode-wol@<if>`, `ethtool <if>` shows `Wake-on: g` (as root), it survives a reboot; wake it from another machine (`node_wake`). The sudoers file has the exact line `<helper> --wol-interfaces`.
   Engine path: load a model with `ghcr.io/ggml-org/llama.cpp:server` and `engine_paths: {...: /app/llama-server}`; `docker inspect` shows `Path: /app/llama-server` and `WorkingDir: /app`, `/health` answers.
9. `amd_gpu_access` on an AMD machine whose user is not in `video`/`render`: the plan has the `usermod -aG video,render <user>` step; after applying and restarting the service `id -nG` shows both groups.
10. `sudo ./install.sh --uninstall` removes the helper and the sudoers file; Docker, the toolkit and the other results of the recipes stay (see each plan's `undo`).

## Manual check on the old laptop (Fujitsu LifeBook E series, no GPU)
Models on the CPU, a laptop as a node. The tests use cpuinfo and sysfs fixtures and a fake docker; none of this proves it on real hardware.
1. `./install.sh` (or `sudo ./install.sh --yes`), set `mode: operational`, copy `examples/presets/example-cpu.yaml` to `presets/` with a small quantized model (a 1-3B Q4 gguf) and images you have built for your CPU's level. `gpus` stays empty. `ainode doctor`: the `cpu` line names the CPU and its level, `preset GPUs` says the node runs models on the cpu, `preset cpu levels` is ok (or lists what this CPU cannot run), `power` says AC or battery.
2. `node_identity`: the wired interface's MAC and the Wake-on-LAN state (the wired port only; often not supported on laptops).
3. `node_inventory`: `cpu.features` and `cpu.level` match `grep -m1 flags /proc/cpuinfo` (check avx2 / fma / f16c / bmi2 by eye); `accelerators` lists an NPU if the laptop has one, with `usable_by_node: false`.
4. `preset_load_start(preset, "cpu")`, follow `job_result` until ready. `docker inspect` of the container: no `Devices`, no extra groups, label `ainode.gpus=cpu`, and the engine log shows the threads (`--threads` = physical cores - 1). A preset whose images are all above your level is refused with the clear message and nothing stops. `curl http://<node>:<port>/health` answers 200 and a short completion works.
5. `node_status`: `containers[].gpus` is `["cpu"]`; `cpu.packages[0].temperature_c` and `frequency` are plausible next to `sensors` / `lscpu`; `cpu.load` moves while a prompt runs. Run a long prompt with the lid closed on AC and with the `logind.conf` lines set (README): the node must stay up. Under sustained load `cpu.throttling` and `warnings` appear if the CPU throttles (compare `grep . /sys/devices/system/cpu/cpu*/thermal_throttle/*_count`).
6. Unplug the charger: `cpu.battery.on_battery` becomes true and `ainode doctor` warns. Plug it back.
7. `preset_stop`: the container is gone. Loading a second cpu preset stops the first; one with `cpu_exclusive: false` does not.
Not covered by the tests: the real `/proc/cpuinfo` and `/sys` of a laptop (hwmon names, `thermal_throttle`, RAPL being root-only), the real docker run on a CPU-only host, whether the engine honours `-ngl 0` and `--threads` in your image.

## Manual check of detection and diagnostics (laptop with Intel HD 4600, 8086:0416)
Tests use sysfs/ip fixtures and a fake systemctl; none of this proves real hardware.
1. `ainode gpus`: the Intel GPU is listed with `8086:0416` as *seen but not usable*, the printed block has no active entry for it; `node_info.gpus_detected` and `ainode doctor` say the same. On a machine with a Radeon/NVIDIA card the block names `rocm`/`nvidia` (or `vulkan`) and the right `render_node`.
2. `ainode doctor` with the node RUNNING: the port line is ok ("held by this node"); with another program on the port it fails. With zero presets: "no presets found".
3. `bind: <interface name>`: the service starts; change the lease (`dhclient -r; dhclient` or the router) and restart: it follows. With a fixed `bind: <ip>` on a DHCP interface `ainode doctor` warns.
4. `node_suspend`: the machine suspends after 5 s; a magic packet over the cable (`wakeonlan` from another PC) wakes it in seconds; the sudoers drop-in has the `systemctl suspend` line (`sudo -n -l`).
5. `node_identity`: `wake_paths` lists the wired port only (WoL `g`); the wifi MAC and `wwan0` are not in it.
Not covered: the real llama.cpp Vulkan rejection, real DHCP renewal, real suspend/resume, real sudo.
