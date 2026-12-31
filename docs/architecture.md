# Architecture (milestones M1-M2)

Status: feature-first phase. The skeleton keeps a **minimal safety floor** and postpones the rest on purpose
(the repository is private). See "Deliberately postponed" below.

## One layer, three doors

```
MCP (/mcp) ─┐
REST (/api) ─┼─> NodeService.dispatch(name, args, source) ──> permission check ──> action ──> Executor ──> docker, shutdown...
Web (/ui)  ─┘                       └──> AuditLog (every call, allowed or refused)
```

Everything a client can do is a method of `NodeService` decorated with `@action(Level.X)`.
Adding one method makes it appear as an MCP tool and as a REST route; there is no second place to
keep in sync, so a button and an MCP tool cannot end up with different barriers.

| Module | Role |
|---|---|
| `config.py` | Reads `config.yaml`; validates the bind address (private IPv4 only) and the token hash |
| `executor.py` | The only place that runs commands: argument lists, never a shell. Tests swap in a fake |
| `permissions.py` | Levels (0 read, 1 preset, 2 recipe) and modes (`read_only`, `operational`) |
| `audit.py` | Append-only JSON lines of every call; secrets are masked; moved to `archive_dir` by size (`audit_max_mb`); a line that cannot be written goes to the node's log and `node_status` warns |
| `alerts.py` | Which warnings cannot wait (`Critical`), said by what found them; `node_status.warnings_level` |
| `heat.py` | A card too hot, or hot with its own fan almost still (`gpu_heat`), judged on every reading of the history; and the memory of critical alarms (`alert_memory_hours`, `node_status.recent_alerts`, `node_alert` lines in the audit log) |
| `trend.py` | One line per hour (lowest, average, highest of each reading, and which card was behind each GPU number), kept for good in `trend_file` |
| `statefile.py` | The one way the small state files are written (temporary file and rename) and the end of a log is read; the archive (`archive_dir`), where full logs are moved and never deleted |
| `presets.py` | One validated YAML file per model; launch arguments come only from here |
| `inventory.py` | CPU (AVX flags), memory, interfaces (MAC, speed, IPv6 state) from `/proc` and `/sys` |
| `service.py` | The action layer (`dispatch`) |
| `launcher.py` | Plans and runs model loads/stops from presets (image check, GPU freeing, `docker run`, health wait) |
| `jobs.py` | Long operations as jobs: start returns an id, `job_result` waits a little |
| `shared.py` | The dict for what several threads read while a load changes it (presets, profiles) |
| `clockdoubt.py` | A log with entries later than now: is the clock behind, or were they written with the clock ahead (`clock_doubt_hours`)? |
| `hardware.py` | Parsers for `rocm-smi` and `sensors` output |
| `tokens.py` | Writes the token (0600 file) and its hash into the config as text; checks that they match |
| `profiles.py` | Profiles: named sets of steps (a preset on a GPU, or a model file with an engine and its own settings), validated at startup |
| `identity.py` | Interfaces with MAC, IPv4, broadcast and the best-effort wake-on-LAN state (sysfs; `ip -j`, or an ioctl fallback) |
| `wol.py` | The Wake-on-LAN magic packet and its UDP sender (no shell) |
| `gpuid.py` | Which card is which: PCI address by render node, the card's own serial (`unique_id`), the slot link. Every other module asks here; `cardN` and tool indexes are never an identity; and which cards must never be read (`gpu_no_read`: `tests/test_gpu_no_read.py` watches every file opened and command run) |
| `importer.py` | One-time import of presets from the existing `flux_model.sh` |
| `server.py` | One ASGI app on one port: MCP, REST, `/health`, `/ui`; Host and token guard |
| `cli.py` | `ainode serve`, `ainode doctor`, `ainode token` |

## Where the files live
- `presets/` and `profiles/` are the node's **live** folders (a real user keeps their own files there). Git ignores their `*.yaml`; only a `.gitkeep` is tracked, so
  the folders exist in a fresh checkout and a real install never conflicts with the repo.
- `examples/presets/` and `examples/profiles/` hold the example files, to be copied by hand. Neither the node nor the tests read them from there at run time.
- An empty or missing `presets/` or `profiles/` is valid: `ainode doctor` warns ("0 preset(s)") and the node starts with nothing to load.
- `config.yaml`, `audit.jsonl`, `token.txt` and `*.token` are local state and are ignored too.

## Permission levels

| Level | Examples | Rule |
|---|---|---|
| 0 read | `node_info`, `node_inventory`, `node_status`, `node_system`, `node_disks`, `node_inference`, `node_history`, `node_trend`, `node_pcie`, `node_gpu_health`, `node_fans`, `model_search`, `model_load_options`, `model_load_preview`, `node_logs`, `node_network`, `node_gpu`, `node_containers`, `node_images`, `node_ports`, `node_processes`, `preset_list`, `preset_log`, `profile_list`, `node_identity`, `node_peers`, `job_result`, `audit_tail`, `audit_history`, `archive_list` | always allowed |
| 1 preset | `preset_load_start`, `model_load_start`, `preset_stop`, `profile_load_start`, `profile_stop`, `profile_save`, `profile_trash`, `node_wake`, `node_shutdown`, `node_shutdown_cancel`, `node_suspend`, `node_benchmark_start`, `archive_trash` | only in `operational` mode |
| 2 recipe | `recipe_apply` | `operational` mode AND `recipes_enabled: true` (which needs a token); two-phase plan, see "Recipes" |
| 3 shell | `shell_run`, a free shell as the node's user | `operational` AND `shell_access: true` (see below) |
| never | a tty on the node, deleting data on its own, touching keys or the network setup | no function exists |

**Low protection (`lan_trust`).** On a LAN the owner controls (for example the two machines of a home lab joined by a cable), the token is more friction than protection. `lan_trust: [CIDR, ...]` (private networks only, never with `network: any`) makes the node skip the token for callers whose address is inside those networks, and lets `recipes_enabled`, `ui_control` and `shell_access` be on without a `token_sha256`. When one of them is on without a token, callers outside `lan_trust` get 403 on everything but `/health`, `/ui` and the share door. The typed ACCETTO for the shell and the model files' own share token are unchanged; the audit log keeps every caller's address; `ainode doctor` warns while the level is on. The source address is what the node sees: behind a proxy that is the proxy.

The mode lives in `config.yaml` and is changed by hand on the machine, never through MCP or the web page.

## Safety floor already present

- By default (`network: private`) the daemon binds to **one private IPv4 address** (10/8, 172.16/12, 192.168/16, or loopback for tests).
  IPv6, `0.0.0.0`, host names and public addresses make it refuse to start, with the reason (see "Exposure rule" below for the deliberate way out).
- Commands are argument lists; there is no shell and no tty.
- The `Host` header must be acceptable in every mode: the node's own address and port, or a name in `allowed_hosts` (see below).
- Every call is audited; the web page, MCP and REST share the same checks.
- Optional token (`ainode token`): when configured, everything except `/health` and `/ui` requires
  `Authorization: Bearer <token>`. Only the SHA-256 is stored.
- **Trusted browsers** (the web page): the page asks for the token once; `POST /ui/register` (which needs the token) gives that browser a random
  secret in an `HttpOnly`, `SameSite=Strict` cookie, and the node keeps only its SHA-256 in `devices.json` (mode 0600, at most 20 devices). The token is
  never kept in the browser. The cookie is accepted for **`GET /api/<action>` (level 0 only) and `POST /ui/forget`, nothing else** (and `POST /ui/act` for the page's actions only when the owner turned `ui_control` on, see below): not MCP, not any
  action that changes something, not registering more browsers. The network checks are switched with the action `network_checks_set` (level PRESET, through `POST /ui/act`, so `ui_control` and the audit apply; stored in `prefs_file`), the same from the page and from MCP. Reads made by a trusted page are not audited one by one (it refreshes every 10 s);
  **models by card, and loading from the page.** The page shows each card with the model running on it, the CPU slot, "all cards together" and the profiles (`preset_list`, `profile_list`, `node_status`: reads only). The buttons that load and stop appear only when the owner set
  **History and archive window.** The button in the *Curves* card opens curves over days, months or years (`node_trend`), the calls and failures per period (`audit_history`) and the archive (`archive_list`; `archive_trash` with `ui_control`, after a confirmation).
  **Benchmark popup.** The header's *Benchmark* button opens a dialog with the speed of each preset (reading the prompt and writing, in tokens per second, the fastest marked per prompt size, from `benchmark_results`) and the history of tests; it works for any engine because results are kept per preset. With `ui_control` it also has a form that starts a test (`node_benchmark_start`, followed as a job) after a confirmation. The text for a report to an engine's authors is not built by the page: ask the assistant, which has the table and the context.
  `ui_control: true` in `config.yaml` (by hand, like `recipes_enabled`; refused without a token) AND the node's mode is `operational`. Then a trusted browser, or the token, may `POST /ui/act` with `{"action", "args"}` for exactly four actions (`UI_ACTIONS` in `server.py`:
  `preset_load_start`, `model_load_start`, `preset_stop`, `profile_load_start`, `profile_stop`, `profile_save`, `profile_trash`, `node_benchmark_start`); no shutdown, no wake, no recipe, no free action name. The request must carry `X-AINode-UI: 1` (a custom header a page on another site cannot add without a CORS preflight, which the node never allows), an `Origin`, if
  sent, must be the node's own, the cookie is `SameSite=Strict`, and the call goes through `service.dispatch` like every other door (same permission levels, an audit line with `source: ui`, a refused call is audited as failed). The page asks for confirmation before each click and follows a load's job until it ends.
  Without `ui_control` a trusted browser's POST to `/ui/act` is a 401 (the cookie opens nothing), and with the token it is a 403 that names the switch.
  failures and registrations are. `ainode devices` lists the browsers and `--revoke ID` removes one. Without TLS the cookie travels in clear text on the
  private network, like the token does.

## Exposure rule and security modes
Three independent settings, each a deliberate choice of the owner, edited by hand on the machine (never through MCP, REST or the web page):

| Setting | Values | Meaning |
|---|---|---|
| `mode` | `read_only` / `operational` | whether preset-level actions are allowed |
| `token_sha256` | optional | one token per node, the same for MCP, REST and the web page; a manager of several nodes keeps one token per node |
| `network` | `private` (default) / `any` | `private`: one private IPv4 address. `any`: a public or IPv6 address, or `0.0.0.0` |

**`network: any` without a token is refused**: the node does not start and `ainode doctor` fails. The four combinations:

| | no token | token |
|---|---|---|
| `private` | allowed, with a warning (for tests) | allowed |
| `any` | **refused** | allowed; `doctor` and `serve` warn when there is no TLS |

- Optional `tls_cert` / `tls_key` (both or neither, files must exist) make uvicorn serve HTTPS. They work in both modes; the URL then starts with `https://`.
- The Host check keeps working in every case. The port must be the node's. A **name** must be listed in `allowed_hosts` (optional list, names without scheme or port,
  for example the name in a TLS certificate). An **IP address** must be the node's own `bind` address, or any IP address when the node listens on every
  interface (an IP literal cannot be forged by a DNS trick). IPv6 must be written in brackets (`[::1]:8700`).
- With `0.0.0.0` or `::` the MCP SDK's own Host/Origin check cannot know the names in advance, so it is switched off there and the node's guard, which runs first on
  every route, is the only check. With one specific address both checks apply.
- The IPv6 warning of `doctor` is for `network: private` only; with `any`, IPv6 is allowed on purpose.
- `/health` answers `{"status": "alive"}` only when `network: any` (no node name for strangers); on a private network it also gives `"node"`.

### The models' own ports
The model servers (llama-server) have no authentication, so the node token does not protect their ports. Where `docker run -p` publishes them is `model_bind`:

| `network` | `model_bind` | published on |
|---|---|---|
| `private` | not set (default) | the node's own address |
| `any` | not set (default) | `127.0.0.1`: this machine only |
| either | an IP address | that address (IPv6 as `[addr]`) |
| `private` | `publish: all` (old option) | every interface; `doctor` warns |
| `any` | `publish: all` | refused: the node does not load the config |

`ainode doctor` **fails** (exit code 1) when the address is not a private LAN address or loopback (10/8, 172.16/12, 192.168/16, 127/8, `::1`, unique-local `fc00::/7`, or inside
`trusted_networks`) or is a wildcard (`0.0.0.0`, `::`), on any network, and for any case under `network: any`. `publish: all` on a private network is only a **warning**: it is what
the old `flux_model.sh` did and the node is still bound to a private address. `ainode serve` prints a warning in every one of these cases. The node still starts: opening the models is
the owner's decision, but it is not silent.
A load reports the `address` the model answers on. A node that must serve models to other machines over a public network should put an authenticating proxy in front of them.

### Trusted networks
`trusted_networks: [CIDR, ...]` (optional, empty by default) lists networks the owner declares private, typically `100.64.0.0/10` for Tailscale. Addresses inside them count as private
for `bind` under `network: private` (also IPv6, if the IPv6 network is listed), for `model_bind` and for `doctor`'s verdicts on the models' ports. Rules: each entry is a valid CIDR
(`/32` and `/128` allow a single address; host bits must be zero); entries wider than /8 (IPv4) or /16 (IPv6) are refused because they would stop the "private" rule from meaning
anything; a wildcard or multicast address is never private, whatever the list says. With the default empty list nothing changes: the classification is exactly the one described above
(a test pins it address by address). `ainode doctor` shows the list so that it is never silent.

## Detection and diagnostics
- **GPUs (`gpudetect.py`, `ainode gpus`, `node_info.gpus_detected`, `ainode doctor`).** Every `/dev/dri/renderD*` is read from sysfs: PCI vendor and device (`device/vendor`, `device/device`), driver, PCI address, the matching `card*` node, integrated GPUs included (an Intel GPU at `00:02.0` is marked `integrated`).
  Vendor -> backends: `0x1002` AMD -> rocm (vulkan first when there is no `/dev/kfd`, which is the case for Polaris and for machines without the ROCm host driver), `0x8086` Intel -> vulkan or intel (vulkan suggested), `0x10de` NVIDIA -> nvidia (index = rank by PCI address, `nvidia-smi`'s default order: an assumption) or vulkan; any other vendor gets no suggestion.
  **Detected is not enabled.** The node enables nothing: `ainode gpus` prints the table and a `gpus:` block (it parses as the real config and is tested to load) for the person to paste after checking. **"Seen but not usable":** sysfs cannot tell whether the engine can use a card, so `usable` is `null` ("not tested") except for cards seen failing on a real machine, which are in a short table (`KNOWN_UNUSABLE`): today the Intel HD Graphics 4600 (`8086:0416`), which llama.cpp's Vulkan backend finds and rejects ("does not support 16-bit storage"). Those get `usable: false`, are left out of the pasted block (as a comment with the reason) and the doctor lists them as seen-but-not-usable; the cpu is the way to use that machine.
- **`ainode doctor`:** with no presets it says "no presets found" (not "presets cannot be loaded"). A port held by **this node itself** is `ok` ("in use by this node itself, which is running"): the doctor asks `GET /health` (with the node's own certificate when it serves TLS, nothing is switched off) and requires `status: alive` and, when the answer names a node, this node's name; any other holder is still a failure.
- **The bind address.** `bind` may be the **name of a network interface** (`bind: enp3s0`): the node takes that interface's IPv4 address when it starts, then every rule for a written address applies (private LAN only...). The reason: the node listens on one exact address, and after DHCP changes it the service stays "activating" because it cannot bind. With an interface name a restart picks up the new address (`Restart=on-failure` retries until the interface has one). **Limit:** the address is read when the node starts; if DHCP changes it while the node is running the node keeps listening on the old one until restarted. The doctor warns when the bind address was given by DHCP (`ip -j` marks it `dynamic`; the warning suggests a reservation in the router or the interface name) and its failure message for an address the machine does not have mentions DHCP.
- **`node_suspend`** (level 1, next to `node_shutdown`): stops the model containers and runs `sudo -n /usr/bin/systemctl suspend` about 5 seconds later (after the answer is sent; there is no cancel). It returns `can_be_woken` and `wake_paths`, with a warning when no wired interface has wake-on-LAN enabled.
- **Which interface can wake this node (`node_identity`).** Every interface has a `medium` (`wired`, `wireless`, `modem`, `virtual`, `other`; a `ww*` interface is a modem even though sysfs shows it as wired) and `wake.can_wake_node`: true only for a wired device the kernel says can wake the system. `wake_paths` lists those (name, MAC, broadcast addresses, whether the kernel flag is enabled): the only MACs to use to wake this node; a wifi MAC is never in it. That the card wakes on a magic packet (`g` in `ethtool`'s `Supports Wake-on`) can only be read as root, so it is not claimed here: the `wol_enable` plan checks it. `node_peers` is unchanged: it lists the neighbours THIS node may wake.

## Identity, Wake-on-LAN and neighbours
Wake-on-LAN is a **layer-2 broadcast**: it only works from a machine on the same LAN as the target. **A node cannot wake itself.**

- `node_identity` (read): name, hostname, and for every interface (loopback excluded) `mac`, `state`, `kind` (`physical` / `virtual`), `ipv4` (`address`, `prefix`, `broadcast`) and
  `wol: {supported, enabled, source}`. Addresses come from `ip -j -4 addr show`; where `ip` is missing the node asks the kernel directly (ioctl), so no external command is required.
- **Why sysfs for the wake state, and not `ethtool`:** `ethtool <if>` shows the card's own "Wake-on" setting but needs root, and the node never runs as root nor needs an extra sudoers line for this.
  `/sys/class/net/<if>/device/power/wakeup` needs no privilege: the file exists when the kernel considers the device able to wake the system and says `enabled` or `disabled`.
  It is the kernel's flag, **not proof** that the card is armed for magic packets or that the BIOS/UEFI allows it, so the value is a hint (`ainode doctor` says so). The real test is to send a packet from another machine on the LAN.
- `peers:` in `config.yaml` (empty by default): `[{name, mac, broadcast}]`. The MAC must be written in quotes (an unquoted `10:20:30:40:50:11` is read by YAML as a number) and must be one
  machine's address (broadcast and multicast MACs are refused, so a packet can never wake "everything"). The broadcast must be a **private IPv4** address (or inside `trusted_networks`): the
  subnet broadcast of the peer's LAN, like `172.16.1.255`; `255.255.255.255` and public addresses are refused when the config loads and again when the packet is sent. Names and MACs are unique.
- `node_peers` (read) lists them. `node_wake(peer)` (level 1, refused in `read_only`) sends the 102-byte magic packet (6 x `0xFF` then the MAC 16 times) to UDP port 9 from Python; no shell, no
  external command. Only configured peers can be woken, by name; the call is audited as usual (by name).
- `ainode doctor`: warns when the kernel's wake flag is off on the physical interface the node listens on (with `ethtool -s <if> wol g`, the sysfs flag and the BIOS option; the recipe `wol_enable` of item 8
  is planned to do it), and warns when a peer's network is not one this node is connected to (the packet could not reach it). A machine that is never woken remotely can ignore the first warning.
- **Distance:** a PC on another network cannot be woken by a node that is not on its LAN. It needs an always-on node or device on *its* LAN (another node, a Raspberry Pi), or a smart plug together with the
  BIOS option "power on after AC loss", or the board's remote management (IPMI/BMC, AMT). The node cannot invent these.

## The engine inside the image
The node's own images keep `llama-server` at `/workspace/llama.cpp/build/bin/llama-server` (the default, unchanged). The public images (`ghcr.io/ggml-org/llama.cpp:server`, `:full`, `:full-vulkan`) keep it in `/app`.
`engine_paths: {<image>: <path inside the image>}` in `config.yaml` says where, per image (the image the backend chose, so a preset with `images:` per backend can mix both): the run line then uses that binary and `--workdir` is its directory
(`/app` for `/app/llama-server`; the default workdir stays `/workspace/llama.cpp`). The path is validated like the other paths (absolute, letters/digits/`._-/`, no `..`, not a directory); a client never chooses it. The test pins the exact `docker run` line for
`ghcr.io/ggml-org/llama.cpp:server` with `/app/llama-server`. **Not verified against the real image**: that `--workdir=/app` and the engine's libraries (found next to the binary) work as expected there.

**Registering instead of typing (`engines.py`).** `image_engine_register(image, path?)` (level 1) fills in what the owner did not write. It looks inside the image with `docker run --rm --pull=never --network=none --entrypoint test <image> -x <path>`:
a one-shot container with no volume, no port, no GPU and no model, whose entrypoint is replaced, so no engine and no GPU runtime start and nothing is downloaded. Without `path` it tries, in order, the node's default, `/app/llama-server`,
`/app/build/bin/llama-server` and `/usr/local/bin/llama-server`. The answer is kept in `engines.json` next to `config.yaml` (written atomically; a damaged or hand-broken file counts as empty, and an entry whose path is not a plain absolute path is ignored).
What keeps this from becoming "a client picks what runs in a container with a GPU": the image must already be one the owner chose (used by a preset, or listed in `recipe_images`) and must already be on the machine; a given `path` is validated like
`engine_paths`, its file name must say `server` (no `/bin/sh`, no interpreter) and the file must exist and be executable in that image. `engine_paths` in `config.yaml` wins and is never overwritten (the register call is refused for such an image).
Order of authority at load time: `config.yaml`, then `engines.json`, then the node's default. `image_engines` (read-only) shows each image, its path and which of the three decided; `preset_preview` shows the same for one preset.
`image_engine_forget` removes the entry. Not done: importing an image from a neighbour node.

**Rule for containers that use a GPU: never `--user`.** With `--user 1000:1000` the card is not seen and the model runs on the cpu with no visible error. What works is root inside the container with the devices and groups the backend table
below gives (`--device /dev/kfd`, `--device /dev/dri/...`, `--group-add video`, `--group-add render`), and always checking afterwards that the VRAM is really used (`node_gpu`). Containers that only compile and use no GPU may use `--user`.
Nothing the node builds adds it, and `tests/test_engines.py` fails if a plan contains `--user` or if `launcher.py` or `gpubackends.py` ever build one.

## Model files (`models.py`)
`node_models` (read-only) lists the `.gguf` files in the folders the owner wrote in the presets, and nowhere else: not a disk search, and not inside sub-folders (a preset's `file` has no directories). For each file: size, modified time and `used_by`, what uses it
(a preset's `file`, found in the first of its folders that has it, as the launcher does; any `/models/<file>` in its `args`, whatever the option: a projector, a draft model; a path in a command preset; `profile <id>` for a model chosen directly in a profile; links are followed, so the target of a used link is used too). A model in shards (`name-00001-of-00003.gguf`) is one entry whose size is the sum; a preset on the first shard uses them all.
`folders` adds what is unused, what already sits in `_to_delete` and the free space of the disk; `missing` lists a preset whose file is in none of its folders. A model that is a link (moved to another disk) also loads: the launcher adds, for that file alone, a read-only `--volume` where the link points (`link_volumes`). `used_by: []` is information, not a verdict: the owner may load that file by hand.
**Level 3, the free shell (opt-in, with a warning the owner accepts).** Flux gives an assistant a forced-command key (fixed commands only) and a deroga that lifts the "yes" for a few hours; here the owner may go further, once, knowingly. `shell_access: true` is refused at load unless there is a token and `shell_risk_accepted`, and the only thing that writes them is `ainode shell --enable` (also offered by `install.sh` on a first install in a terminal): it prints the risks, wants the word `ACCETTO` typed at a terminal (a script cannot feed it) and may add `--until 4h` (or a date), which the node checks at every call, so it ends by itself without a restart. `ainode shell --disable` removes it. The switch lives in `config.yaml`, so it **survives a restart of the service, a reboot and a power-off and wake-up** of the machine (seen on NODE_A: shut down, woken by Wake-on-LAN, shell still `on`); the clock keeps running while the machine is off, so an `--until` that passes during the stop is `expired` when it comes back. Changing the file by hand (for example `recipes_enabled`) takes effect only after a restart of the service. `shell_run` runs `bash -c` (PowerShell on Windows) as the node's user, no tty, at most 600 s, output cut at 20000 characters. Audit: the whole command, then a second line with the exit code and sizes (so no secrets in commands). `install.sh --with-restart-rule` (opt-in, asked after the shell question on a first install) writes a separate `/etc/sudoers.d/ainode-restart` with the one line `<user> ALL=(root) NOPASSWD: /usr/bin/systemctl restart ainode.service` (checked with visudo, no wildcard, removed by `--uninstall`), so shell access can `git pull`, `pip install -e .` and restart the node with no general sudo; the user stays in the `sudo` group with a password for everything else, and `sudo -n true` still asks for it. Test it with `sudo -n systemctl status ainode.service` (must fail) and a restart (must pass): `sudo -n -l <command>` lists any command a password could allow, so it proves nothing. The page cannot run it (it is not in `UI_ACTIONS`) and cannot turn it on (the page never writes the configuration); it shows a red banner while it is on and a yellow one after it ended. Everything runs as the one user the service runs as: a sudo rule for that user stays the owner's own choice, the node adds none.

The node never deletes data on its own. Full audit logs and speed tests go to `archive_dir`, where `audit_history` and `benchmark_results` still read them; `archive_trash` (level 1, with the human's answer in `agreed`) only moves a file into its `_to_delete`. Freeing space is the recipe `model_trash` (level 2, plan then approval): it makes `<folder>/_to_delete` and MOVES the file there with `mv -n` (a rename on the same disk, no copy, nothing overwritten), after checking again at apply time
that no preset uses it; the plan shows the exact `mkdir` and `mv` lines and the undo (`mv` back). The owner deletes `_to_delete` by hand. Getting a model in: `model_copy_ssh` (level 2, plan then approval) fetches a file from a machine the owner listed in `ssh_sources` (rsync over ssh, the owner's key and pinned host-key file, `BatchMode`, `StrictHostKeyChecking=yes`); it writes `<name>.gguf.part` in a preset folder, verifies (rsync's whole-file check, plus the SHA-256 when given) and renames last; it never overwrites, continues a stopped copy and checks the free space in the plan. `node_models.downloading` lists the `.part` files, `model_checksum` (a read-only job) hashes a file copied by hand. `model_pull` (same rules) downloads a `.gguf` at the top of a Hugging Face repo the owner listed in `hf_repos`: the plan reads the repo's commit, the file's size and SHA-256 from the Hub's API (`/api/models/<repo>?blobs=true`), pins the download to that commit (`/resolve/<commit>/<file>`, so the plan's hash covers the exact file), runs `curl -C -` into `<name>.gguf.part`, checks the Hub's SHA-256 and renames last. A file the Hub gives no SHA-256 for is never downloaded. For a restricted repo `hf_token_file` names a curl config file (mode 600, checked at plan time) that is passed as `--config`: the token never appears in an argument, a plan or the audit log. `model_copy` is the same download from another node's **own door**. On the sending node the owner sets `model_share: true` and a `share_token_sha256` of its own (`ainode token --write config.yaml --share`; a different token from the main one, refused at load if equal; refused with `network: any` unless TLS is on). Then `GET /share/models` lists the `.gguf` files directly inside the preset folders (never a link, a `.part` or `_to_delete`) with `size_bytes` and `sha256`, and `GET|HEAD /share/models/<file>` serves one with `Range` (Starlette's `FileResponse`), so a stopped copy resumes. These two paths are the only ones the share token opens (the main-token guard leaves them to their handlers; the Host check still applies; the share token opens nothing else and the main token does not open them); a node that does not share answers 404 to everything there. Every use and refusal is audited (`source: share`, the Range asked, the client; never the token). The `sha256` comes from `HashCache` (`hashes_file`, default `model_hashes.json`): `model_checksum` writes each result with the file's size and time, a changed file loses its entry, and the door never hashes while a neighbour waits (`sha256: null` = run `model_checksum` there first). On the receiving node `share_peers` (name, address, port, `token_file` = a curl config file with `header = "Authorization: Bearer <share token>"`, mode 600, optional `tls`) lists who it may fetch from; `model_copy(peer, folder, file)` plans from the listing, pins the hash in the plan, and runs the same `.part` / `sha256sum` / `mv -n` steps as `model_pull`. A file that changes on the other node after the plan is refused at apply (the plan is rebuilt and no longer matches). Not done: a live test of `model_pull` and `model_copy` (planned).

## The CPU backend and instruction sets
- `cpu` is a backend without a card: `gpu: "cpu"` in `preset_load_start`. The preset must list `cpu` under `gpus` (or list nothing and have `images.cpu`) and have an image for it. The docker run line has **no `--device`, no `--group-add`**, `-ngl 0` and `--threads N`; the container carries the label `ainode.gpus=cpu` so the node can tell it from the GPU containers (`node_status.containers[].gpus` shows `["cpu"]`).
- It takes **no GPU slot**: a cpu load frees only another cpu container (the default `cpu_exclusive: true`), a GPU load never frees a cpu container, and `cpu_exclusive: false` lets the preset share the cpu. `gpus` may be empty: a node with no GPU is valid.
- `--threads` = `cpu_threads` if set, else physical cores - 1 (physical cores from the `(physical id, core id)` pairs of `/proc/cpuinfo`, else `cpu cores`, else the logical cores), at least 1 and never more than the logical cores.
- **Instruction-set level** (`inventory.cpu_level`), from the flags **every** logical CPU has (a hybrid chip must run the model on any core): `baseline < avx < avx2 < avx512 < amx`. avx needs `avx`; avx2 needs avx2+fma+f16c+bmi2; avx512 needs avx512f+bw+dq+vl; amx needs amx_tile+amx_int8+amx_bf16 (my reading of what llama.cpp's AMX path wants; say if you want a different rule). A CPU that is not x86 (no `flags` line) has no levels: `x86: false`, treated as `baseline`. Nothing is ever executed to find out: an unsupported instruction would crash the probe, which is the failure being avoided.
- **Image choice** (`Preset.image_for(backend, cpu_level)`): for the cpu, `images.cpu` is one image, or a map level -> image; the node takes the best entry not above the CPU's level. `requires_cpu` (a level) is checked for every backend, before anything runs. Both refuse with `this CPU is <level>; preset '<id>' needs <lowest> or an image for the <level> level`, from `plan()`, which is pure: nothing is stopped or freed. Profile steps on the cpu are checked when the node starts.
- **An image to start from:** `docker/llama-cpu-vulkan/` builds llama.cpp for AVX2 and Vulkan in one image (`llama-cpu-vulkan:avx2`), used by a cpu preset like `examples/presets/example-cpu.yaml`.
- **Accelerators** (`inventory.accelerators`): `/dev/accel*` and `/dev/accel/accel*`, `/sys/class/accel/*` (the driver behind it: `intel_vpu` = Intel NPU, `amdxdna` = AMD XDNA NPU) and the NPU drivers in `/proc/modules`. Every entry has `usable_by_node: false`: reported, never claimed. No capability is invented.
- **CPU monitoring** (`cpumon.CpuMonitor`, from `/proc` and `/sys`, nothing run, nothing as root; a missing file gives null for that field only): per package the temperature (hwmon chips `coretemp`, `k10temp`, ...: `Package id N`, `Tctl`/`Tdie`, else the hottest reading; every sensor listed with its chip) and frequency (`scaling_cur_freq` min/avg/max and the hardware limits); machine-wide load, memory and swap; throttling from `thermal_throttle/{core,package}_throttle_count` (core counts summed, the package count is one number per package), compared with the values read when the node started and with the previous call (a counter that goes back after a reset counts as no change), and a warning in `node_status.warnings` when it went up; power in watts from two `intel-rapl` energy readings (null the first time, null where the counter is root-only, wrap-around handled); battery from `power_supply` (`on_battery` is false when a mains supply is online, true when all are offline or the battery discharges). `ainode doctor` shows the CPU and its level, warns for presets this CPU cannot run, for `cpu_threads` above the cores, and when the machine is on battery.
- **Fixtures:** `tests/fixtures/cpuinfo/` — the i5-8400 (avx2) and the Xeon E5-2670 v2 (avx) are the **first processor block of the real `/proc/cpuinfo`** of the owner's machines, trimmed of the `bugs`, `vmx flags` and power management lines (only that block was provided, so the files have one logical CPU; tests that need all the cores repeat the real block); the other five are hand-written from documented flag names. Said in each file.

## Recipes (level 2)
Optional, off by default, built into the code (`recipes.py`): a client can choose a recipe and a few validated parameters, never a command.
- **Config:** `recipes_enabled: false` (default; `true` is refused at load without `token_sha256`) and `recipe_images: [...]`, the allow-list of images `image_pull` may pull. Level 2 is allowed only in `operational` mode with recipes on; `recipe_plan` needs recipes on but works in `read_only` (it changes nothing).
- **Two phases:** `recipe_plan(recipe, params)` validates the parameters, looks at the machine (read-only commands) and returns the exact argv of each step with its verify command, `already_done`, `missing`, `would_change`, `reversible`/`undo`, a `plan_id` and a SHA-256 of the recipe, parameters and every argv, valid 10 minutes. `recipe_apply(plan_id)` takes the plan out of the table (it runs once), checks it has not expired, **validates the parameters again and rebuilds the steps and compares the hash** (so a changed allow-list or machine invalidates it), then runs it as a job: each step, then its verify command; the first failure stops everything, nothing is retried, one result per step, and each step is written to the audit log (`source: recipe`, `recipe_apply.<job>.stepN`, with the argv) besides the call's own line and the job's final line. One recipe runs at a time (409 otherwise). Plans live in memory: a restart forgets them.
- **Without root:** `image_pull` (parameter `image`, must be in `recipe_images`) and the detection in `amd_gpu_access` (`/proc/modules` for amdgpu, `/dev/kfd`, `/dev/dri/renderD*`, the node user's groups, `rocm-smi`; it explains what is missing). These run through the node's executor.
- **With root: the helper.** `docker_install`, `docker_group`, `nvidia_container_toolkit`, `wol_enable` and the group step of `amd_gpu_access` run as root, but never from the node. `install.sh --with-recipes` (opt-in, so a plain install gives the node no way to become root for anything but `shutdown`) copies `helper/ainode-recipe` to `/usr/local/sbin/ainode-recipe` (root:root, 0755) and adds one sudoers line that lists each recipe id (`<helper> docker_install, <helper> docker_group, ...`; no wildcard). Rules, because the checkout is writable by the node's user:
  - **The helper imports nothing from the checkout or the venv**: standard library only, its own table of recipes. A test reads its imports from the syntax tree and fails on anything else.
  - **Python runs it isolated** (`#!/usr/bin/python3 -I`): no `PYTHON*` environment variable, no user site-packages, and neither the caller's current directory nor the script's directory on the module search path. A test plants a `json.py` in the caller's directory and in `PYTHONPATH`: without `-I` it is imported, with the shebang it is not.
  - **It takes one argument, a recipe id from its table.** Anything else (no argument, two arguments, a flag, an unknown id) is refused with exit 2 and nothing runs. (`--show <id>` only prints the plan and changes nothing; sudo does not allow it.)
  - **It refuses to run unless it is installed safely**: it and every directory above it owned by root and not writable by group or others, and it is root. `install.sh` checks the same before copying and the node's `doctor` checks it again.
  - **Every step is a fixed argument list**: absolute command paths, no shell, a clean environment (fixed `PATH`, no inherited variables), a verify command whose output must contain the expected words (whole words: `inactive` does not pass for `active`), `apt-get install --no-remove` (it never removes software). The first failing step ends the run; nothing is retried.
  - **The only things read from the machine** are `/etc/os-release`, `dpkg --print-architecture`, the user who called sudo (`SUDO_USER`, set by sudo itself and checked: a normal account, uid >= 1000, a plain name) and the names of the wired interfaces under `/sys/class/net`. Nothing comes from the client.
  - **Everything is logged to syslog** (`ainode-recipe`), and each step is printed as one JSON line that the node turns into the job result and the audit log.
  - **The node has its own copy of the table** (`recipes.py`, `ROOT_STEPS`), used to show the plan. A test makes both produce the same commands (argv, the text written to files, the checks, the timeouts) for every recipe and several machines, and the same refusals. At apply time the node also compares every step the helper reports with the plan the human approved and fails the job if one differs.
  - **Repository keys (Docker, NVIDIA):** the check is the fingerprint **and** that the key file holds exactly one public key (exactly one `pub:` line in the output of `gpg --show-keys --with-colons`), so a second key cannot ride along in the same file. Tested with the real gpg: Docker's real release key (`tests/fixtures/docker-release-key.asc`) is one key; the same file with a second key appended is refused although the fingerprint is still there.
  - `docker_install`: Docker's official repository over HTTPS with the key's fingerprint checked (`9DC8 5822 9FC7 DD38 854A E2D8 8D81 803C 0EBF CD88`), deb822 sources file with `Signed-By`, Debian and Ubuntu on amd64 and arm64 only (anything else, including derivatives such as Linux Mint, is refused with a message), and it **refuses to plan when the distribution's own `docker.io`, `containerd`, `runc`, `podman-docker`... are installed** (they conflict; the recipe never removes software).
  - `nvidia_container_toolkit`: NVIDIA's repository, the toolkit, `nvidia-ctk runtime configure --runtime=docker`, **a Docker restart (every running container stops: the plan says so)** and `nvidia-ctk cdi generate`. The driver is never installed; without `nvidia-smi` the plan warns that the last step will fail.
  - `wol_enable`: `ethtool -s <if> wol g` through the unit `ainode-wol@<if>.service`, only for an interface that is physical and wired (not wireless, not virtual, **not a cellular modem: `ww*` such as `wwan0`, which sysfs shows as type 1 with a device**; names of letters and digits only) **and whose card says it can wake on a magic packet** (`ethtool <if>` shows `Supports Wake-on: ...g...`). ethtool shows that line to root only, so the helper does the probe and the node asks it with the read-only `sudo -n helper --wol-interfaces` (a second, exact sudoers entry; it takes no argument and changes nothing), then plans exactly the interfaces it listed. ethtool must already be installed: the recipe no longer installs it, because it cannot tell which interface to enable before ethtool is there; without it the plan says so. An interface that fails the probe is never offered (so a USB dongle without WoL or a modem cannot make the recipe fail half way).
  - After `docker_group` or `amd_gpu_access` the service must be restarted: a running process does not get new groups (the plan says so in `after_apply`).
- **Not done on purpose:** arbitrary commands, kernel or driver installation (detect and explain only), a client-supplied recipe, a recipe that removes software.
- **Not done on purpose:** arbitrary commands, kernel or driver installation (detect and explain only), a client-supplied recipe.

## GPU backends
`gpus` maps a card number to a backend and how it is handed to a container (`config.gpu_specs`; `config.gpus` still holds the device files, empty for nvidia):

| backend | config | what `docker run` gets |
|---|---|---|
| `rocm` (also the old list form) | `devices: [...]` | `--device /dev/kfd`, `--device <each file>`, `--group-add video` (and `--group-add render` only with `rocm_render_group: true`, off by default) |
| `vulkan`, `intel` | `devices: [/dev/dri/...]` | `--device <each file>`, `--group-add video`, `--group-add render` (no `/dev/kfd`) |
| `nvidia`, `nvidia_mode: gpus` | `index: N` | `--gpus device=N` (`"device=0,1"` quoted for several), `--label ainode.gpus=<cards>`; no `/dev/dri`, no `--group-add` |
| `nvidia`, `nvidia_mode: cdi` | `index: N` | `--device nvidia.com/gpu=N` for each card, the same label |

- A combination (`both`, a profile step) must use one backend; it is refused when the model is planned and when a profile is loaded. The image comes from the preset (`image` for all, or `images.<rocm|cuda|vulkan|intel>`; `nvidia` uses `cuda`); a missing one is refused with "preset X has no image for backend nvidia", before anything is freed.
- NVIDIA containers have no device files that show which card they hold, so they carry the label `ainode.gpus`; `containers()` reads it (one extra `docker inspect`, only when the node has an nvidia card) so that loading on one card frees only the container that holds it.
- `backends.<name>.args` are appended after the preset's `args`; `backends.<name>.env` becomes `--env NAME=value` (names: capital letters, digits, `_`). Both come only from the preset file.
- The render nodes `/dev/dri/renderD*` belong to the `render` group, so vulkan and intel get it as well; rocm keeps the line that is proven on a real machine, and `rocm_render_group: true` is there for a host that needs it.
- Not verified here: a real `docker run` with `--gpus` or CDI, and any NVIDIA/Intel/Vulkan hardware (see the checklist in [parity.md](parity.md)).

### Reading the hardware
`gpubackends.py` has one class per backend with `docker_args(cards)`, `read(cards)` (and `memory()` / `metrics()` on top of it) and `doctor(cards)`.
- `rocm`: ONE call, `rocm-smi --showuse --showmeminfo vram --showtemp --showpower`, for memory, load, temperature and power (`node_status`, `node_gpu` and `doctor` all use it; `node_gpu.output` is its text). `node_status.vram` keeps rocm-smi's own numbering.
  The card number in `gpus` is taken as rocm-smi's GPU number. `hardware.parse_rocm_smi` reads stdout and stderr together and was written against a **real output from the 2-card AMD node** (`tests/fixtures/rocm_smi_two_cards.txt`, noise included):
  lines that are not a known `GPU[n] : ...` value are ignored (`Expected integer value from monitor, but got ""`, `GPU[0] : get_power_avg, Unexpected data received`), `N/A` becomes `null`, and a GPU that prints no value gets `null`, never a guess
  (on that machine GPU 0 has no temperature lines and `N/A` power; GPU 1 has edge, junction and memory sensors).
  **Temperature:** `temperatures_c` is a dict by sensor (`{"edge": 33.0, "junction": 36.0, "memory": 32.0}`, only the sensors that gave a number, `null` when none did) and `temperature_c` is the hottest of them (`36.0`), the same single number the other backends give.
  `temperatures_c` is `null` for nvidia and sysfs cards. Other `rocm-smi` versions may word the power line differently (`Current Socket Graphics Package Power`): that would show as `power_w: null`, not as a wrong value.
- `nvidia`: `nvidia-smi --query-gpu=index,memory.total,memory.used,temperature.gpu,utilization.gpu,power.draw --format=csv,noheader,nounits`, one call for all cards; `[N/A]` and `[Not Supported]` become `null`.
- `vulkan`, `intel`: sysfs, `/sys/class/drm/<device>/device/` (`mem_info_vram_total/used`, `gpu_busy_percent`, `hwmon/*/temp1_input`, `power1_average`). Only what exists is reported (amdgpu exposes all of it; most Intel drivers expose little), nothing is invented.
- A missing tool, a missing file or a card that the tool does not list makes **only those cards** `available: false` with a `reason`; the call never fails because of it. `node_status.gpus` and `node_gpu.gpus` hold one entry per configured card:
  `{card, backend, available, reason?, total_mb, used_mb, temperature_c, utilization_pct, power_w}`.
- `parse_sensors` prefixes each line with the chip header that `sensors` prints (`amdgpu-pci-4300: fan1: 0 RPM ...`) and names the chip in the alarm (`fan1 is at 0 RPM (amdgpu-pci-4300)`).
  **On the AMD node the `fan1 0 RPM ALARM` that `sensors` shows does not come from a GPU: it is the motherboard's Super-I/O chip `it8772` (an unused fan header).** With the chip label the alarm now reads `fan1 is at 0 RPM (it8772-isa-...)` (the full chip name, with its address, is whatever `sensors` prints); it is safe to ignore on that machine, and a real GPU fan would be named after the `amdgpu-pci-...` chip.
- `ainode doctor`, per backend in use, all warnings (never failures): device files exist (rocm also `/dev/kfd`) and `rocm-smi` runs; for nvidia `nvidia-smi` runs, every configured index is listed, and `docker info` lists the nvidia runtime
  (`nvidia_mode: gpus`) or a CDI file exists in `/etc/cdi` or `/var/run/cdi` (`nvidia_mode: cdi`); for vulkan/intel the devices exist and sysfs gives values. A preset with no image for the backend of a card it allows is a warning too (`preset images`).
- The sample outputs in `tests/fixtures/` were written from the documented formats, **not captured from real hardware**.

## Installer
`install.sh` (Debian/Ubuntu) installs a node as a systemd service. It is idempotent and has `--dry-run` and `--uninstall`; see the README for the steps.
Choices that matter:
- **The service runs as the user who called `sudo` (or `--user`), never as root.** The script refuses root. The unit does not set `NoNewPrivileges`, because `node_shutdown` needs the sudo rule.
- **Sudoers:** a drop-in with the marker comment and exactly `/usr/sbin/shutdown -h +1 Shutdown-requested-by-ainode`, `/usr/sbin/shutdown -c` and `/usr/bin/systemctl suspend` (the commands `node_shutdown`, `node_shutdown_cancel` and `node_suspend` run, no wildcard; a test builds the node's commands from `service.py` and compares them with the file, so the two cannot drift; the message has no character that sudoers treats specially), written to a temporary file, checked with `visudo -c -f`, then installed with mode 0440.
  The script never touches a sudoers or unit file that lacks its marker comment, and `--uninstall` removes only files that have it.
- **Starts in `read_only`** with `network: private`; the bind address is the first private IPv4 address of the machine (confirmed unless `--yes`), never a wildcard, never IPv6.
- **`ainode doctor` runs before the first start** (the port would look "in use" afterwards); a failure stops the start, warnings are shown. When the service already runs, the port check is skipped (`doctor --no-port-check`).
- **Docker:** only checked. A missing Docker is a warning; the script never installs Docker or drivers (item 8, recipes).
- **Existing files win:** an existing `config.yaml` or token is never rewritten (the flags `--name/--bind/--port` only matter for a new config).
- `ainode identity` prints the interface, MAC, address, broadcast and the Wake-on-LAN flag of the node's own address; the installer shows it at the end.
- Tests run the real script against stub commands in a temporary root; the real systemd, `visudo` and the docker group are only covered by the manual list in [parity.md](parity.md).

## Other operating systems
The node is Linux-only today (Docker with device files, `/proc` and `/sys`, `sudo shutdown`, systemd, sudoers, the root helper). [portability.md](portability.md) is the design note for Windows and macOS (a native engine runner behind a small interface, host-information and power
interfaces, a neutral "workload" for Stable Diffusion / speech engines, phases and what each can be tested with). Nothing in it is implemented or verified on those systems.

## Deliberately postponed (decide before opening the node beyond a trusted LAN)

Certificate pinning in the orchestrator, request rate limiting, preset directory read-only for the daemon and an
allow-list of engine options, host firewall rules, a mandatory token on `private` nodes (it is already mandatory for `network: any`), Yes-approval for `node_shutdown` on the
orchestrator side, treating container log output as untrusted data.

## Roadmap

- **M1 (done)**: structure, executor, config and IPv4 rule, inventory, status, presets (read), audit, `/health`, `/ui`, `doctor`.
- **M2 (first implementation, done)**: `preset_load_start` / `preset_stop` / `job_result`, GPU and sensors in `node_status`, read-only system actions, `preset_log`, preset importer; parity with the NODE_B scripts is tested (see [parity.md](parity.md)). To try on real hardware.
- **Token tooling and profiles (done)**: `ainode token --write/--check`, duplicate-key and token-file checks in `doctor`, `client` in the audit log, `node` flag in `node_containers`; profiles (`profile_list`, `profile_load_start`, `profile_stop`) with rollback. GPU backends come next.
- **M3**: permissions refinements, registry hardening, `shutdown`.
- **M3b**: the control-room page; node list with a green dot inside the orchestrator.
- **Installer (done)**: `install.sh` (systemd service as the normal user, sudoers drop-in, doctor before start, `--dry-run`, `--uninstall`). Recipes (item 8) come next; then the cut-over from the old script.

## Open decisions

One process on one port is the starting point; split MCP and web onto two ports only if testing shows a problem.
The port in `config.example.yaml` is an example: check that it is free on the real machine first (`ainode doctor`).

## Command presets (a server that is not a llama-server container)

Some servers cannot run as one container (a Python server that drives its own engine, as Strata does). A preset with a `command:` block describes one: the node starts and stops it with the owner's commands and treats it like a model in every other way.

```yaml
id: pc3-strata
description: Strata Qwen4 on the two MI50, MTP, port 8100
port: 8100
gpus: {"1,2": {}}              # the cards it occupies; a list of cards is allowed as a key. Never cpu.
command:
  start: [/home/me/strata-start.sh]    # must return at once (it starts the server in the background); absolute path, a list, never a shell string
  stop: [/home/me/strata-stop.sh]      # must end it and tolerate "nothing running"
  workdir: /home/me                    # optional (run with `env -C`)
  env: {SOME_VAR: "1"}                 # optional
  host: 172.17.0.1                     # optional: where the server listens, when it is not the address models are published on
  health_path: /v1/models              # ready and running = GET on `port` answers 200 (default /v1/models)
  timeout_seconds: 300                 # optional, default load_timeout_seconds
  log: /home/me/strata.log             # optional: what preset_log shows (its last lines)
```

- No `file`, `folders`, `image`, `images`, `context`, `args` or `backends` (the commands do all of it); `context` cannot be asked for it.
- Loading it frees the cards it lists (containers are removed, other command presets are stopped with their `stop`), runs `start` (which may take up to `timeout_seconds`, 120 at least), waits for `health_path`, and on a timeout runs `stop`.
- While it answers it appears in `node_containers`-style lists as running on its cards and port, so a profile step `{preset, gpu: "1,2"}` is "loaded" and loading a model on those cards stops it with `stop`. `preset_stop` and `profile_stop` run `stop`.
- Only the owner's preset files can hold commands: nothing a client sends (MCP, REST, the page) can add or change one, and a client never supplies an argument of them.
- The node does not follow the server's output and does not restart it; `start` must leave it running when the node restarts (a docker container survives that, a child process of the node would not).
