# Running the node on Windows and macOS: a feasibility and design note

Status: **a plan, not an implementation.** Nothing in this note has been run on Windows or macOS. The node is Linux-only today. Where a statement below comes from
reading our own code it says so; where it comes from what I know about the other systems, it is marked **(not verified)**; where I simply do not know, it says **(unknown)**.
Facts the owner gave me (for example "ROCm does not support Polaris", "Docker Desktop cannot pass AMD GPUs to containers") are marked **(owner)** and were not checked by me.

## 1. What is Linux-only today

All of this comes from reading the source (`src/ainode/`, `install.sh`, `helper/`). The test suite fakes the commands and the files, so it says nothing about other systems.

| Where | What it does | Why it is Linux-only |
|---|---|---|
| `launcher.py` | Starts, lists, stops and inspects models with `docker run / ps / inspect / rm / logs / image inspect` | The model runs **in a container**. The run line passes `--device /dev/kfd`, `/dev/dri/...`, `--group-add video/render` (ROCm, Vulkan, Intel), `--gpus` or a CDI device (NVIDIA). Device files and groups are Linux concepts; Docker on Windows/macOS runs containers in a Linux VM that does not see the host's GPU (Windows: depends on WSL2 and the card, **not verified**) |
| `launcher.py`, `gpubackends.py` | Labels (`ainode.gpus=...`) on containers to remember which GPU a container holds | Needs Docker to keep that state |
| `gpubackends.py` | Memory, load, temperature, power: `rocm-smi`, `nvidia-smi`, and for Vulkan/Intel the files under `/sys/class/drm/<dev>/device/` (`mem_info_vram_*`, `gpu_busy_percent`, `hwmon/*`) | `rocm-smi` and the sysfs files are Linux. `nvidia-smi` also exists on Windows as far as I know **(not verified)** and its CSV query would probably work unchanged |
| `inventory.py` | CPU model, cores and **instruction-set flags** from `/proc/cpuinfo`; memory from `/proc/meminfo`; uptime from `/proc/uptime`; interfaces, MAC, speed from `/sys/class/net`; IPv6 state from `/proc/sys/net/ipv6`; NPUs from `/dev/accel*`, `/sys/class/accel`, `/proc/modules` | `/proc` and `/sys` |
| `cpumon.py` | Temperature (`/sys/class/hwmon`), frequency (`cpufreq`), throttling (`thermal_throttle`), power (`intel-rapl`), battery (`power_supply`), load (`/proc/loadavg`), memory/swap (`/proc/meminfo`) | `/proc` and `/sys`; Windows has no `loadavg` and no standard temperature or throttling source |
| `identity.py` | Interface addresses, MAC, broadcast: `ip -j -4 addr show`, with an `ioctl` fallback; Wake-on-LAN flag from `/sys/class/net/<if>/device/power/wakeup` | `ip`, `fcntl.ioctl(SIOCGIF...)` and sysfs. **`import fcntl` is at the top of the module, and `fcntl` does not exist on Windows: the module, and so the whole service, fails to import there** (from reading; not run) |
| `recipes.py` | `import pwd` at the top (also POSIX-only: same import failure on Windows); `/etc/os-release`, `dpkg`, `getent`, `id -nG`, `dpkg-query`, `systemctl`, `docker --version` | Debian/Ubuntu tooling |
| `service.py` | `node_shutdown` = `sudo -n /usr/sbin/shutdown -h +1 <message>`, `node_shutdown_cancel` = `... -c`; `node_system` runs `uptime`, `free -h`, `df -h`; `node_ports` runs `ss -ltn`; `node_processes` runs `ps -eo ... --sort=-pcpu`; `node_status` runs `sensors` | Linux commands and `sudo` |
| `tokens.py` | Token file written with mode `0600` (`os.open(..., 0o600)`, **`os.fchmod`**, `stat` mode bits) and checked for "readable by others" | POSIX permission bits; `os.fchmod` does not exist on Windows; ACLs are a different model |
| `config.py` | Device files must match `/dev/...`; defaults such as `presets_dir: presets` are relative paths | The device-file rule is Linux-specific. Windows paths (`C:\...`) in YAML need quoting and have not been exercised |
| `install.sh` | Checks Debian/Ubuntu, makes a venv, writes a **systemd** unit, a **sudoers** drop-in (checked with `visudo`), adds the user to the `docker` group, copies the root helper | bash, systemd, sudo, Debian packaging |
| `helper/ainode-recipe` and the root recipes | The only program the node may run as root; installs Docker from Docker's apt repository, the NVIDIA toolkit, a systemd unit for Wake-on-LAN, group changes | apt, systemd, `usermod`, POSIX ownership checks |

**What is not Linux-specific** (reading the code; the package has not been imported on another OS): the permission levels and modes (`permissions.py`), the audit log, the jobs
(`jobs.py`), token hashing and checking (`tokens.py` apart from the file mode), the config rules about private addresses (`config.py`), presets and profiles (`presets.py`, `profiles.py`),
the recipe engine's plan/apply logic (`recipes.py` apart from the table of root steps), the REST/MCP/web doors (`server.py`, built on Starlette and the MCP SDK; I have not run them on Windows),
the Wake-on-LAN sender (`wol.py`: a UDP broadcast with `socket`), the parsers for `nvidia-smi` and `rocm-smi` text (`hardware.py`, `gpubackends.py`), the health probe (HTTP), and
`SubprocessExecutor` (argument lists, no shell).

## 2. Windows

### 2.1 The idea: a native "engine runner" instead of Docker
- **(owner)** Docker Desktop cannot pass AMD GPUs to containers, and WSL2 does not help for AMD Polaris. So on Windows the model would run as a **native child process**:
  `llama-server.exe` started by the node with the same arguments the container gets today (`-m`, `--ctx-size`, `--cache-type-k/v`, `--flash-attn`, `-ngl`, `--threads`, `--port`, the preset's `args`).
- **Backend: Vulkan.** **(owner)** ROCm does not support Polaris (RX 4xx/5xx). llama.cpp has a Vulkan backend, and as far as I know the project publishes Windows release builds for several variants
  (Vulkan, CUDA, and CPU builds for AVX/AVX2/AVX512) **(not verified: I have not looked at the current release list or file names)**. Whether a Vulkan build runs a useful model on the owner's card, with how much
  memory and at what speed, is **unknown** until someone tries it on the real card.
- **The executable comes from an allow-list in the config, with a sha256, never from a client.** Sketch:
  ```yaml
  engines:
    - {id: llama-vulkan, path: 'C:\ainode\engines\llama-vulkan\llama-server.exe', sha256: "...", backend: vulkan}
    - {id: llama-cpu-avx2, path: 'C:\ainode\engines\llama-avx2\llama-server.exe', sha256: "...", backend: cpu, level: avx2}
  ```
  A preset names an engine id (the way it names an image today), never a path. An `engines` entry is the native equivalent of `images:`; the CPU-level choice of PR F (best engine not above the CPU level) works the same way.
  Two details matter: (a) `llama-server.exe` loads DLLs from its own folder, so the allow-list must pin **every file in that folder** (a manifest of sha256 values), not just the `.exe`;
  (b) only `.exe` files are ever started, never `.bat`, `.cmd` or `.ps1` (starting a batch file goes through `cmd.exe`, which re-parses the arguments: that is argument injection even without `shell=True`).
- **Starting it:** `subprocess` with an argument list, an absolute path, a clean environment (no token, no inherited variables), working directory fixed, stdout/stderr to log files, `--host` set to the model address
  (the equivalent of `-p <address>:<port>:8080`: see section 6). Stopping it means terminating the process **and its children**; the clean way on Windows is a **Job Object** with "kill on close" **(not verified: I have not used it from Python)**.

### 2.2 Reading the hardware without `/proc` and `/sys`
What I believe exists; none of it is tested, and the exact calls are to be confirmed on a real machine.

| Need | Candidate source on Windows | Confidence |
|---|---|---|
| CPU model, cores, logical cores | `Get-CimInstance Win32_Processor` (Name, NumberOfCores, NumberOfLogicalProcessors), or `wmic` on older systems | good, **not verified** |
| CPU instruction sets (avx, avx2, avx512...) | `IsProcessorFeaturePresent` (Win32 API through `ctypes`) has constants for AVX, AVX2 and AVX-512 on recent Windows 10/11; or reading CPUID directly | **unknown** how complete it is (FMA, F16C, BMI2, AMX, AVX-VNNI are the ones I am not sure about). The CPU level rule (avx2 needs avx2+fma+f16c+bmi2) needs all of those. **I do not know a text source equivalent to the flags line of `/proc/cpuinfo`** |
| Memory, swap | `GlobalMemoryStatusEx`, or `Win32_OperatingSystem` | good, not verified |
| Uptime | `GetTickCount64`, or `Win32_OperatingSystem.LastBootUpTime` | good, not verified |
| Network adapters, MAC, IPv4, speed | `Get-NetAdapter`, `Get-NetIPAddress`, or `getmac /v` and `ipconfig` | good, not verified; parsing text or JSON from PowerShell is slow (about a second per call) |
| Broadcast address | computed from address and prefix (the code can do this itself) | fine |
| GPU adapters and memory | DXGI (`IDXGIAdapter3::QueryVideoMemoryInfo`) needs native code or a library; the performance counters `GPU Adapter Memory` / `GPU Engine` (`Get-Counter`) exist on recent Windows 10/11 I believe; `nvidia-smi` for NVIDIA | **unknown** for AMD without a vendor tool. Per-GPU **temperature and power on AMD Windows: unknown**, probably a vendor utility or nothing |
| CPU temperature, throttling, frequency | no standard Windows source that I know of; WMI thermal zones are unreliable on many machines; reading the CPU's sensors needs a third-party driver-based tool | **unknown**: the node would report `null`, as it does today for a missing sensor |
| Battery and AC | `GetSystemPowerStatus`, or `Win32_Battery` | good, not verified |
| Load average | none; CPU utilisation from a performance counter | different meaning: it would be a new field, not a copy |

Whether to use **`psutil`** (a third-party package that wraps most of the above and also works on macOS) or only the standard library plus built-in tools is an open question (section 7). The current
rule "reads files and runs fixed commands, installs nothing" would stay if built-in tools are used; `psutil` is a new dependency.

### 2.3 Shutdown, service, permissions
- **Shutdown:** `shutdown /s /t 60 /c "<message>"` and `shutdown /a` to cancel (the equivalents of `-h +1` and `-c`) **(not verified on the target)**. On Windows client editions an ordinary interactive user can normally shut the machine down;
  whether a **service or scheduled task running as that user** may do it **(unknown)**. The Windows analogue of the sudoers line is a **scheduled task that the administrator creates once** (runs as SYSTEM, fixed action
  `shutdown /s /t 60`), which the node starts with `schtasks /run /tn <name>`; it takes no arguments, so the node can do nothing else through it. Giving a normal user the right to run only that task
  needs task permissions that I have not worked out **(unknown)**.
- **Service:** two options, and I cannot choose between them without the owner: (a) a **Windows service** (Python cannot be one on its own: it needs `pywin32` or a wrapper such as NSSM, both third-party) running under a
  normal user account; (b) a **Task Scheduler** task "at startup" or "at log on" running as a normal user (simpler, no extra package; "run whether the user is logged on or not" stores the user's password).
  Either way: **runs as a normal user, never as an administrator.** Administrator rights are used once, by the installer, for the firewall rule and the service or task.
- **Permission model without sudoers:** the node itself can do what a normal user can: start and stop its own child processes, read files it has access to, open its port. It may **not** install software, edit
  the firewall, change services, or shut down except through the fixed task above. There is no root helper and **no root recipes on Windows** in the first phases (`docker_install`, `docker_group`,
  `nvidia_container_toolkit`, `wol_enable` do not apply). The recipe engine (plan/apply/audit) could stay, but with nothing to run. Engines are installed by the owner by hand and added to the allow-list with a hash
  (a CLI command could print the config line for a folder: `ainode engine add <folder>`; the human runs it).
- **Firewall:** Windows blocks inbound connections by default. The installer (as administrator) would add one inbound TCP rule for the node port, restricted to the local subnet and the **Private** network profile
  (`New-NetFirewallRule ... -LocalPort <port> -RemoteAddress LocalSubnet -Profile Private`) **(not verified)**. The model ports are separate; with the native runner they would be bound to the model address and
  need their own rule or the same one for a range. A network classified as Public by Windows would be unreachable: the doctor would need to say so.
- **Wake-on-LAN:** the machine can be woken only if the **adapter's "Wake on Magic Packet"** is on (Device Manager, adapter properties; also a BIOS/UEFI setting), and **Fast Startup is off**
  (it makes "shut down" a hibernation that many adapters do not wake from) **(not verified on the target)**. Wired only in practice. The node's own limit stays the same: **it cannot wake itself**; another machine on the
  LAN (another node, a Raspberry Pi) sends the packet. `wol.py` already works for that (UDP broadcast).

## 3. macOS

- **No GPU in containers here either.** Docker Desktop runs containers in a Linux VM with no access to Metal **(not verified, but I believe it is so)**. llama.cpp's **Metal backend** runs as a **native process** on the host, so the
  same "engine runner" as on Windows applies, with an `engines` allow-list of `llama-server` builds (macOS release builds exist for Apple Silicon and Intel as far as I know, **not verified**), sha256 for the folder.
- **Service:** `launchd`. A **LaunchDaemon** (starts at boot, can name `UserName` so it does not run as root) suits a headless server; a LaunchAgent only runs after someone logs in **(not verified)**. The plist replaces the systemd unit.
- **Sleep and wake:** `pmset` (`pmset -g` to look, `pmset sleep 0` / `disablesleep` to stay awake, `pmset womp 1` = "Wake for network access") **(not verified)**. `caffeinate` is the per-process way to prevent sleep.
- **Shutdown:** `sudo shutdown -h +1` exists on macOS, but I do not know that it has a cancel option like `-c` on Linux; I believe a pending shutdown is cancelled by killing the `shutdown` process **(unknown)**. A sudoers drop-in
  (`/etc/sudoers.d/`) is available on macOS; the paths are `/sbin/shutdown`, not `/usr/sbin/shutdown`.
- **Wake-on-LAN:** "Wake for network access" wakes a **sleeping** Mac on a magic packet, usually only on Ethernet; I do not believe a Mac that is **shut down** can be woken this way, and Apple Silicon notebooks may behave
  differently **(not verified)**. So the node can promise only "wake from sleep", and the machine must be set to sleep instead of shut down if the owner wants remote waking. The node still cannot wake itself.
- **No AVX levels on Apple Silicon.** The current `baseline < avx < avx2 < avx512 < amx` ladder is x86-specific (a CPU that is not x86 is treated as `baseline` today). The concept to keep is "the highest instruction-set level an
  engine build needs"; it would be expressed **per architecture**: x86 keeps its ladder; arm64 gets its own ordered levels based on what llama.cpp builds target (for example NEON as baseline, then dot-product, int8 matrix multiply, SVE/SME
  where they exist). The flags on macOS come from `sysctl hw.optional.*` and `machdep.cpu.*` (including Intel Macs: `machdep.cpu.features`, `machdep.cpu.leaf7_features`) **(not verified; I do not know the exact keys on current macOS)**.
  On Apple Silicon the model runs on the GPU with unified memory, so the CPU level matters much less, and "GPU memory" is system memory: the memory report has to say so. The same arm64 ladder would also fix the
  Linux-on-ARM case, which is `baseline` today.
- **Gatekeeper:** a downloaded unsigned binary carries a quarantine attribute and may be refused or prompt. How an allow-listed, hash-pinned `llama-server` should be installed so that it starts headless is **unknown**.

## 4. A neutral "workload"

Today a preset means "a llama.cpp model": `launcher.py` hard-codes the engine binary, its flags and `-ngl`, and `presets.py` knows `file`, `context` and `cache`. The owner also wants **Stable Diffusion, text-to-speech and
speech-to-text** on the same server. This note does not design those engines (their APIs, ports and memory needs differ and **I do not know them well enough**). It proposes only how a preset could name them without
breaking the rules.

Proposal (a sketch to discuss, not a schema to implement as is):
```yaml
id: sd-main
kind: image            # a closed list in the code: llm | image | tts | stt (a new kind is new code, not a client or config choice)
runner: native         # docker | native
engine: sd-vulkan      # an image name (docker) or an id from the engines allow-list (native); never a path from a client
port: 8090
health: {kind: http, path: /health, expect: 200}      # or {kind: tcp}
gpus: {"0": {}}        # same keys as today: a card, both, cpu
args: [...]            # the owner's fixed arguments, as today
```
- **Same rules.** (1) Arguments are **fixed lists** built by the node from the preset: for the `llm` kind by the existing code, for other kinds by one small builder per kind in the code
  (or a template in the preset with a closed set of placeholders such as `{port}`, `{host}`, `{threads}`, with values the node supplies, never text from a client). (2) The engine is
  an **image or executable from an allow-list**. (3) **One GPU owner at a time**: a workload on card 0 frees whatever holds card 0, exactly as today (the label/state mechanism must work for native processes too);
  `cpu` stays a separate, non-exclusive slot. (4) Every start, stop and refusal is in the **audit log** as now.
- **What a client may choose** stays: the preset, the GPU, and for `llm` the context within the preset's limit. Other kinds would declare which parameters (if any) a client may set, with type and range, in the preset.
  Nothing else.
- **Health:** today `/health` on the model's port. Other engines may not have one: the preset says which check proves "ready" (an HTTP path and status, or only that the TCP port accepts). A load that never becomes ready is removed, as now.
- **Ports and authentication:** the engines' own HTTP ports have **no authentication** (like the model ports today); the existing `model_bind` / `publish` rules and doctor warnings would apply unchanged.
  Whether the node should instead put the token in front of them (a proxy) is a large design question and is listed in section 7.
- **GPU sharing:** an image model and a language model on a 4-8 GB card will often not fit together. "One owner at a time" is the safe default; running two at once would need a memory budget per preset (unknown values) and is left out.
- What changes in the code: `Preset` gains `kind`, `runner`, `engine`, `health`; the launcher's llama.cpp argument list moves behind the `llm` kind; `check_images` becomes "check the engine artifact". `preset_*` action names could stay;
  new names (`workload_*`) would be a breaking change for clients and skills and should be decided separately.

## 5. A phased plan

### Phase 0 (Linux only): put a seam where Docker is
Nothing new for the user; the same behaviour, the same tests. Order matters: this comes first because every later phase needs it and it can be fully tested here.
1. **A small runner interface** between `launcher.py` and the thing that runs a model: `build(plan) -> RunSpec`, `check(spec)` (image present / executable and hashes match), `start(spec)`, `stop(name)`, `list()` (what is running and which
   GPU slot each holds), `logs(name, n)`. The Docker implementation is today's code moved, with the same commands (a test pins the exact `docker run` lines, so a regression shows at once). The `ainode.gpus` label becomes
   "how the Docker runner remembers which slot a container holds"; a native runner needs a **state file** (pid, start time, slot) instead.
2. **A host-information interface** (`HostInfo`: cpu, memory, interfaces, uptime, battery, temperatures) with the existing Linux code behind it, and a **power interface** (`shutdown`, `cancel`). Every module that reads `/proc` or `/sys` goes through it.
3. **Make the package import on any OS:** `fcntl` and `pwd` imported lazily inside the Linux code, `os.fchmod` guarded. A CI job on `windows-latest` and `macos-latest` that only runs `python -c "import ainode"` and the platform-neutral tests would show these problems
   without any hardware.
4. **Native runner on Linux first** (`llama-server` as a child process, Vulkan via Mesa on the AMD node, or a CPU build). This is the cheapest way to **test the native runner for real**: process start/stop, process-tree kill,
   health wait, log capture, the executable allow-list and the hash manifest, state file after a node restart. It can be run here and on the owner's AMD node, long before a Windows machine is involved.

What can be shared as it is: `config.py` (with the new `engines` section), `audit.py`, `jobs.py`, `tokens.py` (with a different file-permission step), `permissions.py`, presets/profiles, the recipe engine's plan/apply, `server.py` (REST, MCP, web), `wol.py`, the
`nvidia-smi`/`rocm-smi` parsers, the doctor's structure.

### Phase 1: Windows
Needs: native runner (done in Phase 0 on Linux) with the Windows process details (Job Object, `.exe` only, no `.bat`), `engines` allow-list, `HostInfo` and power for Windows, firewall rule and service or task at install time (`install.ps1`,
the counterpart of `install.sh`, with `-DryRun` and `-Uninstall`), a token file protected by an ACL instead of mode 0600.
- **Can be tested without Windows (fake executor, temporary files, on Linux or the Windows CI runner):** building the exact argument list; reading the config with Windows paths; the allow-list and sha256 manifest checks; the CPU-level choice of an engine;
  parsing of the text/JSON the Windows tools print (from saved samples: **I have none yet; they must come from the real machine**); refusal rules; the audit trail.
- **Cannot be tested without a real Windows machine:** starting and killing a real `llama-server.exe` and its children (Job Objects); Vulkan on the owner's Polaris card (does it load, how much memory, speed); the performance counters or vendor tool for GPU memory;
  the service or scheduled task (survives reboot, runs as a normal user); `shutdown /s /t` and `/a` from that account; the scheduled-task shutdown trick and its permissions; the firewall rule and the Public/Private profile;
  Wake-on-LAN (adapter setting, Fast Startup, BIOS); antivirus or SmartScreen reacting to the engine; long paths and drive letters; the PowerShell tools' behaviour and speed.

### Phase 2: macOS
Needs: the same native runner, `launchd` plist and installer, `pmset` readers, `sysctl` readers, the arm64 levels. **Cannot be tested without a real Mac:** Metal, unified-memory reporting, launchd as a non-root user, `pmset`, Wake for network access,
Gatekeeper behaviour, and the real `sysctl` keys. The GitHub `macos-latest` runner can run the neutral tests and the import check, but it has no GPU for Metal and is a virtual machine **(not verified)**.

### Phase 3: other workloads
After the runner seam exists: the `kind` / `runner` / `health` fields, one builder per kind, and one real engine at a time, each with its own allow-list entry and a manual hardware checklist like the ones in `docs/parity.md`.
Which engine for Stable Diffusion, text-to-speech and speech-to-text is the owner's choice and is not part of this note.

## 6. Security: what changes when the node starts programs itself

The rules today, all of which must hold on every new path that starts a program: **no shell; fixed argument lists; programs and images only from an allow-list in the config; no free text from clients reaching a command;
every step audited; the node never runs as an administrator or root.** New risks of native processes, and how to limit them:

| Risk | Limit |
|---|---|
| **No container isolation.** A model server runs with the node user's rights: it can read the user's files and open sockets | A dedicated, unprivileged account for the node (`ainode`) that owns only its own folders (models, engines, logs, state). Never an administrator. Say in the docs that this is weaker than Docker's isolation |
| **The executable is replaced** after the hash was checked (a writable folder), or a **DLL next to it** is replaced | Pin every file of the engine folder in a manifest; install engines in a folder the node user can read but **not write** (admin-owned); re-check the hashes right before each start. Honest limit: if an attacker can already write as the node user, they own the node; the allow-list protects against remote clients and mistakes, not against a local compromise |
| **Argument injection** through `cmd.exe` or Windows command-line re-parsing | Start only `.exe` files by absolute path with an argument list; never `.bat/.cmd/.ps1`; reject arguments with NUL or line-break characters (the preset validators reject NUL today; the environment values already reject line breaks); no argument is ever taken from a client |
| **The engine binds to every interface** (there is no `-p address:port` translation any more) | The node passes `--host <model address>` itself (the rule in `model_bind`/`publish` becomes the value of `--host`); `0.0.0.0` only where the same private-network checks allow it; the doctor tests the address as it does today. Firewall rule limited to the subnet |
| **Environment leaks** (the token, API keys) into the child | A clean environment built from scratch, as the root helper does |
| **Orphans and PID reuse:** a child survives a node crash and a later process gets its PID, so the node kills the wrong process | State file with (pid, start time, executable path, slot) and a check of all three before killing; on Windows a Job Object ties the children to the node; decide whether children should survive a node restart (section 7) |
| **Resource exhaustion:** no cgroup memory limit | Job Object limits on Windows; `ulimit`/launchd limits on macOS; one GPU owner at a time; the preset's context limit stays |
| **Logs:** engine output may contain text from prompts | Written to size-limited files owned by the node user; returned to clients as data, never instructions (as now) |
| **Privileged actions without sudoers** (shutdown, firewall, service) | Done only by fixed, admin-created objects (one scheduled task for shutdown), never by the node holding administrator rights. No root recipes on these systems in the first phases |
| **Downloads:** an `engine_download` recipe would fetch executables | Not proposed. Engines are installed by the human; the node only checks the hash |
| **Token file** on Windows is protected by ACLs, not 0600 | Set the ACL to the node user only at creation; the doctor checks it; **how to read ACLs reliably from Python is unknown** to me |

## 7. Open questions for the owner

1. **Targets and order.** Which Windows version and edition (10/11 Home/Pro, Server), which GPU(s) (RX 5xx 4 GB or 8 GB, others), and which comes first, Windows or macOS? Which Mac (Apple Silicon generation, RAM), headless or not?
2. **Linux without Docker.** Is a native runner on Linux (Phase 0, step 4) acceptable as a first deliverable? It would be tested on the AMD node before any Windows work, and it might also be the better answer for Polaris on Linux.
3. **Third-party pieces.** May the Windows/macOS node depend on `psutil`, `pywin32`, NSSM or a hardware-monitor tool, or only the standard library and built-in tools (less information, no extra software)?
4. **Service or scheduled task** on Windows; is storing a password for "run whether logged on or not" acceptable, or does the machine log in automatically?
5. **Should models survive a node restart?** Containers do today. A native child can be left running (needs the state file and re-adoption) or stopped with the node (simpler, models reload on restart).
6. **Engines:** who installs and updates `llama-server` builds, from where (official releases or self-built), and is a per-folder hash manifest that must be updated on every upgrade acceptable?
7. **Shutdown and wake on the Windows box:** may Fast Startup be turned off, do you have BIOS access, and is a scheduled-task shutdown acceptable? On the Mac, is "sleeps instead of shuts down" acceptable for Wake-on-LAN?
8. **Workloads:** which Stable Diffusion, text-to-speech and speech-to-text engines do you want first, and are they started as programs with an HTTP port? Should they ever run at the same time as a language model on one card, or strictly one at a time?
9. **Authentication of workload ports:** keep them unauthenticated and local to the private network like the model ports today, or should the node front them with its token (a proxy: more code, one more thing that can break)?
10. **Names:** keep `preset_*` for all workloads, or add `workload_*` and break clients and skills?
11. **Monitoring that will be missing:** are you content that on Windows the CPU and AMD GPU temperature, throttling and power fields are `null` until a source is found?
12. **Model files:** where do they live on Windows and macOS (drive letters, network shares)? Network shares add latency, permissions and path-length problems I have not looked at.
13. **Testing:** can I rely on a Windows machine and a Mac you give access to for the manual checklists, and is a GitHub Actions run on `windows-latest` / `macos-latest` (no GPU) acceptable as the automatic part?

## 8. Beyond loading models

The idea of the node as a controlled door to a desktop, a phone or a browser (Windows-MCP, MacOS-MCP, Android-MCP, Web-Use) is analysed separately; it would be one more workload kind (`control`) with its own, off-by-default permission level.
