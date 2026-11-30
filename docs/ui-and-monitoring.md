# The node as the place to direct a machine that runs AI: UI, sensors and logs

Status: **first slice built (pull request "Control room": trusted browsers, `node_disks`, the new `/ui` page); the rest is still a plan.** Written after the owner's review. It replaces the "node as the door to the desktop" direction of that file.

## 1. What the owner decided

- The node is **not** a remote-desktop tool. The owner had understood the earlier ideas as *more commands*, not as *operating the Windows desktop*; that is not wanted. The three CursorTouch servers (Windows, macOS, Android) stay out of the node.
- The **browser agent** ([Jeomon/Web-Use](https://github.com/Jeomon/Web-Use)) may be interesting for **Flux** as it is, "without reinventing the wheel". The owner will decide later whether to download it. It is a Flux question, not a node one.
- What the node needs: **all the information needed to direct a node where an AI runs** (state of the machine, of the models, of the logs), on **Windows and Linux**.
- A **human UI with full control** already exists in part (Flux's). The node's own UI must stand on its own: Flux should be **one client among others**, reaching the node as an MCP connector, and the node's page (`http://<node>:8700/ui`) should learn from Flux's interface.
- Wanted in that page: **temperatures, fans, general status** of a node (Windows or Linux), **logs**, and the rest of what directing a node takes.
- Open question from the owner: is there a similar open-source project to take ideas from, or is this new?
- Second round: on Windows, **say "not available"** for what Windows does not expose for now, to keep tonight's code small; later, a **CPU-Z / GPU-Z-like reader** is wanted. **Disks** matter: while testing other engines the disks filled up, so CPU, memory, **disk** and processes belong on the page. The llama.cpp dashboards and Netdata are sources of ideas (not of code): list the useful features in a table, then choose.

## 2. What the node has today (read from the code)

| Area | Linux | Windows |
|---|---|---|
| CPU temperature, load, frequency, memory, swap, throttling, battery | yes (`/proc`, `/sys`) | partial: ACPI thermal zones, load, memory, uptime |
| GPU temperature, load, power, video memory | yes: `rocm-smi`, sysfs (amdgpu), `nvidia-smi` | **no**: only name, driver, total memory; temperature, load, power and used memory are empty |
| Fans, other chips | yes, from `sensors` (a fan at 0 RPM raises an alarm) | **no** (no `sensors`, no reading of motherboard fans) |
| Disks, uptime, processes, ports | yes | yes |
| Model containers and their logs | yes (`preset_log`) | no model loading yet (llama-server / Vulkan on the kind-A card is not done) |
| Node's own audit log | yes (`audit_tail`) | yes |
| **System logs** (journal, Event Log) and **the node's own service log** | **no tool** | **no tool** (the service writes `service.log`, only readable on the machine) |
| UI | `/ui`: a **placeholder of 51 lines** with five buttons that print raw JSON (its own comment says "the real design comes later") | same |

So the data side is good on Linux and thin on Windows, there is no way to read logs, and the UI is only a proof of wiring.

## 3. Similar projects (found by a web search; I read only the Netdata page; for the others I have the title and the one-line description of the search result, so every claim below is theirs and unchecked)

The search found **no project that does what this node does as a whole** (one authenticated door, MCP + REST + UI, permission levels, an audit log, model loading on GPUs, a private-network rule, Windows and Linux). Pieces of it exist separately:

- **Dashboards for llama.cpp servers:** [llamawatch](https://github.com/Huzy85/llamawatch) (model health, slots, GPU, fleet, Docker, approvals for agents; "no Prometheus"), [inferenceinquire](https://github.com/nisesen/inferenceinquire/tree/main) (read-only host agent plus a web dashboard), [llama-monitor](https://github.com/arte-fact/llama-monitor) (wraps and monitors a llama server over a web UI), [LLMTOP](https://github.com/Twcat0503/LLMTOP) (read-only TUI and web monitor: vLLM, llama.cpp, host and NVIDIA GPU stats), [llama.cpp-Monitor-Dashboard](https://github.com/abhiFSD/llama.cpp-Monitor-Dashboard) (one HTML file, no dependencies), [llamactl](https://github.com/lordmathis/llamactl) (management and routing for llama.cpp, MLX, vLLM with a dashboard), [rpc_manager](https://github.com/arseniy0924/rpc_manager) (web UI for llama.cpp RPC clusters with node discovery). Good places to **take UI ideas** (which numbers to show, how to lay out slots, KV cache, tokens per second).
- **System monitors exposed as MCP:** [huhabla/mcp-system-monitor](https://github.com/huhabla/mcp-system-monitor) (cross-platform), [hungtrungthinh/mcp-system-monitor](https://github.com/hungtrungthinh/mcp-system-monitor) (Linux; MCP and REST), [19miha99/system-monitor-mcp](https://github.com/19miha99/system-monitor-mcp). Per their descriptions they cover CPU, memory, disk, network and processes; none is described as covering fans or GPU temperatures, and none as having permissions or an audit log.
- **General observability:** [Netdata](https://github.com/netdata/netdata) (per its page): temperatures and fans are rated full on Linux and only "some" on Windows; logs from the systemd journal and the Windows Event Log; many agents can be gathered; the agent is GPL v3+, its UI is closed-source (free), and an MCP server is **not confirmed** (only a repository topic). It could run **beside** the node, but it is a different product with a different licence; copying from it is not an option for an Apache-2.0 repository.
- **Read (each project's own page, one pass, nothing run):** see the table in section 4 for what each shows. Platform facts that matter: llamawatch is AGPL-3.0, Linux/macOS only (Windows needs WSL2), reads AMD through sysfs and NVIDIA through `nvidia-smi`, other machines over `ssh`; LLMTOP is MIT, Linux/macOS, NVIDIA only, a read-only reader of the engines' `/metrics`; llama-monitor is MIT, small (33 stars, no releases), AMD through `rocm-smi` and NVIDIA through `nvidia-smi`, starts/stops servers from presets and has a live log tab; llamactl is MIT, runs on Windows, manages llama.cpp / MLX / vLLM instances with logs, health, API keys and remote hosts, and shows no GPU or system stats. inferenceinquire could not be read (its site blocks automated reading), so it is only a name here.
- **CPU-Z and GPU-Z** are closed-source programs; I did not read how they work and have no source for it. What can be said without guessing: nothing in this repository can copy them. The open equivalent on Windows is [LibreHardwareMonitor](https://github.com/LibreHardwareMonitor/LibreHardwareMonitor) (MPL-2.0 per a third-party summary; a .NET library, runs with administrator rights, reads CPU/GPU temperatures, clocks, voltages and fans; that summary does not confirm motherboard fans and warns that unusual or OEM boards may not work, so NODE_B's old board is a real unknown). See section 5.

Conclusion: the combination seems new, the individual pieces are not. The sensible stance is to **look at these for ideas, not to depend on them**, and to keep the node's own rules (token, levels, audit, private network).

## 4. Proposal (to discuss; nothing is scheduled)

**Principle:** one set of readings, three doors. Every number the page shows comes from the same action the MCP tool and the REST call already use, so Flux, Claude Desktop and a human see the same thing, with the same permissions.

1. **Complete the readings.**
   - Windows: GPU temperature, load, power and used memory (AMD through the driver's own counters, `Get-Counter` GPU performance counters; NVIDIA through `nvidia-smi`, which exists on Windows); motherboard fans and temperatures need a sensor source that Windows does not give by itself (WMI usually shows nothing), so say plainly "not available" instead of inventing it, and check whether a read-only helper is acceptable.
   - Both: a `node_logs` read action: the node's own service log, and a **short allow-listed** set of system sources (journal units on Linux, a few Event Log channels on Windows), **with a size and line limit, no free path and no free command**, as with every other read.
2. **A real `/ui`.** One self-contained page (no build step, no external fonts or scripts: the node must work on an isolated network), reading the existing actions, with: a general-status header, a card per GPU (temperature, fan, load, power, video memory), CPU and memory, disks, the models running (with log tail), the audit log, and the alarms (`warnings`). Read first; load/stop of models and power actions behind the same permission levels, with confirmation. Flux's interface is the model for layout and wording; the **page must not need Flux**.
3. **History.** A short ring buffer of readings (for example one point per 10 s for the last hour, kept in memory, and since item 6 also in a JSON-lines file for 24 hours so a restart does not empty it) so the page can draw temperature curves; no database, nothing leaves the machine.
4. **Flux as a client.** Flux already talks to the node as a connector; nothing to build here except to make sure each page feature has a matching tool, so Flux can do what a human does.

Order: readings first (they also serve MCP clients), then logs, then the page, then history.

## 5. Feature candidates (to choose from)

"Today" is what the node already reads. Effort is my rough guess: S = a few hours, M = a day or two, L = several days. Nothing is decided.

| # | Feature | Seen in | Today in the node | Effort | Suggested |
|---|---|---|---|---|---|
| 1 | Status header: node name, up/down, uptime, list of warnings | all of them | yes (`node_status`, `warnings`) | S | first slice |
| 2 | **Disks: every volume with free space, a warning threshold (for example 90 %), size of the model folders and of Docker images** | llamawatch (disk gauge); the owner's own need | Linux: `df` text; Windows: volume list; no threshold, no folder sizes | S to M | first slice |
| 3 | CPU, memory and swap gauges, CPU temperature and throttling | llamawatch, LLMTOP | yes on Linux; partial on Windows | S | first slice |
| 4 | Top processes (by CPU and by memory) | llamawatch, LLMTOP | yes (`node_processes`) | S | first slice |
| 5 | GPU card: temperature, load, power, video memory, name, driver | llama-monitor, llamawatch | Linux yes (rocm-smi, sysfs, nvidia-smi); **Windows: name, driver and total memory only** | S on Linux, M on Windows | first slice (Windows fields show "not available") |
| 6 | GPU and case fans, with an alarm at 0 RPM | Netdata; GPU-Z / CPU-Z | Linux yes (`sensors`); Windows no | L on Windows | later (see section 6) |
| 7 | Models running: state, port, GPUs; stop and start from presets | llama-monitor, llamactl, llamawatch | yes (actions exist) | S to read, M to act | read-only first, actions later |
| 8 | Tail of a model server's log | llama-monitor (live tab), llamactl | yes on Linux (`preset_log`) | S | first slice |
| 9 | Node, service and system logs (journal, Event Log), short allow-list | Netdata | no (only the audit log, and `service.log` on the machine) | M | done (second slice) |
| 10 | Audit log: who did what and when | none of them | yes (`audit_tail`) | S | first slice |
| 11 | Inference numbers: tokens per second, slots in use, KV cache, queue | llamawatch, LLMTOP, llama-monitor (from the engine's `/metrics` and `/slots`) | no | M | done (second slice) |
| 12 | History curves (temperature, load, disk growth) from an in-memory ring buffer | llamawatch (temperature log), LLMTOP (trends) | no | M | done (second slice) |
| 13 | Alerts with thresholds (disk, temperature, fan stopped, node unreachable) shown on the page and in `warnings` | llamawatch, Netdata | partial (`warnings`) | S to M | with #2 |
| 14 | Several nodes on one page | llamawatch (per-machine cards), llamactl (remote hosts) | `node_peers` exists | M | later |
| 15 | Docker containers: list, start/stop/restart | llamawatch | list yes; control through presets only | S | later |
| 16 | Phone-friendly page (installable) | llamawatch, llama-monitor | no | S | with the page |
| 17 | `/metrics` in Prometheus format, so Grafana or LLMTOP can read the node | LLMTOP reads such endpoints | no | M | later, if wanted |
| 18 | Chat, browser terminal, research, spend ledger, scheduled jobs | llamawatch | no | - | **leave out**: a terminal is a free shell, against the node's rules; the rest is Flux's job |
| 19 | **Network check** (internet with DNS, and the LAN): two separate checks, each with its × on the page and a switch in Settings, every 15 minutes by default, shows "at 14:15 internet (DNS) and LAN were fine" with the time of the last check and of the last failure; interval and targets set by the owner | the owner's own need (network problems on NODE_C/NODE_B) | no | M | done (third slice) |
| 20 | Model running on the CPU by mistake: compare the speed with the usual one for that model (learned over time) and warn when it is far lower; tell a model switch from an outage | inferenceinquire (learned speed baseline) | no (needs row 11, now in PR #26) | M | done (third slice): the start-up log (0 layers on the GPU, no usable GPU) and a speed far below the usual one; the usual speed is learned in memory, so it is empty after a restart. "Model switch vs outage" is not done |
| 21 | What the loaded model is (layers, size, context) read from the GGUF header | inferenceinquire (model anatomy) | no | S to M | proposed |
| 22 | More host numbers: network traffic, GPU clocks, throttling and PCIe link against each card's limits; speculative-decoding acceptance; push notifications (ntfy) for alerts; a long history on disk (SQLite) | inferenceinquire (MIT; summary of its README, code not read) | no | M each | to decide: a long history on disk breaks the "memory only" rule |

## 6. Windows sensors "like GPU-Z / CPU-Z" (later)

- **Tonight:** where Windows exposes nothing, the node answers `null` with a reason ("not available on this machine") and the page prints "not available", never a made-up value. No new code beyond that.
- **Later, a read-only helper:** a small optional piece that reads the sensors through an open-source library (LibreHardwareMonitor is the candidate) and hands the node a JSON file or a local answer; the node stays Python and keeps its rules. Costs and risks to check first: it needs administrator rights and probably a kernel driver (a security surface on a machine that is a service), it is a .NET dependency next to a Python node, and NODE_B's old board may not be supported. It must be **off by default** and tried by hand on NODE_B before anything is written, the same way sleep was.
- GPU temperature and load on Windows have an easier path than fans: `nvidia-smi` exists on Windows for NVIDIA cards, and the GPU performance counters of Windows cover load and memory for AMD cards; whether they give temperature for the kind-A card on NODE_B has to be tried there.

## 7. Questions for the owner

1. Which rows of the table in section 5 go in the **first slice**? Suggested: 1, 2, 3, 4, 5, 8, 10, 13 (everything already readable, plus the disk warning that came from your tests), read-only.
2. Second slice: rows 9 (system logs), 11 (inference numbers), 12 (history)? In which order?
3. Row 18: agreed to leave chat, terminal and spend out of the node?
4. Should the page work **without a token on a trusted private network** for the page itself (the data actions still ask for it, as now), or always ask?
5. Disk warning: one threshold for every volume (for example 90 %), or a different one per volume, and should the node also list the biggest folders (models, Docker) so you see what is filling the disk?
