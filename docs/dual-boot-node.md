# The Windows side of a dual-boot node (`ai-win-node`): what is known and what is still to do

Status: **documentation only.** The owner asked to set this aside and come back to it later. Nothing here is built or changed by this note. Where a statement comes from reading our own
code it says so; where it comes from what the owner told me it says **(owner)**; where it was seen on a real machine it says **(seen)**; what nobody has tried is **(untried)**.
The wider plan (what is Linux-only, a native runner instead of Docker) is in [portability.md](portability.md); this note is only about the state of NODE_B and the node's Windows side.

## 1. The situation

- NODE_B (an older desktop-class platform, two AMD cards, tens of GB of RAM) has **two operating systems**. **(owner)** With its old BIOS the system is chosen **in the BIOS** at power-on;
  there is no menu that a program can drive from the running system.
- On **Linux** the node `node_b` runs as a systemd service on its LAN address, port 8700, and answers **(seen)**; it is on the current code.
- On Windows the node is meant to run as a Windows service installed by the zip built by `scripts/build_windows_zip.py` and `install.ps1` (CI builds it on `windows-latest`).
  **Whether it is installed and running on NODE_B's Windows today is unknown to me.**
- On NODE_C there were two Claude Desktop extensions for the same machine: `ai-node` (Linux, `http://<NODE_B address>:8700/mcp`, token = the one in `token.txt` on NODE_B **(owner)**) and `ai-win-node`.
  `ai-win-node` reported `failed: Connection closed` **(seen)**: in the node's log the clients that came without a valid token were refused with `401` and the extension's connection helper then closed.
  The owner **disabled `ai-win-node`** and the 401 lines are expected to stop; the reason it failed is **not established**: it could be that the Windows node was not running (the machine was on Linux),
  that it listens on another address, or that the token in the extension was not the node's.

## 2. What stays true whichever system runs

- The two systems share **one machine, one network cable and probably one address** (DHCP, or a reservation in the router). Only one of them runs at a time, so only one node answers.
  An MCP extension per system is therefore normal, but **the one for the system that is not running will always fail**, which is what the 401/closed lines were. Two things follow:
  1. the extension for the system that is off should be **disabled**, not left failing (done for `ai-win-node`);
  2. a client should be able to tell **which system answered**: `node_inventory` already reports the OS (`os`), `node_info` does not; the extension name and the node name (`node_b`) should say it too
     (**proposal:** `node_b` on Linux and `node_b-win` on Windows, set in each system's `config.yaml`).
- The node **cannot switch the system for the next boot**: no program on the running system can pick the other one with this BIOS **(owner)**. `node_shutdown` + a person at the BIOS is the only way.
  **Idea, not checked:** if the Linux boot loader (GRUB) can start Windows, `grub-reboot` from Linux could choose Windows once; it depends on how both systems were installed on the disks, so look at it first.
  Wake-on-LAN starts the machine in the **default** system, not a chosen one.

## 3. What is untried on the Windows side

From reading `service.py` and `winsys.py` (the tests fake PowerShell, so they say nothing about a real Windows):

| Piece | State |
|---|---|
| `shell_run` on Windows | The command is `powershell -NoProfile -NonInteractive -Command <text>` (`service.py`, the `os.name == "nt"` branch). **(untried)** on a real Windows. Things to check: the **encoding of the output** (Windows PowerShell 5.1 writes in the OEM code page unless told otherwise, so accents and some symbols come back wrong), **quoting** of a command with quotes or `$`, the **exit code** of a failing native command, the **timeout** (a child process must die with the call: a Job Object), no console attached, and that a command which asks a question does not hang. |
| Read-only readers | CPU, memory, uptime, disks, network are read through PowerShell (`winsys.py`). **(untried)** on NODE_B. |
| GPU memory, temperature and load | **Empty on Windows** (the next-steps list says so); the readings for the Radeon cards need a source (vendor tool, or Windows performance counters) **(unknown which)**. |
| Loading a model | **Not built.** Docker Desktop cannot pass AMD cards to a container **(owner)**; the plan is a native `llama-server.exe` started by the node from an allow-list with its SHA-256, Vulkan backend (see portability.md). Only worth doing if the models really run on NODE_B under Windows. |
| `node_shutdown` | A Windows command exists in `winsys.py` (`SHUTDOWN_COMMAND`, cancel). **(untried)**; no `sudo` there, so it depends on the service account's rights. |
| Installation | `install.ps1` from the zip, the service, the token file (ACL, not mode bits), the firewall for the node's port (and, later, the model ports). **(untried on NODE_B)**; CI proves only that the zip builds and installs on a clean runner. |
| Level 3 | `ainode shell --enable` asks for the word ACCETTO at a terminal; on Windows this goes through the same code. **(untried)**. |

## 4. When the owner comes back to it: a plan in this order

1. **Decide whether NODE_B will really run models under Windows.** The first decision of the portability note still stands: it depends on which system drives the cards better. If Linux wins, the Windows node is only a
   convenience (monitoring, a shell) and the model-loading work is not needed.
2. **Find out why `ai-win-node` failed**, with Windows booted: is the service running (`Get-Service`), which address does it listen on (`netstat`), does `curl http://<address>:8700/health` answer, does the token in the extension
   match the node's. This is read-only and tells which of the three causes above it was.
3. **Rename the node** per system (`node_b` / `node_b-win`) and keep one extension per system, one enabled at a time.
4. **Test `shell_run` on Windows** with a short list of commands that exercise the points in section 3 (accents in the output, quotes, a failing command, a long command and its timeout, a child process left behind),
   and fix what fails. This is the PowerShell branch the list called "untried".
5. **GPU readings** for the two cards (even only memory and temperature) so that `node_status` is not empty.
6. **Only then** the native runner (portability.md, section 2): allow-listed `llama-server.exe` with its hash, Job Object, firewall rule, the real test on NODE_B.

## 5. Questions for the owner

- Is the Windows node installed on NODE_B at all, and from which zip (the files in release `v0.1.0-alpha` still have the old check for `10.x.x.x` addresses, see next-steps)?
- Which address does NODE_B have under Windows, and is it the same as under Linux?
- What does he want to use Windows on NODE_B for (a game, a program that needs it, models)? That decides how much of the plan above is worth doing.
