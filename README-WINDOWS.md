# AI-Launcher-Pro on Windows (ALPHA)

Status: **alpha.** Run on one real Windows 10 machine (two RDNA2 cards): the installer, the node as a Windows service that comes back after a reboot,
the read tools (CPU, memory, GPUs, network, processes, ports) and shutdown with cancel work. Loading models on Windows is not done yet. The online install
from a git clone and `install.bat` are written and tested on Linux only.

## What works, and what does not (today)

| Part | Windows today |
|---|---|
| Install, offline, from the zip (`install.ps1`) | **works** (checked on a real PC). From a git clone it installs from PyPI; `install.bat` is the double-click version (both not yet run on Windows) |
| Node service (MCP `/mcp`, REST `/api`, health `/health`, web `/ui`) | by default starts at log-on through a scheduled task; restarts on failure. With `-AsService` (PowerShell as administrator) it is a real Windows service instead: starts at boot, before anyone logs on (**checked**: it came back by itself after a reboot) |
| Token and config | created by the installer; the token file has **no ACL yet** (it is not protected like on Linux) |
| Firewall, Private network only | created by the installer when run as administrator |
| Hardware reading (CPU, memory, disks, uptime, network, GPUs, processes, listening ports) | read through PowerShell (CIM and NetAdapter): **written, to be checked on the real machine**. Temperatures, fans, throttling and GPU load/temperature are not available on Windows yet |
| Loading and stopping models | **not done**: the model runner is Docker. The native runner (`llama-server.exe` with Vulkan for the RDNA2 cards) is the next step |
| Shutdown and cancel from the node (`node_shutdown`, `node_shutdown_cancel`) | `shutdown.exe /s /t 60` and `/a`: **checked on a real PC** |
| Sleep (`node_suspend`) | sleep, not hibernate. **Off by default** (`suspend_enabled: true` in `config.yaml` turns it on); see the warning below |
| Wake-on-LAN | the sender works (UDP). `node_identity.wake_paths` reads the adapter's *Wake on Magic Packet* setting; it also needs wake-on-LAN in the BIOS/UEFI and Windows Fast Startup off |

## Install

1. Install Python 3.12: `winget install --id Python.Python.3.12 -e`.
2. Unzip the file `ai-launcher-pro-windows-<version>.zip` into a folder.
3. **Easiest:** double-click `install.bat` in that folder. It asks for administrator rights, lists the private addresses of this machine and asks which one the node uses, then installs the node as a Windows service.
   **By hand**, in PowerShell as administrator (to also open the firewall port; add `-AsService` for the service):
   `powershell -ExecutionPolicy Bypass -File .\scripts\install.ps1 -Bind 172.16.2.20`
   Use the private IPv4 address of this machine. `-DryRun` prints the steps without doing them.
4. Check from another machine on the same network: `http://172.16.2.20:8700/health` should answer `{"status": "alive", ...}`.

**From a git clone** (no zip): the same `install.bat` / `install.ps1` work. A clone has no `wheels` folder, so the installer downloads the package and its dependencies from PyPI: the machine needs internet for that step. The zip needs none.

To remove: `powershell -ExecutionPolicy Bypass -File .\scripts\install.ps1 -Uninstall`.

## Notes

- The node runs as your normal user, never as administrator.
- The installer does not download anything: the wheels are in the zip.
- The RDNA2 cards need the Vulkan build of llama.cpp for Windows, which is not yet installed or checked by the node.

## Connecting from Claude Desktop (extension `ai-win-node`)

- `node_url` must be filled in by hand with the machine's address, for example `http://172.16.1.15:8700/mcp`. A typo (`172.16.2.15` instead of `172.16.1.15`) gives only a 10-second timeout in `mcp-server-ai-win-node.log`.
- `node_token`: copy it on the Windows machine with `Get-Content "$env:LOCALAPPDATA\AI-Launcher-Pro\token.txt" | Set-Clipboard` and paste it without pressing Enter, then Tab.
- After changing the settings, quit Claude Desktop (Ctrl+Q) and open it again.
- 401 in the log means the token is wrong; a timeout means the address (or the firewall) is wrong.

## Running as a Windows service (`-AsService`)

- Open PowerShell **as administrator** in the unzipped folder: `powershell -ExecutionPolicy Bypass -File .\scripts\install.ps1 -Bind 172.16.1.15 -AsService`.
- The service is called `AI-Launcher-Pro` (see `services.msc`), starts automatically after boot (delayed, so the network is up), runs as the system account and is restarted by Windows if it stops. A small supervisor inside it restarts the node itself with growing pauses, for example when the network card has no address yet.
- The log is `service.log` in the install folder (`%LOCALAPPDATA%\AI-Launcher-Pro`). The installer waits for `/health` to answer; only then does it remove the scheduled task. If the service does not come up, the task is started again and nothing is lost.
- Test in a console, without installing anything: `python scripts\ainode_service.py --console %LOCALAPPDATA%\AI-Launcher-Pro\config.yaml`.
- Stop or start it: `Stop-Service AI-Launcher-Pro` / `Start-Service AI-Launcher-Pro`. Remove it: `install.ps1 -Uninstall` (as administrator) or `sc.exe delete AI-Launcher-Pro`.
- Because it runs as the system account, `node_shutdown` (and `node_suspend`, if you turned it on) work with no one logged on.

## Warning: sleep (`node_suspend`) is off by default

Some boards do not come back from sleep. On the author's PC (an older board) sleep followed by a wake-on-LAN packet ended in a loop of power-off and power-on without ever booting, and Windows ran a disk check afterwards. Sleep depends on the BIOS, the chipset and the drivers, not on this program.

- `node_suspend` answers "suspend is off" until you add `suspend_enabled: true` to `config.yaml` and restart the service.
- Before turning it on, sleep the machine by hand (Start > Power > Sleep), wake it with a magic packet from another PC, and check it comes back. Keep someone near the machine for the first test: there is no way to cancel a sleep.
- The safe way to switch a machine off and on from the LAN is `node_shutdown` followed, later, by `node_wake` from another node (wake-on-LAN must be on in the BIOS and, on Windows, Fast Startup off).
