# AI-Launcher-Pro on Windows (ALPHA)

Status: **alpha.** Run on one real Windows 10 machine (two RDNA2 cards): the installer, the node as a Windows service that comes back after a reboot,
the read tools (CPU, memory, GPUs, network, processes, ports) and shutdown with cancel work. The shell (`shell_run`, PowerShell) is there; loading models on Windows is not done yet. The online install
from a git clone and `install.bat` are written and tested on Linux only.

## What works, and what does not (today)

| Part | Windows today |
|---|---|
| Install, offline, from the zip (`install.ps1`) | **works** (checked on a real PC). From a git clone it installs from PyPI; `install.bat` is the double-click version (both not yet run on Windows) |
| Node service (MCP `/mcp`, REST `/api`, health `/health`, web `/ui`) | by default starts at log-on through a scheduled task; restarts on failure. With `-AsService` (PowerShell as administrator) it is a real Windows service instead: starts at boot, before anyone logs on (**checked**: it came back by itself after a reboot) |
| Token and config | created by the installer; the token file is restricted to your user and SYSTEM (`icacls`, best effort) |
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
   The installer also checks that the network of this address is **Private**: Windows drops the packets on a Public network and a `curl` from another PC only times out. If it warns, run `Set-NetConnectionProfile -InterfaceIndex <n> -NetworkCategory Private` as administrator (the warning prints it), or add `-SetPrivate` to the installer.
4. Check from another machine on the same network: `http://172.16.2.20:8700/health` should answer `{"status": "alive", ...}`.

**From a git clone** (no zip): the same `install.bat` / `install.ps1` work. A clone has no `wheels` folder, so the installer downloads the package and its dependencies from PyPI: the machine needs internet for that step. The zip needs none.

To remove: `powershell -ExecutionPolicy Bypass -File .\scripts\install.ps1 -Uninstall`.

## A Windows test box (run and try Windows programs from a chat)

The goal: a Windows 10/11 machine on the network where an AI can start programs, read their output and try software built for Windows.

- **Install in the user mode, not as a service.** `install.bat` installs the service (it runs as the system account, in session 0: it cannot open windows on the desktop). For a test box use the scheduled task, which runs as **your user in your session**, so a program started by `shell_run` runs as you and can show a window. In PowerShell as administrator (the firewall rule needs it), from the unzipped folder:
  `powershell -ExecutionPolicy Bypass -File .\scripts\install.ps1 -Bind <ip of this machine>`
  The node starts at every log-on of this user. For a box that restarts alone, set automatic log-on (use `netplwiz`).
- **Turn the shell on, on the machine** (an AI cannot do it): in PowerShell
  `& "$env:LOCALAPPDATA\AI-Launcher-Pro\venv\Scripts\ainode.exe" shell --enable --config "$env:LOCALAPPDATA\AI-Launcher-Pro\config.yaml"`
  It shows the risks and asks you to type `ACCETTO`; add `--until` to give it an end time. Then restart the node (see "Restart the node cleanly" below: stopping the task alone may leave the old process on the port). Turn it off with `ainode shell --disable`, or with `shell_off` from the chat.
- `shell_run` runs one PowerShell line (UTF-8, no terminal, default 60 s, at most 600). For a program that runs longer start it in the background (`Start-Process`) and read its log later. The whole line goes to the audit log.
- **Security:** with the shell on, anyone who holds the token can run any command as your user. Keep the node on the private network (the installer's firewall rule is Private only). The token file is now restricted to your user and SYSTEM (`icacls`).
- Loading models is still not done on Windows (see the table): the test box is for running programs, not for LLMs.

## Updating the node

The node does not update by itself, on purpose: code that runs with the shell on is not downloaded behind your back. You ask for it:

- **From the page:** when GitHub has a newer commit, an **Update node…** button appears in the header (needs `ui_control: true` and a trusted browser). It asks first; the node stops and starts again in about a minute. `config.yaml` and the token are kept.
- **From PowerShell:** `& "$env:LOCALAPPDATA\AI-Launcher-Pro\venv\Scripts\ainode.exe" update --config "$env:LOCALAPPDATA\AI-Launcher-Pro\config.yaml"` shows what is installed and what is new; add `--apply` to install it.
- Which repo and branch: `update_repo` (default `Caerleus/AI-Launcher-Pro`) and `update_branch` (default `main`) in `config.yaml`.
- The commit the node was installed from is written next to `config.yaml`, in `.installed_commit`, after a successful update. A box installed from a zip has none yet: the first update writes it.
- It runs the same `install.ps1` as the first install (as the same user, with `-AsService` if the service exists). The log is printed by the command and shown by the page.

## First install on a real box: what went wrong, and the fix

Collected on the first test box (Windows 10 Pro, one Ethernet card, 12 Dec 2026).

| Symptom | Cause | Fix |
|---|---|---|
| `winget` is not found | old Windows 10 without App Installer | install Python 3.12 from python.org (tick *Add python.exe to PATH*) |
| `python` / `py -3.12` not found right after installing it | the open PowerShell has the old PATH | close PowerShell and open a new one |
| The node listens but another PC gets only a **timeout** (not "refused") | the network is **Public**: the firewall rule is Private only, and Windows may add `python.exe` Block rules for Public | as administrator: `Set-NetConnectionProfile -InterfaceAlias "Ethernet" -NetworkCategory Private` (or `install.ps1 -SetPrivate`). Windows can put it back to Public after a reboot or a change of the network card: check it again |
| `ping` gets no answer | Windows drops ICMP echo by default | not a fault: test with `curl -m 5 http://<ip>:8700/health` |
| Even `curl` on the box itself times out, but the port is in `Listen` | the node froze. Typical cause: it was started from a console window and a click inside the window (QuickEdit) pauses the program until Enter | never start the node from a console. Kill the process on the port and start the scheduled task, see below |
| Same freeze after changing IP, DHCP or IPv6 on the card | the socket was bound to an address that Windows removed and put back | restart the node, see below |
| `Stop-ScheduledTask` did not free port 8700 | it stops the task, not always the Python process | kill the process that owns the port |
| `node_info` shows the name `node-1` | default name | change the first `name:` line of `%LOCALAPPDATA%\AI-Launcher-Pro\config.yaml`, then restart the node |

**Restart the node cleanly** (PowerShell as administrator):

```
$p = (Get-NetTCPConnection -LocalPort 8700 -State Listen -ErrorAction SilentlyContinue).OwningProcess
if ($p) { Stop-Process -Id $p -Force }
Start-Sleep 2
Start-ScheduledTask "AI-Launcher-Pro node"
Start-Sleep 8
curl.exe -m 5 http://<ip of this machine>:8700/health
```

**Fixed IPv4 and no IPv6** (a test box should keep its address). Keep the values the router gave: read them first with `Get-NetIPConfiguration`. Example for `192.168.129.112/23`, gateway `192.168.128.1`:

```
netsh interface ip set address name="Ethernet" source=static addr=192.168.129.112 mask=255.255.254.0 gateway=192.168.128.1 gwmetric=1
Set-DnsClientServerAddress -InterfaceAlias "Ethernet" -ServerAddresses 1.1.1.1,192.168.128.1
Disable-NetAdapterBinding -Name "Ethernet" -ComponentID ms_tcpip6
```

- Run it from a script started with `Start-Process` if you are connected through the node: the connection drops for a moment.
- After it, set the network to Private again and restart the node (both tables above).
- With IPv6 off the router's DNS answered "non-existent domain" for some names: a public DNS first and the router second fixed it.
- Also reserve the address in the router (DHCP reservation on the MAC) so no other device takes it.

**The shell expires.** With `--until 4h` it turns itself off. `node_info.shell.minutes_left` says how long is left. An AI cannot turn it on again: the owner runs `ainode shell --enable` on the machine.

**A node that stops answering.** The scheduled task has no console, so the node writes `node.log` next to `config.yaml` (1 MB, 3 files; `log_file` in the config). Every `watchdog_seconds` (60) it also asks its own `/health` from another thread. After `watchdog_failures` (3) misses in a row it writes the stack of every thread to `node.log`: that shows where it is stuck. With `watchdog_exit: true` it then ends the process and the scheduled task starts a new one (the task restarts a process that ends with an error). The task waits 30 s after log-on before it starts the node (`install.ps1 -StartDelay`, 0 = none).

## Notes

- The node runs as your normal user, never as administrator. If that user is itself an administrator (as on the first test box), `shell_run` has administrator rights: give the AI a work folder (for example `C:\win-box-prove`) and keep it there.
- The installer does not download anything: the wheels are in the zip.
- The RDNA2 cards need the Vulkan build of llama.cpp for Windows, which is not yet installed or checked by the node.

## Connecting from Claude Desktop (extension `ai-win-node`)

- `node_url` must be filled in by hand with the machine's address, for example `http://172.16.1.15:8700/mcp`. A typo (`172.16.2.15` instead of `172.16.1.15`) gives only a 10-second timeout in `mcp-server-ai-win-node.log`.
- `node_token`: copy it on the Windows machine with `Get-Content "$env:LOCALAPPDATA\AI-Launcher-Pro\token.txt" | Set-Clipboard` and paste it without pressing Enter, then Tab.
- After changing the settings, quit Claude Desktop (Ctrl+Q) and open it again.
- 401 in the log means the token is wrong; a timeout means the address (or the firewall) is wrong, or the node is frozen (see the table above).
- On Linux the same can be done with a `mcpServers` entry that runs `npx -y mcp-remote <url> --allow-http --header Authorization:${AUTH_HEADER}` with `AUTH_HEADER=Bearer <token>` in its `env`. `mcp-remote` needs Node.js 20 or newer. In the log, `Request timed out` after `Connecting to remote server` with no 401 means the packets never arrive.
- Remote nodes show up in Claude Desktop as deferred tools: they appear after a tool search for the node name, not in the plain tool list.

## Running as a Windows service (`-AsService`)

- Open PowerShell **as administrator** in the unzipped folder: `powershell -ExecutionPolicy Bypass -File .\scripts\install.ps1 -Bind 172.16.1.15 -AsService`.
- The service is called `AI-Launcher-Pro` (see `services.msc`), starts automatically after boot (delayed, so the network is up), runs as the system account and is restarted by Windows if it stops. A small supervisor inside it restarts the node itself with growing pauses, for example when the network card has no address yet.
- The log is `service.log` in the install folder (`%LOCALAPPDATA%\AI-Launcher-Pro`). The installer waits for `/health` to answer; only then does it remove the scheduled task. If the service does not come up, the task is started again and nothing is lost.
- Test in a console, without installing anything: `python scripts\ainode_service.py --console %LOCALAPPDATA%\AI-Launcher-Pro\config.yaml`.
- Stop or start it: `Stop-Service AI-Launcher-Pro` / `Start-Service AI-Launcher-Pro`. Remove it: `install.ps1 -Uninstall` (as administrator) or `sc.exe delete AI-Launcher-Pro`.
- Because it runs as the system account, `node_shutdown` (and `node_suspend`, if you turned it on) work with no one logged on.
- **After a boot, wait 2-3 minutes.** The delayed start means the node answers about two minutes after Windows has started (checked: boot at 12:44:16, node listening at 12:46:28, nobody logged on). Logging on does not speed it up and is not needed.
- **`shell_run` runs as the system account**, not as you: `%LOCALAPPDATA%` points to the system profile, so use full paths (`C:\Users\<you>\AppData\Local\AI-Launcher-Pro`) and a work folder of your own, and a program started that way cannot show a window on your desktop. For trying Windows programs as a normal user, use the scheduled-task mode (see "A Windows test box").

## Warning: sleep (`node_suspend`) is off by default

Some boards do not come back from sleep. On the author's PC (an older board) sleep followed by a wake-on-LAN packet ended in a loop of power-off and power-on without ever booting, and Windows ran a disk check afterwards. Sleep depends on the BIOS, the chipset and the drivers, not on this program.

- `node_suspend` answers "suspend is off" until you add `suspend_enabled: true` to `config.yaml` and restart the service.
- Before turning it on, sleep the machine by hand (Start > Power > Sleep), wake it with a magic packet from another PC, and check it comes back. Keep someone near the machine for the first test: there is no way to cancel a sleep.
- The safe way to switch a machine off and on from the LAN is `node_shutdown` followed, later, by `node_wake` from another node (wake-on-LAN must be on in the BIOS and, on Windows, Fast Startup off).
