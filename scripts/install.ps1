# AI-Launcher-Pro node: installer for Windows 10 / 11 (ALPHA, not yet tested on a real Windows machine).
#
# Run from the unzipped folder, in PowerShell:
#   powershell -ExecutionPolicy Bypass -File .\scripts\install.ps1 -Bind 172.16.2.20
#
# What it does, in order (every step is printed; -DryRun prints them without doing anything):
#   1. checks Python 3.12 is installed (py -3.12);
#   2. copies the source to -Target (default %LOCALAPPDATA%\AI-Launcher-Pro);
#   3. makes a virtual environment there and installs the package: from the wheels in the zip (no internet needed), or, in a git clone
#      that has no wheels folder, from PyPI (internet needed);
#   4. writes config.yaml from config.example.yaml with your -Bind and -Port (only if config.yaml does not exist yet);
#   5. creates the node token (token.txt, and its hash in config.yaml) if the config has none;
#   6. if this window is run as administrator: adds a firewall rule for the node port on the Private network only;
#      then checks the network of -Bind: a Public network blocks the port whatever the rule says (it warns; -SetPrivate switches it to Private);
#   7. creates a scheduled task that starts the node (the MCP server included) at every log-on of this user,
#      restarts it if it stops, and starts it now.
# With -AsService step 7 is a Windows service instead (see below). It never runs as administrator itself: administrator rights are
# needed for step 6 and for -AsService; without them step 6 is skipped and printed as a manual command, and -AsService stops with a clear message.
#
# -AsService  (PowerShell as administrator) installs the node as the Windows service "AI-Launcher-Pro": it starts at boot, before anyone logs on,
#             runs as the system account, is restarted if it stops, and writes service.log in the install folder. The scheduled task is removed
#             only after the service answers /health; if it does not, the task is started again and nothing is lost.
# -Uninstall removes the service, the scheduled task, the firewall rule and the -Target folder (the token and config included).

[CmdletBinding()]
param(
    [Parameter(Mandatory = $false)] [string] $Bind,
    [int] $Port = 8700,
    [string] $Target = (Join-Path $env:LOCALAPPDATA "AI-Launcher-Pro"),
    [string] $TaskName = "AI-Launcher-Pro node",
    [string] $ServiceName = "AI-Launcher-Pro",
    [switch] $AsService,
    [int] $StartDelay = 30,                         # seconds the scheduled task waits after log-on before it starts the node (the network card may not have its address yet); 0 = none
    [switch] $SetPrivate,                           # also switch this machine's network from Public to Private (the firewall rule below only applies to Private)
    [switch] $Ask,                                  # ask for the address when -Bind is missing (install.bat sets it)
    [switch] $DryRun,
    [switch] $Uninstall
)

$ErrorActionPreference = "Stop"
$Source = Split-Path -Parent $PSScriptRoot                  # the unzipped folder (this script lives in its scripts\ subfolder)
$FirewallName = "AI-Launcher-Pro node (private network)"

function Write-Step([string] $text) { Write-Host "==> $text" -ForegroundColor Cyan }
function Write-Note([string] $text) { Write-Host "    $text" }

function Test-Admin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    return (New-Object Security.Principal.WindowsPrincipal $id).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Remove-NodeService {
    if (-not (Get-Service -Name $ServiceName -ErrorAction SilentlyContinue)) { Write-Note "service not present"; return }
    if (-not (Test-Admin)) { Write-Note "the service '$ServiceName' exists: run as administrator to remove it  (sc.exe delete $ServiceName)"; return }
    Stop-Service -Name $ServiceName -Force -ErrorAction SilentlyContinue
    & sc.exe delete $ServiceName | Out-Null
}

function Stop-Node {
    if (Get-Service -Name $ServiceName -ErrorAction SilentlyContinue) { Stop-Service -Name $ServiceName -Force -ErrorAction SilentlyContinue }
    # a node that is already running holds ainode.exe and the venv's files: pip and Remove-Item cannot replace them (WinError 32)
    if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
        Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    }
    # In a venv, ainode.exe starts the venv's python.exe, which starts the real interpreter (C:\...\Python312\python.exe): that process has a path
    # outside $Target, but its command line names the venv. So match the path, or the command line of a python/ainode process only (never an editor that has config.yaml open).
    $prefix = (Join-Path $Target '')            # ends with a backslash, so a folder with a longer name is not matched
    $running = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        $_.ProcessId -ne $PID -and (
            ($_.ExecutablePath -and $_.ExecutablePath.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) -or
            ($_.CommandLine -and $_.Name -match '^(python|pythonw|ainode)\.exe$' -and $_.CommandLine.IndexOf($prefix, [StringComparison]::OrdinalIgnoreCase) -ge 0)) })
    foreach ($p in $running) {
        Write-Note "stopping $($p.Name) (pid $($p.ProcessId))"
        Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
    }
    if ($running.Count -gt 0) { Start-Sleep -Seconds 2 }
}

function Invoke-Step([string] $text, [scriptblock] $action) {
    Write-Step $text
    if ($DryRun) { Write-Note "(dry run: not done)"; return }
    & $action
}

if ($Uninstall) {
    Invoke-Step "remove the Windows service '$ServiceName'" { Remove-NodeService }
    Invoke-Step "remove the scheduled task '$TaskName'" {
        if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
            Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
            Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        } else { Write-Note "not present" }
    }
    Invoke-Step "remove the firewall rule" {
        if (Get-NetFirewallRule -DisplayName $FirewallName -ErrorAction SilentlyContinue) {
            if (Test-Admin) { Remove-NetFirewallRule -DisplayName $FirewallName } else { Write-Note "needs administrator: run  Remove-NetFirewallRule -DisplayName '$FirewallName'" }
        } else { Write-Note "not present" }
    }
    Invoke-Step "remove $Target" {
        Stop-Node
        if (Test-Path $Target) { Remove-Item -Recurse -Force $Target } else { Write-Note "not present" }
    }
    exit 0
}

if (-not $Bind -and $Ask) {                                     # install.bat: show this machine's private addresses and ask which one the node uses
    $found = @(Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -match '^(10\.|192\.168\.|172\.(1[6-9]|2[0-9]|3[01])\.|100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.)' -and $_.InterfaceAlias -notmatch 'vEthernet|VirtualBox|VMware|Loopback|Host-Only' })
    Write-Host "Private IPv4 addresses of this machine:"
    $found | ForEach-Object { Write-Host ("  {0,-16} {1}" -f $_.IPAddress, $_.InterfaceAlias) }
    $default = if ($found.Count -eq 1) { $found[0].IPAddress } else { "" }
    $answer = Read-Host $(if ($default) { "Address the node listens on (Enter = $default)" } else { "Address the node listens on" })
    $Bind = if ($answer) { $answer.Trim() } else { $default }
}
if (-not $Bind) {
    throw "Give -Bind with ONE private IPv4 address of this machine (for example -Bind 172.16.2.20). The node never listens on every interface by default."
}
if ($Bind -notmatch '^(10\.\d{1,3}\.|192\.168\.|172\.(1[6-9]|2[0-9]|3[01])\.|100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.)\d{1,3}\.\d{1,3}$') {
    throw "-Bind $Bind is not a private IPv4 address (10/8, 172.16/12, 192.168/16 or 100.64/10 for Tailscale)."
}

# 1. Python 3.12
Write-Step "check Python 3.12"
$py = $null
try { $py = (& py -3.12 -c "import sys; print(sys.executable)" 2>$null) } catch { $py = $null }
if (-not $py) {
    throw "Python 3.12 is not installed. Install it with:  winget install --id Python.Python.3.12 -e   (or from python.org), then run this again."
}
Write-Note "found $py"

# 1b. a node that is already running holds ainode.exe and the venv's files: pip cannot replace them (WinError 32), so stop it first
Invoke-Step "stop a running node (scheduled task and any process started from $Target)" { Stop-Node }

# 2. copy the source
Invoke-Step "copy the node to $Target" {
    New-Item -ItemType Directory -Force -Path $Target | Out-Null
    # from a git clone, leave out the history and the build output (a zip has neither)
    Get-ChildItem -Path $Source -Force | Where-Object { $_.Name -notin @('.git', 'dist', '.venv', '__pycache__') } |
        Copy-Item -Destination $Target -Recurse -Force
}

# 3. virtual environment and package, offline
$Venv = Join-Path $Target "venv"
$Exe = Join-Path $Venv "Scripts\ainode.exe"
$Wheels = Join-Path $Source "wheels"
$Offline = Test-Path $Wheels                                  # the zip carries its wheels; a git clone does not and installs from PyPI (needs internet)
$PipSource = if ($Offline) { @("--no-index", "--find-links", (Join-Path $Target "wheels")) } else { @() }
Invoke-Step $(if ($Offline) { "create the virtual environment and install the package from the zip's wheels (no internet needed)" } else { "create the virtual environment and install the package and its dependencies from PyPI (this folder has no wheels: internet needed)" }) {
    if (-not (Test-Path $Exe)) { & py -3.12 -m venv $Venv }
    # The zip stores every file with the same date, so setuptools thinks the build\ folder of an earlier install is up to date and packs the OLD code again.
    foreach ($stale in @((Join-Path $Target "build"), (Join-Path $Target "src\ainode.egg-info"), (Join-Path $Target "src\ai_launcher_pro.egg-info"))) {
        if (Test-Path $stale) { Remove-Item -Recurse -Force $stale }
    }
    # a pip run that failed halfway leaves folders starting with "~" in site-packages: pip warns "Ignoring invalid distribution" and may skip files
    Get-ChildItem -Path (Join-Path $Venv "Lib\site-packages") -Filter "~*" -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
    # the build runs without isolation, so the build tools must be in the venv first
    & "$Venv\Scripts\python.exe" -m pip install --quiet @PipSource setuptools wheel
    if ($LASTEXITCODE -ne 0) { throw "pip could not install the build tools (exit $LASTEXITCODE)$(if (-not $Offline) { ': is this machine online?' })" }
    & "$Venv\Scripts\python.exe" -m pip install --quiet @PipSource --no-build-isolation --force-reinstall $Target
    if ($LASTEXITCODE -ne 0) { throw "pip install failed (exit $LASTEXITCODE)$(if (-not $Offline) { ': is this machine online?' })" }
}

# 4. config.yaml
$Config = Join-Path $Target "config.yaml"
Invoke-Step "write config.yaml (bind $Bind, port $Port) if there is none" {
    if (Test-Path $Config) { Write-Note "config.yaml already exists: kept as it is"; return }
    $text = Get-Content -Raw -Encoding UTF8 (Join-Path $Target "config.example.yaml")
    $text = [regex]::Replace($text, '(?m)^bind:.*$', "bind: $Bind")
    $text = [regex]::Replace($text, '(?m)^port:.*$', "port: $Port")
    # the Windows machine has no /dev/dri: the GPUs are configured later, with `ainode gpus` on this machine
    $text = [regex]::Replace($text, '(?ms)^gpus:\r?\n(  .*\r?\n)*', "gpus: {}`r`n")
    Set-Content -Path $Config -Value $text -Encoding UTF8
}

# 5. token
Invoke-Step "create the node token (only if config.yaml has none)" {
    $active = Select-String -Path $Config -Pattern '^token_sha256\s*:' -Quiet
    if ($active) { Write-Note "a token already exists: kept"; return }
    & $Exe token --write $Config
    if ($LASTEXITCODE -ne 0) { throw "ainode token --write failed" }
    Write-Note "the token is in $Target\token.txt (keep it: it is the password of the node)"
}

# 6. firewall (administrator only)
Invoke-Step "open port $Port on the Private network only" {
    if (-not (Test-Admin)) {
        Write-Note "not run as administrator: skipped. Run this as administrator to open the port:"
        Write-Note "New-NetFirewallRule -DisplayName '$FirewallName' -Direction Inbound -Protocol TCP -LocalPort $Port -RemoteAddress LocalSubnet -Profile Private -Action Allow"
        return
    }
    Remove-NetFirewallRule -DisplayName $FirewallName -ErrorAction SilentlyContinue
    New-NetFirewallRule -DisplayName $FirewallName -Direction Inbound -Protocol TCP -LocalPort $Port -RemoteAddress LocalSubnet -Profile Private -Action Allow | Out-Null
}

# 6b. the rule above is for the Private profile: on a Public network Windows drops the packets (curl from another PC just times out)
Invoke-Step "check the network profile of $Bind is Private" {
    try {
        $index = (Get-NetIPAddress -IPAddress $Bind -ErrorAction Stop).InterfaceIndex
        $net = Get-NetConnectionProfile -InterfaceIndex $index -ErrorAction Stop
    } catch { Write-Note "could not read the network profile of ${Bind}: check by hand with  Get-NetConnectionProfile"; return }
    if ($net.NetworkCategory -eq "Private") { Write-Note "network '$($net.Name)' ($($net.InterfaceAlias)) is Private: ok"; return }
    $fix = "Set-NetConnectionProfile -InterfaceIndex $index -NetworkCategory Private"
    if ($SetPrivate -and (Test-Admin)) { Invoke-Expression $fix; Write-Note "network '$($net.Name)' set to Private"; return }
    Write-Note "WARNING: network '$($net.Name)' ($($net.InterfaceAlias)) is $($net.NetworkCategory): other PCs cannot reach the node (the rule is for Private, and Windows may also hold Block rules for python.exe on Public)."
    Write-Note "As administrator run:  $fix    (or run this installer again with -SetPrivate)"
}

# 7a. Windows service (with -AsService): starts at boot, runs as the system account
if ($AsService) {
    Invoke-Step "install the Windows service '$ServiceName' (starts at boot, before log-on) and start it" {
        if (-not (Test-Admin)) { throw "-AsService needs PowerShell run as administrator (creating a service is an administrator action). Open PowerShell as administrator and run this again." }
        $script = Join-Path $Target "scripts\ainode_service.py"
        if (-not (Test-Path $script)) { throw "$script is missing: this zip is too old for -AsService." }
        $binary = "`"$py`" `"$script`" `"$Config`""
        if (Get-Service -Name $ServiceName -ErrorAction SilentlyContinue) {
            Stop-Service -Name $ServiceName -Force -ErrorAction SilentlyContinue
            & sc.exe delete $ServiceName | Out-Null
            Start-Sleep -Seconds 2
        }
        New-Service -Name $ServiceName -BinaryPathName $binary -DisplayName "AI-Launcher-Pro node" -StartupType Automatic `
            -Description "AI-Launcher-Pro node: reads this machine and loads models on request, over the private network (MCP and REST)." | Out-Null
        & sc.exe config $ServiceName start= delayed-auto | Out-Null           # after the network is up
        & sc.exe failure $ServiceName reset= 86400 actions= restart/60000/restart/60000/restart/60000 | Out-Null
        try {
            Start-Service -Name $ServiceName
            $up = $false
            for ($i = 0; $i -lt 40 -and -not $up; $i++) {
                try { $up = ((Invoke-WebRequest -UseBasicParsing -Uri "http://${Bind}:${Port}/health" -TimeoutSec 2).StatusCode -eq 200) } catch { Start-Sleep -Seconds 1 }
            }
            if (-not $up) { throw "the service started but http://${Bind}:${Port}/health does not answer: read $Target\service.log" }
        } catch {
            Stop-Service -Name $ServiceName -Force -ErrorAction SilentlyContinue
            if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) { Start-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue }
            throw "the service did not come up ($($_.Exception.Message)). The service is left installed but stopped; the scheduled task (if any) was started again."
        }
        if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {       # a second node on the same port would fail
            Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
            Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
            Write-Note "the scheduled task '$TaskName' was removed: the service replaces it"
        }
        Write-Note "running as a service. Check it from another machine on the LAN: http://${Bind}:${Port}/health"
    }
    Write-Host ""
    Write-Host "Done (alpha). The node is a Windows service now (services.msc: $ServiceName). Log: $Target\service.log"
    exit 0
}

# 7. scheduled task: starts at log-on, restarts on failure, runs as this user (never as administrator)
Invoke-Step "register the scheduled task '$TaskName' (starts the node at every log-on) and start it" {
    $action = New-ScheduledTaskAction -Execute $Exe -Argument "serve --config `"$Config`"" -WorkingDirectory $Target
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
    if ($StartDelay -gt 0) { $trigger.Delay = "PT${StartDelay}S" }
    $settings = New-ScheduledTaskSettingsSet -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) -ExecutionTimeLimit ([TimeSpan]::Zero) -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    $principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    try {
        Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings -Principal $principal -ErrorAction Stop | Out-Null
    } catch {
        throw "could not register the scheduled task (Access denied: run this installer as administrator, or check Task Scheduler rights): $($_.Exception.Message)"
    }
    Start-ScheduledTask -TaskName $TaskName -ErrorAction Stop
    Write-Note "started. Check it from another machine on the LAN: http://${Bind}:${Port}/health"
}

Write-Host ""
Write-Host "Done (alpha). Read $Target\README-WINDOWS.md for what works on Windows today and what does not." -ForegroundColor Green
