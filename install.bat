@echo off
rem AI-Launcher-Pro node: double-click installer for Windows 10 / 11 (ALPHA).
rem It asks for administrator rights (needed for the Windows service and the firewall rule), asks which address of this
rem machine the node listens on, then runs scripts\install.ps1 -AsService. Nothing else is changed.
rem Extra options go to install.ps1, for example:  install.bat -Port 8800
setlocal
net session >nul 2>&1
if not errorlevel 1 goto :admin
echo Asking for administrator rights...
rem an empty -ArgumentList is an error in Windows PowerShell, so it is passed only when there are options
if "%~1"=="" (set "ARGS=") else (set "ARGS=-ArgumentList '%*'")
powershell -NoProfile -Command "Start-Process -FilePath '%~f0' %ARGS% -Verb RunAs"
if errorlevel 1 (
    echo Could not ask for administrator rights. Right-click install.bat and choose "Run as administrator".
    pause
)
exit /b
:admin
cd /d "%~dp0"
if not exist "scripts\install.ps1" (
    echo scripts\install.ps1 not found: run install.bat from the unzipped folder or the git clone.
    pause
    exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\install.ps1" -AsService -Ask %*
echo.
if errorlevel 1 (echo The installation stopped with an error: read the message above.) else (echo Finished.)
pause
