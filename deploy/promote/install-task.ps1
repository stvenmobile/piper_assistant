<#
Registers the daily 2:01 PM task that promotes an approved update (promote.ps1). Safe to re-run.

It runs as you, only while you are signed in (a locked screen is fine): that way git uses your own GitHub sign-in. If the PC
is off or signed out at 2:01 PM, the update waits for the next day, so nothing ships outside the maintenance window.

    In an elevated PowerShell (Run as administrator):
        cd E:\Projects\piper_assistant\deploy\promote
        powershell -ExecutionPolicy Bypass -File .\install-task.ps1
    Remove it:  Unregister-ScheduledTask -TaskName "Piper Promote"

    If it picks the wrong Python:  ... -File .\install-task.ps1 -Python C:\path\to\python.exe

Version 1.0.1 - created 2026-12-18, last modified 2026-12-18
History:
    1.0.1  2026-12-18  Looks at every Python on the PC for one that can run the tests (the first on the PATH was ESP-IDF's).
    1.0.0  2026-12-18  First version.
#>
#Requires -RunAsAdministrator
param([string]$Python = "")
$ErrorActionPreference = "Stop"
$TaskName = "Piper Promote"
$Root = Split-Path (Split-Path $PSScriptRoot)

# The Python that runs the tests: yours if given, else the project's own, the py launcher's, then those on the PATH
$Needs = "pytest, numpy, yaml"
function Test-Python($exe) {
    $ErrorActionPreference = "Continue"                       # local: a failed import must not stop the installer
    $null = & $exe -c "import $Needs" 2>&1
    return $LASTEXITCODE -eq 0
}
$found = @()
if ($Python) { $found += $Python } else {
    $found += Join-Path $Root ".venv\Scripts\python.exe"
    if (Get-Command py.exe -ErrorAction SilentlyContinue) {
        $found += & py.exe -0p | ForEach-Object { if ("$_" -match '([A-Za-z]:\\.*python\.exe)') { $Matches[1] } }
    }
    $found += Get-Command python.exe -All -ErrorAction SilentlyContinue | ForEach-Object { $_.Source }
}
$found = @($found | Where-Object { $_ -and $_ -notmatch "WindowsApps" -and (Test-Path $_) } | Select-Object -Unique)
$py = ""
foreach ($exe in $found) {
    $ok = Test-Python $exe
    Write-Host ("  {0}  {1}" -f $(if ($ok) { "can run the tests " } else { "lacks $Needs" }), $exe)
    if ($ok) { $py = $exe; break }
}
if (-not $py) {
    Write-Host "Nothing was installed: no Python here can run the tests (it needs $Needs)." -ForegroundColor Yellow
    exit 1
}

$arguments = "-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$PSScriptRoot\promote.ps1`" -Python `"$py`""
$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $arguments -WorkingDirectory $Root
$trigger = New-ScheduledTaskTrigger -Daily -At 2:01PM
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 30) `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings -Principal $principal `
    -Description "Commits and pushes the approved piper_assistant update, if there is one (deploy/promote/promote.ps1)" -Force | Out-Null
Write-Host "Installed: '$TaskName' runs daily at 2:01 PM as $env:USERNAME, with $py."
Write-Host "Its log: $Root\data\promote\promote.log"
