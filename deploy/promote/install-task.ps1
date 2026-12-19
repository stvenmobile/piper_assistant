<#
Registers the daily 2:01 PM task that promotes an approved update (promote.ps1). Safe to re-run.

It runs as you, only while you are signed in (a locked screen is fine): that way git uses your own GitHub sign-in. If the PC
is off or signed out at 2:01 PM, the update waits for the next day, so nothing ships outside the maintenance window.

    In an elevated PowerShell (Run as administrator):
        cd E:\Projects\piper_assistant\deploy\promote
        powershell -ExecutionPolicy Bypass -File .\install-task.ps1
    Remove it:  Unregister-ScheduledTask -TaskName "Piper Promote"

Version 1.0.0 - created 2026-12-18, last modified 2026-12-18
#>
#Requires -RunAsAdministrator
$ErrorActionPreference = "Stop"
$TaskName = "Piper Promote"
$Root = Split-Path (Split-Path $PSScriptRoot)

$py = Get-Command python.exe -All -ErrorAction SilentlyContinue | Where-Object { $_.Source -notmatch "WindowsApps" } | Select-Object -First 1
if (-not $py) { throw "Python not found on the PATH" }
& $py.Source -m pytest --version
if ($LASTEXITCODE -ne 0) { throw "pytest isn't installed for $($py.Source)" }

$arguments = "-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$PSScriptRoot\promote.ps1`" -Python `"$($py.Source)`""
$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $arguments -WorkingDirectory $Root
$trigger = New-ScheduledTaskTrigger -Daily -At 2:01PM
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 30) `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings -Principal $principal `
    -Description "Commits and pushes the approved piper_assistant update, if there is one (deploy/promote/promote.ps1)" -Force | Out-Null
Write-Host "Installed: '$TaskName' runs daily at 2:01 PM as $env:USERNAME, with $($py.Source)."
Write-Host "Its log: $Root\data\promote\promote.log"
