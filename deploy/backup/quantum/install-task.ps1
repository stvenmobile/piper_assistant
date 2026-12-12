<#
Installs Piper Backup on Quantum: copies backup.ps1 and excludes.txt to C:\ProgramData\PiperBackup
(writable by administrators and SYSTEM only - the scheduled task runs as SYSTEM, so it must never run a
script an ordinary program could edit) and registers the daily 4 AM task. Safe to re-run after
changing backup.ps1 or excludes.txt in the repo: it copies them again and updates the task.

    Run in an elevated PowerShell (Run as administrator):
        cd E:\Projects\piper_assistant\deploy\backup\quantum
        powershell -ExecutionPolicy Bypass -File .\install-task.ps1
#>
#Requires -RunAsAdministrator
$ErrorActionPreference = "Stop"
$Base = "C:\ProgramData\PiperBackup"
$TaskName = "Piper Backup - Projects"

New-Item -ItemType Directory -Force -Path $Base, "$Base\logs", "$Base\cache", "$Base\status" | Out-Null
Copy-Item -Path "$PSScriptRoot\backup.ps1", "$PSScriptRoot\excludes.txt" -Destination $Base -Force

# Only SYSTEM (S-1-5-18) and Administrators (S-1-5-32-544) may touch the folder ...
icacls $Base /inheritance:r /grant:r "*S-1-5-18:(OI)(CI)F" "*S-1-5-32-544:(OI)(CI)F" | Out-Null
# ... except status\, which ordinary users (S-1-5-32-545) may read, for Piper's tool service
icacls "$Base\status" /grant "*S-1-5-32-545:(OI)(CI)RX" | Out-Null

$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$Base\backup.ps1`" -Tag scheduled"
$trigger = New-ScheduledTaskTrigger -Daily -At 4:00AM
# StartWhenAvailable: if Quantum was off at 4 AM, run as soon as it's back on
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Hours 6) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$principal = New-ScheduledTaskPrincipal -UserId "SYSTEM" -LogonType ServiceAccount -RunLevel Highest
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
    -Principal $principal -Description "restic snapshot of E:\Projects to piper-mind (append-only)" -Force | Out-Null

Write-Host "Installed. Scripts in $Base; task '$TaskName' runs daily at 4:00 AM."
foreach ($f in "restic.exe", "repository.txt", "password.txt") {
    if (-not (Test-Path "$Base\$f")) { Write-Host "Still needed: $Base\$f (see README.md)" -ForegroundColor Yellow }
}
