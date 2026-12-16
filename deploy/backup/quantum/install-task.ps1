<#
Installs Piper Backup on Quantum: copies backup.ps1 and excludes.txt to C:\ProgramData\PiperBackup
(writable by administrators and SYSTEM only - the scheduled task runs as SYSTEM, so it must never run a
script an ordinary program could edit) and registers the daily 4 AM task. Safe to re-run after
changing backup.ps1 or excludes.txt in the repo: it copies them again and updates the task. It also lets
you (the user running it) start the task without admin rights, for Piper's "back up now".

Version 1.1.1 - created 2026-12-12, last modified 2026-12-16
History:
    1.1.1  2026-12-16  Fix: the permission was skipped when your SID was only the task's group (G:...), so
                       "back up now" got "Access is denied". It now looks for an actual permission entry.
    1.1.0  2026-12-16  The installing user may read and start the task (Quantum tools runs as that user).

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

# Let the signed-in user (you, not only administrators) see and START this task - Piper's tool service
# (deploy/quantum-tools) runs as you and starts it for "back up now". It runs as SYSTEM either way, and
# only this fixed script. Re-registering resets the permissions, so this runs on every install.
$sid = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$svc = New-Object -ComObject Schedule.Service; $svc.Connect()
$task = $svc.GetFolder("\").GetTask($TaskName)
$sd = $task.GetSecurityDescriptor(0xF)
$ace = "(A;;GRGX;;;$sid)"
# Your SID can also appear as the task's owner (O:) or group (G:), so look for a permission entry: "(A;...;<sid>)"
if ($sd -notmatch ("\(A;[^)]*;" + [regex]::Escape($sid) + "\)")) {
    $i = $sd.IndexOf("S:")                       # ACEs go in the D: part, before any S: part
    $sd = $(if ($i -ge 0) { $sd.Insert($i, $ace) } else { $sd + $ace })
    $task.SetSecurityDescriptor($sd, 0)
}
if ($task.GetSecurityDescriptor(0xF) -match ("\(A;[^)]*;" + [regex]::Escape($sid) + "\)")) {
    Write-Host "You ($env:USERNAME) may read and start the task (for Piper's 'back up now')."
} else {
    Write-Host "Couldn't give $env:USERNAME permission to start the task - 'back up now' will be refused." -ForegroundColor Yellow
}

Write-Host "Installed. Scripts in $Base; task '$TaskName' runs daily at 4:00 AM."
foreach ($f in "restic.exe", "repository.txt", "password.txt") {
    if (-not (Test-Path "$Base\$f")) { Write-Host "Still needed: $Base\$f (see README.md)" -ForegroundColor Yellow }
}
