<#
Installs Quantum tools (server.py) on Quantum: a token, a firewall rule, and a scheduled task that
starts it - windowless - when you sign in. Safe to re-run (keeps the token, replaces the rule and task).

    In an elevated PowerShell (Run as administrator - the firewall rule needs it):
        cd E:\Projects\piper_assistant\deploy\quantum-tools
        powershell -ExecutionPolicy Bypass -File .\install.ps1
    Optional: -AllowFrom 192.168.1.60   only the Jetson may connect (default: the home network)

It prints the token at the end: put it in piper_assistant/.env on the Jetson as QUANTUM_TOOLS_TOKEN=...

The server runs as you, not as an administrator. Version 1.0.0 - created 2026-12-16
#>
#Requires -RunAsAdministrator
param([string]$AllowFrom = "192.168.1.0/24", [int]$Port = 8790)
$ErrorActionPreference = "Stop"
$TaskName = "Quantum Tools (Piper)"
$Home2 = Join-Path $env:LOCALAPPDATA "QuantumTools"
$Server = Join-Path $PSScriptRoot "server.py"

# 1. Python: the real interpreter, not the Microsoft Store stub
$py = $null
try { $py = (& py -3 -c "import sys; print(sys.executable)" 2>$null | Select-Object -First 1) } catch { }
if (-not $py) {
    $cmd = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source -notmatch "WindowsApps") { $py = $cmd.Source }
}
if (-not $py -or -not (Test-Path $py)) { throw "Python 3 not found. Install it from python.org (with the 'py' launcher) and re-run." }
$pyw = Join-Path (Split-Path $py) "pythonw.exe"
if (-not (Test-Path $pyw)) { $pyw = $py }
Write-Host "Python: $pyw"

# 2. The token Piper must send (kept if it already exists)
New-Item -ItemType Directory -Force -Path $Home2 | Out-Null
$tokenFile = Join-Path $Home2 "token.txt"
if (-not (Test-Path $tokenFile)) {
    $bytes = New-Object byte[] 32
    [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    ($bytes | ForEach-Object { $_.ToString("x2") }) -join "" | Set-Content $tokenFile -NoNewline
}
$token = (Get-Content $tokenFile -Raw).Trim()

# 3. Firewall: only this port, only from the home network (or the Jetson alone)
Get-NetFirewallRule -DisplayName $TaskName -ErrorAction SilentlyContinue | Remove-NetFirewallRule
New-NetFirewallRule -DisplayName $TaskName -Direction Inbound -Protocol TCP -LocalPort $Port `
    -RemoteAddress $AllowFrom -Action Allow -Profile Any | Out-Null

# 4. Start at sign-in, as you, no window; restart if it ever stops
$action = New-ScheduledTaskAction -Execute $pyw -Argument "`"$Server`"" -WorkingDirectory $PSScriptRoot
$trigger = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -RestartCount 5 -RestartInterval (New-TimeSpan -Minutes 1) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
    -Principal $principal -Description "Piper's tool service on Quantum (deploy/quantum-tools/server.py)" -Force | Out-Null
Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
Start-ScheduledTask -TaskName $TaskName
Start-Sleep -Seconds 3

# 5. Check it answers
try {
    $r = Invoke-RestMethod -Uri "http://localhost:$Port/health" -Headers @{ Authorization = "Bearer $token" } -TimeoutSec 5
    Write-Host "Quantum tools is running on port $Port (health: $($r.ok))." -ForegroundColor Green
} catch {
    Write-Host "Installed, but it didn't answer yet - see $Home2\audit.log" -ForegroundColor Yellow
}
Write-Host ""
Write-Host "Put this line in piper_assistant/.env on the Jetson:"
Write-Host "QUANTUM_TOOLS_TOKEN=$token"
