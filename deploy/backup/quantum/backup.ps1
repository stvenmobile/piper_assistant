<#
Piper Backup: one restic snapshot of E:\Projects and E:\Dropbox to the append-only repository on piper-mind.

    backup.ps1                 scheduled run (Task Scheduler, daily 4 AM, as SYSTEM)
    backup.ps1 -Tag on-demand  "back up now" (later: Piper's tool service)

Reads its settings from C:\ProgramData\PiperBackup (admin-only):
    restic.exe       the restic program (keep it current with: restic self-update)
    repository.txt   rest:http://quantum:<server password>@192.168.1.102:8000/quantum/projects/
    password.txt     the repository's encryption password (ALSO keep it in your password manager -
                     without it the backups can never be read)
    excludes.txt     what to skip (copied here by install-task.ps1)
Writes:
    status\status.json   the last run: when, ok or not, snapshot id, how much changed (readable by
                         ordinary users, so Piper's tool service can report on it)
    logs\backup-<time>.log

piper-mind's server is append-only: this machine can add snapshots but can never delete or change
old ones, so nothing that runs here - mistakes or malware - can wipe the backups.

To back up more folders, add them to $Sources and re-run install-task.ps1. A folder that doesn't
exist (yet) is skipped, not an error.

Version 1.1.0 - created 2026-12-12
History:
    1.1.0  2026-12-12  Several folders ($Sources): E:\Projects and E:\Dropbox.
#>
param([string]$Tag = "scheduled")

$ErrorActionPreference = "Stop"
$Base      = "C:\ProgramData\PiperBackup"
$Sources   = @("E:\Projects", "E:\Dropbox")
$StatusDir = Join-Path $Base "status"
$LogDir    = Join-Path $Base "logs"
New-Item -ItemType Directory -Force -Path $StatusDir, $LogDir, (Join-Path $Base "cache") | Out-Null

$Stamp   = Get-Date -Format "yyyyMMdd-HHmmss"
$Log     = Join-Path $LogDir "backup-$Stamp.log"
$OutFile = Join-Path $LogDir "backup-$Stamp.json"
$Restic  = Join-Path $Base "restic.exe"
$Started = Get-Date

function Write-Status($ok, $fields) {
    $status = [ordered]@{
        ok         = $ok
        tag        = $Tag
        started    = $Started.ToString("o")
        finished   = (Get-Date).ToString("o")
        sources    = ($Sources -join ", ")
        log        = $Log
    }
    foreach ($k in $fields.Keys) { $status[$k] = $fields[$k] }
    $status | ConvertTo-Json | Set-Content -Path (Join-Path $StatusDir "status.json") -Encoding UTF8
}

try {
    foreach ($f in @($Restic, (Join-Path $Base "repository.txt"), (Join-Path $Base "password.txt"))) {
        if (-not (Test-Path $f)) { throw "Missing $f - see deploy/backup/README.md" }
    }
    $env:RESTIC_REPOSITORY_FILE = Join-Path $Base "repository.txt"
    $env:RESTIC_PASSWORD_FILE   = Join-Path $Base "password.txt"
    $env:RESTIC_CACHE_DIR       = Join-Path $Base "cache"

    $present = @($Sources | Where-Object { Test-Path $_ })
    if ($present.Count -eq 0) { throw "None of the folders to back up exist: $($Sources -join ', ')" }

    # --use-fs-snapshot: a Volume Shadow Copy, so files open at 4 AM (databases, logs) are copied consistently
    $argList = @("backup") + $present + @("--iexclude-file", (Join-Path $Base "excludes.txt"),
                 "--tag", $Tag, "--host", "quantum", "--use-fs-snapshot", "--json")
    $p = Start-Process -FilePath $Restic -ArgumentList $argList -NoNewWindow -Wait -PassThru `
                       -RedirectStandardOutput $OutFile -RedirectStandardError $Log

    # restic exit codes: 0 = done, 3 = done but some files couldn't be read (snapshot still made)
    $summary = $null
    if (Test-Path $OutFile) {
        foreach ($line in Get-Content $OutFile) {
            if ($line -match '"message_type"\s*:\s*"summary"') { $summary = $line | ConvertFrom-Json }
        }
    }
    if (($p.ExitCode -eq 0 -or $p.ExitCode -eq 3) -and $summary) {
        Write-Status $true ([ordered]@{
            snapshot_id     = $summary.snapshot_id
            files_new       = $summary.files_new
            files_changed   = $summary.files_changed
            data_added_mb   = [math]::Round($summary.data_added / 1MB, 1)
            total_files     = $summary.total_files_processed
            total_gb        = [math]::Round($summary.total_bytes_processed / 1GB, 2)
            duration_s      = [math]::Round($summary.total_duration, 0)
            warnings        = $(if ($p.ExitCode -eq 3) { "some files could not be read - see the log" } else { "" })
        })
        Remove-Item $OutFile -ErrorAction SilentlyContinue      # the summary is in status.json
        exit 0
    }
    $err = (Get-Content $Log -Tail 5 -ErrorAction SilentlyContinue) -join " "
    Write-Status $false ([ordered]@{ exit_code = $p.ExitCode; error = $err })
    exit 1
}
catch {
    Write-Status $false ([ordered]@{ error = $_.Exception.Message })
    Add-Content -Path $Log -Value $_.Exception.Message
    exit 1
}
finally {
    # keep 60 days of logs
    Get-ChildItem $LogDir -File | Where-Object { $_.LastWriteTime -lt (Get-Date).AddDays(-60) } |
        Remove-Item -ErrorAction SilentlyContinue
}
