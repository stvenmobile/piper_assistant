<#
Steve's yes or no to a staged update. Nothing is promoted without it.

Shows the commit message, the files and how much each changes, and asks. "yes" records the approval of exactly this
message and these file contents: if either changes afterwards, the approval no longer counts and promote.ps1 stops.

    cd E:\Projects\piper_assistant
    powershell -ExecutionPolicy Bypass -File deploy\promote\approve.ps1            show it and ask
    powershell -ExecutionPolicy Bypass -File deploy\promote\approve.ps1 -Diff      ... with every changed line
    powershell -ExecutionPolicy Bypass -File deploy\promote\approve.ps1 -Cancel    withdraw an approval (the update stays staged)

It only works at a keyboard, on purpose: the approval is meant to be typed by a person.

Version 1.0.0 - created 2026-12-18, last modified 2026-12-18
#>
param([switch]$Diff, [switch]$Cancel, [string]$Root = "")
$ErrorActionPreference = "Stop"
if (-not $Root) { $Root = Split-Path (Split-Path $PSScriptRoot) }      # not as a default above: empty there in Windows PowerShell
. (Join-Path $PSScriptRoot "staged.ps1")

if ($Cancel) {
    Remove-Item $Approval -ErrorAction SilentlyContinue
    Write-Host "No update is approved now."
    exit 0
}
if (-not (Test-Path $Message)) { Write-Host "No update is staged."; exit 0 }
$update = Read-Staged
if ($update.Problem) { Write-Host "This update can't be approved: $($update.Problem)" -ForegroundColor Red; exit 1 }

Write-Host "`nCommit message:`n" -ForegroundColor Cyan
Write-Host (Get-Content $Message -Raw -Encoding UTF8)
Write-Host "Files ($($update.Paths.Count)):`n" -ForegroundColor Cyan
foreach ($path in $update.Paths) {
    $numbers = @((Repo diff --numstat HEAD '--' $path) -split "`n" -match '^\d+\s+\d+\s' | Select-Object -Last 1) -split "\s+"
    $what = $(if (-not (Test-Path (Join-Path $Root $path))) { "deleted" } elseif ($numbers.Count -ge 2) { "+$($numbers[0]) -$($numbers[1]) lines" }
              elseif (Repo ls-files '--' $path) { "no change" } else { "new file" })
    Write-Host ("  {0,-20} {1}" -f $what, $path)
}
if ($update.Mind) { Write-Host "`npiper-mind runs some of this: afterwards, run deploy/piper-mind/update.sh there." -ForegroundColor Yellow }
if ($Diff) {
    Write-Host "`nChanges:`n" -ForegroundColor Cyan
    $files = $update.Paths
    Write-Host (Repo diff HEAD '--' @files)
    foreach ($path in $update.Paths) {
        if (-not (Repo ls-files '--' $path)) { Write-Host "`n--- new file: $path"; Write-Host (Get-Content (Join-Path $Root $path) -Raw -Encoding UTF8) }
    }
}
$answer = Read-Host "`nPromote this at 2:01 PM? Type yes to approve"
if ("$answer".Trim() -ne "yes") {
    Remove-Item $Approval -ErrorAction SilentlyContinue
    Write-Host "Not approved. Nothing will be promoted."
    exit 0
}
Set-Content -Path $Approval -Value $update.Fingerprint -Encoding ASCII
Write-Host "Approved. It is tested, committed and pushed at the next 2:01 PM." -ForegroundColor Green
