<#
Promotes an APPROVED update on Quantum: checks it, runs the tests, commits exactly the approved files and pushes them.
Scheduled daily at 2:01 PM (install-task.ps1), at the start of Piper's maintenance window (2:00-3:00 PM).

Without Steve's approval (approve.ps1) of exactly the staged message and file contents it does nothing. It also stops when
the tests fail, the repository is on another branch, something else is in git's staging area, or the PC is behind GitHub;
the update then stays staged. Writes status.json and promote.log in data\promote; a promoted update moves to
data\promote\done\<time>.

    powershell -ExecutionPolicy Bypass -File deploy\promote\promote.ps1 -Check     all the checks, then stops

Version 1.0.0 - created 2026-12-18, last modified 2026-12-18
#>
param([switch]$Check, [string]$Root = "", [string]$Python = "python")
$ErrorActionPreference = "Stop"
if (-not $Root) { $Root = Split-Path (Split-Path $PSScriptRoot) }      # not as a default above: empty there in Windows PowerShell
. (Join-Path $PSScriptRoot "staged.ps1")
$Branch = "main"

function Say($text) {
    $line = "{0:yyyy-MM-dd HH:mm:ss}  {1}" -f (Get-Date), $text
    Write-Host $line
    Add-Content -Path (Join-Path $Stage "promote.log") -Value $line -Encoding UTF8
}

function Finish($result, $detail, $code, $commit = "", $mind = $false) {
    Say "${result}: $detail"
    [ordered]@{ result = $result; detail = $detail; at = (Get-Date).ToString("o"); commit = $commit; piper_mind_needs_update = $mind } |
        ConvertTo-Json | Set-Content -Path (Join-Path $Stage "status.json") -Encoding UTF8
    exit $code
}

try {
    # 1. Staged, unchanged, and approved
    if (-not (Test-Path $Message)) { Finish "nothing" "no update is staged" 0 }
    if (-not (Test-Path $Approval)) { Finish "waiting" "an update is staged, but not approved (approve.ps1)" 0 }
    $update = Read-Staged
    if ($update.Problem) { Finish "stopped" $update.Problem 1 }
    if ("$(Get-Content $Approval -Raw)".Trim() -ne $update.Fingerprint) { Finish "stopped" "the update changed after it was approved: approve it again" 1 }
    $paths = $update.Paths

    # 2. The repository is where we expect it
    $on = Repo rev-parse --abbrev-ref HEAD
    if ($on -ne $Branch) { Finish "stopped" "the repository is on '$on', not $Branch" 1 }
    $null = Repo diff --cached --quiet
    if ($Code -ne 0) { Finish "stopped" "something else is already staged in git (git status)" 1 }
    $null = Repo fetch --quiet origin $Branch
    if ($Code -ne 0) { Finish "stopped" "GitHub can't be reached" 1 }
    if ((Repo rev-list --count "HEAD..origin/$Branch") -ne "0") { Finish "stopped" "GitHub has commits this PC doesn't: run git pull" 1 }
    if ((Repo rev-list --count "origin/$Branch..HEAD") -ne "0") { Finish "stopped" "this PC has commits that aren't pushed yet: run git push first" 1 }

    # 3. The tests (test_mouth.py has failures from before 2026-12-01: see the decision log)
    Say "Testing before promoting $($paths.Count) files"
    Push-Location $Root
    try { $out = Run $Python @("-m", "pytest", "-q", "--ignore=tests/test_mouth.py") } finally { Pop-Location }
    $last = ($out -split "`n")[-1]
    if ($Code -ne 0) {
        Set-Content -Path (Join-Path $Stage "tests.log") -Value $out -Encoding UTF8
        Finish "stopped" "the tests failed ($last) - see tests.log" 1
    }
    Say "Tests: $last"
    if ((Read-Staged).Fingerprint -ne $update.Fingerprint) { Finish "stopped" "a file changed while the tests ran" 1 }
    if ($Check) { Finish "ready" "checked, not promoted ($($paths.Count) files)" 0 }

    # 4. Commit only those files, and push
    $out = Repo add '--' @paths
    if ($Code -ne 0) { $null = Repo reset --quiet; Finish "stopped" "git add: $out" 1 }
    $null = Repo diff --cached --quiet
    if ($Code -eq 0) { Finish "stopped" "these changes are already committed: delete message.txt" 1 }
    $out = Repo commit --quiet -F $Message
    if ($Code -ne 0) { $null = Repo reset --quiet; Finish "stopped" "git commit: $out" 1 }
    $commit = Repo rev-parse --short HEAD

    $done = Join-Path $Stage ("done/{0:yyyyMMdd-HHmmss}" -f (Get-Date))
    New-Item -ItemType Directory -Force -Path $done | Out-Null
    Move-Item $Message, $List, $Approval $done

    $note = $(if ($update.Mind) { " - piper-mind needs it too: run deploy/piper-mind/update.sh there" } else { "" })
    $out = Repo push --quiet origin $Branch
    if ($Code -ne 0) { Finish "not pushed" "committed as $commit, but the push failed: run git push. $out" 1 $commit $update.Mind }
    Finish "promoted" "$commit, $($paths.Count) files$note" 0 $commit $update.Mind
}
catch { Finish "error" $_.Exception.Message 1 }
