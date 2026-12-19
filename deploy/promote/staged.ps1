<#
Shared by approve.ps1 and promote.ps1: where a staged update lives, and reading and checking it. ($Root must be set.)

    data\promote\message.txt    the commit message
    data\promote\files.txt      one line per file: <SHA256 of its content> <path from the repo root, with />, or "deleted <path>"
    data\promote\approved.txt   written by approve.ps1 only: the fingerprint of the two files above

Version 1.0.0 - created 2026-12-18, last modified 2026-12-18
#>
$Stage    = Join-Path $Root "data/promote"
$Message  = Join-Path $Stage "message.txt"
$List     = Join-Path $Stage "files.txt"
$Approval = Join-Path $Stage "approved.txt"
# piper-mind runs these; it is updated by hand
$MindPaths = '^(src/piper_(research|memory|dashboard|mail)/|src/piper_brain/config\.py$|config\.yaml$|[a-z_]+_questions\.yaml$|requirements-mind\.txt$|deploy/piper-mind/)'
New-Item -ItemType Directory -Force -Path $Stage | Out-Null

# Runs a program and returns its output as text; $script:Code is its exit code. (Windows PowerShell turns a program's
# stderr into errors, and git and pytest write ordinary messages there.)
function Run($exe, $arguments) {
    $old = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $out = & $exe @arguments 2>&1 | ForEach-Object { "$_" }
        $script:Code = $LASTEXITCODE
    } finally { $ErrorActionPreference = $old }
    return (@($out) -join "`n").Trim()
}

# Not named Git: PowerShell ignores case, so it would call itself instead of git. Quote '--' when calling it, or
# PowerShell swallows it.
function Repo { return Run "git" (@("-C", $Root) + $args) }

# Problem: why it can't go ahead ("" = it can). Paths: the files. Fingerprint: of exactly this message and these contents.
function Read-Staged {
    $r = @{ Problem = ""; Paths = @(); Fingerprint = ""; Mind = $false }
    if (-not "$(Get-Content $Message -Raw)".Trim()) { $r.Problem = "message.txt is empty"; return $r }
    if (-not (Test-Path $List)) { $r.Problem = "files.txt is missing"; return $r }
    foreach ($line in Get-Content $List -Encoding UTF8) {
        if (-not $line.Trim()) { continue }
        $hash, $path = $line.Trim() -split "\s+", 2
        if (-not $path -or $path -match '(^|[\\/])\.\.([\\/]|$)' -or $path -match '^([\\/]|[A-Za-z]:|:)' -or $path -match '[*?\[\]]' `
                -or $path -match '(^|[\\/])\.(git|env)([\\/]|$)') {
            $r.Problem = "files.txt: not a path in the repository: '$line'"; return $r
        }
        $full = Join-Path $Root $path
        if ($hash -eq "deleted") {
            if (Test-Path $full) { $r.Problem = "$path should be deleted, but is still there"; return $r }
        } elseif (-not (Test-Path $full -PathType Leaf)) {
            $r.Problem = "$path is missing"; return $r
        } elseif ((Get-FileHash $full -Algorithm SHA256).Hash -ne $hash) {
            $r.Problem = "$path has changed since it was staged"; return $r
        }
        $r.Paths += $path
    }
    if (-not $r.Paths) { $r.Problem = "files.txt lists no files"; return $r }
    $r.Fingerprint = (Get-FileHash $Message -Algorithm SHA256).Hash + "-" + (Get-FileHash $List -Algorithm SHA256).Hash
    $r.Mind = [bool]($r.Paths | Where-Object { $_ -match $MindPaths })
    return $r
}
