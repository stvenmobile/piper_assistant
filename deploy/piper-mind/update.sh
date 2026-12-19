#!/usr/bin/env bash
# ==============================================================================
# Updates piper-mind by hand, when an update touches research, the memory, the dashboard or the mail sorter: stop the
# services, back up the memory database (the last 5 of these backups are kept), git pull, start them again.
#
#   bash ~/piper_assistant/deploy/piper-mind/update.sh        (between 2 and 3 PM; sudo may ask for your password)
#
# Version 1.0.0 - created 2026-12-18, last modified 2026-12-18
# ==============================================================================
set -uo pipefail

main() {
    cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
    local db="data/memory/piper_memory.db" before
    git fetch --quiet origin main || { echo "GitHub can't be reached: nothing changed"; exit 1; }
    before="$(git rev-parse HEAD)"
    if [[ "$(git rev-list --count HEAD..origin/main)" == "0" ]]; then echo "Already up to date ($(git log -1 --format='%h %s'))"; exit 0; fi
    sudo systemctl stop piper-research piper-dashboard || exit 1
    trap "sudo systemctl start piper-research piper-dashboard" EXIT         # whatever happens, they are started again
    if [[ -f "${db}" ]]; then
        python3 - "${db}" "${db}.bak-$(date +%Y%m%d-%H%M%S)" <<'PY' || { echo "The backup failed: not updated"; exit 1; }
import sqlite3, sys
source, copy = sqlite3.connect(sys.argv[1]), sqlite3.connect(sys.argv[2])
source.backup(copy)
PY
        ls -1t "${db}".bak-????????-?????? 2>/dev/null | tail -n +6 | xargs -r rm --
    fi
    git merge --ff-only --quiet origin/main || { echo "NOT updated: local changes are in the way (git status)"; exit 1; }
    git log --format='  %h %s' "${before}..HEAD"
    git diff --quiet "${before}" HEAD -- requirements-mind.txt || .venv/bin/pip install -q -r requirements-mind.txt
    echo "Updated. Starting the services; check them with: systemctl status piper-research piper-dashboard"
}

main "$@"; exit $?
