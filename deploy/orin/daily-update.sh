#!/usr/bin/env bash
# ==============================================================================
# Piper's daily restart on the Orin, inside her maintenance window (2:00-3:00 PM): wait for a quiet moment, stop her,
# git pull, start her again. If the new version doesn't stay up, the previous one is put back and started instead.
#
#   bash deploy/orin/daily-update.sh --install    add the cron job (daily, 2:10 PM), after checking what it needs
#   bash deploy/orin/daily-update.sh --start      start Piper the way the cron job does (add --quiet for quiet mode)
#   bash deploy/orin/daily-update.sh              what cron runs
#
# Piper runs in a tmux session, because a cron job has no terminal:
#   tmux attach -t piper        watch her and type to her ('q' + Enter still stops her); leave with Ctrl+B, then D
#
# She is only started again if she was running: stop her yourself and she stays stopped. Quiet mode is kept.
# Log: log/daily-update.log; what Piper prints: log/piper-<date>.log (14 days).
#
# Version 1.0.0 - created 2026-12-18, last modified 2026-12-18
# ==============================================================================
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SESSION="${PIPER_SESSION:-piper}"
BRANCH="main"
LATEST="${PIPER_LATEST:-1445}"            # no longer wait for a conversation to end after this time
QUIET_S="${PIPER_QUIET_S:-180}"           # a conversation is over after this long without a spoken line
SETTLE_S="${PIPER_SETTLE_S:-120}"         # she must still be running after this long
STOP_S="${PIPER_STOP_S:-90}"              # time to say goodbye and save the visit

say() { echo "$(date '+%F %T')  $*" | tee -a "${ROOT}/log/daily-update.log"; }

piper_pid() {                             # only the one started from this folder
    local p
    for p in $(pgrep -u "$(id -u)" -f "^[^ ]*python3? src/main\.py" || true); do
        [[ "$(readlink "/proc/$p/cwd" 2>/dev/null)" == "${ROOT}" ]] && { echo "$p"; return 0; }
    done
    return 1
}

start_piper() {
    local log
    log="${ROOT}/log/piper-$(date +%F).log"
    tmux kill-session -t "=${SESSION}" 2>/dev/null || true
    # a login shell, for the same environment as when you start her by hand; 9>&- : don't pass the lock on to her
    tmux new-session -d -s "${SESSION}" -x 200 -y 50 -c "${ROOT}" "bash -lic 'cd \"${ROOT}\" && ./start_piper.sh $*'" 9>&- || return 1
    tmux pipe-pane -t "=${SESSION}:" -o "cat >> '${log}'" 2>/dev/null || true
}

stop_piper() {
    local pid waited=0
    pid="$(piper_pid)" || return 0
    kill -INT "${pid}"                    # the same as Ctrl+C: she says goodbye and keeps the visit in progress
    while piper_pid > /dev/null; do
        sleep 1; waited=$((waited + 1))
        if (( waited == STOP_S )); then say "She didn't stop in ${STOP_S} s: ending the process"; kill -TERM "${pid}" 2>/dev/null; fi
        if (( waited >= STOP_S + 15 )); then kill -KILL "${pid}" 2>/dev/null; sleep 1; break; fi
    done
    sleep 3                               # the head link and vision stop with her
}

stays_up() {
    local waited=0
    while (( waited < SETTLE_S )); do
        sleep 2; waited=$((waited + 2))
        if (( waited >= SETTLE_S / 2 )) && ! piper_pid > /dev/null; then return 1; fi
    done
    piper_pid > /dev/null
}

wait_for_quiet() {
    local dialog="${ROOT}/log/dialog.txt" told=false
    while [[ -f "${dialog}" ]] && (( $(date +%s) - $(stat -c %Y "${dialog}") < QUIET_S )) && (( 10#$(date +%H%M) < LATEST )); do
        ${told} || say "She is in a conversation: waiting"
        told=true
        sleep "${PIPER_POLL_S:-10}"
    done
}

update() {
    cd "${ROOT}" || exit 1
    exec 9> log/daily-update.lock
    flock -n 9 || { say "Already running"; exit 0; }
    find log -maxdepth 1 -name 'piper-*.log' -mtime +14 -delete

    local was_running=false args="" before after bad="log/bad-version" pid
    if pid="$(piper_pid)"; then
        was_running=true
        tr '\0' ' ' < "/proc/${pid}/cmdline" | grep -qE -- ' (--quiet|-q|/quiet)( |$)' && args="--quiet"
    fi

    before="$(git rev-parse HEAD)"
    git fetch --quiet origin "${BRANCH}" || say "GitHub can't be reached: staying on the current version"
    if ${was_running}; then
        wait_for_quiet
        say "Stopping Piper"
        stop_piper
    else
        say "Piper isn't running: updating only"
    fi

    if [[ "$(git rev-parse --abbrev-ref HEAD)" != "${BRANCH}" ]]; then
        say "NOT updated: the repository isn't on ${BRANCH}"
    elif [[ -f "${bad}" && "$(cat "${bad}")" == "$(git rev-parse "origin/${BRANCH}")" ]]; then
        say "NOT updated: $(cut -c1-7 "${bad}") didn't stay up before; waiting for a newer version"
    elif ! git merge --ff-only --quiet "origin/${BRANCH}" 2>> log/daily-update.log; then
        say "NOT updated: local changes or commits are in the way (git status)"
    fi
    after="$(git rev-parse HEAD)"
    if [[ "${before}" != "${after}" ]]; then
        say "Updated $(git rev-parse --short "${before}") -> $(git rev-parse --short "${after}"): $(git log -1 --format=%s)"
        git diff --quiet "${before}" "${after}" -- requirements.txt \
            || say "requirements.txt changed: install what is new by hand (torch and kokoro need the Jetson's builds)"
    fi

    ${was_running} || return 0
    start_piper ${args} || { say "FAILED: tmux couldn't start her"; return 1; }
    if stays_up; then
        say "Piper is running ($(git rev-parse --short HEAD)${args:+, quiet mode})"
    elif [[ "${before}" != "${after}" ]]; then
        say "The new version didn't stay up: going back to $(git rev-parse --short "${before}")"
        echo "${after}" > "${bad}"
        stop_piper
        if git reset --quiet --keep "${before}" && start_piper ${args} && stays_up; then
            say "Piper is running on the previous version"
        else
            say "FAILED: the previous version doesn't stay up either - see log/piper-$(date +%F).log"; return 1
        fi
    else
        say "FAILED: she doesn't stay up - see log/piper-$(date +%F).log"; return 1
    fi
}

install() {
    command -v tmux > /dev/null || { echo "tmux is missing: sudo apt install -y tmux"; exit 1; }
    git -C "${ROOT}" fetch --quiet origin "${BRANCH}" || { echo "git can't reach GitHub from here"; exit 1; }
    local line="10 14 * * * bash ${ROOT}/deploy/orin/daily-update.sh >> ${ROOT}/log/daily-update.cron.log 2>&1"
    { crontab -l 2>/dev/null | grep -v "deploy/orin/daily-update.sh" || true; echo "${line}"; } | crontab - || exit 1
    echo "Installed: daily at 2:10 PM on this machine's clock, which says $(date '+%H:%M %Z')."
    [[ "$(date +%Z)" =~ ^E[SD]T$ ]] || echo "WARNING: that isn't Eastern time, so it would miss the window. Set it: sudo timedatectl set-timezone America/New_York"
    echo "After the first run Piper is in tmux. Watch her with: tmux attach -t ${SESSION}   (leave with Ctrl+B, then D)"
}

main() {                                  # in a function, so that git can replace this file while it runs
    mkdir -p "${ROOT}/log"
    export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"        # cron doesn't set it; PulseAudio needs it
    case "${1:-}" in
        --install) install ;;
        --start)   piper_pid > /dev/null && { echo "She is already running"; exit 0; }
                   start_piper "${@:2}" && echo "Started. Watch her with: tmux attach -t ${SESSION}" ;;
        "")        update ;;
        *)         echo "Unknown option: $1"; exit 2 ;;
    esac
}

main "$@"; exit $?
