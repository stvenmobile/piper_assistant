#!/usr/bin/env bash
# ==============================================================================
# Piper Assistant - start the voice runtime (src/main.py)
#   ./start_piper.sh            normal start
#   ./start_piper.sh --quiet    do not disturb: Piper doesn't listen or speak (research, vision and
#                               the head still run) - same as ./start_quiet.sh
#   ./start_piper.sh --verbose  also log what the listener dropped as noise (or -v)
#
# Version 1.1.0 - created before 2026-11-24 (see git history), last modified 2026-12-19
# History:
#   1.1.0  2026-12-19  Prints which code is running ([Version], the git commit) right after the banner.
#   1.0.0  -           earlier work, unversioned (git history)
# ==============================================================================
set -eo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PATH="${PROJECT_ROOT}/.venv"

echo "=== Starting Piper Voice Assistant ==="
echo "[Version] $(python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); from piper_brain.version import describe; print(describe())' "${PROJECT_ROOT}/src" 2>/dev/null || echo "unknown")"

# 1. Python virtual environment
if [[ ! -d "${VENV_PATH}" ]]; then
    echo "[Error] Virtual environment not found at ${VENV_PATH}"
    echo "        Create it and install requirements.txt first."
    exit 1
fi
source "${VENV_PATH}/bin/activate"
echo "[Setup] Virtual environment: $(python3 --version)"

# 2. Audio: Piper opens the SP-200 directly (raw ALSA, all 6 mic channels). If PulseAudio/PipeWire
#    holds the card, the device is busy and silently missing from Piper's device list - so switch
#    the PulseAudio card named by audio.speaker_device_hint to profile "off" (releases it).
if command -v pactl &> /dev/null; then
    HINT="$(python3 -c 'import sys; sys.path.insert(0, "src"); from piper_brain.config import CONFIG; print(CONFIG["audio"]["speaker_device_hint"])' 2>/dev/null || true)"
    CARD="$(pactl list short cards 2>/dev/null | grep -i -- "${HINT}" | head -1 | cut -f2 || true)"
    if [[ -n "${HINT}" && -n "${CARD}" ]]; then
        pactl set-card-profile "${CARD}" off || true
        echo "[Audio] Released ${CARD} from PulseAudio for Piper"
    else
        echo "[Audio] PulseAudio has no card matching '${HINT}' - nothing to release"
    fi
fi

# 3. Environment
export ORT_LOGGING_LEVEL="3"
export TOKENIZERS_PARALLELISM="false"
export PYTHONUNBUFFERED="1"

# 4. The head link (piper-watch's mouth) in the background; stopped when Piper exits
cd "${PROJECT_ROOT}"
HEAD_ENABLED="$(python3 -c 'import sys; sys.path.insert(0, "src"); from piper_brain.config import CONFIG; print(CONFIG["head"]["enabled"])' 2>/dev/null || echo False)"
if [[ "${HEAD_ENABLED}" == "True" ]]; then
    python3 src/piper_head/link.py &
    HEAD_PID=$!
    trap 'kill ${HEAD_PID} 2>/dev/null || true' EXIT
    echo "[Head] Link service started (pid ${HEAD_PID})"
    MOUTH_STYLE="$(python3 -c 'import sys; sys.path.insert(0, "src"); from piper_brain.config import CONFIG; print(CONFIG["head"].get("mouth_style"))' 2>/dev/null || echo "?")"
    echo "[Head] Mouth style: ${MOUTH_STYLE}  (head.mouth_style in config.yaml: lips or spectrum)"
fi

# 5. Vision (camera, face tracking -> the pan / tilt servos), also in the background
VISION_ENABLED="$(python3 -c 'import sys; sys.path.insert(0, "src"); from piper_brain.config import CONFIG; print(CONFIG["vision"]["enabled"])' 2>/dev/null || echo False)"
if [[ "${VISION_ENABLED}" == "True" ]]; then
    python3 src/piper_vision/service.py &
    VISION_PID=$!
    trap 'kill ${HEAD_PID:-} ${VISION_PID} 2>/dev/null || true' EXIT
    echo "[Vision] Service started (pid ${VISION_PID})"
fi

# 6. Research, in the background. Quiet mode: the research RHYTHM (research.session_hours 0): no end -
#    explore, pause 10-17 on weekdays, consolidate 05-07, a daily report at 07:00 (research.rhythm). Interactive
#    mode: only in timed windows, if any are set (none by default), so the PC's model stays free.
QUIET=false
for a in "$@"; do [[ "$a" == "--quiet" || "$a" == "/quiet" || "$a" == "-q" ]] && QUIET=true; done
RESEARCH_ENABLED="$(python3 -c 'import sys; sys.path.insert(0, "src"); from piper_brain.config import CONFIG; print(CONFIG["research"]["enabled"])' 2>/dev/null || echo False)"
if [[ "${RESEARCH_ENABLED}" == "True" ]]; then
    if [[ "${QUIET}" == "true" ]]; then
        python3 src/piper_research/service.py --session &
    else
        python3 src/piper_research/service.py &
    fi
    RESEARCH_PID=$!
    trap 'kill ${HEAD_PID:-} ${VISION_PID:-} ${RESEARCH_PID} 2>/dev/null || true' EXIT
    echo "[Research] Service started (pid ${RESEARCH_PID})"
fi

# 7. The dashboard (read-only web view of the research memory) on dashboard.port, home network only
DASH_ENABLED="$(python3 -c 'import sys; sys.path.insert(0, "src"); from piper_brain.config import CONFIG; print(CONFIG["dashboard"]["enabled"])' 2>/dev/null || echo False)"
if [[ "${DASH_ENABLED}" == "True" ]]; then
    python3 src/piper_dashboard/server.py &
    DASH_PID=$!
    trap 'kill ${HEAD_PID:-} ${VISION_PID:-} ${RESEARCH_PID:-} ${DASH_PID} 2>/dev/null || true' EXIT
    echo "[Dashboard] http://$(hostname -I 2>/dev/null | cut -d' ' -f1):$(python3 -c 'import sys; sys.path.insert(0, "src"); from piper_brain.config import CONFIG; print(CONFIG["dashboard"]["port"])' 2>/dev/null)/"
fi

# 8. Run (Ctrl+C, or type q + Enter, to stop)
python3 src/main.py "$@"
