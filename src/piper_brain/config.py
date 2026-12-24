"""
Piper Brain: Central configuration loader - the one place config.yaml is read.

Every setting has a default here; config.yaml overrides any of them (nested sections are
merged, so a partial section is fine), and a few environment variables override those.

Version 1.20.0 - created before 2026-11-24 (see git history), last modified 2026-12-24
History:
    1.20.0 2026-12-24  research.sleep: the nightly sleep (piper_research/sleep.py).
    1.19.0 2026-12-20  research.full_papers, reread_limit, reread_abstract, passages_per_page: whole papers, less rereading.
    1.18.0 2026-12-18  maintenance.window: the daily hour when Piper may be shut down for updates; she is told of it.
                       research.free_time: half an hour a night that is hers.
    1.17.0 2026-12-16  quantum_tools.repos_timeout_s; research_vault section (the review dashboard's finds).
    1.16.0 2026-12-16  quantum_tools section: Piper's tool service on Quantum (backups by voice).
    1.15.1 2026-12-16  vision.follow.gain 0.6 -> 0.35: with camera lag the head overshot and swung.
    1.15.0 2026-12-16  mail.move, PIPER_MAIL_MOVE: the mail sorter files junk instead of only reporting it.
    1.14.0 2026-12-16  mail section (piper_mail).
    1.13.0 2026-12-15  llm.num_ctx (8192): set here, so it no longer depends on QUANTUM's OLLAMA_CONTEXT_LENGTH. people.summaries,
                       people.summary_days; assistant.keep_talk_minutes.
    1.12.0 2026-12-12  people.followups_min / followups_max: follow-up questions after her one question.
    1.11.0 2026-12-12  audio.adaptive_threshold, audio.threshold_max_factor: the noise floor follows the background.
    1.10.0 2026-12-12  llm.social_temperature, llm.compose_max_tokens, llm.compose_timeout_s: her own short lines.
    1.9.0  2026-12-02  assistant.welcome_aloud, assistant.welcome_listen_minutes: the silent welcome back.
    1.8.0  2026-12-01  people.owner, people.self_questions_file, people.self_min_hours: Piper asks Steve about herself.
    1.7.0  2026-12-01  people section: the people Piper knows (conversations, the one question, the digest).
    1.6.0  2026-11-29  vision.transcript_file: the dialog persists across restarts.
    1.5.0  2026-11-29  vision.transcript_lines (the preview page's dialog).
    1.4.0  2026-11-29  calendar section (piper_calendar); PIPER_CALENDAR_URLS from .env.
    1.3.1  2026-11-29  Note: vision.follow.tilt_id null = pan-only head.
    1.3.0  2026-11-25  health.post_url / post_every_s: the monitor sends live snapshots and reports to the dashboard.
    1.2.0  2026-11-24  health section (piper_health).
    1.1.0  2026-11-24  Chat model qwen3:14b (thinking off); research only 02:00-08:00 (pause 08:00-02:00 daily).
    1.0.0  -           earlier work, unversioned (git history)
"""

from pathlib import Path
import copy
import os
import yaml

try:
    from dotenv import load_dotenv
except ImportError:          # optional: only needed when a .env file is used
    load_dotenv = None

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = ROOT_DIR / "config.yaml"
ENV_PATH = ROOT_DIR / ".env"

DEFAULTS: dict = {
    "assistant": {
        "name": "Piper",
        "engaged_timeout_seconds": 20.0,
        "max_conversation_turns": 8,
        "keep_talk_minutes": 10,          # the last messages carry into a new visit only for the same person,
                                          #   back within this long (else: a fresh start + the visit summaries)
        "require_known_person": False,    # with vision: only help people Piper knows by name (the
                                          #   meet-a-person skill) - off while research has priority
        "welcome_back_minutes": 10,       # don't re-greet someone who was here this recently
        "welcome_aloud": False,           # True: "Welcome back, Steve! How can I help?" - False: in silence,
        "welcome_listen_minutes": 3,      #   the listening face for this long (no wake word needed)
    },
    "llm": {
        "provider": "ollama",
        "base_url": "http://192.168.1.150:11434",
        "model": "qwen3:14b",             # all on QUANTUM's 12 GB GPU: ~0.7 s a reply (tools/ollama_bench.py,
                                          #   2026-11-24; llama3.2 3B was as fast but a weaker talker)
        "think": False,                   # qwen3's thinking mode stays off for conversation (speed)
        "num_ctx": 8192,                  # context window (tokens). Set nowhere, Ollama uses 4k on this GPU and cuts
                                          #   a longer prompt; 8192 still fits qwen3:14b on the 12 GB
        "temperature": 0.4,
        "keep_alive": "2h",               # how long Ollama keeps the model loaded between requests
        # spoken replies: the model ignored "1 to 2 sentences" and once spoke for 2 3/4 minutes,
        # numbered lists and all. A hard cap on what it may generate, then the first few sentences.
        "reply_max_tokens": 160,
        "reply_max_sentences": 3,
        # her own short lines (supervisor.compose: greetings, goodbyes, the skills' lines): warmer, so
        # they don't come out the same each time; past the timeout the old canned line is said instead
        "social_temperature": 0.8,
        "compose_max_tokens": 80,
        "compose_timeout_s": 6.0,
    },
    "audio": {
        # Substrings of the sounddevice names (run `python3 src/piper_audio/devices.py` to list
        # them). The SP-200 speakerphone is both the microphone and the speaker.
        "mic_device_hint": "usb",
        "speaker_device_hint": "usb",
        "mic_channel": 0,                 # which input channel to listen to on a multi-channel mic
                                          #   (SP-200, measured: 0 = echo-cancelled voice, 1-4 raw
                                          #   mics, 5 = what the speaker is playing)
        "hardware_rate": 48000,
        "whisper_rate": 16000,
        "whisper_model": "base.en",
        "whisper_compute": "int8",
        # the loudness that counts as speech follows the background (a 3D printer started later no longer
        # counts as talking); it can rise to at most threshold_max_factor x the start-up measurement
        "adaptive_threshold": True,
        "threshold_max_factor": 4.0,
        "tts_engine": "piper",            # "kokoro" (GPU) or "piper" (CPU)
        "kokoro_voice": "af_heart",
        "voice_model": "en_US-amy-medium.onnx",
        "volume": 0.45,
    },
    "head": {                             # piper-watch's mouth: the head link service and its clients
        "enabled": True,
        "mouth_port": "auto",             # the mouth OLED's XIAO: "auto" = the Espressif device that answers
                                          # "?" with "mouth:", a path like /dev/ttyACM1, or "off"
        "mouth_style": "spectrum",        # the mouth's look: "lips" or "spectrum" (bars like an audio analyser);
                                          # None = leave it as the mouth has it
        "baud": 115200,
        "host": "127.0.0.1",
        "port": 8770,
    },
        "vision": {                           # piper_vision: camera, face detection, attention
        "enabled": True,
        "camera_name": "C920",            # matched against /sys/class/video4linux/*/name
        "camera_device": "/dev/video0",   # fallback if no name matches
        "width": 1280, "height": 720, "fps": 30,
        "focus": 20,                      # locked focus (C920: 0 = infinity ... 250 = close)
        "hfov_deg": 70.4,                 # C920 horizontal field of view at 16:9
        "detect_width": 640,              # faces are detected on a copy this wide
        "score": 0.8,                     # YuNet confidence threshold
        "lost_s": 0.8,                    # let go of a target unseen this long
        "preview_port": 8081,             # live preview page (0 = off)
        "transcript_lines": 500,          # the preview page's running dialog keeps this many lines ...
        "transcript_file": "log/dialog.txt",   # ... and the file it's kept in across restarts ("" = memory only;
                                          #   relative to the repo; log/ is git-ignored)
        "events_port": 8771,              # the vision hub: who is present, enrolment (localhost)
        # face recognition (SFace) - faces/ holds the face prints, never in git
        "recognize": True,
        "match_threshold": 0.40,          # cosine similarity to count as the same person
        "recognize_s": 0.5,               # how often to take a face print of the tracked person
        "min_face_px": 90,                # ignore faces smaller than this (too far away)
        "min_sharpness": 15.0,            # ignore blurry looks (Laplacian variance of the crop)
        "enroll_looks": 5,                # looks stored when meeting someone ...
        "enroll_min_looks": 3,            # ... at least this many, or enrolment fails
        "enroll_s": 8.0,                  # ... within this long
        "enroll_gap_s": 0.3,              # ... this far apart
        # face following: the pan/tilt servos (STS3215 on the Waveshare bus adapter, USB) turn the head
        # toward the tracked face. Angles are servo degrees: pan + = left, tilt + = up (see servos.py)
        "follow": {
            "enabled": True,
            "port": "auto",               # "auto" = the adapter's CH343 USB ID, else e.g. /dev/ttyACM0
            "baud": 1000000,
            "pan_id": 1, "tilt_id": 2,        # tilt_id: null in config.yaml for a pan-only head (head v7)
            "pan_dir": -1, "tilt_dir": -1,    # raw servo direction -> robot convention (checked on the robot 2026-11-22)
            "pan_limits": [-60, 60],      # tested on the robot 2026-11-22: no strain on the head's cables
            "tilt_limits": [-16, 50],     # robot 2026-11-22: 0 = head level; -19 touches nose-down (also stored in the servo)
            "home": [0, 0],               # straight ahead, head level (the servos' centres were set there)
            "speed": 1500,                # servo steps/s (~130 deg/s) and acceleration (x100 steps/s^2)
            "acc": 40,
            "rate_hz": 10,                # follow updates per second
            "gain": 0.35,                 # fraction of the error corrected per update (0.6 overshot with camera lag)
            "deadband_deg": 2.5,          # don't chase errors smaller than this
            "max_step_deg": 12,
            "tilt_ratio": 1.0,            # tilt servo degrees per degree of head tilt near level (robot linkage ~1; test stand was 1.6)
            "home_after_s": 4.0,          # nobody in view this long -> look straight ahead again
        },
    },
    "memory": {                           # piper_memory: the research memory (SQLite + embeddings)
        "path": "data/memory/piper_memory.db",   # relative to the repo root; data/ is git-ignored
        "embed_model": "nomic-embed-text",       # served by Ollama
        "embed_url": None,                # None = llm.base_url (the PC)
        # similarity thresholds (cosine, nomic-embed-text "clustering:" prefix, calibrated 2026-10-07)
        "concept_merge": 0.90,            # concept names this similar are put to a judge (LLM) to merge -
                                          #   never merged on similarity alone ('predator population' ~
                                          #   'prey population' is 0.95)
        "finding_duplicate": 0.92,        # two findings this similar say the same thing
        "related": 0.80,                  # closely related findings
        "cross_topic": 0.68,              # cross-topic pairs above this are link candidates
    },
    "research": {                         # piper_research: the research loop (a background service)
        "enabled": True,
        "session_hours": 0,               # a research SESSION (start_quiet.sh starts one). 0 = no end, in the
                                          #   daily RHYTHM below; N = research N hours, write the summary, stop
        "rhythm": {                       # research with no end, in a structure (piper_research/rhythm.py)
            "pause": ["08:00-02:00"],     # research only 02:00-08:00: the GPU is left to conversation
                                          #   the rest of the day (2026-11-24; was 10:00-17:00 weekdays)
            "pause_days": "daily",        # ... on these days: "weekdays", "daily", or a list ["mon", "tue", ...]
            "consolidate": "05:00-07:00", # no new reading: reflect, synthesize over everything, prune, review
            "report_at": "07:00",         # the daily report (dashboard + a remark Piper can say)
            "weekly_day": "sun",          # the weekly report and topic decisions (retire/rest/spawn/propose)
            "block_minutes": 60,          # a checkpoint this often while exploring
        },
        "free_time": {                    # piper_research/free_time.py: at the start of the night she chooses what to do
            "enabled": True,              #   (the dashboard can pause it, too)
            "minutes": 30,
            "new_subjects": 2,            # random Wikipedia articles among the options
            "max_steps": 4,               # at most this many questions, one growing out of the other
        },
        "sleep": {                        # piper_research/sleep.py: before consolidation she sorts what she remembers
            "enabled": True,
            "window": "04:00-05:00",      #   it ends early when nothing is left (exploring takes the rest)
            "model": "",                  #   "" = research.model; another is loaded for the window, then unloaded
            "min_age_days": 3,            #   findings settle this long first
            "cluster_min": 0.80,          #   similarity to belong together
            "cluster_min_size": 3,
            "cluster_max": 12,
            "fade_after_days": 14,        #   a detail folded into a gist fades this long after
            "wear_after_days": 90,        #   a faded detail keeps only a trace after this long
            "off_topic_days": 30,
            "keep_sources": 3,            #   found on this many pages: kept sharp
            "tensions_per_night": 30,     #   conflicts looked at each night
            "revisit_days": 60,
        },
        "windows": [],                    # optional timed windows instead ([] = none), local time; a window
                                          #   may cross midnight ("22:00-06:00"). Env: "01:00-08:00,13:00-14:00"
        "days": "daily",                  # or a list: ["mon", "tue", ...] (the day a window starts on)
        "mind_url": "http://192.168.1.102:8080",   # piper-mind's dashboard: the Orin holds research there while
                                          #   someone talks to Piper (piper_brain/research_hold.py); "" = never
        "hold_s": 300,                    # a hold lasts this long unless renewed (the Orin renews every minute)
        "url": None,                      # Ollama for the reasoning model; None = llm.base_url (the PC)
        "model": "qwen3:30b-a3b",         # research only - conversation keeps llm.model. The 30B (mixture of
                                          #   experts) judges stance clearly better than qwen3:14b; on the
                                          #   12 GB RTX 5070 half of it runs on the CPU: ~2-4 min a cycle
        "think": False,                   # qwen3's thinking mode: better reasoning, several times slower
        "temperature": 0.3,
        "num_ctx": 8192,                  # context window (tokens): 8192 keeps qwen3:14b all on the 12 GB
                                          #   GPU (45 tok/s); 12288 spilled it to the CPU (12 tok/s)
        "keep_alive": "30m",
        "max_tokens": 3000,               # per reply, thinking included (a runaway think hit the old 900 s timeout)
        "timeout_s": 300,
        "pages_per_question": 3,          # Wikipedia pages read per question
        "sep_pages": 1,                   # + Stanford Encyclopedia of Philosophy entries (0 = off); its
                                          #   passages compete with Wikipedia's for the question
        "openalex_papers": 2,             # + research papers from OpenAlex per question (0 = off)
        "openalex_api_key": "",           #   free key from openalex.org (set OPENALEX_API_KEY in .env): without one the daily allowance
                                          #   is ~100 searches, then Piper skips OpenAlex until it resets;
                                          #   with one she can also fetch OpenAlex's own copies of papers
        "arxiv_papers": 1,                # + arXiv preprints per question (0 = off)
        "full_papers": True,              # read the whole paper where there is an open copy (False: abstracts only)
        "reread_limit": 20,               # a page read this often for a topic gives way to others ...
        "reread_abstract": 5,             # ... a paper with only an abstract already after this many
        "passages": 8,                    # best passages (by similarity to the question) given to the model
        "passage_chars": 1200,
        "passages_per_page": 4,           # at most this many of them from one page
        "max_findings": 8,                # per cycle
        "judge_think": True,              # thinking mode for the judges (stance + relevance, cross-topic
                                          #   links, reflection) - slower, but they're where 14B errs
        "rejudge_per_cycle": 6,           # findings stored before the judge existed, judged after each cycle
        "max_open_questions": 30,         # per topic; follow-ups stop being added beyond this
        "reflect_every": 3,               # cycles on a topic between reflections (position + remarks)
        # SYNTHESIS (synthesis.py): cycles that look for relationships between findings already known
        "synthesis": True,
        "synth_saturation": 0.5,          # a topic this saturated (recent cycles found little new) gets synthesis
        "synth_every_max": 6,             # ... and at most this many research cycles go by without one
        "synth_min_findings": 15,         # a topic needs this much to synthesize from
        "synth_topic_gap": 3,             # not again on a topic within its last N cycles
        "synth_near_min": 0.55,           # similarity for the cross-topic "neighbourhood" material
        "bridge_max_topics": 3,           # a "bridge" concept is shared by 2..this many topics (more = a hub word)
        "synth_max_tokens": 6000,         # synthesis thinks longer than the judges (thinking + the answer)
        "synth_timeout_s": 600,
        "max_derived_open": 10,           # per topic: open questions DERIVED from insights (own cap)
        "spawn_similarity": 0.75,         # weekly: 3+ derived questions this alike -> a sub-topic PROPOSAL
        # MASTERY (piper_research/mastery.py): the goal for every topic; you confirm it on the dashboard
        "max_current_topics": 8,          # current-topic slots; mastering a topic frees one
        "mastery_saturation": 0.7,        # checklist: this share of the last mastery_window research cycles
        "mastery_window": 10,             #   found nothing new ... (a request stands until it drops below
        "mastery_keep_saturation": 0.5,   #   mastery_keep_saturation - so it doesn't flicker)
        "mastery_min_findings": 60,       # ... with at least this many findings (+ synthesis done, insight
                                          #   questions tested, your guidance explored, a stated position)
        "mastery_drive": 0.4,             # topics close to mastery get up to this much more of her time
        "cross_topic_checks": 3,          # new findings per cycle checked for links to other topics
        "cross_topic_min": 0.75,          # similarity for a cross-topic candidate (memory.cross_topic is 0.68)
        "cross_links_per_window": 20,     # cross-topic links flagged per research day (rhythm) or window
        "cross_links_per_pair": 2,        # after this many, two topics are known to be linked - no more flags
        "pause_s": 20,                    # between cycles
    },
    "health": {                           # piper_health: how hard Piper's services work, what's left of the machine
        "interval_s": 1.0,                # seconds between samples
        "history_dir": "data/health",     # reports (relative to the repo root; data/ is git-ignored); the
                                          #   dashboard also keeps the reports it receives here
        "post_url": None,                 # the dashboard the monitor reports to; None = research.mind_url
                                          #   (piper-mind), "" = don't send
        "post_every_s": 60,               # a live snapshot this often while the monitor runs
        "services": {                     # name -> a part of the command line that identifies it
            "assistant": "src/main.py",
            "vision": "piper_vision/service.py",
            "head_link": "piper_head/link.py",
            "research": "piper_research/service.py",
            "dashboard": "piper_dashboard/server.py",
        },
    },
    "dashboard": {                        # piper_dashboard: read-only web view of the research memory
        "enabled": True,
        "host": "0.0.0.0",                # every interface: reachable on the home network - keep it there
        "port": 8080,
    },
    "maintenance": {                      # a promise to Piper (ABOUT YOURSELF, self_model.py): updates and restarts
        "window": "14:00-15:00",          #   happen in this daily window, local time, and not outside it if it can be
    },                                    #   helped. Change it here, so what she is told stays true; "" = say nothing
    "weather": {
        "location": "Matthews,NC",
        "cache_minutes": 10,
    },
    # Google Calendar, read-only, through each calendar's secret iCal address (piper_calendar).
    # The addresses go in .env as PIPER_CALENDAR_URLS (space separated) - never here or in git.
    "people": {                           # the people Piper knows (piper_memory/people.py, people_digest.py)
        "enabled": True,                  # conversations go to piper-mind; she asks one question per visit
        "ask_question": True,             # the one question per visit (off: she still remembers conversations)
        "ask_min_hours": 12,              # at most one question per person this often (two declines in a row
                                          #   double the wait)
        "followups_min": 1,               # after a real answer, a random number of her own follow-up questions
        "followups_max": 4,               #   (min..max), so it's a short conversation, not one question
        "questions_file": "people_questions.yaml",   # the starter questions (relative to the repo)
        "owner": "Steve",                 # the only one she asks about herself (self_questions_file); his
                                          #   visit's question alternates: about him, then about her
        "self_questions_file": "self_questions.yaml",
        "self_min_hours": 24,             # at most one question about herself this often
        "spool_dir": "log/conversations", # the Orin keeps conversations here while piper-mind is unreachable
        "context_facts": 8,               # facts about the person put in the conversation prompt
        "context_cache_s": 300,           # the Orin asks piper-mind for them at most this often per person
        "summaries": True,                # a short summary of each visit, written when it ends (else overnight)
        "summary_days": 30,               # summaries older than this stay out of the conversation prompt
        "digest_minutes": 30,             # the nightly digest's share of the consolidation, at most
    },
    "calendar": {
        "enabled": True,
        "urls": "",                       # from PIPER_CALENDAR_URLS
        "owner": "Steve",                 # reminders and the agenda are for this person only
        "refresh_minutes": 5,
        "horizon_days": 14,               # how far ahead the feed is read
        "agenda_days": 7,                 # what the conversation model sees
        "agenda_max_events": 15,
        "lead_minutes": 15,               # "Dentist at 3 PM, in 15 minutes"
        "evening_hour": 20,               # from 8 PM: early events tomorrow ...
        "morning_cutoff_hour": 10,        #   ... = starting before 10 AM
        "all_day_hour": 7,                # all-day events: said once, from 7 AM
        "quiet_hours": "22:00-07:00",     # no reminders in this window ("" = none)
        "need_presence": True,            # with vision: only when the owner is in view
    },
    "quantum_tools": {                    # deploy/quantum-tools on Quantum: the fixed menu of things Piper may ask
        "enabled": True,                  #   it to do (phase 1: backups). Also needs QUANTUM_TOOLS_TOKEN in .env -
        "url": "http://192.168.1.150:8790",   #   without it the backup skill says it isn't set up
        "timeout_s": 4,
        "repos_timeout_s": 45,            # "anything new in my repos?": it fetches from GitHub first
        "repos_ignore": ["esptool"],      # clones of other people's projects: left out of her answers
    },
    "research_vault": {                   # the ResearchVault review dashboard on piper-mind (its /api/pending)
        "enabled": True,
        "url": "http://192.168.1.102:8090",
        "timeout_s": 20,                  # it syncs with GitHub before answering
        "seen_file": "data/research_vault_seen.json",   # the finds she has told about (data/ is git-ignored)
    },
    "mail": {                             # piper_mail, on piper-mind (README 5.5c)
        "move": True,                     # file junk under the [AI] labels; False: only report (PIPER_MAIL_MOVE)
        "folder": "data/mail",            # accounts.yaml (passwords!), the whitelists, mail.db - all git-ignored
        "lookback_days": 3,               # unread inbox mail this recent is judged
        "max_per_run": 50,                # messages per account and pass
        "mixed_senders": ["amazon.com"],  # send both ads and things that matter: never [AI] Junk, at most Potential
        "keep_days": 30,                  # the decisions (sender, subject, reason) are kept this long
    },
}

# environment variable -> (section, key)
ENV_OVERRIDES = {
    "PIPER_OLLAMA_URL": ("llm", "base_url"),
    "PIPER_LLM_MODEL": ("llm", "model"),
    "PIPER_VOICE_MODEL": ("audio", "voice_model"),
    "PIPER_RESEARCH_WINDOWS": ("research", "windows"),
    "PIPER_RESEARCH_MODEL": ("research", "model"),
    "OPENALEX_API_KEY": ("research", "openalex_api_key"),   # keep the key in .env (git-ignored), not config.yaml
    "PIPER_RESEARCH_ENABLED": ("research", "enabled"),     # per machine: false on the Orin once piper-mind
    "PIPER_DASHBOARD_ENABLED": ("dashboard", "enabled"),   #   runs research and the dashboard
    "PIPER_MAIL_MOVE": ("mail", "move"),
    "PIPER_QUANTUM_TOOLS_URL": ("quantum_tools", "url"),
    "PIPER_CALENDAR_URLS": ("calendar", "urls"),           # secret iCal addresses: .env only
}


def deep_merge(base: dict, override: dict) -> dict:
    """Returns base updated with override; nested dicts are merged rather than replaced."""
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: Path = CONFIG_PATH, env: dict | None = None) -> dict:
    """Defaults <- config.yaml <- environment variables."""
    if env is None:
        if load_dotenv is not None:
            load_dotenv(ENV_PATH)
        env = os.environ

    user_cfg = {}
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            user_cfg = yaml.safe_load(f) or {}
    else:
        print(f"[Config] {path} not found - using defaults.")

    cfg = deep_merge(DEFAULTS, user_cfg)
    for var, (section, key) in ENV_OVERRIDES.items():
        if env.get(var):
            value = env[var]
            if isinstance(cfg[section][key], bool):
                value = value.strip().lower() in ("1", "true", "yes", "on")
            cfg[section][key] = value
    return cfg


CONFIG = load_config()
