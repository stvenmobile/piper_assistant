"""
Piper Assistant: State-driven interactive runtime loop with LangGraph Supervisor.

    python3 src/main.py            normal: listens for the wake word, greets people she sees
    python3 src/main.py --quiet    do not disturb: the microphone is never opened and Piper
                                   never speaks (also /quiet); research, vision and the head
                                   still run. 'q' + Enter exits either way.
    python3 src/main.py --verbose  also log what the listener dropped as noise (also -v)

By voice: "Piper, please go quiet" -> quiet while running: no greetings, questions, reminders or
replies, and nothing heard is logged; "Piper, I have a question" brings her back (piper_brain/modes.py).
Her nightly SLEEP (piper_research/sleep.py on piper-mind) is do-not-disturb time: nobody is answered or greeted,
no reminders, nothing heard is kept; if someone calls her, her sleeping face shows for a moment.

Version 1.12.0 - created before 2026-11-24 (see git history), last modified 2026-12-24
History:
    1.12.0 2026-12-24  Do not disturb while she sleeps (research.asleep(), Steve): only the sleeping face, briefly.
    1.11.0 2026-12-19  Start-up logs which code is running: the git commit (piper_brain/version.py), printed and
                       written to the journal, in quiet mode too.
    1.10.0 2026-12-16  "Remember ...", "forget that", "that's wrong, it's ..." change her memory at once
                       (piper_skills/remember.py).
    1.9.0  2026-12-16  More tool skills: "anything new in my repos?" (piper_skills/repos.py, through Quantum tools) and
                       "what did the research scan find?" (piper_skills/research_finds.py, the vault dashboard).
    1.8.0  2026-12-16  Backups by voice (piper_skills/backups.py, through Quantum tools): "when was the last backup?",
                       "back up now". Off until QUANTUM_TOOLS_TOKEN is in .env.
    1.7.0  2026-12-15  Visit summaries: when a visit ends it goes to piper-mind with a short summary
                       (visit_summarizer.py), also when Piper is shut down mid-visit (it was lost). A new visit starts
                       without the last person's messages (state.start_visit). "Think carefully" gets her full
                       context. "Forget me" also clears the visit itself, the dialog page and the journal.
    1.6.3  2026-12-15  --verbose / -v: show the listener's "Ignored noise" lines, now left out of the log.
    1.6.2  2026-12-12  A smile instead of words: when the model answers a closing pleasantry with (smile)
                       (supervisor nonverbal "smile"), she says nothing and the face smiles.
    1.6.1  2026-12-12  Her one question can become a short conversation: people.followups_min..max follow-ups.
    1.6.0  2026-12-12  Her own words: what she says is worded by the model (supervisor.compose) - greetings,
                       goodbyes, "I'm listening", going quiet, reminders, the skills' lines - with the old
                       line only as the fallback. The quick router only spots intents (goodbye, nothing,
                       shut down, status); date, time and weather go to the model. Composing waits while
                       research holds the GPU (the fallback is said instead), so it never evicts research.
    1.5.0  2026-12-02  Silent welcome back: the listening face for assistant.welcome_listen_minutes, no words;
                       "How can I help?" only after calendar reminders.
    1.4.1  2026-12-01  "Nothing right now" (quick_responder kind "nothing") ends the conversation like goodbye.
    1.4.0  2026-12-01  Quiet by voice: "Piper, please go quiet" / "Piper, I have a question" (modes.py).
                       What she knows about herself, with her research brief, goes in the prompt (SelfModel).
    1.3.0  2026-12-01  The people Piper knows: every visit's conversation goes to piper-mind when she goes IDLE
                       (ConversationLog -> PeopleClient, spooled if piper-mind is away); her one question per
                       visit (get_to_know, via meet_person); what she knows about them goes in the prompt.
                       A request given instead of an answer to her question is answered straight away.
    1.2.0  2026-11-29  The running dialog (everything heard and said) goes to the vision preview page.
    1.1.0  2026-11-29  Calendar: reminders spoken when the owner is in view (piper_calendar), and the agenda
                       handed to the supervisor for "what's on my calendar?".
    1.0.0  -           earlier work, unversioned (git history)
"""

import sys
import os
import time
import re
import select
import threading
from datetime import datetime

os.environ["ORT_LOGGING_LEVEL"] = "3"


class _Timestamped:
    """Prefix every console line with the time (HH:MM:SS.mmm), to see where the latency goes."""
    def __init__(self, stream):
        self.stream, self.at_line_start = stream, True

    def write(self, text):
        out = []
        for part in text.splitlines(keepends=True):
            if self.at_line_start and part.strip():
                t = time.time()
                out.append(time.strftime("%H:%M:%S", time.localtime(t)) + f".{int(t % 1 * 1000):03d} ")
            out.append(part)
            self.at_line_start = part.endswith("\n")
        return self.stream.write("".join(out))

    def __getattr__(self, name):                # flush, isatty, fileno ... from the real stream
        return getattr(self.stream, name)


sys.stdout = _Timestamped(sys.stdout)

from langchain_core.messages import HumanMessage, AIMessage

from piper_audio.listener import PiperListener
from piper_brain import deep_think
from piper_brain.config import CONFIG, ROOT_DIR
from piper_brain.quick_responder import QuickResponder
from piper_brain.research_hold import ResearchHold, just_attention
from piper_brain.supervisor import PiperSupervisor, PiperBrainState
from piper_brain.state import AgentState, create_initial_state, append_and_truncate_message, start_visit
from piper_brain.journal import ActivityJournal
from piper_brain.conversation_log import ConversationLog
from piper_brain.people_client import PeopleClient
from piper_brain.quantum_client import QuantumClient
from piper_brain.vault_client import VaultClient
from piper_brain.modes import is_go_quiet, is_return
from piper_brain.self_model import SelfModel
from piper_brain.version import describe as code_version
from piper_brain.visit_summarizer import chat_llm, finish_visit
from piper_calendar import CalendarFeed, Reminders
from piper_head.client import HeadClient
from piper_head.expression import Expression
from piper_skills import Context
from piper_skills.backups import BackupSkill
from piper_skills.repos import RepoSkill
from piper_skills.research_finds import FindsSkill
from piper_skills.face_test import FaceTest
from piper_skills.get_to_know import GetToKnow
from piper_skills.remember import Remember, wants as wants_memory
from piper_skills.meet_person import MeetPerson, is_forget_request
from piper_vision.client import VisionClient

ENGAGED_TIMEOUT_SECONDS = float(CONFIG["assistant"]["engaged_timeout_seconds"])
SLEEP_FACE_S = 15.0                   # someone calls her while she sleeps: her sleeping face this long
running = True


head = HeadClient()        # the link to piper-watch's mouth (silently does nothing if it isn't there)
expression = Expression(head)   # the mouth OLED: expression + status symbol (piper_head/expression.py)
research = ResearchHold()  # holds research on piper-mind while someone talks to Piper
people = PeopleClient()    # what Piper knows about people (kept on piper-mind)
conversation = ConversationLog()   # this visit's conversation, sent to piper-mind when it ends


def set_status(state: AgentState, status: str, mood: str = "neutral"):
    """Change the assistant's state and show it on the mouth."""
    state["status"] = status
    expression.assistant(status, mood)
    if status == "IDLE":
        research.release()                  # the conversation is over: research carries on
        payload = conversation.finish()     # ... and goes to piper-mind, with a summary for next time
        if payload:
            threading.Thread(target=finish_visit, args=(payload, people, research), daemon=True).start()


def make_speaker():
    """The TTS engine named by audio.tts_engine: "kokoro" (GPU) or "piper" (CPU).
    (main() used to build a PiperSpeaker regardless, so Kokoro was never used.)"""
    engine = CONFIG["audio"]["tts_engine"].lower()
    if engine == "kokoro":
        from piper_audio.kokoro_speaker import KokoroSpeaker
        return KokoroSpeaker()
    from piper_audio.speaker import PiperSpeaker
    return PiperSpeaker()


def keyboard_monitor(journal: ActivityJournal):
    """Background thread watching for 'q' or 'exit' on stdin."""
    global running
    print("\n[Controls] Type 'q' and press [Enter] to exit cleanly.\n")
    while running:
        if select.select([sys.stdin], [], [], 0.5)[0]:
            line = sys.stdin.readline().strip().lower()
            if line in ("q", "quit", "exit"):
                print("\n[System] Exit signal received from keyboard.")
                journal.log("SHUTDOWN", "Operator requested exit via keyboard CLI.")
                running = False
                break

def quiet_requested(argv: list[str]) -> bool:
    return any(a.lower() in ("--quiet", "/quiet", "-q") for a in argv)


def verbose_requested(argv: list[str]) -> bool:
    return any(a.lower() in ("--verbose", "/verbose", "-v") for a in argv)


def run_quiet():
    """Do not disturb: no microphone, no speech - wait for 'q' (research runs separately)."""
    global running
    journal = ActivityJournal()
    expression.assistant("IDLE")
    expression.start()
    print("--- Piper Assistant: QUIET mode (not listening, not speaking) ---")
    version = code_version()
    print(f"[Version] {version}")
    journal.log("SYSTEM", "Piper started in quiet mode.", f"Microphone closed; no speech. Code: {version}")
    threading.Thread(target=keyboard_monitor, args=(journal,), daemon=True).start()
    try:
        while running:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    journal.log("SYSTEM", "Piper assistant (quiet mode) terminated.")
    print("--- Shutting Down Piper Assistant ---")


def main():
    global running
    if quiet_requested(sys.argv[1:]):
        run_quiet()
        return
    print("--- Starting Piper Assistant ---")
    version = code_version()
    print(f"[Version] {version}")
    speaker = make_speaker()

    def talk(state: AgentState, text: str, mood: str = "neutral"):
        """Say `text`. The mouth shows "thinking" while the voice is synthesized and starts talking when the
        sound starts (synthesis takes a moment, longer for long replies)."""
        vision.transcript("Piper", text, role="piper")         # the preview page's running dialog
        conversation.add("Piper", text, "piper")
        if state["status"] != "IDLE":                 # (the startup greeting: stay dark until the sound starts)
            set_status(state, "PROCESSING")
        speaker.speak(text, on_start=lambda: set_status(state, "SPEAKING", mood))

    listener = PiperListener(verbose=verbose_requested(sys.argv[1:]))
    quick_responder = QuickResponder()
    supervisor = PiperSupervisor()
    # her own lines need the chat model: not while research has the GPU (a held research has let go of it)
    supervisor.compose_ready = lambda: research.held or not research.active()
    journal = ActivityJournal()
    journal.log("SYSTEM", "Piper started.", f"Code: {version}")

    state: AgentState = create_initial_state()
    set_status(state, "IDLE")
    expression.start()

    # Who is Piper talking to? With vision, whoever she recognises (and she won't help anyone
    # she doesn't know by name - piper_skills/meet_person.py). Without it, the old default.
    vision = VisionClient()
    active_user = None
    journal.who = lambda: active_user if state["status"] != "IDLE" else None
    KEEP_TALK_S = 60 * float(CONFIG["assistant"]["keep_talk_minutes"])
    quiet = False                         # "Piper, please go quiet" until "Piper, I have a question"

    def asleep_now() -> bool:
        """Her nightly sleep on piper-mind (do not disturb). Only between conversations: one going on carries on."""
        return state["status"] == "IDLE" and research.asleep()

    def line(situation: str, fallback: str, must_include: str | None = None, no_question: bool = False) -> str:
        """What she says in this moment, in her own words (the fallback if the model can't word it in time)."""
        return supervisor.compose(situation, fallback, user=active_user, history=state["messages"],
                                  must_include=must_include, no_question=no_question)

    # everything Piper hears goes to the preview page's dialog, under the name of whoever is in view
    def heard_by_name() -> str:
        p = vision.who()
        return p["who"] if p["present"] and p["who"] else (active_user or "Someone")

    def visit_starts(who: str | None):
        """Someone starts talking to her: only their own recent messages stay in the conversation."""
        start_visit(state, who, time.time() - state["last_interaction_time"], KEEP_TALK_S)

    def forget_traces(name: str):
        """After "forget me": what this machine still holds of `name` (piper-mind has deleted its part)."""
        conversation.drop(name)                        # or this visit would be sent, and teach her them again
        state["messages"], state["messages_with"] = [], None
        supervisor.recent.clear()
        journal.forget(name)
        if not vision.forget_dialog(name):
            print(f"[People] Couldn't clear {name} from the dialog page (vision isn't running)")

    def logged(listen):
        def wrapper(*a, **k):
            text = listen(*a, **k)
            if text and not quiet and not asleep_now():     # quiet or asleep: nothing she hears is kept
                who = heard_by_name()
                vision.transcript(who, text, role="person")
                conversation.add(who, text)
            return text
        return wrapper

    listener.listen_for_wake_word_and_command = logged(listener.listen_for_wake_word_and_command)
    listener.listen_command_window = logged(listener.listen_command_window)

    def say(text: str, mood: str = "neutral"):
        print(f"[Piper]: {text}")
        talk(state, text, mood)
        set_status(state, "ENGAGED", mood)
        state["timeout_s"] = None               # a real exchange: the normal listening window again

    def hear() -> str:
        text = listener.listen_command_window()
        text = listener._strip_wake_word(text) if text else ""
        if text:
            print(f"[User]: {text}")
        return text

    skill_ctx = Context(say=say, hear=hear, vision=vision, log=journal.log,
                        compose=lambda situation, fallback, user=None, must_include=None, no_question=False:
                            supervisor.compose(situation, fallback, user=user or active_user,
                                               must_include=must_include, no_question=no_question))
    pcfg = CONFIG["people"]
    gtk = GetToKnow(skill_ctx, people, ask_min_hours=float(pcfg["ask_min_hours"]),
                    enabled=bool(pcfg["enabled"] and pcfg["ask_question"]), on_asked=conversation.note_question,
                    followups=(int(pcfg.get("followups_min", 1)), int(pcfg.get("followups_max", 4))))
    meet = MeetPerson(skill_ctx,
                      welcome_back_s=60 * float(CONFIG["assistant"]["welcome_back_minutes"]),
                      required=bool(CONFIG["assistant"]["require_known_person"]),
                      people=people, get_to_know=gtk,
                      welcome_aloud=bool(CONFIG["assistant"]["welcome_aloud"]))
    WELCOME_LISTEN_S = 60 * float(CONFIG["assistant"]["welcome_listen_minutes"])
    supervisor.people = people              # what she knows about the person goes in the prompt
    supervisor.self_model = SelfModel(people)   # ... and about herself, with her research brief
    threading.Thread(target=people.flush, daemon=True).start()   # conversations kept while piper-mind was away

    remember = Remember(skill_ctx, people, chat_llm)     # "remember ...", "forget that", "that's wrong, it's ..."
    face_test = FaceTest(expression, say)       # "Piper, smile", "show me your faces", ...
    quantum = QuantumClient.from_config()       # Quantum tools: None until QUANTUM_TOOLS_TOKEN is in .env
    print("[Quantum] tools " + (f"at {quantum.url}" if quantum else "not set up (QUANTUM_TOOLS_TOKEN)"))
    # tool skills, tried in this order: each says whether a sentence is for it, and answers it if so
    tool_skills = [
        BackupSkill(skill_ctx, quantum),        # "when was the last backup?", "back up now"
        RepoSkill(skill_ctx, quantum, CONFIG["quantum_tools"].get("repos_ignore", [])),          # "anything new in my repos?", "did I forget to push anything?"
        FindsSkill(skill_ctx, VaultClient.from_config(),   # "what did the research scan find?", "what else?"
                   ROOT_DIR / CONFIG["research_vault"]["seen_file"]),
    ]

    # Calendar: reminders for its owner when Piper can see them, and the agenda for the model
    cal_cfg = CONFIG["calendar"]
    calendar = CalendarFeed.from_config(cal_cfg).start()
    reminders = Reminders.from_config(calendar, cal_cfg) if calendar.enabled else None
    if calendar.enabled:
        supervisor.agenda = lambda: calendar.agenda_text(days=int(cal_cfg["agenda_days"]),
                                                         max_events=int(cal_cfg["agenda_max_events"]))
    else:
        print("[Calendar] Off (no PIPER_CALENDAR_URLS in .env)")
    last_reminder_check = 0.0

    def owner_in_view() -> bool:
        """The calendar's owner is in front of Piper - or vision can't tell (then just say it)."""
        if not cal_cfg["need_presence"] or not vision.enabled or not vision.connected:
            return True
        p = vision.who()
        return bool(p["present"] and (p["who"] or "").lower() == str(cal_cfg["owner"]).lower())

    def check_reminders():
        """Say any calendar reminders that are due (each once), if the owner is here."""
        nonlocal last_reminder_check
        if reminders is None or quiet or asleep_now() or time.time() - last_reminder_check < 15:
            return
        last_reminder_check = time.time()
        if not owner_in_view():
            return
        due = reminders.due(datetime.now().astimezone())
        if due:
            text = " ".join(due)
            journal.log("CALENDAR", "Reminder", text)
            say(line(f"These calendar reminders are due now: {text} Tell {cal_cfg['owner']} in your own words, "
                     "keeping every event name, day and time exactly as given, then ask if they need anything.",
                     text + " How can I help?"))
            state["last_interaction_time"] = time.time()        # they may answer ("thanks, Piper")

    def pause_research(user_text: str) -> bool:
        """A conversation is starting: hold research on piper-mind and get the chat model loaded.
        If research was running, say so while it pauses ("Research in progress..." on the mouth).
        Returns True if that already answered them (they only wanted Piper's attention)."""
        was_running = research.active()
        if not research.start():
            return False                            # piper-mind not reachable: carry on as before
        if not was_running:                         # nothing to wait for: load the chat model quietly
            threading.Thread(target=research.swap_in_chat_model, daemon=True).start()
            return False
        journal.log("RESEARCH", "Held for a conversation")
        expression.research_notice(True)
        # fixed on purpose: the research model has the GPU, so wording this would take longer than the pause
        say("Sure, give me a second to pause my research.")
        research.wait_ready()
        expression.research_notice(False)
        if just_attention(user_text):
            say(line("You've just paused your research so you can talk. Tell them you're ready and listening.",
                     "OK, I'm ready. How can I help?"), "warm")
            return True
        return False

    def engage(name: str, silent: bool = False):
        """Piper has just greeted / met `name`: listen for them without the wake word. A silent
        welcome back listens for longer (welcome_listen_minutes) - the face shows it, no words."""
        nonlocal active_user
        active_user = name
        visit_starts(name)
        if research.start():                        # she'll likely be asked something: hold research
            threading.Thread(target=research.swap_in_chat_model, daemon=True).start()
        set_status(state, "ENGAGED")
        expression.show(mode="smile", seconds=3.0)  # glad to see a known face
        state["last_interaction_time"] = time.time()
        state["timeout_s"] = WELCOME_LISTEN_S if silent else None
        if silent:
            journal.log("PERSON", f"Silent welcome back {name}", f"listening {WELCOME_LISTEN_S:g}s")

    journal.log("SYSTEM", "Piper assistant runtime initialized.", f"Inactivity timeout: {ENGAGED_TIMEOUT_SECONDS:g}s | Memory window: {CONFIG['assistant']['max_conversation_turns']} turns | TTS: {CONFIG['audio']['tts_engine']}")

    kb_thread = threading.Thread(target=keyboard_monitor, args=(journal,), daemon=True)
    kb_thread.start()

    # the greeting moves the mouth too (it bypassed set_status, so the mouth stayed dark); then back
    # to IDLE (dark), since nobody is talking to her yet
    talk(state, line("You've just started up and are ready to listen. Say so in a few words - nobody in "
                     "particular is in front of you.", "Piper assistant is online and ready."), "warm")
    set_status(state, "IDLE")
    first_turn = False                          # the first thing said after the wake word
    farewell_said = False                       # a voice "shut down" already said goodbye

    while running:
        try:
            # 1. Inactivity timeout check
            now = time.time()
            timeout_s = state.get("timeout_s") or ENGAGED_TIMEOUT_SECONDS    # longer after a silent welcome
            if state["status"] == "ENGAGED" and (now - state["last_interaction_time"] > timeout_s):
                print(f"\n[State Transition] ENGAGED -> IDLE ({timeout_s:g}s inactivity reached)")
                journal.log("STATE", "ENGAGED -> IDLE", f"Inactivity window exceeded ({timeout_s:g}s).")
                state["timeout_s"] = None
                set_status(state, "IDLE")

            # 1b. Calendar reminders (between turns; only when the owner is in view)
            if state["status"] in ("IDLE", "ENGAGED"):
                check_reminders()

            # 2. State-dependent listening strategy
            if state["status"] == "IDLE" and asleep_now():
                # her sleep (sleep.py on piper-mind): do not disturb - nobody is answered, greeted or reminded
                if listener.listen_for_wake_word_and_command():
                    expression.sleep(SLEEP_FACE_S)         # asleep, not broken: the sleeping face for a moment
                    journal.log("STATE", "Asleep", "Someone called her during her sleep; not answered.")
                continue

            if state["status"] == "IDLE" and quiet:
                # quiet: only "Piper, I have a question" (or "wake up", ...) is heard
                raw_text = listener.listen_for_wake_word_and_command()
                if not raw_text or not is_return(raw_text):
                    continue
                quiet = False
                print("\n[State Transition] QUIET -> ENGAGED")
                journal.log("STATE", "QUIET -> ENGAGED", f"'{raw_text}'")
                set_status(state, "ENGAGED")
                visit_starts(heard_by_name())
                state["last_interaction_time"] = time.time()
                pause_research("")
                say(line("You'd been asked to stay quiet, and now someone says they have a question. Tell them "
                         "you're back and listening.", "I'm here. What's your question?"), "warm")
                state["last_interaction_time"] = time.time()
                continue

            if state["status"] == "IDLE":
                # someone new in view, or someone back? (meets / welcomes them - no wake word)
                name = meet.on_idle()
                if name:
                    engage(name, silent=meet.silent_welcome)
                    user_text = gtk.take_pending()          # asked her question, they asked one back
                    if not user_text:
                        continue
                else:
                    raw_text = listener.listen_for_wake_word_and_command()
                    if not raw_text:
                        continue

                    print("\n[State Transition] IDLE -> ENGAGED (Wake word detected)")
                    journal.log("STATE", "IDLE -> ENGAGED", f"Wake-word triggered with: '{raw_text}'")
                    # (no chime: the mouth's listening symbol shows she heard her name)
                    set_status(state, "ENGAGED")
                    visit_starts(heard_by_name())
                    first_turn = True                  # the gate below may know better who it is
                    state["last_interaction_time"] = time.time()

                    # Strip wake phrase to isolate actual command if spoken together
                    user_text = listener._strip_wake_word(raw_text)
                    if not user_text:
                        # Only the wake-word was spoken ("Hi Piper")
                        user_text = raw_text

                    # research on piper-mind pauses for the conversation (and says so if it was running)
                    if pause_research(user_text):
                        state["last_interaction_time"] = time.time()
                        continue
            else:
                print("[Listener] In conversation (listening for follow-up)...")
                user_text = listener.listen_command_window()
                if not user_text:
                    continue
                state["last_interaction_time"] = time.time()

            if not running or not user_text:
                continue

            # only her name ("Piper.", "Hey Piper") - or "can I ask you a question?": no question yet, so
            # don't send it to the model (it guessed: "Paper." -> "you're looking for a paper on a topic");
            # the mouth already shows she's listening
            if just_attention(user_text):
                print(f"\n[User]: {user_text}   (just her attention - listening for the question)")
                rest = listener._strip_wake_word(user_text)
                if rest:                                    # "can I ask you a question?", "good evening"
                    say(line(f'They want your attention ("{rest}") and are about to ask you something. Let them '
                             "know you're listening, in a few words - don't answer anything yet.",
                             "Sure, go ahead." if re.search(r"question|minute|second|moment", rest, re.I)
                             else "Yes?"), "warm")
                state["last_interaction_time"] = time.time()
                continue

            print(f"\n[User]: {user_text}")

            # 2a. "Piper, please go quiet": anyone may ask
            if is_go_quiet(user_text):
                say(line('You\'ve been asked to go quiet. Agree briefly, and tell them that to bring you back they '
                         'just say exactly: "Piper, I have a question".',
                         "Okay, I'll be quiet. Just say: Piper, I have a question.",
                         must_include="Piper, I have a question"), "neutral")
                quiet = True
                journal.log("STATE", "-> QUIET", f"'{user_text}'")
                print("[State Transition] -> QUIET (asked to go quiet)")
                set_status(state, "IDLE")
                expression.sleep()                 # the sleep mouth, then the dark screen
                continue

            # 2b. Only people Piper knows by name get an answer
            go_ahead, name = meet.gate(user_text)
            if name:
                active_user = name
                if first_turn:
                    visit_starts(name)
                state["messages_with"] = name
            first_turn = False
            if not go_ahead:
                pending = gtk.take_pending() if name else None   # met them; they answered her question with one
                if name:
                    engage(name)
                else:
                    set_status(state, "IDLE")
                if not pending:
                    continue
                user_text = pending
                print(f"\n[User]: {user_text}")
            if meet.handle_command(user_text, active_user):
                if is_forget_request(user_text):
                    forgotten, active_user = active_user, None
                    if forgotten:
                        forget_traces(forgotten)
                    set_status(state, "IDLE")
                else:
                    set_status(state, "ENGAGED")
                state["last_interaction_time"] = time.time()
                continue

            # 2c. Her memory ("remember ...", "forget that", "that's wrong, it's ..."): done now, not overnight. The
            #     request stays out of the visit's conversation: the note is the record, and forgotten is forgotten
            memory = wants_memory(user_text)
            who = active_user or ("Steve" if not meet.active() else None)
            if memory and who and people.on:
                start = conversation.last_request()
                recent = [(who if isinstance(m, HumanMessage) else "Piper", str(m.content)) for m in state["messages"]]
                set_status(state, "PROCESSING")
                if remember.handle(user_text, who, recent):
                    conversation.cut(start)
                    if memory[0].startswith("forget"):
                        state["messages"] = []                 # or she'd still know it from these
                    else:
                        append_and_truncate_message(state, HumanMessage(content=user_text))
                        append_and_truncate_message(state, AIMessage(content=remember.said))
                    set_status(state, "ENGAGED")
                    state["last_interaction_time"] = time.time()
                    continue

            # 2d. Mouth test phrases ("Piper, smile", "test happy talk", "go to sleep", ...)
            face_action = face_test.handle(user_text)
            if face_action:
                journal.log("FACE_TEST", f"'{user_text}'", face_action)
                if face_action == "sleep":
                    set_status(state, "IDLE")          # ends the conversation; the sleep mouth shows
                    print("[State Transition] ENGAGED -> IDLE (asked to sleep)")
                else:
                    state["last_interaction_time"] = time.time()
                continue

            append_and_truncate_message(state, HumanMessage(content=user_text))

            # 2e. Tool skills: backups, repos, research finds (through Quantum tools and the vault dashboard)
            tool = next((t for t in tool_skills if t.wants(user_text)), None)
            if tool is not None:
                set_status(state, "PROCESSING")
                tool_reply = tool.handle(user_text, active_user)
                append_and_truncate_message(state, AIMessage(content=tool_reply or ""))
                set_status(state, "ENGAGED")
                state["last_interaction_time"] = time.time()
                continue

            # 3. Intents that change what happens next (goodbye, nothing, shut down, status): the router
            #    spots them, she words the reply herself
            intent = quick_responder.match(user_text)
            if intent:
                set_status(state, "PROCESSING")
                quick_reply = line(intent.situation, intent.fallback, no_question=intent.no_question)
                print(f"[Piper ({intent.kind})]: {quick_reply}")
                journal.log("INTENT_LOCAL", f"Matched '{user_text}' ({intent.kind})", f"Replied: '{quick_reply}'")

                warm = intent.kind in QuickResponder.WARM_KINDS
                talk(state, quick_reply, "warm" if warm else "neutral")
                append_and_truncate_message(state, AIMessage(content=quick_reply))

                if intent.kind in QuickResponder.ENDING_KINDS:
                    set_status(state, "IDLE")             # goodbye, and "nothing right now"
                    journal.log("STATE", "ENGAGED -> IDLE", "User issued dismissal.")
                    print("[State Transition] ENGAGED -> IDLE (Dismissed)")
                elif intent.kind == "shutdown":
                    journal.log("SHUTDOWN", "Voice shutdown issued.")
                    farewell_said = True
                    running = False
                    break
                else:
                    set_status(state, "ENGAGED")
                    state["last_interaction_time"] = time.time()
                continue

            # 3b. "Piper, think carefully: ..." -> the research model, thinking (slower, better reasoned)
            deep_q = deep_think.question(user_text)
            if deep_q:
                say(line("They asked you to think carefully about their question. Tell them briefly you'll think "
                         "it over - it takes a little while. Don't answer it yet.",
                         "Let me think about that carefully."))
                set_status(state, "PROCESSING")
                journal.log("INTENT_DEEP", f"Thinking carefully about '{deep_q}'")
                t_deep = time.time()
                deep_reply = deep_think.answer(deep_q, state["messages"][:-1],
                                               supervisor.context_prompt(
                                                   active_user or ("Steve" if not meet.active() else None), deep_q))
                if deep_reply:
                    print(f"[Piper (Deep, {time.time() - t_deep:.1f} s)]: {deep_reply}")
                    journal.log("REPLY_DEEP", f"Generated: '{deep_reply}'")
                    talk(state, deep_reply)
                    append_and_truncate_message(state, AIMessage(content=deep_reply))
                    set_status(state, "ENGAGED")
                    state["last_interaction_time"] = time.time()
                    continue
                user_text = deep_q                     # the research model isn't there: ask as usual

            # 4. LangGraph Supervisor (Remote Ollama)
            set_status(state, "PROCESSING")
            print(f"[Piper (Supervisor Processing)]: Escalating '{user_text}'...")
            journal.log("INTENT_LLM", f"Escalated prompt to Ollama: '{user_text}'")

            brain_state: PiperBrainState = {
                "mode": "ENGAGED",
                "active_user": active_user or ("Steve" if not meet.active() else None),
                "input_text": user_text,
                "output_text": None,
                "user_context": "",
                "messages": state["messages"],
                "introspection_topic": None,
                "introspection_result": None
            }

            t_llm = time.time()
            result = supervisor.process(brain_state)
            state["messages"] = result.get("messages", state["messages"])

            if result.get("nonverbal") == "smile":          # "you too!" - nothing to add: just a smile
                print(f"[Piper (smiles, {time.time() - t_llm:.1f} s)]")
                journal.log("REPLY_LLM", "Smiled (no words)")
                vision.transcript("Piper", "(smiles)", role="piper")
                conversation.add("Piper", "(smiles)", "piper")
                set_status(state, "ENGAGED", "warm")
                expression.show(mode="smile", seconds=3.0)
                state["last_interaction_time"] = time.time()
                continue

            reply_text = result.get("output_text") or "I processed your request."
            llm_failed = bool(result.get("error"))

            print(f"[Piper (LLM Reply, {time.time() - t_llm:.1f} s)]: {reply_text}")
            journal.log("REPLY_LLM", f"Generated: '{reply_text}'")

            talk(state, reply_text, "concerned" if llm_failed else "neutral")

            set_status(state, "ENGAGED")
            if llm_failed:
                expression.confused()                       # ??? for a few seconds after saying so
            state["last_interaction_time"] = time.time()

        except KeyboardInterrupt:
            journal.log("SHUTDOWN", "SIGINT caught.")
            running = False
            break

    print("--- Shutting Down Piper Assistant ---")
    journal.log("SYSTEM", "Piper assistant terminated.")
    research.release()
    people.send_visit(conversation.finish())    # stopped mid-visit: keep it (its summary is written overnight)
    if not farewell_said:                       # stopped from the keyboard: say goodbye once
        speaker.speak(line("You are being shut down right now - powering OFF, not starting up. Say a short "
                           "goodbye - no question.", "Goodbye.", no_question=True))
    sys.exit(0)

if __name__ == "__main__":
    main()