"""
Piper Supervisor: Voice-Driven Autonomous State Machine with Dynamic Context and Remote Ollama.

Version 1.8.0 - created before 2026-11-24 (see git history), last modified 2026-12-16
History:
    1.8.0  2026-12-16  Notes (what they asked her to remember) are in WHAT YOU KNOW ABOUT; when there are more than fit, or
                       private ones, those that match the question are looked up.
    1.7.0  2026-12-15  Visit summaries in WHAT YOU KNOW ABOUT: earlier today, the last visits, what she said herself and
                       what was left open (known_person_text). llm.num_ctx is set here, not left to the Ollama server.
                       context_prompt(user): the same context for "think carefully" (deep_think).
    1.6.1  2026-12-12  compose(): the situation is the last message she reads (it sat at the end of the system
                       prompt, and "q" got "I'm just powering up - how can I assist you?"); no_question=True
                       rejects a line that asks something (goodbyes, shutting down) - the fallback is said.
    1.6.0  2026-12-12  A smile instead of words: to a pleasantry that closes the exchange ("you too!", "thanks"),
                       she may reply "(smile)" - nonverbal "smile", no words; main.py shows the smile. Only for a
                       short remark with no question or request (allows_silence); otherwise she answers in words.
    1.5.0  2026-12-12  compose(): Piper words her own short lines (greetings, goodbyes, "I'm listening", the
                       skills' lines) from the same context as her replies, warmer temperature, avoiding her
                       recent lines; the old canned line is only the fallback (LLM down, slow, or not loaded).
                       The goodbye check needs the whole utterance to be a goodbye: "tell me about exit polls"
                       or "how do you say bye in French?" were answered "Goodbye Steve. Standing by."
    1.4.1  2026-12-01  The person's profile is labelled as theirs, not her research: asked what she'd been researching,
                       she presented Steve's profile's focus areas ("geometric interpretability") as her own.
    1.4.0  2026-12-01  ABOUT YOURSELF (self.self_model, a SelfModel set by main.py): her body, models, schedule,
                       what Steve told her about herself, and the brief of her own research.
    1.3.0  2026-12-01  What Piper knows about the person she's talking to (self.people, a PeopleClient set by
                       main.py: piper-mind's portrait, facts, interests, last talk) goes in the context, after
                       the hand-written profile - with a rule to use it naturally and never invent more.
    1.2.0  2026-11-29  Calendar: the owner's agenda (self.agenda, set by main.py) goes in the context, with
                       a rule never to invent events.
    1.1.0  2026-11-24  Thinking mode off for qwen3 (llm.think); any <think> block is removed before speaking.
    1.0.0  -           earlier work, unversioned (git history)
"""

import os
import sys
import threading
import time
from collections import deque
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from pathlib import Path

# Ensure src/ directory is on sys.path for direct script execution
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from typing import TypedDict, Optional, Literal, List, Dict, Any
import re
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, END

from piper_brain.config import CONFIG
from piper_brain.tools import get_current_datetime_str, get_local_weather

# Workspace path resolution
WORKSPACE_DIR = Path(__file__).resolve().parents[2]
PROFILES_DIR = WORKSPACE_DIR / "profiles"
JOURNAL_FILE = WORKSPACE_DIR / "daily_journal.md"
SYSTEM_DNA_FILE = WORKSPACE_DIR / "system_dna.md"

WAKE_PATTERNS = [r"\bhi\s+piper\b", r"\bhey\s+piper\b", r"\bhello\s+piper\b", r"\bpaper\b"]
# The whole utterance must be a goodbye ("Goodbye, Piper.", "OK bye", "shut down") - these used to match
# anywhere, so "tell me about exit polls" ended the conversation
DISMISS_RE = re.compile(r"(?:ok(?:ay)?\s+|alright\s+|well\s+)?(?:good ?bye|bye(?: bye)?|see you(?: later)?|see ya|"
                        r"good night|shut down|exit|stop listening)(?:\s+(?:piper|paper))?(?:\s+(?:now|then|for now))?")


def is_dismissal(text: str) -> bool:
    return bool(DISMISS_RE.fullmatch(" ".join(re.sub(r"[^a-z\s]", " ", (text or "").lower()).split())))


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", (text or "").lower()).split())


# compose() runs the model here, so a slow call can be abandoned (the canned line is said instead)
_COMPOSE_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="compose")


class PiperBrainState(TypedDict):
    mode: Literal["ALONE", "ENGAGED"]
    active_user: Optional[str]
    input_text: Optional[str]
    output_text: Optional[str]
    user_context: str
    messages: List[BaseMessage]
    introspection_topic: Optional[str]
    introspection_result: Optional[str]
    error: bool                     # set when the LLM couldn't be reached
    nonverbal: Optional[str]        # "smile": she answers with her face, no words (output_text "")


def load_system_prompt() -> str:
    """Loads identity parameters from system_dna.md with voice constraints."""
    base_dna = SYSTEM_DNA_FILE.read_text(encoding="utf-8") if SYSTEM_DNA_FILE.exists() else "You are Piper, an authentic and concise embedded assistant."
    voice_rules = (
        "\n\nVOICE RULES:\n"
        "1. Keep spoken responses concise, natural, and direct (1 to 2 sentences maximum).\n"
        "2. Strictly avoid markdown headers, asterisks, bullet points, numbered lists, and code blocks.\n"
        "3. Address the interlocutor directly without meta-announcements.\n"
        "4. You don't have to have the last word. When their message is only a pleasantry that closes the "
        "exchange (\"you too!\", \"thanks\", \"cool\", \"sounds good\") and you have nothing worth adding, "
        "reply with exactly (smile) and nothing else: you'll just smile at them. Never do this for a question "
        "or a request."
    )
    return base_dna + voice_rules


_LIST_MARK = re.compile(r"^\s*(?:[-*\u2022]+|\d+[.)]|#+)\s*", re.MULTILINE)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|(?<=[.!?][\"')\]])\s+")


_SMILE = re.compile(r"^\W*(?:\(|\[|\*)?\s*smiles?\s*(?:\)|\]|\*)?\W*$", re.IGNORECASE)
_REQUEST_START = re.compile(
    r"^(?:what|whats|who|why|how|when|where|which|is|are|was|were|do|does|did|can|could|would|will|should|"
    r"tell|show|give|play|set|remind|turn|please|help|explain|find|check|let's|lets)\b")
# ... or anywhere in it ("thanks, can you remind me at five")
_REQUEST_ANYWHERE = re.compile(
    r"\b(?:can you|could you|would you|will you|tell me|remind|please|help me|explain|what|whats|why|how|"
    r"when|where|who|which)\b")


def is_smile(text: str) -> bool:
    """The model chose to answer with a smile, no words."""
    return bool(_SMILE.match((text or "").strip()))


def allows_silence(text: str, max_words: int = 8) -> bool:
    """May she answer this with only a smile? A short remark - no question, no request."""
    t = (text or "").strip().lower()
    words = re.findall(r"[a-z0-9']+", t)
    joined = " ".join(words)
    return (0 < len(words) <= max_words and "?" not in t and not _REQUEST_START.match(joined)
            and not _REQUEST_ANYWHERE.search(joined))


_THINK = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL | re.IGNORECASE)


def spoken_reply(text: str, max_sentences: int = 3) -> str:
    """What Piper says aloud: no thinking, no markdown, no list numbering, one paragraph, and at most
    `max_sentences` complete sentences (a reply cut off by the token cap loses its unfinished end)."""
    t = _THINK.sub("", text or "")                     # a thinking model's <think>...</think>, if it leaks
    t = _LIST_MARK.sub("", t).replace("*", "").replace("#", "")
    t = " ".join(t.split())
    sentences = [s for s in _SENTENCE_END.split(t) if s.strip()]
    if not sentences:
        return t
    kept = sentences[:max_sentences]
    if len(kept) > 1 and not re.search(r"[.!?][\"')\]]*$", kept[-1]):
        kept = kept[:-1]                               # drop a sentence the token cap cut off
    return " ".join(kept).strip()


def _ago(iso: str, now: datetime | None = None) -> str:
    """When something was, as people say it, by the local calendar: "earlier today, 9:40 AM", "yesterday"."""
    try:
        t = datetime.fromisoformat(iso).astimezone()
    except (TypeError, ValueError):
        return "recently"
    days = ((now or datetime.now()).astimezone().date() - t.date()).days
    clock = t.strftime("%I:%M %p").lstrip("0")
    return f"earlier today, {clock}" if days <= 0 else f"yesterday, {clock}" if days == 1 else f"{days} days ago"


def visit_lines(visits: list[dict], now: datetime | None = None, today_max: int = 4, before_max: int = 2) -> list[str]:
    """Her earlier visits with someone, oldest first: up to `today_max` from today and `before_max` from before.
    `visits` is newest first, as piper-mind sends them."""
    today, before = [], []
    for v in visits or []:
        when = _ago(v.get("when"), now)
        (today if when.startswith("earlier today") else before).append((when, v))
    lines = []
    for when, v in reversed(today[:today_max] + before[:before_max]):
        others = f" (with {', '.join(v['with'])} too)" if v.get("with") else ""
        lines.append(f"- {when[0].upper()}{when[1:]}{others}: {v['summary']}"
                     + (f" What you said yourself: {v['piper_said']}" if v.get("piper_said") else ""))
        if v.get("open"):
            lines.append("  Left open then (it may be settled by now): " + "; ".join(v["open"]))
    return lines


def known_person_text(name: str, ctx: dict) -> str:
    """The prompt block for what Piper knows about `name` (from PeopleClient.context), or ""."""
    if not ctx:
        return ""
    lines = []
    if ctx.get("portrait"):
        lines.append(f"- In short: {ctx['portrait']}")
    for f in ctx.get("facts") or []:
        lines.append(f"- {f}")
    if ctx.get("often_asks_about"):
        lines.append("- Often asks you about: " + "; ".join(ctx["often_asks_about"]))
    for n in ctx.get("notes") or []:
        lines.append(f"- They asked you to remember ({_ago(n.get('created_at'))}): {n['text']}")
    lines += visit_lines(ctx.get("recent_visits"))
    last = ctx.get("last_talk")                # a visit without a summary (yet)
    if last and last.get("they_said"):
        lines.append(f"- The last time you talked ({_ago(last.get('when'))}) they said: "
                     + " / ".join(f'"{t[:160]}"' for t in last["they_said"][:3]))
    if not lines:
        return ""
    return (f"\n\nWHAT YOU KNOW ABOUT {name.upper()} (learned from your own conversations):\n" + "\n".join(lines)
            + "\nUse this naturally when it helps - a follow-up, a fitting example - never recite it as a list. "
              "Only what is listed here is known; never claim to remember anything else about them.")


class PiperSupervisor:
    def __init__(self):
        llm_cfg = CONFIG["llm"]
        print(f"[Supervisor] Connecting to ChatOllama ({llm_cfg['model']}) at {llm_cfg['base_url']}...")
        self.llm = self._make_llm(llm_cfg, llm_cfg.get("temperature", 0.4), llm_cfg.get("reply_max_tokens", 160))
        # her own short lines: the same model (no reload), a warmer temperature so they don't repeat
        self.social_llm = self._make_llm(llm_cfg, llm_cfg.get("social_temperature", 0.8),
                                         llm_cfg.get("compose_max_tokens", 80))
        self.compose_timeout_s = float(llm_cfg.get("compose_timeout_s", 6.0))
        self.compose_ready = None             # () -> bool: is the chat model free to use? (main.py sets it;
                                              #   while research holds the GPU, compose() uses the fallback)
        self.recent = deque(maxlen=8)         # her last few composed lines, so she doesn't repeat herself
        self.max_sentences = llm_cfg.get("reply_max_sentences", 3)
        self.system_prompt = SystemMessage(content=load_system_prompt())
        self.agenda = None                    # () -> the calendar agenda text (main.py sets it), or None
        self.people = None                    # a PeopleClient (main.py sets it): what she knows about people
        self.self_model = None                # a SelfModel (main.py sets it): what she knows about herself
        self.agenda_owner = str(CONFIG.get("calendar", {}).get("owner", "") or "")
        # build the graph first: it used to be built at the end of the warm-up, so a question asked
        # while the model was still loading crashed Piper ('PiperSupervisor' has no attribute 'graph')
        self.graph = self._build_graph()
        threading.Thread(target=self._warm_up, daemon=True).start()

    @staticmethod
    def _make_llm(llm_cfg: dict, temperature: float, num_predict: int):
        kw = dict(
            model=llm_cfg["model"],
            temperature=temperature,
            base_url=llm_cfg["base_url"],
            keep_alive=llm_cfg.get("keep_alive", "2h"),   # Ollama unloads idle models after 5 min,
                                                          #   and reloading took ~80 s on the PC
            num_ctx=int(llm_cfg.get("num_ctx", 8192)),    # the same everywhere, or Ollama reloads the model
            num_predict=num_predict,                      # spoken replies stay short (and fast)
        )
        try:                                              # qwen3 thinks by default: off for conversation
            return ChatOllama(**kw, reasoning=bool(llm_cfg.get("think", False)))
        except Exception:                                 # an older langchain-ollama without `reasoning`
            print("[Supervisor] langchain-ollama can't turn thinking off - upgrade it (pip install -U langchain-ollama)")
            return ChatOllama(**kw)

    def _warm_up(self):
        """Load the model on the Ollama server in the background, so the first question after
        start-up doesn't wait for it."""
        t0 = time.time()
        try:
            self.llm.invoke([HumanMessage(content="Reply with OK.")])
            print(f"[Supervisor] Model warm ({time.time() - t0:.1f} s)")
        except Exception as e:
            print(f"[Supervisor] Warm-up failed (is Ollama reachable?): {e}")

    def evaluate_audio_event_node(self, state: PiperBrainState) -> PiperBrainState:
        text = (state.get("input_text") or "").strip()
        current_mode = state.get("mode", "ALONE")

        if current_mode == "ENGAGED" and is_dismissal(text):
            user = state.get("active_user")
            state["mode"] = "ALONE"
            state["output_text"] = self.compose(
                "They're saying goodbye and the conversation ends here. Say goodbye briefly - no question.",
                f"Goodbye {user or ''}. Standing by.".replace("  ", " "), user=user, history=state.get("messages"))
            state["active_user"] = None
            state["user_context"] = ""
            return state

        if current_mode == "ALONE":
            if any(re.search(p, text, re.IGNORECASE) for p in WAKE_PATTERNS):
                state["mode"] = "ENGAGED"
                cleaned = re.sub(r"^(hey|hi|hello)?\s*(piper|paper)[,\.\?!]*\s*", "", text, flags=re.IGNORECASE).strip()
                state["input_text"] = cleaned
            else:
                state["mode"] = "ALONE"
                state["output_text"] = None

        return state

    def resolve_user_node(self, state: PiperBrainState) -> PiperBrainState:
        text = (state.get("input_text") or "").strip()
        
        match = re.search(r"(?:i am|my name is|this is)\s+([A-Za-z]+)", text, re.IGNORECASE)
        if match:
            state["active_user"] = match.group(1).capitalize()

        state["user_context"] = self._profile(state.get("active_user"))
        return state

    @staticmethod
    def _profile(user) -> str:
        """The hand-written profile for `user` (profiles/<name>.md), or a one-line stand-in."""
        if not user:
            return ""
        profile_path = PROFILES_DIR / f"{user.lower()}.md"
        if profile_path.exists():
            return profile_path.read_text(encoding="utf-8")
        return f"Collaborator: {user}"

    def execute_engaged_node(self, state: PiperBrainState) -> PiperBrainState:
        text = (state.get("input_text") or "").strip()
        if "messages" not in state or state["messages"] is None:
            state["messages"] = []

        if not text:
            state["output_text"] = "I'm listening."
            return state

        # main.py has usually added this turn already: adding it twice made the model see every question
        # repeated ("you're testing my loop-breaking skills")
        last = state["messages"][-1] if state["messages"] else None
        if not (isinstance(last, HumanMessage) and last.content == text):
            state["messages"].append(HumanMessage(content=text))

        context_prompt = self._context_prompt(state.get("active_user"), state.get("user_context"),
                                              state.get("input_text") or "")

        max_turns = CONFIG["assistant"].get("max_conversation_turns", 8)
        history_window = state["messages"][-max_turns:]
        payload = [SystemMessage(content=context_prompt)] + history_window

        try:
            response = self.llm.invoke(payload)
            if is_smile(response.content):
                if allows_silence(text):                  # "you too!": a smile is the whole answer
                    state["output_text"] = ""
                    state["nonverbal"] = "smile"
                    state["messages"].append(AIMessage(content="(smile)"))
                    state["messages"] = state["messages"][-max_turns:]
                    return state
                # a question or a request deserves words: ask once more
                payload = [SystemMessage(content=context_prompt + "\n\nAnswer this one in words.")] + history_window
                response = self.llm.invoke(payload)
            clean_reply = spoken_reply(response.content, self.max_sentences)
            if is_smile(clean_reply):
                clean_reply = ""
            state["output_text"] = clean_reply
            state["messages"].append(AIMessage(content=clean_reply))
        except Exception as e:
            print(f"[Supervisor Error]: LLM invocation failed: {e}")
            state["output_text"] = "I am having trouble communicating with my neural core."
            state["error"] = True

        state["messages"] = state["messages"][-max_turns:]
        return state

    def context_prompt(self, user, question: str = "") -> str:
        """Everything she knows right now, for a reply to `user` made elsewhere (deep_think)."""
        return self._context_prompt(user, self._profile(user), question)

    def _context_prompt(self, user, user_context: str = "", question: str = "") -> str:
        """The system prompt with everything Piper knows right now: time, weather, the calendar (for its
        owner), the person she's talking to, herself."""
        current_time_str = get_current_datetime_str()
        weather_summary = get_local_weather()          # cached for weather.cache_minutes
        location = CONFIG["weather"]["location"].replace(",", ", ")

        temporal_context = (
            f"\n\nENVIRONMENT CONTEXT:\n"
            f"- Current Date & Time: {current_time_str}\n"
            f"- Location: {location}\n"
            f"- Local Weather: {weather_summary}\n"
        )

        context_prompt = self.system_prompt.content + temporal_context
        agenda = self._agenda_for(user)
        if agenda:
            context_prompt += (
                f"\n\nCALENDAR ({self.agenda_owner}'s Google Calendar, local times):\n{agenda}\n"
                "Answer calendar questions only from this list. Never invent, move or guess events; "
                "if a day isn't listed, say you can only see the next week."
            )
        if user_context:
            who = user or "the person you're talking to"
            context_prompt += (f"\n\nABOUT {who.upper()} - the person you're talking to (THEIR interests and work, "
                               f"never your own research):\n{user_context}")
        if self.self_model is not None:
            try:
                context_prompt += self.self_model.text()
            except Exception as e:                        # never let it stop a reply
                print(f"[Supervisor] Self context failed: {e}")
        if user and self.people is not None:
            try:
                known = self.people.context(user)
                if question and known.get("more_notes"):
                    have = {n["id"] for n in known.get("notes") or []}
                    found = [n for n in self.people.search_notes(user, question) if n["id"] not in have]
                    known = {**known, "notes": found + (known.get("notes") or [])}
                context_prompt += known_person_text(user, known)
            except Exception as e:                        # never let it stop a reply
                print(f"[Supervisor] People context failed: {e}")

        return context_prompt

    # ---- her own short lines -----------------------------------------------------------------------
    def compose(self, situation: str, fallback: str, user=None, history=None, must_include: str | None = None,
                no_question: bool = False) -> str:
        """A short line in Piper's own words for `situation` (what is happening and what she should get
        across), from the same context as her replies. `fallback` is said instead when the model is
        slow, unreachable or busy with research, or when the line leaves out `must_include` (words the
        person needs to hear exactly, e.g. "Piper, I have a question"), or asks a question when
        `no_question` (a goodbye, shutting down). Never raises."""
        text = None
        ready = True
        if self.compose_ready is not None:
            try:
                ready = bool(self.compose_ready())
            except Exception:
                ready = False
        if ready:
            t0 = time.time()
            future = _COMPOSE_POOL.submit(self._compose_now, situation, user, list(history or []))
            try:
                text = future.result(timeout=self.compose_timeout_s)
            except FuturesTimeout:
                print(f"[Supervisor] compose: no line after {self.compose_timeout_s:g} s - using the fallback")
            except Exception as e:
                print(f"[Supervisor] compose failed: {e}")
            else:
                print(f"[Supervisor] composed in {time.time() - t0:.1f} s")
        if text and must_include and _norm(must_include) not in _norm(text):
            print(f"[Supervisor] compose: left out \"{must_include}\" - using the fallback")
            text = None
        if text and no_question and "?" in text:
            print(f"[Supervisor] compose: asked a question where it shouldn't ({text!r}) - using the fallback")
            text = None
        line = text or fallback
        if line:                              # "" = the caller would rather say nothing than a canned line
            self.recent.append(line)
        return line

    def _compose_now(self, situation: str, user, history: list) -> str | None:
        recent = "\n".join(f'- "{r}"' for r in self.recent) or "- (none yet)"
        prompt = (self._context_prompt(user, self._profile(user))
                  + "\n\nWHAT TO SAY NOW (a note from your own runtime - nobody said this to you):\n"
                  + situation
                  + "\nSay it as yourself, in your own words, fitting this moment: one or two short spoken "
                    "sentences, no lists. Don't reuse or start like any of your recent lines:\n" + recent)
        max_turns = CONFIG["assistant"].get("max_conversation_turns", 8)
        msgs = [m for m in history[-max_turns:] if isinstance(m, (HumanMessage, AIMessage))]
        # the situation is the last thing she reads: a note at the end of the system prompt got lost
        # ("q" to shut down was answered "I'm just powering up - how can I assist you today?")
        msgs.append(HumanMessage(content=f"[A note from your own runtime - nobody said this: {situation} "
                                         "Reply with only the words you say aloud.]"))
        response = self.social_llm.invoke([SystemMessage(content=prompt)] + msgs)
        line = spoken_reply(response.content, 2).strip().strip('"').strip()
        return line or None

    def _agenda_for(self, user) -> str:
        """The agenda, but only for the calendar's owner (a visitor doesn't get Steve's appointments)."""
        if self.agenda is None or not user or user.lower() != self.agenda_owner.lower():
            return ""
        try:
            return self.agenda() or ""
        except Exception as e:
            print(f"[Supervisor] Calendar agenda failed: {e}")
            return ""

    def autonomous_introspection_node(self, state: PiperBrainState) -> PiperBrainState:
        topic = "Manifold Curvature Analysis (Residual Layers 8-12)"
        result = "Computed geodesic drift; stable semantic basin verified."
        
        state["introspection_topic"] = topic
        state["introspection_result"] = result
        state["output_text"] = None
        return state

    def _route_mode(self, state: PiperBrainState) -> str:
        if state["mode"] == "ENGAGED":
            return "resolve_user"
        return "introspect"

    def _build_graph(self):
        workflow = StateGraph(PiperBrainState)

        workflow.add_node("eval_audio", self.evaluate_audio_event_node)
        workflow.add_node("resolve_user", self.resolve_user_node)
        workflow.add_node("engaged_exec", self.execute_engaged_node)
        workflow.add_node("introspect", self.autonomous_introspection_node)

        workflow.set_entry_point("eval_audio")

        workflow.add_conditional_edges(
            "eval_audio",
            self._route_mode,
            {
                "resolve_user": "resolve_user",
                "introspect": "introspect"
            }
        )

        workflow.add_edge("resolve_user", "engaged_exec")
        workflow.add_edge("engaged_exec", END)
        workflow.add_edge("introspect", END)

        return workflow.compile()

    def process(self, state: PiperBrainState) -> PiperBrainState:
        return self.graph.invoke(state)


if __name__ == "__main__":
    supervisor = PiperSupervisor()
    initial_state: PiperBrainState = {
        "mode": "ENGAGED",
        "active_user": "Steve",
        "input_text": "What is the date today and how is the weather?",
        "output_text": None,
        "user_context": "",
        "messages": [],
        "introspection_topic": None,
        "introspection_result": None
    }

    result = supervisor.process(initial_state)
    print("\n--- Pipeline Execution Output ---")
    print(f"Mode:   {result['mode']}")
    print(f"Output: {result['output_text']}")