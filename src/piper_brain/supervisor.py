"""
Piper Supervisor: Voice-Driven Autonomous State Machine with Dynamic Context and Remote Ollama.

Version 1.4.1 - created before 2026-11-24 (see git history), last modified 2026-12-01
History:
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
DISMISS_PATTERNS = [r"\bbye\s+piper\b", r"\bgoodbye\s+piper\b", r"\bbye\b", r"\bgoodbye\b", r"\bshut\s+down\b", r"\bexit\b"]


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


def load_system_prompt() -> str:
    """Loads identity parameters from system_dna.md with voice constraints."""
    base_dna = SYSTEM_DNA_FILE.read_text(encoding="utf-8") if SYSTEM_DNA_FILE.exists() else "You are Piper, an authentic and concise embedded assistant."
    voice_rules = (
        "\n\nVOICE RULES:\n"
        "1. Keep spoken responses concise, natural, and direct (1 to 2 sentences maximum).\n"
        "2. Strictly avoid markdown headers, asterisks, bullet points, numbered lists, and code blocks.\n"
        "3. Address the interlocutor directly without meta-announcements."
    )
    return base_dna + voice_rules


_LIST_MARK = re.compile(r"^\s*(?:[-*\u2022]+|\d+[.)]|#+)\s*", re.MULTILINE)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|(?<=[.!?][\"')\]])\s+")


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


def _ago(iso: str) -> str:
    from datetime import datetime, timezone
    try:
        days = (datetime.now(timezone.utc) - datetime.fromisoformat(iso)).total_seconds() / 86400
    except (TypeError, ValueError):
        return "recently"
    return "earlier today" if days < 1 else "yesterday" if days < 2 else f"{int(days)} days ago"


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
    last = ctx.get("last_talk")
    if last and last.get("they_said"):
        lines.append(f"- Last time you talked ({_ago(last.get('when'))}) they said: "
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
        kw = dict(
            model=llm_cfg["model"],
            temperature=llm_cfg.get("temperature", 0.4),
            base_url=llm_cfg["base_url"],
            keep_alive=llm_cfg.get("keep_alive", "2h"),   # Ollama unloads idle models after 5 min,
                                                          #   and reloading took ~80 s on the PC
            num_predict=llm_cfg.get("reply_max_tokens", 160),   # spoken replies stay short (and fast)
        )
        try:                                              # qwen3 thinks by default: off for conversation
            self.llm = ChatOllama(**kw, reasoning=bool(llm_cfg.get("think", False)))
        except Exception:                                 # an older langchain-ollama without `reasoning`
            print("[Supervisor] langchain-ollama can't turn thinking off - upgrade it (pip install -U langchain-ollama)")
            self.llm = ChatOllama(**kw)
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

        if current_mode == "ENGAGED" and any(re.search(p, text, re.IGNORECASE) for p in DISMISS_PATTERNS):
            state["mode"] = "ALONE"
            state["output_text"] = f"Goodbye {state.get('active_user', '')}. Standing by."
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

        user = state.get("active_user")
        if user:
            profile_path = PROFILES_DIR / f"{user.lower()}.md"
            if profile_path.exists():
                state["user_context"] = profile_path.read_text(encoding="utf-8")
            else:
                state["user_context"] = f"Collaborator: {user}"
        else:
            state["user_context"] = ""

        return state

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
        agenda = self._agenda_for(state.get("active_user"))
        if agenda:
            context_prompt += (
                f"\n\nCALENDAR ({self.agenda_owner}'s Google Calendar, local times):\n{agenda}\n"
                "Answer calendar questions only from this list. Never invent, move or guess events; "
                "if a day isn't listed, say you can only see the next week."
            )
        if state.get("user_context"):
            who = state.get("active_user") or "the person you're talking to"
            context_prompt += (f"\n\nABOUT {who.upper()} - the person you're talking to (THEIR interests and work, "
                               f"never your own research):\n{state['user_context']}")
        if self.self_model is not None:
            try:
                context_prompt += self.self_model.text()
            except Exception as e:                        # never let it stop a reply
                print(f"[Supervisor] Self context failed: {e}")
        user = state.get("active_user")
        if user and self.people is not None:
            try:
                context_prompt += known_person_text(user, self.people.context(user))
            except Exception as e:                        # never let it stop a reply
                print(f"[Supervisor] People context failed: {e}")

        max_turns = CONFIG["assistant"].get("max_conversation_turns", 8)
        history_window = state["messages"][-max_turns:]
        payload = [SystemMessage(content=context_prompt)] + history_window

        try:
            response = self.llm.invoke(payload)
            clean_reply = spoken_reply(response.content, self.max_sentences)
            state["output_text"] = clean_reply
            state["messages"].append(AIMessage(content=clean_reply))
        except Exception as e:
            print(f"[Supervisor Error]: LLM invocation failed: {e}")
            state["output_text"] = "I am having trouble communicating with my neural core."
            state["error"] = True

        state["messages"] = state["messages"][-max_turns:]
        return state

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