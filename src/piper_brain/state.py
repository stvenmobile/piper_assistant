"""
Piper Brain: Global Agent State Definition with Conversation Windowing.

Version 1.1.0 - created before 2026-11-24 (see git history), last modified 2026-12-15
History:
    1.1.0  2026-12-15  start_visit(): messages carry into a new visit only for the same person, back soon - the last
                       person's messages used to stay in the prompt for whoever spoke next. First version block here.
"""

from typing import TypedDict, Literal, List
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

from piper_brain.config import CONFIG

StatusType = Literal["IDLE", "ENGAGED", "PROCESSING", "SPEAKING"]

# Messages kept (8 = 4 user turns + 4 replies), from assistant.max_conversation_turns
MAX_CONVERSATION_TURNS = int(CONFIG["assistant"]["max_conversation_turns"])

class AgentState(TypedDict):
    messages: List[BaseMessage]
    status: StatusType
    last_interaction_time: float
    user_intent: str | None
    messages_with: str | None       # who the messages were exchanged with

def create_initial_state() -> AgentState:
    return {
        "messages": [],
        "status": "IDLE",
        "last_interaction_time": 0.0,
        "user_intent": None,
        "messages_with": None
    }

def start_visit(state: AgentState, who: str | None, away_s: float, keep_s: float) -> bool:
    """A visit with `who` begins, `away_s` after the last exchange. The earlier messages stay only if they were
    with the same person, within `keep_s`. Returns True if they were cleared."""
    same = (who or "").lower() == (state.get("messages_with") or "").lower()
    cleared = bool(state["messages"]) and not (same and away_s <= keep_s)
    if cleared:
        state["messages"] = []
    state["messages_with"] = who
    return cleared


def append_and_truncate_message(state: AgentState, message: BaseMessage, max_turns: int = MAX_CONVERSATION_TURNS):
    """Appends a dialogue turn and ensures message history does not exceed context limits."""
    state["messages"].append(message)
    if len(state["messages"]) > max_turns:
        # Slice off oldest turns while keeping the latest context
        state["messages"] = state["messages"][-max_turns:]