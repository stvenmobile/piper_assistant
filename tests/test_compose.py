"""supervisor.compose(): Piper words her own lines; the canned line is only the fallback."""
import time

import pytest

pytest.importorskip("langchain_ollama")
pytest.importorskip("langgraph")
from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

from piper_brain import supervisor as sup  # noqa: E402


class FakeLLM:
    def __init__(self, reply="", delay=0.0, fail=False):
        self.reply, self.delay, self.fail, self.calls = reply, delay, fail, []

    def invoke(self, messages):
        self.calls.append(messages)
        if self.fail:
            raise ConnectionError("Ollama down")
        time.sleep(self.delay)
        return AIMessage(content=self.reply)


@pytest.fixture
def s(monkeypatch):
    monkeypatch.setattr(sup.PiperSupervisor, "_warm_up", lambda self: None)
    monkeypatch.setattr(sup, "get_local_weather", lambda: "Cloudy, 48°F")
    return sup.PiperSupervisor()


def test_her_own_words(s):
    s.social_llm = FakeLLM("Hey Steve, good to see you. I spent the night on bird migration.")
    line = s.compose("Steve came back.", "Welcome back, Steve!", user="Steve",
                     history=[HumanMessage(content="hi")])
    assert line.startswith("Hey Steve")
    prompt = s.social_llm.calls[0][0].content
    assert "WHAT TO SAY NOW" in prompt and "Steve came back." in prompt and "Cloudy" in prompt


def test_avoids_her_recent_lines(s):
    s.social_llm = FakeLLM("Morning!")
    s.compose("a", "x")
    s.compose("b", "y")
    assert '"Morning!"' in s.social_llm.calls[1][0].content


def test_fallback_when_the_model_is_down_or_slow(s):
    s.social_llm = FakeLLM(fail=True)
    assert s.compose("x", "Goodbye!") == "Goodbye!"
    s.social_llm, s.compose_timeout_s = FakeLLM("late", delay=1.0), 0.1
    assert s.compose("x", "Goodbye!") == "Goodbye!"


def test_fallback_while_research_has_the_gpu(s):
    s.social_llm = FakeLLM("should not be asked")
    s.compose_ready = lambda: False
    assert s.compose("x", "Standing by.") == "Standing by." and s.social_llm.calls == []


def test_must_include_exact_words(s):
    s.social_llm = FakeLLM("Sure, I'll keep quiet. Just call me when you need me.")
    fb = "Okay, I'll be quiet. Just say: Piper, I have a question."
    assert s.compose("go quiet", fb, must_include="Piper, I have a question") == fb
    s.social_llm = FakeLLM("Going quiet - say Piper I have a question when you want me.")
    assert "Piper I have a question" in s.compose("go quiet", fb, must_include="Piper, I have a question")


@pytest.mark.parametrize("text, bye", [
    ("Goodbye, Piper.", True), ("OK bye", True), ("shut down", True), ("See you later", True),
    ("Tell me about exit polls", False), ("How do you say bye in French?", False),
    ("Goodbye to that idea, what is a manifold?", False),
])
def test_goodbye_must_be_the_whole_utterance(text, bye):
    assert sup.is_dismissal(text) == bye


# ---- a smile instead of words (2026-12-12: "Have a nice day" - "You too!" - "Thank you, I'm here when ...")
@pytest.mark.parametrize("text, smile", [("(smile)", True), ("*smiles*", True), ("[smile]", True), ("Smile.", True),
                                         ("You too, Steve!", False), ("I smile when I see you.", False)])
def test_is_smile(text, smile):
    assert sup.is_smile(text) == smile


@pytest.mark.parametrize("text, ok", [("You too!", True), ("Thanks, Piper.", True), ("Cool.", True),
                                      ("Sounds good", True), ("What time is it?", False),
                                      ("Tell me a joke", False), ("thanks can you remind me at five", False),
                                      ("", False)])
def test_allows_silence(text, ok):
    assert sup.allows_silence(text) == ok


def _engaged(s, text):
    return s.execute_engaged_node({"mode": "ENGAGED", "active_user": "Steve", "input_text": text,
                                   "output_text": None, "user_context": "", "messages": [HumanMessage(content=text)],
                                   "introspection_topic": None, "introspection_result": None})


def test_a_pleasantry_can_get_just_a_smile(s):
    s.llm = FakeLLM("(smile)")
    out = _engaged(s, "You too!")
    assert out["nonverbal"] == "smile" and out["output_text"] == ""
    assert "(smile)" in s.llm.calls[0][0].content          # the rule is in her prompt


def test_a_question_always_gets_words(s):
    class TwoReplies(FakeLLM):
        def invoke(self, messages):
            self.calls.append(messages)
            return AIMessage(content="(smile)" if len(self.calls) == 1 else "It's half past noon.")
    s.llm = TwoReplies()
    out = _engaged(s, "What time is it?")
    assert out.get("nonverbal") is None and out["output_text"] == "It's half past noon."


def test_the_situation_is_the_last_thing_she_reads(s):
    """2026-12-12: 'q' (shut down) got "I'm just powering up - how can I assist you today?"."""
    s.social_llm = FakeLLM("Shutting down - see you later!")
    s.compose("You are being shut down right now.", "Goodbye.", history=[AIMessage(content="Hi, I'm online!")])
    last = s.social_llm.calls[0][-1]
    assert isinstance(last, HumanMessage) and "being shut down" in last.content


def test_no_question_lines_never_ask(s):
    s.social_llm = FakeLLM("I'm just powering up - how can I assist you today?")
    assert s.compose("shutting down", "Goodbye.", no_question=True) == "Goodbye."
    s.social_llm = FakeLLM("Powering down - see you soon!")
    assert s.compose("shutting down", "Goodbye.", no_question=True) == "Powering down - see you soon!"
