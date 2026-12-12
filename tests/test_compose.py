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
