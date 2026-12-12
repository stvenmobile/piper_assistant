import pytest

from piper_brain.quick_responder import QuickIntent, QuickResponder


@pytest.fixture
def qr():
    return QuickResponder()


@pytest.mark.parametrize("text", ["What time is it?", "what's the time", "What is the date?", "what's today",
                                  "What's the weather like?", "How are you, Piper?", "What's up?",
                                  "Can I ask you a question?"])
def test_facts_and_small_talk_go_to_the_model(qr, text):
    # 2026-12-12: no more templates - the model has the date, time and weather and words them herself
    assert qr.match(text) is None


@pytest.mark.parametrize("text", ["Hey Piper.", "hello", "Good morning, Piper!", "Hi paper"])
def test_greetings(qr, text):
    intent = qr.match(text)
    assert isinstance(intent, QuickIntent) and intent.kind == "greeting" and intent.situation and intent.fallback


@pytest.mark.parametrize("text", ["Goodbye, Piper.", "bye", "See you!", "OK bye", "Good night, Piper."])
def test_farewells_end_the_conversation(qr, text):
    intent = qr.match(text)
    assert intent.kind == "farewell" and intent.kind in QuickResponder.ENDING_KINDS
    assert intent.fallback in ("Goodbye!", "See you later.", "Standing by.")


@pytest.mark.parametrize("text", ["Shut down.", "exit", "Shut down, Piper"])
def test_shutdown_is_its_own_kind(qr, text):
    intent = qr.match(text)
    assert intent.kind == "shutdown" and intent.no_question and "powering OFF" in intent.situation


@pytest.mark.parametrize("text", [
    "Goodbye to that idea, tell me about black holes",
    "Hey, what is a manifold?",
    "Explain the status of the project",
    "Tell me about exit polls",
])
def test_longer_requests_go_to_the_llm(qr, text):
    assert qr.match(text) is None


@pytest.mark.parametrize("text", ["Nothing right now.", "I don't need anything right now", "Nothing, thanks Piper.",
                                  "nothing", "No thanks, I'm good.", "Not right now", "That's all for now."])
def test_nothing_right_now_ends_the_conversation(qr, text):
    intent = qr.match(text)
    assert intent and intent.kind == "nothing" and qr.last_kind == "nothing"


@pytest.mark.parametrize("text", ["Nothing, but tell me a joke", "Why is there something rather than nothing?",
                                  "Tell me about nothing in physics", "Nothing much, how about you?",
                                  "Is there nothing faster than light", "I need nothing more than a good explanation of how magnets work"])
def test_nothing_in_a_real_question_goes_to_the_llm(qr, text):
    assert qr.match(text) is None or qr.last_kind != "nothing"
