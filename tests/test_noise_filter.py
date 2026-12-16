"""What Whisper writes for noise is dropped; the noise floor follows the background (piper_audio/noise_filter.py)."""
import sys
import types
from collections import namedtuple

import numpy as np
import pytest

from piper_audio.noise_filter import NoiseFloor, clean_transcript, is_hallucination, is_repetition_loop

Seg = namedtuple("Seg", "text compression_ratio no_speech_prob avg_logprob")


def seg(text, cr=1.2, nsp=0.05, lp=-0.3):
    return Seg(text, cr, nsp, lp)


# heard 2026-12-12 while the 3D printer ran
PRINTER = [" ".join(["Okay."] * 29), ", ".join(["Hey"] * 112), "You"]


@pytest.mark.parametrize("text", PRINTER)
def test_printer_noise_is_dropped(text):
    assert clean_transcript([seg(text)]) == ("", clean_transcript([seg(text)])[1])
    assert clean_transcript([seg(text)])[1]


@pytest.mark.parametrize("text", [
    "Piper, what's the weather like?", "No, no, no, that's not it.", "Thank you.", "Bye.", "Okay.",
    "Okay, okay, I get it.", "Hey Piper, hey, are you there?", "You know what, never mind.",
])
def test_speech_is_kept(text):
    assert clean_transcript([seg(text)]) == (text, None)


def test_whisper_own_doubts():
    assert clean_transcript([seg("Okay okay okay", cr=3.1)])[0] == ""                  # failed transcription
    assert clean_transcript([seg("Hmm.", nsp=0.9, lp=-1.4)])[0] == ""                 # probably no speech
    assert clean_transcript([seg("Turn it off.", nsp=0.9, lp=-0.2)])[0] == "Turn it off."   # confident: kept
    # one noisy segment doesn't sink the real one
    assert clean_transcript([seg("Piper, what time is it?"), seg("Okay okay", cr=3.5)])[0] == "Piper, what time is it?"


def test_nothing_at_all():
    assert clean_transcript([]) == ("", None)


def test_loops_and_hallucinations():
    assert is_repetition_loop("the the the the the")
    assert is_repetition_loop("turn left, turn left, turn left, turn left")
    assert not is_repetition_loop("no no no")
    assert is_hallucination("You.") and is_hallucination("Thanks for watching!")
    assert not is_hallucination("Thank you")


def test_noise_floor_rises_with_noise_and_comes_back_down():
    floor = NoiseFloor([50] * 10)
    assert floor.threshold == 200                                  # the minimum, in a quiet room
    floor.noise([900] * 50)                                        # a printer burst, dropped as noise
    assert floor.threshold == pytest.approx(1350)
    for _ in range(600):                                           # a quiet minute
        floor.quiet(60)
    assert floor.threshold == 200


def test_noise_floor_never_deafens_her():
    floor = NoiseFloor([50] * 10, max_threshold=800)
    floor.noise([5000] * 100)
    assert floor.threshold == 800


def test_noise_floor_fixed_when_not_adaptive():
    floor = NoiseFloor([50] * 10, adaptive=False)
    floor.noise([900] * 50)
    floor.quiet(900)
    assert floor.threshold == 200


# --- the listener itself, with the microphone and Whisper faked -----------------------------------
@pytest.fixture
def listener(monkeypatch):
    pytest.importorskip("scipy")
    monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=object))
    sys.modules.pop("piper_audio.listener", None)
    from piper_audio import listener as lmod
    lis = object.__new__(lmod.PiperListener)
    lis.sample_rate = 48000
    lis.noise = NoiseFloor([50] * 10, max_threshold=2000)
    Info = namedtuple("Info", "language_probability")

    class FakeWhisper:
        def __init__(self):
            self.segments = []

        def transcribe(self, path, **kw):
            return iter(self.segments), Info(0.99)

    lis.model = FakeWhisper()
    yield lis
    sys.modules.pop("piper_audio.listener", None)


@pytest.mark.parametrize("verbose", [False, True])
def test_listener_drops_printer_noise_and_learns_from_it(listener, capsys, verbose):
    listener.verbose = verbose
    listener.model.segments = [seg(PRINTER[0], cr=4.0)]
    audio = np.zeros(48000 * 3, dtype=np.int16)
    assert listener._transcribe_buffer(audio, [700.0] * 30) == ""   # a 3 s burst
    assert listener.energy_threshold == pytest.approx(1050)
    out = capsys.readouterr().out
    assert ("Ignored noise" in out) == verbose and "Noise floor raised" in out      # the floor is always logged


def test_listener_short_doubtful_sound_does_not_raise_the_floor(listener):
    listener.model.segments = [seg("You")]
    assert listener._transcribe_buffer(np.zeros(4800, dtype=np.int16), [700.0] * 5) == ""
    assert listener.energy_threshold == 200


def test_listener_passes_speech(listener):
    listener.model.segments = [seg(" Piper, what's on my calendar?")]
    assert listener._transcribe_buffer(np.zeros(48000, dtype=np.int16), [900.0] * 10) == "Piper, what's on my calendar?"
