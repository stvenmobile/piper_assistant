"""
Piper Audio: telling speech from noise the microphone picked up (the 3D printer, the dishwasher ...).

Whisper, given noise, still writes something: a loop ("Okay. Okay. Okay. ..." x 30, "hey, hey, hey, ...")
or a lone "You". Nothing here is a list of the printer's words - next time it would be "Hmm hmm hmm".
Instead:

  * clean_transcript(segments)  keeps only what Whisper itself believes: drops segments it marks as
                                a failed transcription (compression ratio > 2.4 - the repetition
                                loops) or as probably no speech (no_speech_prob > 0.6 with low
                                confidence) - Whisper's own thresholds - then any utterance that is
                                one phrase repeated over and over, or a known noise hallucination
                                ("you", "thanks for watching").
  * NoiseFloor                  the loudness a sound must have to count as someone speaking. It was
                                measured once, at start-up, so a printer started later counted as
                                speech forever. Now: the 95th percentile of the last minute of
                                background (quiet moments, plus recordings that turned out to be
                                noise) x 1.5, never below MIN_THRESHOLD nor above max_threshold (so
                                loud noise can't make her deaf to a normal voice). It comes back down
                                when the noise stops.

Pure Python (numpy, zlib) - no audio hardware or models - so it is unit-tested (tests/test_noise_filter.py).

Version 1.0.0 - created 2026-12-12
History:
    1.0.0  2026-12-12  First version: the 3D printer came out as "Okay. Okay. Okay. ..." and "You"; each
                       burst also kept her recording (and missing her name) for up to 20 s.
"""
from __future__ import annotations

import re
import zlib
from collections import deque

import numpy as np

# Whisper's own defaults for a failed / empty transcription
MAX_COMPRESSION_RATIO = 2.4
NO_SPEECH_PROB = 0.6
LOW_LOGPROB = -1.0

MIN_REPEATS = 4                    # "no, no, no" is speech; the same phrase 4+ times in a row is a loop
# whole utterances Whisper is known to invent from noise (YouTube subtitles in its training data).
# Not "thank you" or "bye": people say those to Piper.
HALLUCINATIONS = {"you", "thanks for watching", "thank you for watching", "please subscribe",
                  "subscribe", "like and subscribe", "see you in the next video", "subtitles by the amara org community"}

MIN_THRESHOLD = 200.0              # the start-up calibration's floor (listener.py)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", (text or "").lower())


def compression_ratio(text: str) -> float:
    """How much the text shrinks when compressed (as Whisper computes it): a loop shrinks a lot."""
    data = (text or "").encode("utf-8")
    return len(data) / len(zlib.compress(data)) if data else 0.0


def is_repetition_loop(text: str, min_repeats: int = MIN_REPEATS) -> bool:
    """One word or short phrase (up to 4 words), repeated min_repeats+ times, making up nearly all of it."""
    words = _words(text)
    if len(words) < min_repeats:
        return False
    for n in range(1, 5):
        if len(words) < n * min_repeats:
            break
        phrase = words[:n]
        repeats = 0
        i = 0
        while i + n <= len(words) and words[i:i + n] == phrase:
            repeats += 1
            i += n
        if repeats >= min_repeats and i >= 0.8 * len(words):
            return True
    # a loop that starts after a word or two ("so okay okay okay okay ..."): one word dominates
    top = max(words.count(w) for w in set(words))
    return len(words) >= 2 * min_repeats and top >= 0.8 * len(words)


def is_hallucination(text: str) -> bool:
    return " ".join(_words(text)) in HALLUCINATIONS


def keep_segment(seg) -> bool:
    """Whisper's own verdict on one segment (faster-whisper's Segment, or anything with the same fields)."""
    if getattr(seg, "compression_ratio", 0.0) > MAX_COMPRESSION_RATIO:
        return False
    if getattr(seg, "no_speech_prob", 0.0) > NO_SPEECH_PROB and getattr(seg, "avg_logprob", 0.0) < LOW_LOGPROB:
        return False
    return True


def clean_transcript(segments) -> tuple[str, str | None]:
    """(the text worth acting on, why the rest was dropped). Text "" means it was all noise; the reason is
    None when there was simply nothing (no segments)."""
    segments = list(segments)
    if not segments:
        return "", None
    kept = [s for s in segments if keep_segment(s)]
    text = " ".join(s.text.strip() for s in kept).strip()
    if not kept or not text:
        return "", "Whisper unsure (no speech / repetition)"
    if is_repetition_loop(text) or compression_ratio(text) > MAX_COMPRESSION_RATIO and len(text) > 40:
        return "", "repetition loop"
    if is_hallucination(text):
        return "", "known noise hallucination"
    return text, None


class NoiseFloor:
    """The loudness (RMS of 0.1 s chunks) that counts as speech, following the background."""

    def __init__(self, seed_rms, factor: float = 1.5, percentile: float = 95.0, window: int = 600,
                 min_threshold: float = MIN_THRESHOLD, max_threshold: float | None = None, adaptive: bool = True):
        self.factor, self.percentile = factor, percentile
        self.min_threshold, self.max_threshold = min_threshold, max_threshold
        self.adaptive = adaptive
        self.background = deque((float(r) for r in seed_rms), maxlen=window)   # ~60 s of 0.1 s chunks
        self.threshold = self._compute()
        self._since = 0

    def _compute(self) -> float:
        level = float(np.percentile(self.background, self.percentile)) if self.background else 0.0
        t = max(self.min_threshold, level * self.factor)
        return min(t, self.max_threshold) if self.max_threshold else t

    def quiet(self, rms: float):
        """A chunk heard while nobody was speaking."""
        if not self.adaptive:
            return
        self.background.append(float(rms))
        self._since += 1
        if self._since >= 10:                      # once a second is plenty
            self._since = 0
            self.threshold = self._compute()

    def noise(self, rms_values) -> float:
        """A recording that turned out to be noise: it is background too. Returns the new threshold."""
        if self.adaptive:
            self.background.extend(float(r) for r in rms_values)
            self.threshold = self._compute()
        return self.threshold
