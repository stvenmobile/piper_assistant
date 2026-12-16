"""
Piper Audio: USB Microphone listener with Wake-Word activation and VAD command capture.

Noise (piper_audio/noise_filter.py): what Whisper writes for noise - "Okay. Okay. Okay. ..." loops, a lone
"You" - is dropped before anyone sees it, and the loudness that counts as speech follows the background
(a 3D printer started after Piper did no longer counts as someone talking).

Version 1.2.0 - created before 2026-11-24 (see git history), last modified 2026-12-15
History:
    1.2.0  2026-12-15  "Ignored noise" lines are printed only with verbose=True (main.py --verbose); the noise is
                       still dropped and still teaches the noise floor. "Noise floor raised" is always printed.
    1.1.0  2026-12-12  Noise filter on every transcript (Whisper's own confidence, repetition loops, known
                       hallucinations) and an adaptive noise floor (NoiseFloor) instead of the one start-up
                       measurement; recordings that turn out to be noise raise it. First version block here.
"""

import os
os.environ["ORT_LOGGING_LEVEL"] = "3"

from pathlib import Path
from collections import deque
import tempfile
import wave
import time
import re
import numpy as np
import sounddevice as sd
from scipy.signal import resample
from faster_whisper import WhisperModel

from piper_brain.config import CONFIG
from piper_audio.devices import resolve, channels_of, pick_channel
from piper_audio.noise_filter import NoiseFloor, clean_transcript

AUDIO_CFG = CONFIG["audio"]
HARDWARE_SAMPLE_RATE = AUDIO_CFG["hardware_rate"]
WHISPER_SAMPLE_RATE = AUDIO_CFG["whisper_rate"]

# Common wake word variations and phonetic misspellings from Whisper
# Whisper often hears "Piper" as one of these (on the robot's speakerphone: "Hyper."). Matched as whole words,
# so "hyperactive" or "paperwork" don't wake her.
WAKE_NAMES = r"(piper|paper|hyper|viper|pipeer|piber)"
WAKE_RE = re.compile(r"\b" + WAKE_NAMES + r"\b", re.IGNORECASE)

# Audio kept from just BEFORE the voice crosses the threshold (0.1 s chunks): the soft start of a sentence
# ("Tell me...") is often under it. 0.2-0.3 s clipped the first words; 0.8 s keeps them.
PRE_ROLL_CHUNKS = 8
# How long a follow-up window waits for speech before main.py opens a new one. Each re-open is a short gap
# with the microphone closed, so fewer of them (8 s, was 4) means fewer chances to lose a sentence's start.
FOLLOW_UP_WAIT_S = 8.0
# When is a sentence over? After this much quiet (1.0 s cut people off at a thinking pause: "I want...").
END_SILENCE_S = 1.8
# The longest one utterance may run, counted from when the voice starts (was 6 s, from when listening started).
MAX_UTTERANCE_S = 20.0
# A recording dropped as noise raises the noise floor only if it ran this long: the printer's bursts run for
# seconds, while a soft word Whisper wasn't sure of is short (and shouldn't make her harder of hearing)
NOISE_MIN_S = 2.0


class PiperListener:
    verbose = False                         # also log what was dropped as noise (main.py --verbose)

    def __init__(
        self,
        model_size: str | None = None,
        device: str = "cpu",
        compute_type: str | None = None,
        sample_rate: int = HARDWARE_SAMPLE_RATE,
        verbose: bool = False
    ):
        self.verbose = verbose
        model_size = model_size or AUDIO_CFG["whisper_model"]
        compute_type = compute_type or AUDIO_CFG["whisper_compute"]
        print(f"[Listener] Loading faster-whisper ({model_size}) on {device} ({compute_type})...")
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        self.sample_rate = sample_rate
        self.input_device = self._resolve_usb_mic()
        self.in_channels = channels_of(self.input_device, "input")   # SP-200: all 6 (raw ALSA device)
        self.mic_channel = int(AUDIO_CFG.get("mic_channel", 0))
        print(f"[Listener] Opening {self.in_channels} input channel(s), listening on channel {self.mic_channel}")
        self.noise = self._calibrate_noise_floor()

    @property
    def energy_threshold(self) -> float:
        """The loudness (RMS of a 0.1 s chunk) that counts as speech right now."""
        return self.noise.threshold

    def _resolve_usb_mic(self) -> int | None:
        """sounddevice index of the microphone named by audio.mic_device_hint (else any USB mic)."""
        return resolve(AUDIO_CFG["mic_device_hint"], "input", "Listener")

    def _calculate_rms(self, audio_chunk: np.ndarray) -> float:
        """Calculates RMS signal energy."""
        return float(np.sqrt(np.mean(audio_chunk.astype(np.float32) ** 2)))

    def _calibrate_noise_floor(self, duration: float = 1.0) -> NoiseFloor:
        """Measures the background for a second; from then on the NoiseFloor follows it."""
        print("[Listener] Calibrating ambient noise floor (remain silent)...")
        chunk_samples = int(self.sample_rate * 0.1)
        samples_to_read = int(duration / 0.1)
        rms_values = []

        with sd.InputStream(samplerate=self.sample_rate, channels=self.in_channels, dtype="int16", device=self.input_device) as stream:
            for _ in range(samples_to_read):
                chunk, _ = stream.read(chunk_samples)
                chunk = pick_channel(chunk, self.mic_channel)
                rms_values.append(self._calculate_rms(chunk))

        ambient_peak = float(np.max(rms_values))
        ambient_mean = float(np.mean(rms_values))
        threshold = max(200.0, ambient_peak * 1.5)
        adaptive = bool(AUDIO_CFG.get("adaptive_threshold", True))
        max_threshold = threshold * float(AUDIO_CFG.get("threshold_max_factor", 4.0))
        print(f"[Listener] Ambient Mean: {ambient_mean:.1f} | Peak: {ambient_peak:.1f} | Active Threshold: {threshold:.1f}"
              + (f" (adapts, at most {max_threshold:.0f})" if adaptive else ""))
        floor = NoiseFloor(rms_values, max_threshold=max_threshold, adaptive=adaptive)
        floor.threshold = threshold                 # start where the old measurement did
        return floor

    def _noise_heard(self, rms_values: list[float], text: str, why: str | None):
        """A recording turned out to be noise: let the noise floor learn from it (and log it, if verbose)."""
        if why is None:
            return
        if self.verbose:
            shown = text if len(text) <= 60 else text[:57] + "..."
            print(f"[Listener] Ignored noise ({why}){': ' + repr(shown) if shown else ''}")
        if len(rms_values) * 0.1 >= NOISE_MIN_S:
            before = self.noise.threshold
            after = self.noise.noise(rms_values)
            if after > before * 1.1:
                print(f"[Listener] Noise floor raised: threshold {before:.0f} -> {after:.0f}")

    def _transcribe_buffer(self, raw_audio_48k: np.ndarray, rms_values: list[float] | None = None) -> str:
        """Resample 48 kHz PCM and transcribe it with Whisper; noise comes back as "" (noise_filter)."""
        num_16k_samples = int(len(raw_audio_48k) * WHISPER_SAMPLE_RATE / self.sample_rate)
        audio_16k = resample(raw_audio_48k.astype(np.float32), num_16k_samples).astype(np.int16)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
            tmp_path = tmp_wav.name
            with wave.open(tmp_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(WHISPER_SAMPLE_RATE)
                wf.writeframes(audio_16k.tobytes())

        transcript = ""
        try:
            segments, info = self.model.transcribe(
                tmp_path,
                beam_size=1,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=300),
                condition_on_previous_text=False,
                temperature=0.0
            )
            segments = list(segments)
            raw_text = " ".join(seg.text.strip() for seg in segments).strip()
            if raw_text and info.language_probability > 0.4:
                transcript, why = clean_transcript(segments)
                if not transcript:
                    self._noise_heard(rms_values or [], raw_text, why)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        return transcript

    def _strip_wake_word(self, text: str) -> str:
        """Removes the wake word prefix from the prompt."""
        pattern = r"^(hey|hi|hello)?[,\s]*" + WAKE_NAMES + r"\b[,\.\?!]*\s*"
        return re.sub(pattern, "", text, flags=re.IGNORECASE).strip()

    def listen_for_wake_word_and_command(self, max_command_duration: float = MAX_UTTERANCE_S, silence_timeout: float = END_SILENCE_S, idle_timeout: float = 3.0) -> str:
        """
        Listens in non-blocking windows for wake-word activation.
        Yields control back every `idle_timeout` seconds if no speech is present.
        """
        chunk_duration = 0.1
        chunk_samples = int(self.sample_rate * chunk_duration)
        pre_roll = deque(maxlen=PRE_ROLL_CHUNKS)
        speech_frames = []
        speech_rms = []
        is_speaking = False
        silence_start = None
        loop_start = time.time()

        with sd.InputStream(samplerate=self.sample_rate, channels=self.in_channels, dtype="int16", device=self.input_device) as stream:
            while True:
                chunk, _ = stream.read(chunk_samples)
                chunk = pick_channel(chunk, self.mic_channel)
                rms = self._calculate_rms(chunk)

                if rms > self.energy_threshold:
                    if not is_speaking:
                        is_speaking = True
                        speech_start = time.time()
                        speech_frames.extend(pre_roll)
                    silence_start = None
                    speech_frames.append(chunk)
                    speech_rms.append(rms)
                elif is_speaking:
                    speech_frames.append(chunk)
                    if silence_start is None:
                        silence_start = time.time()
                    elif time.time() - silence_start > silence_timeout:
                        break
                else:
                    pre_roll.append(chunk)
                    self.noise.quiet(rms)

                if not is_speaking and (time.time() - loop_start > idle_timeout):
                    return ""
                if is_speaking and (time.time() - speech_start > max_command_duration):
                    break

        if not speech_frames or len(speech_frames) < 4:
            return ""

        raw_audio = np.concatenate(speech_frames, axis=0).flatten()
        heard_text = self._transcribe_buffer(raw_audio, speech_rms)
        if not heard_text:
            return ""

        print(f"[Listener Heard]: \"{heard_text}\"")

        clean_lower = heard_text.lower()
        wake_detected = WAKE_RE.search(clean_lower) is not None

        if not wake_detected:
            return ""

        # Return full text so main.py handles chime and state transition
        return heard_text

    def listen_command_window(self, max_duration: float = MAX_UTTERANCE_S, silence_timeout: float = END_SILENCE_S) -> str:
        """Captures voice command follow-up during active engagement."""
        chunk_samples = int(self.sample_rate * 0.1)
        pre_roll = deque(maxlen=PRE_ROLL_CHUNKS)
        speech_frames = []
        speech_rms = []
        is_speaking = False
        silence_start = None
        start_time = time.time()

        with sd.InputStream(samplerate=self.sample_rate, channels=self.in_channels, dtype="int16", device=self.input_device) as stream:
            while True:
                chunk, _ = stream.read(chunk_samples)
                chunk = pick_channel(chunk, self.mic_channel)
                rms = self._calculate_rms(chunk)

                if rms > self.energy_threshold:
                    if not is_speaking:
                        is_speaking = True
                        print("[Listener] Follow-up voice detected, recording...")
                        speech_start = time.time()
                        speech_frames.extend(pre_roll)
                    silence_start = None
                    speech_frames.append(chunk)
                    speech_rms.append(rms)
                elif is_speaking:
                    speech_frames.append(chunk)
                    if silence_start is None:
                        silence_start = time.time()
                    elif time.time() - silence_start > silence_timeout:
                        break
                else:
                    pre_roll.append(chunk)
                    self.noise.quiet(rms)

                if is_speaking and (time.time() - speech_start > max_duration):
                    break
                if not is_speaking and (time.time() - start_time > FOLLOW_UP_WAIT_S):
                    return ""

        if not speech_frames:
            return ""

        raw_audio = np.concatenate(speech_frames, axis=0).flatten()
        return self._transcribe_buffer(raw_audio, speech_rms)