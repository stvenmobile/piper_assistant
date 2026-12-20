"""
Kokoro GPU Speaker for Piper Assistant.

Version 1.1.0 - created before 2026-11-24 (see git history), last modified 2026-12-19
History:
    1.1.0  2026-12-19  KPipeline gets repo_id="hexgrad/Kokoro-82M" explicitly (no "Defaulting repo_id" warning at start-up).
    1.0.0  -           earlier work, unversioned (git history)
"""

import os
os.environ["ORT_LOGGING_LEVEL"] = "3"

import time
import torch

# Bypass cuDNN mismatch by using standard CUDA kernels
torch.backends.cudnn.enabled = False

from pathlib import Path
import numpy as np
import sounddevice as sd
from scipy.signal import resample
from kokoro import KPipeline

from piper_brain.config import CONFIG
from piper_audio.devices import resolve, channels_of, for_output

HARDWARE_SAMPLE_RATE = CONFIG["audio"]["hardware_rate"]
KOKORO_SAMPLE_RATE = 24000

class KokoroSpeaker:
    def __init__(self):
        audio_cfg = CONFIG.get("audio", {})
        self.voice = audio_cfg.get("kokoro_voice", "af_heart")
        self.volume = max(0.0, min(audio_cfg.get("volume", 0.45), 1.0))
        
        print(f"[KokoroSpeaker] Initializing KPipeline on GPU (voice: {self.voice})...")
        self.pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device="cuda")
        
        self.device_index = self._resolve_usb_device()
        self.out_channels = channels_of(self.device_index, "output")   # SP-200: 2
        self.chime_data = self._generate_chime()

    def _resolve_usb_device(self) -> int | None:
        return resolve(CONFIG.get("audio", {}).get("speaker_device_hint", "usb"), "output", "KokoroSpeaker")

    def _generate_chime(self) -> np.ndarray:
        duration = 0.08
        t = np.linspace(0, duration, int(HARDWARE_SAMPLE_RATE * duration), endpoint=False)
        envelope = np.sin(np.pi * t / duration) ** 2
        tone1 = np.sin(2 * np.pi * 880.0 * t) * envelope
        tone2 = np.sin(2 * np.pi * 1320.0 * t) * envelope
        chime = np.concatenate([tone1, tone2]) * 0.25 * 32767.0
        return chime.astype(np.int16)

    def play_chime(self):
        sd.play(for_output(self.chime_data, self.out_channels), samplerate=HARDWARE_SAMPLE_RATE, device=self.device_index)
        sd.wait()

    def speak(self, text: str, on_start=None):
        """Synthesize `text`, then play it. on_start() is called the moment playback begins (synthesis
        comes first and can take seconds), so the mouth starts talking with the sound, not before it."""
        if not text:
            return

        t0 = time.monotonic()
        generator = self.pipeline(text, voice=self.voice, speed=1.0)
        audio_chunks = []
        for gs, ps, audio in generator:
            if isinstance(audio, torch.Tensor):
                audio_np = audio.detach().cpu().numpy()
            else:
                audio_np = np.array(audio, dtype=np.float32)
            audio_chunks.append(audio_np)

        if not audio_chunks:
            return

        combined_audio = np.concatenate(audio_chunks)
        num_samples_48k = int(len(combined_audio) * HARDWARE_SAMPLE_RATE / KOKORO_SAMPLE_RATE)
        audio_48k = resample(combined_audio, num_samples_48k)
        audio_pcm = (audio_48k * self.volume * 32767.0).astype(np.int16)

        print(f"[KokoroSpeaker] {len(audio_pcm) / HARDWARE_SAMPLE_RATE:.1f} s of speech, "
              f"synthesized in {time.monotonic() - t0:.1f} s")
        if on_start:
            on_start()
        sd.play(for_output(audio_pcm, self.out_channels), samplerate=HARDWARE_SAMPLE_RATE, device=self.device_index)
        sd.wait()