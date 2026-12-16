"""Natural speech with Kokoro (a small neural voice running on Apple Silicon), falling back to `say`.

Sentences are generated one at a time and played while the next is being made,
so the assistant starts talking almost as soon as the first sentence is ready.
"""

from __future__ import annotations

import os
import queue
import re
import subprocess
import threading
import warnings

import numpy as np
import sounddevice as sd

KOKORO_REPO = os.getenv("ASSISTANT_TTS_MODEL", "mlx-community/Kokoro-82M-bf16")
# Voices: af_heart, af_bella, af_nicole (US female), am_michael, am_fenrir (US male),
#         bf_emma (UK female), bm_george (UK male). See the Kokoro model card for more.
KOKORO_VOICE = os.getenv("ASSISTANT_VOICE", "af_heart")
SPEED = float(os.getenv("ASSISTANT_VOICE_SPEED", "1.08"))
RATE = 24_000

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")


def clean(text: str) -> str:
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[*_#`>]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(buffer: str) -> tuple[list[str], str]:
    """Split finished sentences off a growing buffer; return (sentences, remainder)."""
    parts = _SENTENCE_END.split(buffer)
    return [p for p in parts[:-1] if p.strip()], parts[-1]


class Voice:
    def __init__(self):
        self.model = None
        self._play_q: queue.Queue = queue.Queue()
        threading.Thread(target=self._player, daemon=True).start()

    def load(self) -> None:
        """Load Kokoro and speak once silently so the first real answer is quick."""
        if os.getenv("ASSISTANT_TTS", "kokoro") != "kokoro":
            return
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                from mlx_audio.tts.utils import load_model

                self.model = load_model(KOKORO_REPO)
                self.synth("Ready.")
        except Exception as e:  # missing package, no network on first run, ...
            print(f"(natural voice unavailable, using macOS say: {e})")
            self.model = None

    def synth(self, text: str) -> np.ndarray:
        """Text to 24 kHz float32 audio (needs load() first)."""
        chunks = [
            np.asarray(r.audio, dtype=np.float32).flatten()
            for r in self.model.generate(text=text, voice=KOKORO_VOICE, speed=SPEED, lang_code=KOKORO_VOICE[0])
        ]
        return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)

    def _player(self) -> None:
        while True:
            audio = self._play_q.get()
            try:
                if isinstance(audio, str):  # fallback: the text itself, for `say`
                    subprocess.run(["say", audio])
                elif audio.size:
                    sd.play(audio, RATE)
                    sd.wait()
            except Exception as e:
                print(f"(audio playback failed: {e})")
            finally:
                self._play_q.task_done()

    def say(self, sentence: str) -> None:
        """Queue one sentence: synthesized here, played in the background."""
        sentence = clean(sentence)
        if not sentence:
            return
        if self.model is None:
            self._play_q.put(sentence)
            return
        try:
            self._play_q.put(self.synth(sentence))
        except Exception as e:
            print(f"(voice error, using say: {e})")
            self._play_q.put(sentence)

    def speak(self, text: str) -> None:
        """Speak a whole reply, sentence by sentence, and wait until it's finished."""
        sentences, rest = split_sentences(clean(text))
        for s in sentences + [rest]:
            self.say(s)
        self.wait()

    def wait(self) -> None:
        self._play_q.join()

    def stop(self) -> None:
        while not self._play_q.empty():
            try:
                self._play_q.get_nowait()
                self._play_q.task_done()
            except queue.Empty:
                break
        sd.stop()
