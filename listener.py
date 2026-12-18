"""Always-on microphone: Silero voice detection, Whisper transcription, "Hey Mac" wake phrase."""

from __future__ import annotations

import collections
import os
import queue
import re
import threading
import time

import warnings

import numpy as np
import sounddevice as sd
import torch

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")  # no download bars over the prompt

SAMPLE_RATE = 16_000
FRAME = 512  # 32 ms, the chunk size Silero VAD expects at 16 kHz
VAD_ON = float(os.getenv("ASSISTANT_VAD_THRESHOLD", "0.5"))  # lower = more sensitive
VAD_OFF = max(0.05, VAD_ON - 0.15)


def load_vad():
    from silero_vad import load_silero_vad

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # torch.jit notice on Python 3.14; the model loads fine
        torch.set_num_threads(1)
        return load_silero_vad()

# Whisper writes "Hey Mac" many ways: "Hey, Mac.", "Hey Max", "Hi Mac", "Okay Mac"...
NAMES = {
    "mac": r"(?:mac|max|mack|macs|mac's|mach|mag)",
    "mickey": r"(?:mickey|micky|mikey|mickie|micki|miki|mickey's|mickeys|mikki)",
}
WAKES = {w: re.compile(r"\b(?:hey|hi|hay|heh|okay|ok)\W{0,3}\s*" + n + r"\b[\s,.!?]*", re.I) for w, n in NAMES.items()}
WAKE = WAKES["mac"]

# Things Whisper "hears" in silence or noise.
HALLUCINATIONS = {
    "", "you", "thank you", "thanks", "thank you for watching", "thanks for watching",
    "bye", "okay", "so", "uh", "um", "hmm", "the end", "subtitles by the amara.org community",
}


def split_wake(text: str, word: str = "mac") -> tuple[bool, str]:
    """Return (woke, command after the wake phrase)."""
    m = WAKES[word].search(text)
    if not m:
        return False, ""
    return True, text[m.end():].strip(" ,.!?")


def transcribe(audio: np.ndarray, whisper_repo: str) -> str:
    """Speech to text with Whisper. Returns "" for silence, noise or Whisper's usual phantom phrases."""
    import mlx_whisper

    if audio.size < SAMPLE_RATE * 0.3:
        return ""
    peak = float(np.abs(audio).max())
    if 0.001 < peak < 0.5:  # quiet microphones: bring speech up to a level Whisper likes
        audio = audio * (0.5 / peak)
    result = mlx_whisper.transcribe(
        audio, path_or_hf_repo=whisper_repo, language="en",
        condition_on_previous_text=False, verbose=None,
    )
    segments = result.get("segments", [])
    if segments and all(s.get("no_speech_prob", 0) > 0.6 for s in segments):
        return ""
    text = result["text"].strip()
    if text.lower().strip(" .!?,") in HALLUCINATIONS:
        return ""
    return text


class Listener:
    def __init__(self, whisper_repo: str, on_level=None):
        self.whisper_repo = whisper_repo
        self.on_level = on_level or (lambda level: None)
        self.q: queue.Queue[np.ndarray] = queue.Queue()
        self.muted = threading.Event()
        self.vad = load_vad()
        self.stream = sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=FRAME, callback=self._cb
        )

    # ----- audio capture -----

    def _cb(self, indata, frames, t, status):
        if not self.muted.is_set():
            self.q.put(indata[:, 0].copy())

    def start(self) -> None:
        self.stream.start()

    def mute(self) -> None:
        self.muted.set()

    def unmute(self) -> None:
        """Resume after speaking: drop anything captured meanwhile, wait for the room to settle."""
        time.sleep(0.15)
        self.flush()
        self.muted.clear()

    def flush(self) -> None:
        while not self.q.empty():
            try:
                self.q.get_nowait()
            except queue.Empty:
                break

    # ----- speech detection (Silero VAD: a small neural net that tells voice from noise) -----

    def speech_prob(self, frame: np.ndarray) -> float:
        return float(self.vad(torch.from_numpy(frame), SAMPLE_RATE).item())

    def next_utterance(self, timeout: float | None = None, max_seconds: float = 12.0,
                       end_silence: float = 0.55) -> np.ndarray | None:
        """Block until someone speaks and stops; return the audio.

        timeout: seconds to wait for speech to start (None = forever). Returns None on timeout.
        """
        self.vad.reset_states()
        preroll = collections.deque(maxlen=int(0.5 * SAMPLE_RATE / FRAME))
        voiced: list[np.ndarray] = []
        start_run = quiet_run = starved = 0
        in_speech = False
        start_wait = time.monotonic()
        quiet_needed = int(end_silence * SAMPLE_RATE / FRAME)
        max_frames = int(max_seconds * SAMPLE_RATE / FRAME)

        while True:
            try:
                frame = self.q.get(timeout=0.25)
                starved = 0
            except queue.Empty:
                frame = None
            if frame is None:
                starved += 1
                if in_speech and starved >= 4:  # mic went quiet (muted): use what we have
                    return np.concatenate(voiced)
                if not in_speech and timeout is not None and time.monotonic() - start_wait > timeout:
                    return None
                continue

            p = self.speech_prob(frame)
            self.on_level(p)

            if not in_speech:
                preroll.append(frame)
                start_run = start_run + 1 if p > VAD_ON else 0
                if start_run >= 2:  # ~64 ms of voice starts an utterance
                    in_speech, voiced, quiet_run = True, list(preroll), 0
                elif timeout is not None and time.monotonic() - start_wait > timeout:
                    return None
                continue

            voiced.append(frame)
            quiet_run = quiet_run + 1 if p < VAD_OFF else 0
            if quiet_run >= quiet_needed or len(voiced) >= max_frames:
                if len(voiced) - quiet_run < int(0.25 * SAMPLE_RATE / FRAME):  # a blip, not speech
                    in_speech, start_run, voiced = False, 0, []
                    preroll.clear()
                    continue
                return np.concatenate(voiced)

    # ----- dedicated wake word -----

    def wait_for_wake(self, detector) -> tuple[np.ndarray, float]:
        """Block until the "Hey Mac" model fires. Nothing is transcribed while waiting.

        Returns the last ~2 s of audio (which holds the wake phrase) and the model's score.
        """
        detector.reset()
        ring = collections.deque(maxlen=int(2.0 * SAMPLE_RATE / FRAME))
        while True:
            frame = self.q.get()
            ring.append(frame)
            score = detector.process(frame)
            if score >= detector.threshold:
                return np.concatenate(ring), score

    def continue_speech(self, end_silence: float = 0.7, max_seconds: float = 12.0) -> np.ndarray:
        """Right after the wake word: keep recording while the user keeps talking
        ("Hey Mac, open Chrome") and stop at the first pause."""
        self.vad.reset_states()
        frames: list[np.ndarray] = []
        quiet = 0
        quiet_needed = int(end_silence * SAMPLE_RATE / FRAME)
        while len(frames) < int(max_seconds * SAMPLE_RATE / FRAME):
            try:
                frame = self.q.get(timeout=0.5)
            except queue.Empty:
                break
            frames.append(frame)
            p = self.speech_prob(frame)
            self.on_level(p)
            quiet = 0 if p > VAD_ON else quiet + (p < VAD_OFF)
            if quiet >= quiet_needed:
                break
        return np.concatenate(frames) if frames else np.zeros(0, np.float32)

    # ----- speech-to-text -----

    def transcribe(self, audio: np.ndarray) -> str:
        return transcribe(audio, self.whisper_repo)

    def warm_up(self) -> None:
        """Load the Whisper weights now so the first "Hey Mac" answers quickly."""
        self.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))
