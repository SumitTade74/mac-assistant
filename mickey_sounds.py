"""Mickey's reaction sounds: little robot chirps made from scratch with numpy.

Each mood of the face firmware has one, about half a second long.
  uv run mickey_sounds.py          play them all
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

RATE = 16000  # same as robot_server.RATE
VOLUME = 0.3


def _env(n: int, attack: float = 0.008, release: float = 0.05) -> np.ndarray:
    e = np.ones(n)
    a, r = min(n, int(RATE * attack)), min(n, int(RATE * release))
    e[:a] = np.linspace(0, 1, a)
    e[n - r:] *= np.linspace(1, 0, r)
    return e


def tone(f0: float, f1: float, dur: float, wave: str = "sine", vib: float = 0, vib_hz: float = 0) -> np.ndarray:
    """A note gliding from f0 to f1 Hz."""
    t = np.arange(int(RATE * dur)) / RATE
    f = np.geomspace(f0, f1, len(t))
    if vib:
        f = f * (1 + vib * np.sin(2 * np.pi * vib_hz * t))
    ph = 2 * np.pi * np.cumsum(f) / RATE
    if wave == "tri":
        y = 2 / np.pi * np.arcsin(np.sin(ph))
    elif wave == "buzz":  # soft square, for grumbles
        y = np.tanh(3 * np.sin(ph)) * 0.8
    else:
        y = np.sin(ph) + 0.25 * np.sin(2 * ph)  # a touch of brightness
    return y * _env(len(t))


def gap(dur: float) -> np.ndarray:
    return np.zeros(int(RATE * dur))


def cat(*parts: np.ndarray) -> np.ndarray:
    return np.concatenate(parts)


def snore(dur: float) -> np.ndarray:
    t = np.arange(int(RATE * dur)) / RATE
    rng = np.random.default_rng(7)
    noise = np.convolve(rng.standard_normal(len(t)), np.ones(40) / 40, "same")  # muffled
    breath = np.sin(np.pi * t / dur) ** 2
    rumble = 0.5 + 0.5 * np.sin(2 * np.pi * 28 * t)
    return noise * breath * rumble * 4


def _make(mood: str) -> np.ndarray:
    if mood == "idle":
        return tone(660, 880, 0.09) * 0.7
    if mood == "happy":
        return cat(tone(700, 900, 0.08), gap(0.02), tone(1000, 1400, 0.13))
    if mood == "laugh":
        return cat(*[cat(tone(950 + 70 * i, 1250 + 70 * i, 0.055, "tri"), gap(0.035)) for i in range(5)])
    if mood == "sad":
        return tone(620, 300, 0.6, vib=0.025, vib_hz=6)
    if mood == "angry":
        return cat(tone(190, 140, 0.16, "buzz"), gap(0.04), tone(175, 115, 0.24, "buzz"))
    if mood == "surprised":
        return cat(tone(380, 1700, 0.16), gap(0.02), tone(1700, 1500, 0.06))
    if mood == "confused":
        return cat(tone(520, 720, 0.11), tone(720, 460, 0.11), tone(460, 820, 0.17))
    if mood == "sleepy":
        return cat(tone(520, 260, 0.4, "tri"), gap(0.08), snore(0.5) * 0.6)
    if mood == "love":
        sparkle = cat(*[cat(tone(f, f * 1.05, 0.035), gap(0.015)) for f in (1800, 2100, 2400)])
        return cat(tone(660, 680, 0.12), gap(0.03), tone(880, 900, 0.2, vib=0.012, vib_hz=8), sparkle * 0.6)
    return np.zeros(0)


@lru_cache(maxsize=None)
def sound(mood: str) -> bytes:
    """16-bit mono PCM at RATE for a face mood ("" if there's none)."""
    y = _make(mood)
    if not len(y):
        return b""
    y = y / max(1e-9, np.abs(y).max()) * VOLUME
    return (y * 32767).astype("<i2").tobytes()


MOODS = ["idle", "happy", "laugh", "sad", "angry", "surprised", "confused", "sleepy", "love"]

if __name__ == "__main__":
    import sounddevice as sd

    for m in MOODS:
        print(m)
        sd.play(np.frombuffer(sound(m), "<i2").astype(np.float32) / 32768, RATE)
        sd.wait()
        sd.sleep(400)
