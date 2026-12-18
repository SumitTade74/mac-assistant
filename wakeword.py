"""Dedicated wake-word detector: "Hey Mac" for the assistant, "Hey Mickey" for the robot.

openWakeWord's frozen speech-feature model turns audio into 96-number embeddings every 80 ms.
A small classifier trained by train_wake.py looks at the last 16 embeddings (~1.3 s) and says
how likely it is that "Hey Mac" just ended. It only recognizes that sound pattern; it never
turns other speech into text.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONFIG = Path.home() / ".config/mac-assistant"
WORDS = {"mac": "Hey Mac", "mickey": "Hey Mickey"}  # wake words that can be trained (train_wake.py --word)


def bundled_model(word: str = "mac") -> Path:
    return HERE / f"models/hey_{word}.npz"  # trained on synthetic voices, shipped with the repo


def personal_model(word: str = "mac") -> Path:
    return CONFIG / f"hey_{word}.npz"  # trained with your own voice, never uploaded


BUNDLED_MODEL, PERSONAL_MODEL = bundled_model(), personal_model()
CHUNK = 1280  # 80 ms at 16 kHz: openWakeWord's step
WINDOW = 16  # embedding frames the classifier sees


def model_path(word: str = "mac") -> Path | None:
    override = os.getenv("ASSISTANT_WAKE_MODEL") if word == "mac" else None
    for p in ([Path(override)] if override else []) + [personal_model(word), bundled_model(word)]:
        if p.exists():
            return p
    return None


def feature_extractor(ncpu: int = 1):
    from openwakeword.utils import AudioFeatures, download_models

    download_models(model_names=["__none__"])  # the shared feature models (~2.5 MB, once)
    return AudioFeatures(inference_framework="onnx", ncpu=ncpu)


class Classifier:
    """Numpy copy of the small network in train_wake.py: 1536 -> 128 -> 128 -> 1."""

    def __init__(self, path: Path):
        w = np.load(path)
        self.layers = [(w[f"w{i}"], w[f"b{i}"], w[f"g{i}"], w[f"beta{i}"]) for i in range(2)]
        self.w_out, self.b_out = w["w_out"], w["b_out"]
        self.threshold = float(w["threshold"])

    @staticmethod
    def _layer_norm(x, g, b):
        mu = x.mean(-1, keepdims=True)
        var = x.var(-1, keepdims=True)
        return (x - mu) / np.sqrt(var + 1e-5) * g + b

    def __call__(self, feats: np.ndarray) -> np.ndarray:
        """feats: (N, 16, 96) -> probabilities (N,)."""
        x = feats.reshape(len(feats), -1).astype(np.float32)
        for w, b, g, beta in self.layers:
            x = np.maximum(self._layer_norm(x @ w + b, g, beta), 0)
        z = (x @ self.w_out + self.b_out)[:, 0]
        return 1 / (1 + np.exp(-z))


class WakeWordDetector:
    def __init__(self, path: Path | None = None, word: str = "mac"):
        path = path or model_path(word)
        if path is None:
            raise FileNotFoundError(f"No {WORDS[word]!r} model. Train one: uv run train_wake.py --word {word}")
        self.path = path
        self.clf = Classifier(path)
        self.threshold = float(os.getenv("ASSISTANT_WAKE_THRESHOLD", self.clf.threshold))
        self.features = feature_extractor()
        self._pending = np.zeros(0, dtype=np.int16)

    def reset(self) -> None:
        self.features.reset()
        self._pending = np.zeros(0, dtype=np.int16)

    def process(self, audio: np.ndarray) -> float:
        """Feed float32 audio (any length); return the highest score among new 80 ms steps."""
        pcm = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
        self._pending = np.concatenate([self._pending, pcm])
        best = 0.0
        while len(self._pending) >= CHUNK:
            chunk, self._pending = self._pending[:CHUNK], self._pending[CHUNK:]
            self.features(chunk)
            best = max(best, float(self.clf(self.features.get_features(WINDOW))[0]))
        return best
