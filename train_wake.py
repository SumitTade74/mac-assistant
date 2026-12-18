"""Train a wake-word classifier: "Hey Mac" (the assistant) or "Hey Mickey" (the robot).

  uv run train_wake.py              train from synthetic voices (Kokoro + macOS voices)
  uv run train_wake.py --record     first record your own voice, then train a personal model
  --word mickey                     the same for "Hey Mickey" (its own model and recordings)

Synthetic clips are cached in ~/.cache/mac-assistant/wakeword, so retraining is quick.
The bundled model goes to models/hey_mac.npz; a model that includes your recordings goes to
~/.config/mac-assistant/hey_mac.npz (kept off GitHub) and is preferred when present.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import re
import random
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from wakeword import WINDOW, WORDS, Classifier, bundled_model, feature_extractor, personal_model  # noqa: E402

SR = 16_000
CLIP = int(3.0 * SR)  # training buffer length
CACHE = Path.home() / ".cache/mac-assistant/wakeword"
USER_DIR = Path.home() / ".config/mac-assistant/wakeword_recordings"
MAX_FALSE_PER_HOUR = 4.0
MY_WEIGHT = 4  # each of your "Hey Mac" takes counts this many times
WHISPER = os.getenv("ASSISTANT_WHISPER", "mlx-community/whisper-small-mlx")
PAUSE_FILE = Path.home() / ".config/mac-assistant/paused"  # the assistant ignores "Hey Mac" while this exists

KOKORO_VOICES = [
    "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore", "af_nicole", "af_nova",
    "af_river", "af_sarah", "af_sky", "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam",
    "am_michael", "am_onyx", "am_puck", "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
    "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
]
SAY_VOICES = [
    "Aman", "Rishi", "Tara", "Daniel", "Karen", "Moira", "Tessa", "Samantha", "Fred", "Kathy",
    "Ralph", "Albert", "Junior", "Eddy (English (US))", "Eddy (English (UK))", "Flo (English (US))",
    "Flo (English (UK))", "Reed (English (US))", "Reed (English (UK))", "Rocko (English (US))",
    "Sandy (English (US))", "Sandy (English (UK))", "Shelley (English (US))", "Shelley (English (UK))",
    "Grandma (English (US))", "Grandpa (English (UK))",
]
# Voices kept out of training, to measure how well the model handles voices it has never heard.
HELD_OUT = {"af_nova", "am_liam", "bf_lily", "bm_lewis", "Rishi", "Karen", "Reed (English (UK))", "Flo (English (US))"}

POSITIVE_TEXTS = ["Hey Mac", "Hey Mac!", "Hey, Mac.", "Hey Mac?"]
CONFUSABLE = [
    "hey man", "hey Mike", "hey Mark", "hey Matt", "hey mom", "hey mate", "a Mac", "my Mac", "the Mac",
    "MacBook", "Big Mac", "hey Jack", "hey back", "hey Zack", "hey there", "hey", "Mac", "hey Siri",
    "hey Google", "okay Google", "hey you", "hey buddy", "hey guys", "hey Meg", "hey Nick", "make",
    "attack", "pay back", "hey Alexa", "haystack", "hey Mia", "hey Ma'am", "hey Marc", "hey Pat",
    "head back", "hey, map", "they matched", "hey mic", "may I", "hey Mac and cheese lovers",
]
SENTENCES = [
    "Can you send me the report by tomorrow morning?", "I think we should leave a bit earlier today.",
    "The meeting has been moved to three o'clock.", "My MacBook battery drains really fast lately.",
    "I bought a new Mac last week and I love it.", "Hey, can you pass me the charger please?",
    "What time does the train to Mumbai leave?", "Let's order some pizza for dinner tonight.",
    "The weather in Pune is quite pleasant this week.", "Please remind me to call the bank.",
    "I need to finish this presentation before Friday.", "Did you watch the cricket match yesterday?",
    "Hey everyone, thanks for joining the call.", "Could you open the window, it's getting warm.",
    "The client wants the new design by Monday.", "My phone is almost out of storage.",
    "Turn left after the second traffic signal.", "I'll be there in about ten minutes.",
    "Can you check if the package has arrived?", "We should update the software on the laptop.",
    "Hey, what are you doing this weekend?", "The coffee machine in the office is broken again.",
    "I'm going to the gym after work.", "Mac and cheese is my favourite comfort food.",
    "This code still has a bug in the login page.", "Let me share my screen with you.",
    "Can you hear me now, is my microphone working?", "The flight was delayed by two hours.",
    "I forgot my password again, can you reset it?", "Hey man, long time no see!",
    "My manager approved the leave request.", "Let's meet at the cafe near the station.",
    "The kids are playing in the garden.", "Please save the file before closing it.",
    "How much does the new iPhone cost?", "I'm reading a book about machine learning.",
    "Hey Mike, are you coming to the party?", "Make sure you lock the door when you leave.",
    "The internet is very slow this afternoon.", "We need more milk and bread from the shop.",
    "Can you play some music in the background?", "Hey, did you see my message on WhatsApp?",
    "The report shows a ten percent increase in sales.", "Let's take a short break and come back.",
    "My Mac keeps asking me to update.", "I'll send you the details by email.",
    "Hey Matt, the build is failing again.", "The doctor said I should drink more water.",
    "Open the document and scroll to the last page.", "Thanks a lot, that was really helpful.",
    "We are planning a trip to Goa in January.", "What's the best way to learn Python?",
    "Hey Siri, set a timer for five minutes.", "The printer on the second floor is out of paper.",
    "Can you explain this part one more time?", "My sister is visiting us next month.",
    "The movie was much better than I expected.", "Hey, back up the database before the update.",
    "I can't find my keys anywhere.", "The new mac mini is surprisingly fast.",
    "Let me think about it and get back to you.", "There is a lot of traffic on the highway.",
    "Please mute yourself if you're not speaking.", "Hey mom, I'll call you after dinner.",
    "The team did a great job on this release.", "Do you want tea or coffee?",
    "I'm working from home tomorrow.", "Make a list of everything we need for the trip.",
    "The stock market went down again today.", "Hey Mark, can you review my pull request?",
]


MICKEY_POSITIVE = ["Hey Mickey", "Hey Mickey!", "Hey, Mickey.", "Hey Mickey?"]
MICKEY_CONFUSABLE = [
    "hey Mikey", "hey Mike", "hey Nicky", "hey Ricky", "hey Vicky", "hey Micah", "hey Michael", "hey Mitch",
    "hey Missy", "hey Becky", "hey Kiki", "hey Lucky", "hey Nikki", "hey Jackie", "hey Rick", "hey me",
    "hey Mac", "hey Mia", "hey Minnie", "hey sticky", "hey picky", "hey Mickey's mom", "Mickey", "hey",
    "my key", "the key", "hey Siri", "hey Google", "okay Google", "hey Alexa", "hey buddy", "hey there",
    "hey guys", "hey you", "a Mickey", "hey Micky Ward", "hey Nick", "hey Mickel", "hey Mikko", "hey Miguel",
]
MICKEY_SENTENCES = [
    "Mickey is my little desk robot.", "Did Mickey finish charging last night?",
    "I think Mickey needs a software update.", "Mickey looked happy when I came home.",
    "Hey, I need the key to the back door.", "My key is somewhere in the kitchen.",
    "Hey Mike, are you free this evening?", "Nicky is coming over for dinner.",
]
LABEL = "Hey Mac"
CACHE_PREFIX = ""


def use_word(word: str) -> None:
    """Switch every phrase list, path and message to one wake word."""
    global POSITIVE_TEXTS, CONFUSABLE, SENTENCES, NAME_WORDS, LABEL, USER_DIR, CACHE_PREFIX
    global BUNDLED_MODEL, PERSONAL_MODEL
    LABEL = WORDS[word]
    BUNDLED_MODEL, PERSONAL_MODEL = bundled_model(word), personal_model(word)
    if word == "mickey":
        POSITIVE_TEXTS, CONFUSABLE = MICKEY_POSITIVE, MICKEY_CONFUSABLE
        SENTENCES = SENTENCES + MICKEY_SENTENCES
        NAME_WORDS = re.compile(r"^(mickey|micky|mikey|mickie|micki|miki|mikki|mickeys|mickey's)$", re.I)
        USER_DIR = Path.home() / ".config/mac-assistant/wakeword_recordings_mickey"
        CACHE_PREFIX = "mickey_"


BUNDLED_MODEL, PERSONAL_MODEL = bundled_model(), personal_model()


# ---------- synthesis ----------

def trim(x: np.ndarray) -> np.ndarray:
    """Cut leading/trailing silence so we know where the phrase ends."""
    if x.size == 0:
        return x
    frames = x[: len(x) // 160 * 160].reshape(-1, 160)
    rms = np.sqrt((frames ** 2).mean(1))
    loud = np.where(rms > rms.max() * 0.06)[0]
    if loud.size == 0:
        return x
    return x[max(0, loud[0] * 160 - 800): min(len(x), (loud[-1] + 1) * 160 + 800)]


class Synth:
    def __init__(self):
        self.kokoro = None

    def kokoro_say(self, text: str, voice: str, speed: float) -> np.ndarray:
        from scipy.signal import resample_poly

        if self.kokoro is None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                from mlx_audio.tts.utils import load_model

                self.kokoro = load_model("mlx-community/Kokoro-82M-bf16")
        parts = [np.asarray(r.audio, np.float32).flatten()
                 for r in self.kokoro.generate(text=text, voice=voice, speed=speed, lang_code=voice[0])]
        audio = np.concatenate(parts) if parts else np.zeros(0, np.float32)
        return resample_poly(audio, 2, 3).astype(np.float32)  # 24 kHz -> 16 kHz

    @staticmethod
    def mac_say(text: str, voice: str, rate: int) -> np.ndarray:
        import soundfile as sf

        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", f.name,
                            "--data-format=LEI16@16000", text], check=True, capture_output=True)
            audio, _ = sf.read(f.name, dtype="float32")
        return audio

    def make(self, text: str, voice: str, speed: float) -> np.ndarray:
        if voice in KOKORO_VOICES:
            return trim(self.kokoro_say(text, voice, speed))
        return trim(self.mac_say(text, voice, int(175 * speed)))


def build_set(name: str, jobs: list[tuple[str, str, float]], synth: Synth) -> list[dict]:
    path = CACHE / f"{CACHE_PREFIX}{name}.npy"
    if path.exists():
        return list(np.load(path, allow_pickle=True))
    out, t0 = [], time.time()
    for i, (text, voice, speed) in enumerate(jobs, 1):
        try:
            audio = synth.make(text, voice, speed)
            if audio.size > SR * 0.2:
                out.append({"audio": audio, "voice": voice, "text": text})
        except Exception as e:
            print(f"  skip {voice!r} {text!r}: {e}")
        if i % 100 == 0 or i == len(jobs):
            print(f"  {name}: {i}/{len(jobs)} ({time.time() - t0:.0f}s)")
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, np.array(out, dtype=object), allow_pickle=True)
    return out


def synthesize(rng: random.Random) -> tuple[list[dict], list[dict]]:
    synth = Synth()
    voices = KOKORO_VOICES + SAY_VOICES
    pos_jobs = [(t, v, s) for v in voices for t in rng.sample(POSITIVE_TEXTS, 2) for s in (0.85, 1.0, 1.15, 1.3)]
    neg_jobs = [(t, v, rng.choice([0.9, 1.0, 1.15])) for t in CONFUSABLE for v in rng.sample(voices, 12)]
    neg_jobs += [(t, v, rng.choice([0.9, 1.0, 1.15])) for t in SENTENCES for v in rng.sample(voices, 5)]
    extra_jobs = [(t, v, rng.choice([0.9, 1.0, 1.15])) for t in CONFUSABLE for v in rng.sample(voices, 12)]
    extra_jobs += [(t, v, rng.choice([0.9, 1.0, 1.15])) for t in SENTENCES for v in rng.sample(voices, 6)]
    print(f"Synthesizing {len(pos_jobs)} '{LABEL}' clips and {len(neg_jobs) + len(extra_jobs)} other phrases "
          "(cached after the first run)…")
    return (build_set("positives", pos_jobs, synth),
            build_set("negatives", neg_jobs, synth) + build_set("negatives_extra", extra_jobs, synth))


# ---------- your own voice ----------

WAKE_WORDS = re.compile(r"^(hey|hi|hay|okay|ok|a)$", re.I)
NAME_WORDS = re.compile(r"^(mac|max|mack|macs|mac's|mach|mag)$", re.I)


def check_take(audio: np.ndarray) -> tuple[np.ndarray | None, str]:
    """Keep only a clean "Hey Mac": Whisper must hear it, and the clip is cut to exactly the phrase.

    Returns (cropped audio, "") or (None, reason).
    """
    import mlx_whisper

    peak = float(np.abs(audio).max()) if audio.size else 0.0
    if peak < 0.015:
        return None, "too quiet (speak a little louder or closer)"
    loud = audio * (0.5 / peak)
    result = mlx_whisper.transcribe(loud, path_or_hf_repo=WHISPER, language="en", word_timestamps=True,
                                    condition_on_previous_text=False, verbose=None)
    words = [w for seg in result.get("segments", []) for w in seg.get("words", [])]
    clean = [re.sub(r"[^\w']", "", w["word"]) for w in words]
    for i in range(len(words) - 1):
        if WAKE_WORDS.match(clean[i]) and NAME_WORDS.match(clean[i + 1]):
            start = max(0, int((words[i]["start"] - 0.15) * SR))
            end = min(len(audio), int((words[i + 1]["end"] + 0.2) * SR))
            if len(words) > 2 + (i > 0):
                extra = " ".join(c for j, c in enumerate(clean) if j not in (i, i + 1))
                if len(extra.split()) > 2:  # other speech in the take (e.g. the assistant answering)
                    return None, f"other speech in the recording (“{extra[:40]}”)"
            return audio[start:end], ""
    heard = result.get("text", "").strip()
    return None, f"didn't hear “{LABEL}” (heard “{heard[:40]}”)" if heard else "didn't hear anything"


@contextlib.contextmanager
def assistant_paused():
    """Stop a running assistant from answering "Hey Mac" into the recordings."""
    PAUSE_FILE.parent.mkdir(parents=True, exist_ok=True)
    PAUSE_FILE.touch()
    try:
        yield
    finally:
        PAUSE_FILE.unlink(missing_ok=True)


def record_user() -> None:
    import sounddevice as sd
    import soundfile as sf

    USER_DIR.mkdir(parents=True, exist_ok=True)
    (USER_DIR / "pos").mkdir(exist_ok=True)
    (USER_DIR / "neg").mkdir(exist_ok=True)
    print("\nWe'll record your voice. Speak at your normal distance from the Mac.")
    print("(A running Mac assistant is paused while recording.)\n")
    with assistant_paused():
        n, good = 20, 0
        while good < n:
            input(f"[{good + 1}/{n}] Press Enter, then say “{LABEL}” once (vary tone and speed a little)…")
            a = sd.rec(int(3.0 * SR), samplerate=SR, channels=1, dtype="float32")
            sd.wait()
            clip, problem = check_take(a[:, 0])
            if clip is None:
                print(f"   ✗ {problem}. Let's try that one again.")
                continue
            sf.write(USER_DIR / f"pos/{int(time.time() * 1000)}.wav", clip, SR)
            good += 1
            print("   ✓")
        input(f"\nNow press Enter and talk normally for 45 seconds about anything, WITHOUT saying “{LABEL}”…")
        a = sd.rec(45 * SR, samplerate=SR, channels=1, dtype="float32")
        for sec in range(45, 0, -5):
            print(f"   {sec}s left…   ", end="\r", flush=True)
            time.sleep(5)
        sd.wait()
        sf.write(USER_DIR / f"neg/{int(time.time())}.wav", a[:, 0], SR)
        input("\nLast one: press Enter and stay quiet for 15 seconds (room noise)…")
        a = sd.rec(15 * SR, samplerate=SR, channels=1, dtype="float32")
        sd.wait()
        sf.write(USER_DIR / f"neg/noise_{int(time.time())}.wav", a[:, 0], SR)
    print("Saved. Training now.\n")


def load_user() -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Your recordings. "Hey Mac" takes are re-checked, so old bad takes are skipped, not learned."""
    import soundfile as sf

    pos, skipped = [], 0
    for p in sorted((USER_DIR / "pos").glob("*.wav")):
        clip, _ = check_take(sf.read(p, dtype="float32")[0])
        if clip is None:
            skipped += 1
        else:
            pos.append(clip)
    if skipped:
        print(f"Skipping {skipped} of your “{LABEL}” takes that were silent, unclear or had other speech.")
    files = sorted((USER_DIR / "neg").glob("*.wav"))
    talk = [sf.read(p, dtype="float32")[0] for p in files if not p.name.startswith("noise_")]
    noise = [sf.read(p, dtype="float32")[0] for p in files if p.name.startswith("noise_")]
    return pos, talk, noise


# ---------- augmentation ----------

def noise_bank(user_noise: list[np.ndarray]) -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    bank = []
    white = rng.normal(0, 1, SR * 20).astype(np.float32)
    pink = np.cumsum(white) ; pink -= np.convolve(pink, np.ones(400) / 400, mode="same")
    for n in (white, pink.astype(np.float32)):
        bank.append(n / (np.abs(n).max() + 1e-9))
    room = CACHE / "room_noise.npy"  # optional: a recording of your quiet room
    if room.exists():
        bank.append(np.load(room).astype(np.float32))
    bank += [n for n in user_noise if n.size > SR]  # quiet-room recordings only, never your talking
    return bank


def place(clip: np.ndarray, end_at: int, length: int = CLIP) -> np.ndarray:
    """Put clip into a buffer so that it ends at sample `end_at` (may be past the end = cut off)."""
    buf = np.zeros(length, np.float32)
    start = end_at - len(clip)
    a, b = max(0, start), min(length, end_at)
    if b > a:
        buf[a:b] = clip[a - start: b - start]
    return buf


def augment(buf: np.ndarray, rng: np.random.Generator, noises: list[np.ndarray], babble: list[np.ndarray]) -> np.ndarray:
    peak = np.abs(buf).max()
    if peak > 0:
        buf = buf / peak * np.exp(rng.uniform(np.log(0.01), np.log(0.8)))  # quiet MacBook mic … loud
    level = max(np.abs(buf).max(), 0.01)
    n = noises[rng.integers(len(noises))]
    off = rng.integers(0, max(1, len(n) - len(buf)))
    seg = np.resize(n[off: off + len(buf)], len(buf))
    buf = buf + seg / (np.abs(seg).max() + 1e-9) * level * rng.uniform(0.0, 0.35)
    if babble and rng.random() < 0.3:  # someone else talking quietly in the background
        b = babble[rng.integers(len(babble))]
        buf = buf + place(b, rng.integers(len(b) // 2, len(buf) + len(b) // 2), len(buf)) / (np.abs(b).max() + 1e-9) * level * rng.uniform(0.05, 0.3)
    return buf


def to_pcm(x: np.ndarray) -> np.ndarray:
    return np.clip(x * 32767, -32768, 32767).astype(np.int16)


# ---------- features ----------

def embed_last(f, buffers: list[np.ndarray]) -> np.ndarray:
    out = []
    for i in range(0, len(buffers), 256):
        batch = np.stack([to_pcm(b) for b in buffers[i: i + 256]])
        out.append(f.embed_clips(batch, batch_size=64)[:, -WINDOW:, :])
    return np.concatenate(out) if out else np.zeros((0, WINDOW, 96), np.float32)


def stream_windows(f, audio: np.ndarray, stride: int = 2, piece_s: float = 30.0) -> np.ndarray:
    """All 16-frame windows over a long recording (one frame = 80 ms), 30 s at a time to save memory."""
    out, piece, overlap = [], int(piece_s * SR), int(2.5 * SR)
    for start in range(0, max(1, len(audio) - overlap), piece):
        emb = f._get_embeddings(to_pcm(audio[start: start + piece + overlap]))
        if len(emb) >= WINDOW:
            out.append(np.stack([emb[i - WINDOW: i] for i in range(WINDOW, len(emb) + 1, stride)]))
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, WINDOW, 96), np.float32)


def make_stream(clips: list[np.ndarray], rng: np.random.Generator, noises) -> np.ndarray:
    """Join phrases into one long recording. Gaps are long enough that "hey" + "Mac" from two
    different phrases can't accidentally form a real "Hey Mac"; each phrase gets its own volume."""
    parts = []
    for c in clips:
        parts.append(np.zeros(int(rng.uniform(1.6, 2.6) * SR), np.float32))
        parts.append(augment(c.copy(), rng, noises, []))
    s = np.concatenate(parts) if parts else np.zeros(SR, np.float32)
    n = noises[rng.integers(len(noises))]
    bed = np.resize(n, len(s)) / (np.abs(n).max() + 1e-9) * 0.004  # quiet room noise under everything
    return (s + bed).astype(np.float32)


# ---------- model ----------

def train_classifier(X: np.ndarray, y: np.ndarray, w: np.ndarray, epochs: int = 40):
    import torch
    from torch import nn

    torch.manual_seed(0)
    net = nn.Sequential(
        nn.Flatten(), nn.Dropout(0.1), nn.Linear(WINDOW * 96, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(128, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    Xt, yt, wt = (torch.tensor(a, dtype=torch.float32) for a in (X, y, w))
    n = len(Xt)
    net.train()
    for epoch in range(epochs):
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, 256):
            b = perm[i: i + 256]
            logits = net(Xt[b])[:, 0]
            loss = (nn.functional.binary_cross_entropy_with_logits(logits, yt[b], reduction="none") * wt[b]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        if (epoch + 1) % 10 == 0:
            print(f"  epoch {epoch + 1}: loss {total / n:.4f}")
    net.eval()
    lin = [m for m in net if isinstance(m, nn.Linear)]
    ln = [m for m in net if isinstance(m, nn.LayerNorm)]
    p = lambda t: t.detach().numpy().astype(np.float32)  # noqa: E731
    return {
        "w0": p(lin[0].weight.T), "b0": p(lin[0].bias), "g0": p(ln[0].weight), "beta0": p(ln[0].bias),
        "w1": p(lin[1].weight.T), "b1": p(lin[1].bias), "g1": p(ln[1].weight), "beta1": p(ln[1].bias),
        "w_out": p(lin[2].weight.T), "b_out": p(lin[2].bias),
    }


def count_activations(scores: np.ndarray, thr: float, refractory: int = 12) -> int:
    hits, last = 0, -refractory
    for i, s in enumerate(scores):
        if s >= thr and i - last >= refractory:
            hits, last = hits + 1, i
    return hits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", action="store_true", help="record your own voice first (recommended)")
    ap.add_argument("--synthetic-only", action="store_true", help="ignore saved recordings of your voice")
    ap.add_argument("--word", choices=sorted(WORDS), default="mac", help="which wake word to train")
    args = ap.parse_args()
    use_word(args.word)

    if args.record:
        record_user()
    user_pos, user_talk, user_noise = ([], [], []) if args.synthetic_only else load_user()
    personal = bool(user_pos)

    rng_py, rng = random.Random(0), np.random.default_rng(0)
    pos, neg = synthesize(rng_py)
    print(f"{len(pos)} positive clips, {len(neg)} negative clips, {len(user_pos)} of your recordings")

    f = feature_extractor(ncpu=os.cpu_count() or 4)
    noises = noise_bank(user_noise)
    babble = [c["audio"] for c in neg if c["text"] in SENTENCES]

    def positives(clips, copies):
        bufs = []
        for c in clips:
            for _ in range(copies):
                end = CLIP - int(rng.uniform(0.0, 0.3) * SR)
                bufs.append(augment(place(c, end), rng, noises, babble))
        return bufs

    def partials(clips, copies):  # "Hey Ma…" cut before the end: must NOT fire yet
        bufs = []
        for c in clips:
            for _ in range(copies):
                end = CLIP + int(rng.uniform(0.25, 0.7) * SR)
                bufs.append(augment(place(c, end), rng, noises, babble))
        return bufs

    def fit(pos_clips: list[np.ndarray], neg_clips: list[np.ndarray], my_talk: list[np.ndarray]) -> dict:
        t0 = time.time()
        Xp = embed_last(f, positives(pos_clips, 8))
        Xpart = embed_last(f, partials(pos_clips, 2))
        # Other phrases placed exactly like the positives (ending at the window's edge after silence),
        # so the model has to learn the sound of "Hey Mac", not "a short phrase just ended".
        Xaligned = embed_last(f, positives(neg_clips, 3) + partials(neg_clips, 1))
        neg_stream = make_stream(rng.permutation(np.array(neg_clips, dtype=object)).tolist(), rng, noises)
        Xn = stream_windows(f, neg_stream, stride=2)
        noise_only = np.concatenate([
            np.resize(n[o: o + CLIP], CLIP) / (np.abs(n).max() + 1e-9) * np.exp(rng.uniform(np.log(0.002), np.log(0.3)))
            for n in noises for o in rng.integers(0, max(1, len(n) - CLIP), 40)
        ]).astype(np.float32)
        Xnoise = stream_windows(f, noise_only, stride=3)
        extra = [stream_windows(f, u, stride=1) for u in my_talk + user_noise if u.size > SR * 2]
        Xuser = np.concatenate(extra) if extra else np.zeros((0, WINDOW, 96), np.float32)
        n_neg = len(Xpart) + len(Xaligned) + len(Xn) + len(Xnoise) + len(Xuser)
        print(f"  {len(Xp)} positive and {n_neg} negative windows in {time.time() - t0:.0f}s; training…")
        X = np.concatenate([Xp, Xpart, Xaligned, Xn, Xnoise, Xuser]).astype(np.float32)
        y = np.concatenate([np.ones(len(Xp)), np.zeros(n_neg)]).astype(np.float32)
        w = np.ones(len(X), np.float32)
        w[: len(Xp)] = n_neg / max(1, len(Xp)) * 0.5  # balance classes
        if len(Xuser):
            w[-len(Xuser):] = 3.0  # your own talking: extra important not to fire
        return train_classifier(X, y, w)

    out = BUNDLED_MODEL if not personal else PERSONAL_MODEL
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")

    # 1) Train without some voices (and, for a personal model, without a quarter of your takes and
    #    part of your talking), then test on exactly what it didn't see, to pick the threshold honestly.
    my_test = user_pos[::4]
    my_train = [a for i, a in enumerate(user_pos) if i % 4]
    talk_train = [t[: int(len(t) * 0.65)] for t in user_talk]
    talk_test = [t[int(len(t) * 0.65):] for t in user_talk]
    print("Step 1/2: training without some voices" + (" and some of your recordings" if personal else "")
          + ", to test on what it has never heard…")
    held = lambda c: c["voice"] in HELD_OUT  # noqa: E731
    weights = fit([c["audio"] for c in pos if not held(c)] + my_train * MY_WEIGHT,
                  [c["audio"] for c in neg if not held(c)], talk_train)
    np.savez(tmp, **weights, threshold=np.float32(0.5))
    models = {"new": Classifier(tmp)}
    if personal and BUNDLED_MODEL.exists():
        models["synthetic-only"] = Classifier(BUNDLED_MODEL)  # never saw your voice: a fair baseline

    def peaks(clf, clips, copies=1):  # the highest score while one phrase is spoken in a quiet room
        out = []
        for audio in clips:
            for _ in range(copies):
                buf = augment(np.concatenate([np.zeros(SR, np.float32), audio, np.zeros(SR, np.float32)]),
                              rng, noises, [])
                win = stream_windows(f, buf, stride=1)
                out.append(float(clf(win).max()) if len(win) else 0.0)
        return np.array(out)

    clf = models["new"]
    pos_scores = peaks(clf, [c["audio"] for c in pos if held(c)], 3)
    tricky = peaks(clf, [c["audio"] for c in neg if held(c) and c["text"] in CONFUSABLE])
    normal = peaks(clf, [c["audio"] for c in neg if held(c) and c["text"] in SENTENCES])
    print(f"\nTest on unseen synthetic voices: {len(pos_scores)} '{LABEL}', {len(tricky)} similar-sounding "
          f"phrases, {len(normal)} normal sentences")
    THRESHOLDS = (0.2, 0.3, 0.5, 0.7, 0.9, 0.95, 0.98)
    results = {}
    for thr in THRESHOLDS:
        recall, ft, fn = (pos_scores >= thr).mean(), (tricky >= thr).mean(), (normal >= thr).mean()
        results[thr] = [recall, ft, fn]
        print(f"  threshold {thr:.2f}: catches {recall:6.1%} of '{LABEL}' · fires on {ft:5.1%} of similar phrases, "
              f"{fn:5.1%} of normal sentences")

    if personal:
        minutes = sum(len(t) for t in talk_test) / SR / 60
        print(f"\nTest on YOUR voice, recordings it didn't train on: {len(my_test)} '{LABEL}' takes, "
              f"{minutes:.1f} min of you talking")
        for name, m in models.items():
            mine = peaks(m, my_test, 3)
            talk_scores = [m(stream_windows(f, t, stride=1)) for t in talk_test if len(t) > SR * 2]
            print(f"  {name} model:")
            for thr in THRESHOLDS:
                fa = sum(count_activations(sc, thr) for sc in talk_scores) / max(minutes, 1e-6)
                print(f"    threshold {thr:.2f}: catches {(mine >= thr).mean():6.1%} of your '{LABEL}' · "
                      f"{fa:4.1f} false triggers per minute of your talking")
                if name == "new":
                    results[thr] += [(mine >= thr).mean(), fa]

    # Whisper double-checks every trigger, so an occasional false trigger is harmless; missing
    # the user is not. Pick the best trade-off, judged mostly on your own voice when we have it.
    def score(thr):
        r = results[thr]
        if personal:
            return r[3] + 0.3 * r[0] - 0.5 * r[1] - 1.0 * r[2] - 0.3 * r[4]
        return r[0] - 0.5 * r[1] - 2 * r[2]
    thr = max(THRESHOLDS, key=score)
    print(f"\nChosen threshold: {thr}")
    tmp.unlink(missing_ok=True)

    # 2) Final model: every voice, including the ones held out above.
    print("\nStep 2/2: training the final model on all voices…")
    weights = fit([c["audio"] for c in pos] + user_pos * MY_WEIGHT, [c["audio"] for c in neg], user_talk)
    np.savez(out, **weights, threshold=np.float32(thr))
    print(f"\n✅ Saved {out} (threshold {thr}). Restart the assistant (or Mickey) to use it.")


if __name__ == "__main__":
    sys.exit(main())
