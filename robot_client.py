"""Talk to the Buddy server from this Mac, exactly the way the ESP32 robot will.

  uv run robot_client.py                  Enter to start talking, Enter to stop; or type a message
  uv run robot_client.py --text "hi"      send one typed message
  uv run robot_client.py --wav clip.wav   send a recording (16 kHz mono works best)
  --url ws://192.168.1.20:8765            server address (default: this Mac)
  --mute                                  don't play the replies
  --face [PORT]                           show Mickey's face on the ESP32 face over USB
                                          (finds the board by itself if PORT is left out)
  --face mickey[:HOST]                    show it on the Arduino UNO Q over Wi-Fi
                                          (HOST defaults to shakespeare.local)
  --wake                                  hands-free: say "Hey Mickey", then your question

The UNO Q link needs the token from the board's mickey app (data/link_token), copied to
~/.config/mac-assistant/mickey_link_token.
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import sounddevice as sd

from mickey_sounds import sound
from robot_server import PORT, RATE, load_token

FACES = {"happy": "😊", "sad": "😢", "surprised": "😮", "thinking": "🤔", "sleepy": "😴",
         "angry": "😠", "love": "🥰", "neutral": "🙂"}


class Face:
    """The ESP32 face over USB. The firmware switches mood when it reads a
    line like "happy", and reports every change ("mood: happy"), also when you
    tap the screen; on_mood hears those. Without a board this does nothing."""

    def __init__(self, port: str | None):
        self.serial = None
        self.on_mood = None
        self.quiet_next = ""  # status moods (listening, thinking) make no sound
        if port is None:
            return
        if port == "auto":
            found = sorted(glob.glob("/dev/cu.usbserial*") + glob.glob("/dev/cu.usbmodem*"))
            if not found:
                print("  ⚠️ no ESP32 found on USB, running without the face")
                return
            port = found[0]
        import serial

        self.serial = serial.Serial(port, 115200, timeout=0)
        time.sleep(2.5)  # opening the port resets the board; wait for it to boot
        self.serial.reset_input_buffer()
        print(f"  face: ESP32 on {port}")
        threading.Thread(target=self._read, daemon=True).start()

    def show(self, emotion: str, quiet: bool = False) -> None:
        if self.serial:
            if quiet:
                self.quiet_next = {"neutral": "idle", "thinking": "confused"}.get(emotion, emotion)
            self.serial.write(f"{emotion}\n".encode())

    def _read(self):
        last = ""
        while True:
            line = self.serial.readline().decode(errors="ignore").strip()
            if not line:
                time.sleep(0.02)
                continue
            if line.startswith("mood: "):
                mood = line[6:]
                if mood == self.quiet_next:
                    self.quiet_next = ""
                elif mood != last and self.on_mood:
                    self.on_mood(mood)
                last = mood


class MickeyLink:
    """Mickey's face on the Arduino UNO Q, over Wi-Fi (the board's mickey app, port 8770).
    Same interface as Face. The board reports its own reactions ("mood"), so the Mac can
    play the chirp, and screen touches ("touch": tap / hold)."""

    TOKEN = Path.home() / ".config/mac-assistant/mickey_link_token"

    def __init__(self, host: str, port: int = 8770):
        self.addr = (host, port)
        self.on_mood = None
        self.on_touch = None
        self.sock = None
        self.lock = threading.Lock()
        if not self.TOKEN.exists():
            print(f"  ⚠️ no {self.TOKEN}: copy the board's data/link_token there; running without the face")
            return
        self.token = self.TOKEN.read_text().strip()
        self.connected = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()
        self.connected.wait(3)  # so the first moods aren't lost

    CHIRPS = {"happy", "sad", "surprised", "sleepy", "angry", "love", "laugh", "confused"}

    def show(self, emotion: str, quiet: bool = False) -> None:
        # Mickey's chirp for a reply's emotion plays on the Mac, so it works even with the board off.
        # Status moods (listening, thinking) are quiet.
        if not quiet and emotion in self.CHIRPS and self.on_mood:
            self.on_mood(emotion)
        with self.lock:
            if self.sock:
                try:
                    self.sock.sendall((json.dumps({"face": emotion}) + "\n").encode())
                except OSError:
                    self.sock = None

    def _run(self):
        warned = False
        while True:
            try:
                sock = socket.create_connection(self.addr, timeout=5)
                sock.sendall((json.dumps({"token": self.token}) + "\n").encode())
                f = sock.makefile("r", encoding="utf-8")
                reply = json.loads(f.readline() or "{}")
                if "ok" not in reply:
                    print(f"  ⚠️ Mickey's face refused the link: {reply.get('error', reply)}")
                    return
                sock.settimeout(None)
                with self.lock:
                    self.sock = sock
                self.connected.set()
                print(f"  face: Mickey on {self.addr[0]}")
                warned = False
                for line in f:
                    msg = json.loads(line)
                    if msg.get("event") == "mood" and self.on_mood:
                        self.on_mood(msg["value"])
                    elif msg.get("event") == "touch" and self.on_touch:
                        self.on_touch(msg["value"])
            except (OSError, ValueError) as e:
                if not warned:
                    print(f"  ⚠️ Mickey's face not reachable ({e}); retrying in the background")
                    warned = True
                self.connected.set()  # don't keep the caller waiting
            with self.lock:
                self.sock = None
            time.sleep(3)


def make_face(arg: str | None):
    if arg and arg.split(":")[0] == "mickey":
        return MickeyLink(arg.split(":", 1)[1] if ":" in arg else "shakespeare.local")
    return Face(arg)


class Speaker:
    def __init__(self, mute: bool, face: "Face"):
        self.mute = mute
        self.face = face  # moves Mickey's mouth while a reply plays
        self.q: queue.Queue = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            pcm, talk = self.q.get()
            try:
                if not self.mute and pcm:
                    if talk:
                        self.face.show("talk")
                    self._play(np.frombuffer(pcm, "<i2").astype(np.float32) / 32768)
                    if talk and self.q.empty():
                        self.face.show("quiet")
            except Exception as e:  # never let one bad sound stop Mickey from talking
                print(f"  ⚠️ couldn't play sound: {e}")
            finally:
                self.q.task_done()

    _player = None

    def _play(self, audio: np.ndarray) -> None:
        """Play in a separate player process (see run_player). If a speaker disappears
        mid-sentence (unplugging a monitor), the sound library can crash; then only the player
        dies, and a fresh one, which finds the current speaker, plays the sentence again."""
        pcm = np.clip(audio * 32767, -32768, 32767).astype("<i2").tobytes()
        for attempt in range(2):
            if self._player is None or self._player.poll() is not None:
                self._player = subprocess.Popen([sys.executable, __file__, "--player"],
                                                stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            try:
                self._player.stdin.write(len(pcm).to_bytes(4, "little") + pcm)
                self._player.stdin.flush()
                if self._player.stdout.readline().strip() == b"done":
                    return
            except (BrokenPipeError, OSError):
                pass
            self._player.kill()
            self._player = None
            print("  🔈 speaker changed, switching to the current one")

    def play(self, pcm: bytes, talk: bool = True):
        """Queue audio; talk=True moves Mickey's mouth while it plays."""
        self.q.put((pcm, talk))

    def wait(self):
        self.q.join()


def run_player() -> None:
    """Child process: play 16-bit PCM clips from stdin (4-byte length, then the bytes), answer
    "done" after each. Exits on a sound error, so the parent starts a fresh one."""
    import sys as _sys

    inp, out = _sys.stdin.buffer, _sys.stdout.buffer
    while True:
        head = inp.read(4)
        if len(head) < 4:
            return
        pcm = inp.read(int.from_bytes(head, "little"))
        try:
            sd.play(np.frombuffer(pcm, "<i2").astype(np.float32) / 32768, RATE)
            sd.wait()
        except sd.PortAudioError:
            _sys.exit(3)
        out.write(b"done\n")
        out.flush()



async def receive_reply(ws, speaker: Speaker, t0: float, face: Face) -> None:
    """Print events and play audio until the server says the reply is done."""
    first = True
    while True:
        msg = await ws.recv()
        data = json.loads(msg)
        kind = data["type"]
        if kind == "transcript":
            print(f"  heard: “{data['text']}”" if data["text"] else "  (didn't catch that)")
        elif kind == "emotion":
            print(f"  face: {FACES.get(data['value'], '🙂')} {data['value']}")
            face.show(data["value"])
        elif kind == "say":
            pcm, need = bytearray(), data["bytes"]
            while len(pcm) < need:
                pcm.extend(await ws.recv())
            if first:
                print(f"  ⏱ first audio {time.time() - t0:.2f}s after you finished")
                first = False
            print(f"🤖 {data['text']}")
            speaker.play(bytes(pcm))
        elif kind == "error":
            print(f"  ⚠️ {data['message']}")
        elif kind == "done":
            return


def record_until_enter() -> bytes:
    chunks: list[np.ndarray] = []
    with sd.InputStream(samplerate=RATE, channels=1, dtype="int16",
                        callback=lambda d, f, t, s: chunks.append(d[:, 0].copy())):
        input("🎙️  Listening… press Enter to stop.")
    return np.concatenate(chunks).astype("<i2").tobytes() if chunks else b""


async def send_audio(ws, pcm: bytes) -> None:
    await ws.send(json.dumps({"type": "start"}))
    for i in range(0, len(pcm), 2048):  # stream it in small pieces, like the robot does
        await ws.send(pcm[i: i + 2048])
    await ws.send(json.dumps({"type": "end"}))


def load_wav(path: str) -> bytes:
    import soundfile as sf
    from scipy.signal import resample_poly

    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != RATE:
        audio = resample_poly(audio, RATE, sr)
    return np.clip(audio * 32767, -32768, 32767).astype("<i2").tobytes()


async def main() -> None:
    import websockets

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=f"ws://localhost:{PORT}")
    ap.add_argument("--token", default=None)
    ap.add_argument("--text")
    ap.add_argument("--wav")
    ap.add_argument("--mute", action="store_true")
    ap.add_argument("--face", nargs="?", const="auto", default=None)
    ap.add_argument("--wake", action="store_true")
    args = ap.parse_args()
    face = make_face(args.face)
    speaker = Speaker(args.mute, face)
    face.on_mood = lambda mood: speaker.play(sound(mood), talk=False)  # a chirp for each reaction

    async with websockets.connect(args.url, max_size=2**22) as ws:
        await ws.send(json.dumps({"type": "hello", "token": args.token or load_token()}))
        ready = json.loads(await ws.recv())
        print(f"Connected to {ready['name']}.")

        if args.wake:
            await wake_loop(ws, speaker, face)
            return

        if args.text or args.wav:
            t0 = time.time()
            face.show("thinking", quiet=True)
            if args.text:
                print(f"🧑 {args.text}")
                await ws.send(json.dumps({"type": "text", "text": args.text}))
            else:
                await send_audio(ws, load_wav(args.wav))
            await receive_reply(ws, speaker, t0, face)
            speaker.wait()
            return

        print("Press Enter to talk (Enter again to stop), or type a message. Ctrl+C to quit.\n")
        while True:
            typed = (await asyncio.to_thread(input, "› ")).strip()
            if typed:
                t0 = time.time()
                face.show("thinking", quiet=True)
                await ws.send(json.dumps({"type": "text", "text": typed}))
            else:
                face.show("neutral", quiet=True)  # listening
                pcm = await asyncio.to_thread(record_until_enter)
                t0 = time.time()
                face.show("thinking", quiet=True)
                await send_audio(ws, pcm)
            await receive_reply(ws, speaker, t0, face)
            await asyncio.to_thread(speaker.wait)


DEBUG = os.getenv("ASSISTANT_DEBUG") == "1"
STRONG_WAKE = 0.97      # the wake model is this sure: trust it even if Whisper misspells "Mickey"
CHAT_WINDOW = float(os.getenv("MICKEY_CHAT_WINDOW", "20"))  # seconds he stays awake for your next words
STOP_WORDS = {"stop", "thanks", "thank you", "that's all", "bye", "goodbye", "bye mickey", "thanks mickey"}


async def wake_loop(ws, speaker: Speaker, face) -> None:
    """Hands-free: nothing is turned into text until the "Hey Mickey" model fires, and only
    what follows the wake word is sent to the brain. After each answer you have a few
    seconds (CHAT_WINDOW) to keep talking without saying "Hey Mickey" again; after that
    much silence he goes back to sleep."""
    from listener import Listener, split_wake
    from robot_server import WHISPER
    from wakeword import WakeWordDetector

    detector = WakeWordDetector(word="mickey")
    listener = Listener(WHISPER)
    print(f"Wake word model: {detector.path.name} (threshold {detector.threshold:.2f}). Loading Whisper…")
    listener.warm_up()
    listener.start()

    print('Say "Hey Mickey". Ctrl+C to quit.\n')

    async def listen_window() -> str:
        """Your next words, or "" after CHAT_WINDOW seconds without speech (noise doesn't count)."""
        deadline = time.monotonic() + CHAT_WINDOW
        while (left := deadline - time.monotonic()) > 0.5:
            audio = await asyncio.to_thread(listener.next_utterance, left)
            if audio is None:
                return ""
            text = await asyncio.to_thread(listener.transcribe, audio)
            if text:
                return text
        return ""

    async def ask(text: str) -> None:
        print(f"🧑 {text}")
        t0 = time.time()
        face.show("thinking", quiet=True)
        listener.mute()  # don't hear Mickey's own voice
        await ws.send(json.dumps({"type": "text", "text": text}))
        await receive_reply(ws, speaker, t0, face)
        await asyncio.to_thread(speaker.wait)
        listener.unmute()

    while True:
        wake_audio, score = await asyncio.to_thread(listener.wait_for_wake, detector)
        if (Path.home() / ".config/mac-assistant/paused").exists():  # wake-word training is recording
            continue
        face.show("surprised", quiet=True)  # perks up while listening
        audio = np.concatenate([wake_audio, await asyncio.to_thread(listener.continue_speech)])
        text = await asyncio.to_thread(listener.transcribe, audio)
        woke, command = split_wake(text, "mickey")
        if not woke and score >= STRONG_WAKE and len(text.split()) <= 2:
            woke, command = True, ""
        if not woke:
            if DEBUG:
                print(f"  · false alarm ({score:.2f}): “{text}”")
            face.show("neutral", quiet=True)
            continue
        print(f"  · Hey Mickey ({score:.2f})")
        if not command:  # just "Hey Mickey": a happy chirp, then listen for the question
            speaker.play(sound("happy"), talk=False)
            await asyncio.to_thread(speaker.wait)
            listener.flush()
            print(f"  👂 listening ({CHAT_WINDOW:.0f} s)…")
            command = await listen_window()
        while command:
            if command.lower().strip(" .!?,") in STOP_WORDS:
                face.show("happy")
                break
            await ask(command)
            face.show("neutral", quiet=True)
            print(f"  👂 still listening ({CHAT_WINDOW:.0f} s)…")
            command = await listen_window()  # no wake word needed
        print('  💤 back to sleep. Say "Hey Mickey" to wake him.\n')
        face.show("sleepy", quiet=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--player"]:
        run_player()
        sys.exit(0)
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, EOFError):
        pass
