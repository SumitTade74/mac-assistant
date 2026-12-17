"""Talk to the Buddy server from this Mac, exactly the way the ESP32 robot will.

  uv run robot_client.py                  Enter to start talking, Enter to stop; or type a message
  uv run robot_client.py --text "hi"      send one typed message
  uv run robot_client.py --wav clip.wav   send a recording (16 kHz mono works best)
  --url ws://192.168.1.20:8765            server address (default: this Mac)
  --mute                                  don't play the replies
  --face [PORT]                           show Buddy's emotions on the ESP32 face over USB
                                          (finds the board by itself if PORT is left out)
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import queue
import threading
import time

import numpy as np
import sounddevice as sd

from robot_server import PORT, RATE, load_token

FACES = {"happy": "😊", "sad": "😢", "surprised": "😮", "thinking": "🤔", "sleepy": "😴",
         "angry": "😠", "love": "🥰", "neutral": "🙂"}


class Face:
    """The ESP32 face over USB. The firmware switches emotion when it reads a
    line like "happy". Without a board this does nothing."""

    def __init__(self, port: str | None):
        self.serial = None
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

    def show(self, emotion: str) -> None:
        if self.serial:
            self.serial.write(f"{emotion}\n".encode())


class Speaker:
    def __init__(self, mute: bool):
        self.mute = mute
        self.q: queue.Queue = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            pcm = self.q.get()
            if not self.mute:
                sd.play(np.frombuffer(pcm, "<i2").astype(np.float32) / 32768, RATE)
                sd.wait()
            self.q.task_done()

    def play(self, pcm: bytes):
        self.q.put(pcm)

    def wait(self):
        self.q.join()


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
    args = ap.parse_args()
    speaker = Speaker(args.mute)
    face = Face(args.face)

    async with websockets.connect(args.url, max_size=2**22) as ws:
        await ws.send(json.dumps({"type": "hello", "token": args.token or load_token()}))
        ready = json.loads(await ws.recv())
        print(f"Connected to {ready['name']}.")

        if args.text or args.wav:
            t0 = time.time()
            face.show("thinking")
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
                face.show("thinking")
                await ws.send(json.dumps({"type": "text", "text": typed}))
            else:
                face.show("neutral")  # listening
                pcm = await asyncio.to_thread(record_until_enter)
                t0 = time.time()
                face.show("thinking")
                await send_audio(ws, pcm)
            await receive_reply(ws, speaker, t0, face)
            await asyncio.to_thread(speaker.wait)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, EOFError):
        pass
