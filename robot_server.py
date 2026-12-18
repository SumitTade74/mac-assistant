"""Buddy: the brain for an ESP32 desk robot, running on this Mac.

The robot streams your voice over local Wi-Fi; this server turns it into text (Whisper),
thinks of a reply (Ollama, locally), speaks it (Kokoro) and sends the audio back with an
emotion for the robot's eyes. Chat only: the robot gets no access to the Mac's tools.
Buddy remembers facts about you and recent conversations in ~/.config/mac-assistant/buddy.db.

  uv run robot_server.py                 start the server (port 8765)
  uv run robot_client.py                 talk to it from this Mac (stands in for the ESP32)

Protocol (WebSocket, ws://<mac-ip>:8765). Text frames are JSON; binary frames are audio,
16 kHz mono 16-bit little-endian PCM in both directions.
  robot  -> server  {"type":"hello","token":"…"}          first message, required
                    {"type":"start"}  …binary audio…  {"type":"end"}   one spoken turn
                    {"type":"text","text":"…"}             a typed turn (for testing)
                    {"type":"stop"}                        interrupt the current reply
  server -> robot   {"type":"ready","name":"Buddy","sample_rate":16000}
                    {"type":"transcript","text":"…"}       what it heard
                    {"type":"emotion","value":"thinking"}  happy|sad|surprised|thinking|sleepy|angry|love|neutral
                    {"type":"say","text":"…","bytes":N}    then N bytes of binary audio for that sentence
                    {"type":"done"}                        end of the reply
                    {"type":"error","message":"…"}
"""

from __future__ import annotations

import asyncio
import datetime
import json
import os
import re
import secrets
import sqlite3
import subprocess
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import ollama

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from listener import transcribe  # noqa: E402
from voice import Voice, clean, split_sentences  # noqa: E402

MODEL = os.getenv("BUDDY_MODEL", "qwen3:8b")
HOME_CITY_FILE = Path.home() / ".config/mac-assistant/home_city"  # private: never in the repo


def home_city() -> str:
    """Used for weather when the user doesn't name a place: $BUDDY_CITY or ~/.config/mac-assistant/home_city."""
    if os.getenv("BUDDY_CITY"):
        return os.environ["BUDDY_CITY"]
    return HOME_CITY_FILE.read_text().strip() if HOME_CITY_FILE.exists() else ""


HOME_CITY = home_city()
WHISPER = os.getenv("ASSISTANT_WHISPER", "mlx-community/whisper-small-mlx")
PORT = int(os.getenv("BUDDY_PORT", "8765"))
CONFIG = Path.home() / ".config/mac-assistant"
DB_PATH = Path(os.getenv("BUDDY_DB", str(CONFIG / "buddy.db")))
TOKEN_PATH = CONFIG / "buddy_token"
RATE = 16_000
MAX_TURN_SECONDS = 30
HISTORY_TURNS = 16  # recent messages Buddy re-reads, so it remembers yesterday's chat
CHUNK_BYTES = 4096  # audio frame size sent to the robot (128 ms)

EMOTIONS = ["happy", "sad", "surprised", "thinking", "sleepy", "angry", "love", "neutral"]
TAG = re.compile(r"^\s*\[(\w+)\]\s*")
EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\u200d\ufe0f]+")
FACTS_FORMAT = {"type": "object", "properties": {"facts": {"type": "array", "items": {"type": "string"}}},
                "required": ["facts"]}


def user_name() -> str:
    if os.getenv("ASSISTANT_USER_NAME"):
        return os.environ["ASSISTANT_USER_NAME"]
    full = subprocess.run(["id", "-F"], capture_output=True, text=True).stdout.strip()
    return full.split()[0] if full else "my friend"


def load_token() -> str:
    """Shared secret the robot must send, so nobody else on the Wi-Fi can use the server."""
    if os.getenv("BUDDY_TOKEN"):
        return os.environ["BUDDY_TOKEN"]
    CONFIG.mkdir(parents=True, exist_ok=True)
    if not TOKEN_PATH.exists():
        TOKEN_PATH.write_text(secrets.token_urlsafe(12))
        TOKEN_PATH.chmod(0o600)
    return TOKEN_PATH.read_text().strip()


# ---------- looking things up ----------

LOOK = Path.home() / ".cache/mac-assistant/look"  # built from look.swift
WEATHER_ASK = re.compile(r"\b(weather|temperature|forecast|rain(?:ing|y)?|snow(?:ing)?|umbrella|"
                         r"how (?:hot|cold|warm) is it|is it (?:hot|cold|warm|sunny))\b", re.I)
WEATHER_PLACE = re.compile(r"\b(?:in|for|at)\s+([A-Z][\w'-]+(?:\s+[A-Z][\w'-]+)?)")
WEATHER_DAY = re.compile(r"\b(today|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.I)
# "what do you see", "can you see me", "look at this", "what am I holding": the camera is used only then
LOOK_ASK = re.compile(r"\b(what (?:do|can) you see|can you see|do you see|look at (?:me|this|that)|"
                      r"take a look|have a look|what am i (?:holding|wearing|showing)|how do i look)\b", re.I)


def look_with_camera() -> str:
    """Take one photo with the Mac's camera and list what is in it. Only use it when the user asks
    you to look, e.g. "what do you see?", "can you see me?", "what am I holding?".
    """
    if not LOOK.exists():
        return "The camera helper isn't built. Tell the user to run: swiftc -O look.swift -o ~/.cache/mac-assistant/look"
    print("  📷 one photo, looked at in memory, not saved")
    try:
        r = json.loads(subprocess.run([str(LOOK)], capture_output=True, text=True, timeout=20).stdout)
    except Exception as e:
        return f"The camera didn't work ({e})."
    if "error" in r:
        return f"The camera didn't work: {r['error']}."
    parts = [f"{r['people']} person(s) and {r['faces']} face(s) visible"]
    if r["things"]:
        parts.append("the image looks like: " + ", ".join(r["things"]))
    if r["text"]:
        parts.append("readable text: " + " | ".join(r["text"]))
    return ("Camera photo: " + "; ".join(parts) + ". These are rough labels from a simple image classifier, "
            "not a full description: say what you see casually and don't claim details you weren't given.")


WEATHER = {0: "clear sky", 1: "mostly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "fog",
           51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 56: "freezing drizzle", 57: "freezing drizzle",
           61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain", 67: "freezing rain",
           71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains", 80: "rain showers",
           81: "rain showers", 82: "heavy rain showers", 85: "snow showers", 86: "heavy snow showers",
           95: "thunderstorms", 96: "thunderstorms with hail", 99: "thunderstorms with hail"}
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def web_search(query: str) -> str:
    """Search the internet. Use it for news, sports results, prices, people, events, and anything recent
    or that you're not sure about.

    Args:
        query: What to search for, e.g. "Bayern Munich result yesterday"
    """
    from ddgs import DDGS

    results = []
    for kind in ("text", "news"):  # text search sometimes comes back empty; news is the fallback
        try:
            results = getattr(DDGS(timeout=8), kind)(query, max_results=5)
        except Exception:
            continue
        if results:
            break
    if not results:
        return "Search found nothing. Tell the user you couldn't look it up right now."
    lines = [f"- {r.get('title', '')}: {r.get('body', '')}" for r in results]
    return f"Search results for \"{query}\" (today is {datetime.date.today():%d %B %Y}):\n" + "\n".join(lines)[:1800]


def get_weather(place: str = "", day: str = "today") -> str:
    """Get the weather now or the forecast for the next 7 days.

    Args:
        place: City name, e.g. "Berlin". Leave empty for the user's home city.
        day: "today", "tomorrow", or a weekday like "saturday"
    """
    import httpx

    place = place.strip() or home_city()
    if not place:
        return "No city given and no home city set. Ask the user which city."
    try:
        geo = httpx.get("https://geocoding-api.open-meteo.com/v1/search",
                        params={"name": place, "count": 1}, timeout=8).json().get("results")
        if not geo:
            return f"Couldn't find a place called {place}."
        g = geo[0]
        w = httpx.get("https://api.open-meteo.com/v1/forecast", timeout=8, params={
            "latitude": g["latitude"], "longitude": g["longitude"], "timezone": "auto", "forecast_days": 7,
            "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m",
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max"}).json()
    except Exception as e:
        return f"Weather lookup failed ({e})."
    name = f"{g['name']}, {g.get('country', '')}".strip(", ")
    daily = w["daily"]
    day = day.strip().lower()
    today = datetime.date.fromisoformat(daily["time"][0])
    if day in ("", "today", "now"):
        i = 0
    elif day == "tomorrow":
        i = 1
    elif day in DAYS:
        i = (DAYS.index(day) - today.weekday()) % 7
    else:
        i = 0
    out = []
    if i == 0:
        c = w["current"]
        out.append(f"Now in {name}: {WEATHER.get(c['weather_code'], 'unknown')}, {c['temperature_2m']:.0f}°C "
                   f"(feels like {c['apparent_temperature']:.0f}°C), wind {c['wind_speed_10m']:.0f} km/h.")
    date = datetime.date.fromisoformat(daily["time"][i])
    out.append(f"{'Today' if i == 0 else date.strftime('%A %d %B')} in {name}: "
               f"{WEATHER.get(daily['weather_code'][i], 'unknown')}, {daily['temperature_2m_min'][i]:.0f} to "
               f"{daily['temperature_2m_max'][i]:.0f}°C, {daily['precipitation_probability_max'][i] or 0}% chance of rain.")
    return " ".join(out)


_thinks: bool | None = None


def llm_options(**extra) -> dict:
    """Arguments for every ollama.chat call. Thinking models (like qwen3:8b) get think=False:
    a spoken reply can't wait for a long hidden reasoning pass."""
    global _thinks
    if _thinks is None:
        try:
            _thinks = "thinking" in (ollama.show(MODEL).capabilities or [])
        except Exception:
            _thinks = False
    # Same num_ctx on every call: a different value would make Ollama reload the model.
    args = {"model": MODEL, "keep_alive": "2h", "options": {"num_ctx": 8192, **extra}}
    if _thinks:
        args["think"] = False
    return args


# ---------- memory ----------

class Memory:
    def __init__(self, path: Path = DB_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock:
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS facts (id INTEGER PRIMARY KEY, text TEXT UNIQUE, created TEXT);
                CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY, role TEXT, content TEXT, created TEXT);
            """)

    def add_fact(self, text: str) -> bool:
        text = text.strip().rstrip(".")
        if not text:
            return False
        with self.lock:
            cur = self.db.execute("INSERT OR IGNORE INTO facts (text, created) VALUES (?, ?)",
                                  (text, datetime.datetime.now().isoformat(timespec="seconds")))
            self.db.commit()
            return cur.rowcount > 0

    def forget(self, about: str) -> int:
        with self.lock:
            cur = self.db.execute("DELETE FROM facts WHERE text LIKE ?", (f"%{about.strip()}%",))
            self.db.commit()
            return cur.rowcount

    def facts(self) -> list[str]:
        with self.lock:
            return [r[0] for r in self.db.execute("SELECT text FROM facts ORDER BY id")]

    def add_message(self, role: str, content: str) -> None:
        with self.lock:
            self.db.execute("INSERT INTO messages (role, content, created) VALUES (?, ?, ?)",
                            (role, content, datetime.datetime.now().isoformat(timespec="seconds")))
            self.db.commit()

    def recent(self, n: int = HISTORY_TURNS) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT role, content FROM messages ORDER BY id DESC LIMIT ?", (n,)).fetchall()
        return [{"role": r, "content": c} for r, c in reversed(rows)]


# ---------- the buddy ----------

class Buddy:
    def __init__(self, memory: Memory):
        self.memory = memory
        self.name = user_name()
        self.voice = Voice()

        def forget(about: str) -> str:
            """Forget saved facts that mention something, when the user asks you to forget it.

            Args:
                about: A word or phrase the facts contain, e.g. "cricket"
            """
            n = self.memory.forget(about)
            return f"Forgot {n} fact{'s' if n != 1 else ''}."

        def get_time() -> str:
            """Get the current local date and time."""
            return datetime.datetime.now().strftime("It's %H:%M on %A, %d %B.")

        self.tools = [forget, get_time, web_search, get_weather, look_with_camera]
        self.tool_map = {f.__name__: f for f in self.tools}

    def load(self) -> None:
        print("Loading Whisper, Kokoro and the LLM…")
        transcribe(np.zeros(RATE, np.float32), WHISPER)
        self.voice.load()
        if self.voice.model is None:
            raise SystemExit("Kokoro voice is needed for the robot; check the mlx-audio install.")
        ollama.chat(messages=self.messages("hi"), tools=self.tools, **llm_options())

    def system_prompt(self) -> str:
        # Kept identical between turns so Ollama can reuse its cache of it; the changing parts
        # (facts, today's date) go in a second message right after it.
        return (
            f"You are Mickey, a small desk robot and {self.name}'s everyday friend. "
            "You talk like a close, warm, slightly playful friend: casual, curious and kind, never formal "
            "or robotic. Keep replies short, usually one to three sentences, because they are spoken aloud; "
            "sometimes ask a friendly follow-up question. No markdown, lists, emojis or URLs. "
            "Start every reply with exactly one emotion tag for your face, chosen from "
            "[happy] [sad] [surprised] [thinking] [sleepy] [angry] [love] [neutral], for example: "
            "[happy] Hey, good to see you! "
            "Only mention things the user actually told you; never invent shared memories or past events. "
            "Facts about the user are saved automatically; never say that you are saving, noting or "
            "remembering something. You can't do things on the computer; you are here to chat. "
            "You can look things up: call web_search for news, sports, prices, people and anything recent or "
            "that you aren't sure about, and get_weather for the weather; never guess those. Answer from what "
            "you found in a sentence or two, without URLs or naming websites. "
            "You have a camera: only when the user asks you to look or what you see, call look_with_camera. "
            "Never say you'll check, look something up later or be right back: you can't come back. Either "
            "call a tool now, answer, or ask the user a question."
        )

    def context(self) -> str:
        facts = self.memory.facts()
        known = "; ".join(facts) if facts else "nothing yet"
        return f"What you know about {self.name}: {known}. Today is {datetime.date.today():%A %d %B %Y}."

    def messages(self, text: str) -> list[dict]:
        return ([{"role": "system", "content": self.system_prompt()},
                 {"role": "system", "content": self.context()}]
                + self.memory.recent() + [{"role": "user", "content": text}])

    def reply(self, text: str, emit, cancel: threading.Event) -> None:
        """Think and speak (runs in the worker thread). emit(kind, payload) sends events out."""
        messages = self.messages(text)
        if WEATHER_ASK.search(text):  # weather: look it up now instead of hoping the model calls the tool
            place_m, day_m = WEATHER_PLACE.search(text), WEATHER_DAY.search(text)
            place = place_m.group(1) if place_m else ""
            if place or home_city():
                print(f"  🔧 get_weather({place or 'home'}, {day_m.group(1) if day_m else 'today'})")
                try:
                    found = get_weather(place, day_m.group(1).lower() if day_m else "today")
                except Exception as e:
                    found = f"The weather lookup failed ({e}); say you couldn't get it right now."
            else:
                found = ("You don't know which city the user is in. Ask them which city, in one short "
                         "question; don't guess and don't say you'll check later.")
            messages[-1] = {"role": "user", "content": f"{text}\n\n[Weather lookup, just done: {found}]"}
        if LOOK_ASK.search(text):  # the user asked Mickey to look: don't leave it to the model
            seen = look_with_camera()
            messages[-1] = {"role": "user", "content": f"{text}\n\n[You CAN see: you just looked through your "
                            f"camera. {seen} Answer from this, as what you see right now.]"}
        self.memory.add_message("user", text)
        spoken: list[str] = []
        emotion_sent = False

        def say(sentence: str) -> None:
            sentence = EMOJI.sub("", TAG.sub("", clean(sentence))).strip()
            sentence = re.sub(r"\[(?:%s)\]\s*" % "|".join(EMOTIONS), "", sentence)
            if sentence and not cancel.is_set():
                spoken.append(sentence)
                emit("say", (sentence, self.voice.synth(sentence)))

        for _ in range(4):  # tool rounds
            content, calls, pending = "", [], ""
            for chunk in ollama.chat(messages=messages, tools=self.tools, stream=True, **llm_options()):
                if cancel.is_set():
                    break
                msg = chunk.message
                if msg.tool_calls:
                    calls.extend(msg.tool_calls)
                if not msg.content:
                    continue
                content += msg.content
                pending += msg.content
                if not emotion_sent:
                    m = TAG.match(pending)
                    if m or len(pending) > 24 or "]" in pending:
                        value = m.group(1).lower() if m and m.group(1).lower() in EMOTIONS else "neutral"
                        emit("emotion", value)
                        emotion_sent = True
                        pending = TAG.sub("", pending, count=1)
                    else:
                        continue
                done, pending = split_sentences(pending)
                for sentence in done:
                    say(sentence)
            if cancel.is_set():
                break
            if not calls:
                if not emotion_sent:
                    emit("emotion", "neutral")
                say(pending)
                break
            messages.append(ollama.Message(role="assistant", content=content, tool_calls=calls))
            for call in calls:
                name, args = call.function.name, call.function.arguments or {}
                print(f"  🔧 {name}({args})")
                try:
                    result = self.tool_map[name](**args) if name in self.tool_map else f"Unknown tool {name}"
                except Exception as e:
                    result = f"Error: {e}"
                messages.append({"role": "tool", "content": str(result), "tool_name": name})

        if spoken:
            self.memory.add_message("assistant", " ".join(spoken))
        if not cancel.is_set():
            self.learn(text)

    def learn(self, text: str) -> None:
        """After a reply: pull lasting facts out of what the user said and save them.

        A separate, structured call is far more reliable with a small model than hoping it
        decides to call a "remember" tool mid-conversation.
        """
        if len(text.split()) < 4:
            return
        known = "\n".join(f"- {f}" for f in self.memory.facts()) or "(none)"
        n = self.name
        prompt = (
            f"Today is {datetime.date.today():%A %d %B %Y}. The user is {n}. From the message below, extract "
            f"NEW facts about {n} worth remembering for weeks: name, likes and dislikes, hobbies, food, family, "
            "friends and pets (with their names), job or studies, where they live, plans, goals, and important "
            "events or achievements with their date. Write each as a short third-person sentence starting with "
            f"\"{n}\"; turn words like today or this weekend into real dates. Ignore greetings, questions and "
            "passing moods, but still extract any facts mentioned alongside them. Skip facts already known. "
            "Return an empty list if there is nothing new.\n\n"
            "Examples (for a user called Alex, today Monday 3 March 2025):\n"
            "\"I'm so tired, my brother Sam is visiting on Saturday\" -> "
            "[\"Alex has a brother named Sam\", \"Alex's brother Sam visits on Saturday 8 March 2025\"]\n"
            "\"Guess what, I passed my driving test today!\" -> [\"Alex passed the driving test on 3 March 2025\"]\n"
            "\"What's the weather like?\" -> []\n\n"
            f"Already known:\n{known}\n\nMessage: {text}"
        )
        try:
            r = ollama.chat(messages=[{"role": "user", "content": prompt}], format=FACTS_FORMAT,
                            **llm_options(temperature=0))
            facts = json.loads(r.message.content).get("facts", [])
        except Exception as e:
            print(f"  (memory skipped: {e})")
            return
        junk = re.compile(r"\b(nothing|not mentioned|no (?:new )?(?:facts?|information)|the message|unknown)\b", re.I)
        for fact in facts[:5]:
            if not isinstance(fact, str) or not 3 < len(fact) < 200 or junk.search(fact):
                continue
            if self.memory.add_fact(fact):
                print(f"  🧠 learned: {fact}")


def to_pcm16_16k(audio24k: np.ndarray) -> bytes:
    from scipy.signal import resample_poly

    a = resample_poly(audio24k, 2, 3)
    return np.clip(a * 32767, -32768, 32767).astype("<i2").tobytes()


# ---------- WebSocket server ----------

class Server:
    def __init__(self):
        self.memory = Memory()
        self.buddy = Buddy(self.memory)
        self.token = load_token()
        self.worker = ThreadPoolExecutor(max_workers=1)  # Whisper/Kokoro (MLX) stay on one thread

    async def handle(self, ws) -> None:
        peer = ws.remote_address[0] if ws.remote_address else "?"
        try:
            hello = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
        except Exception:
            await ws.close(4000, "expected hello")
            return
        if hello.get("type") != "hello" or not secrets.compare_digest(str(hello.get("token", "")), self.token):
            print(f"✋ rejected {peer} (wrong token)")
            await ws.close(4001, "bad token")
            return
        print(f"🤖 robot connected from {peer}")
        await ws.send(json.dumps({"type": "ready", "name": "Mickey", "sample_rate": RATE}))

        audio = bytearray()
        recording = False
        task: asyncio.Task | None = None
        cancel = threading.Event()  # the current turn's; each turn gets a fresh one

        async def run_turn(pcm: bytes | None, typed: str | None, cancel: threading.Event) -> None:
            loop = asyncio.get_running_loop()
            await ws.send(json.dumps({"type": "emotion", "value": "thinking"}))
            text = typed
            if pcm is not None:
                samples = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
                text = await loop.run_in_executor(self.worker, transcribe, samples, WHISPER)
            if not text:
                await ws.send(json.dumps({"type": "transcript", "text": ""}))
                await ws.send(json.dumps({"type": "emotion", "value": "neutral"}))
                await ws.send(json.dumps({"type": "done"}))
                return
            if cancel.is_set():
                return
            print(f"🧑 {text}")
            await ws.send(json.dumps({"type": "transcript", "text": text}))

            events: asyncio.Queue = asyncio.Queue()

            def emit(kind, payload):
                loop.call_soon_threadsafe(events.put_nowait, (kind, payload))

            t0 = time.time()
            job = loop.run_in_executor(self.worker, self.buddy.reply, text, emit, cancel)
            job.add_done_callback(lambda f: loop.call_soon_threadsafe(events.put_nowait, ("end", f.exception())))
            first = True
            while True:
                kind, payload = await events.get()
                if kind == "end":
                    if payload:
                        print(f"  ⚠️ {payload}")
                        await ws.send(json.dumps({"type": "error", "message": str(payload)}))
                    break
                if kind == "emotion":
                    await ws.send(json.dumps({"type": "emotion", "value": payload}))
                elif kind == "say":
                    if cancel.is_set():
                        continue
                    sentence, audio24k = payload
                    pcm16 = to_pcm16_16k(audio24k)
                    if first:
                        print(f"  ⏱ first audio after {time.time() - t0:.2f}s")
                        first = False
                    print(f"🤖 {sentence}")
                    await ws.send(json.dumps({"type": "say", "text": sentence, "bytes": len(pcm16)}))
                    for i in range(0, len(pcm16), CHUNK_BYTES):
                        await ws.send(pcm16[i: i + CHUNK_BYTES])
            if not cancel.is_set():
                await ws.send(json.dumps({"type": "done"}))

        def start_turn(pcm=None, typed=None):
            nonlocal task, cancel
            cancel.set()  # talking over Buddy interrupts the previous reply
            cancel = threading.Event()
            task = asyncio.create_task(run_turn(pcm, typed, cancel))

        try:
            async for msg in ws:
                if isinstance(msg, bytes):
                    if recording and len(audio) < MAX_TURN_SECONDS * RATE * 2:
                        audio.extend(msg)
                    continue
                data = json.loads(msg)
                kind = data.get("type")
                if kind == "start":
                    cancel.set()
                    audio.clear()
                    recording = True
                elif kind == "end" and recording:
                    recording = False
                    start_turn(pcm=bytes(audio))
                elif kind == "text":
                    start_turn(typed=str(data.get("text", "")).strip())
                elif kind == "stop":
                    cancel.set()
        except Exception as e:  # connection dropped
            print(f"  connection closed: {e}")
        finally:
            cancel.set()
            print(f"👋 robot {peer} disconnected")

    async def main(self) -> None:
        import websockets

        self.buddy.load()
        ip = subprocess.run(["ipconfig", "getifaddr", "en0"], capture_output=True, text=True).stdout.strip()
        async with websockets.serve(self.handle, "0.0.0.0", PORT, max_size=2**22):
            print(f"\n✅ Buddy is listening on ws://{ip or 'this-mac'}:{PORT}")
            print(f"   Robot token: in {TOKEN_PATH} (put it in the ESP32 firmware)")
            print(f"   Memory: {DB_PATH} · knows {len(self.memory.facts())} facts\n")
            await asyncio.Future()


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            asyncio.run(Server().main())
        except KeyboardInterrupt:
            pass
