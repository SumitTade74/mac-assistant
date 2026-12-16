"""Mac voice assistant.

Default: always listening for "Hey Mac", with a Siri-style overlay and a menu bar icon.
  "Hey Mac, open Chrome"  -> runs at once
  "Hey Mac" ... "what's in my inbox?"  -> chime, then listens for the command
After it answers you can keep talking for a few seconds without saying "Hey Mac" again.

  uv run assistant.py               wake word + overlay (you can also type commands in the terminal)
  uv run assistant.py --push        old push-to-talk mode (Enter to talk)
  uv run assistant.py --no-hud      wake word, terminal only
  uv run assistant.py --add-mail you@gmail.com   save an email account for check_email
  uv run assistant.py --install     run in the background and start at every login
  uv run assistant.py --uninstall   stop that and remove it from login
  uv run assistant.py --mic-test    live meter: does it hear you?
"""

from __future__ import annotations

import argparse
import datetime
import fcntl
import getpass
import os
import plistlib
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import ollama
import sounddevice as sd

import mac_tools
from listener import SAMPLE_RATE, Listener, split_wake
from mac_tools import TOOL_MAP, TOOLS
from voice import Voice, split_sentences

MODEL = os.getenv("ASSISTANT_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
WHISPER = os.getenv("ASSISTANT_WHISPER", "mlx-community/whisper-small-mlx")
KEEP_ALIVE = os.getenv("ASSISTANT_KEEP_ALIVE", "2h")  # how long Ollama keeps the model in memory
FOLLOW_UP_SECONDS = float(os.getenv("ASSISTANT_FOLLOW_UP", "6"))
DEBUG = os.getenv("ASSISTANT_DEBUG") == "1"
PAUSE_FILE = Path.home() / ".config/mac-assistant/paused"
STRONG_WAKE = 0.97  # a wake score this high is trusted even if Whisper misspells "Hey Mac"  # print speech heard without the wake word


def _user_first_name() -> str:
    """The Mac account's first name, so the assistant can address its owner."""
    try:
        full = subprocess.run(["id", "-F"], capture_output=True, text=True).stdout.strip()
        return full.split()[0] if full else "the user"
    except Exception:
        return "the user"


USER_NAME = os.getenv("ASSISTANT_USER_NAME") or _user_first_name()
MAX_HISTORY = 12
NUM_CTX = 8192

STOP_PHRASES = {"stop", "cancel", "never mind", "nevermind", "nothing", "that's all", "that's it",
                "no thanks", "no thank you", "thank you", "thanks", "goodbye", "bye"}
CHIME = "/System/Library/Sounds/Tink.aiff"

# Tools whose result is already a good spoken reply ("Opened YouTube."): skip a second LLM call.
# Only tools that return raw data (emails, shortcut output) go back to the model to be summarized.
NEEDS_SUMMARY = {"check_email", "run_shortcut"}


def system_prompt() -> str:
    # Keep this identical between requests (no clock time): Ollama then reuses its cache of
    # the prompt and tool list, and only has to read the new words.
    profiles = "; ".join(
        f"{p['name']} ({p['email'] or 'no email'})" for p in mac_tools.chrome_profiles().values()
    )
    accounts = ", ".join(mac_tools.mail_accounts()) or "none set up yet"
    return (
        f"You are Mac, a friendly voice assistant running locally on {USER_NAME}'s Mac. "
        "Talk like a helpful person, warm and natural, not like a machine. "
        "Your words are spoken aloud: no markdown, no lists, no emojis, no URLs. "
        "Usually answer in one or two short sentences; when summarizing emails or search results, "
        "use at most four sentences and mention only what matters. "
        "Use a tool whenever the user asks you to do something on the Mac or needs information "
        "a tool can get. Call the tool right away instead of saying what you will do. "
        "Never claim you did something unless a tool did it. "
        "You cannot know the time, battery, emails, files or anything on this Mac without calling a tool; "
        "never guess them, and only report what a tool returned. "
        "Web apps like Gmail, Outlook, Teams or YouTube open with open_website. "
        "Speech is transcribed, so an email address may arrive garbled, like "
        "'jane doe 42 at the rate gmail dot com' or 'at the red gmail.com': that means @gmail.com, "
        "it is a person's address, not a website. "
        f"Google Chrome profiles: {profiles or 'none found'}. "
        "When the user names no profile, leave chrome_profile empty, and keep using the profile "
        "mentioned earlier in the conversation. Never ask which profile; just act. "
        f"Email accounts readable with check_email: {accounts}. "
        "To say which emails are important, call check_email and prefer ones Gmail marks IMPORTANT, "
        "ones from real people, and anything about deadlines, money, meetings or security; skip newsletters and promotions. "
        f"Today is {datetime.date.today():%A %d %B %Y}."
    )


# ---------- speech out ----------

def dim(text: str) -> str:
    return f"\033[2m{text}\033[0m" if sys.stdout.isatty() else text


def chime() -> None:
    subprocess.Popen(["afplay", CHIME])


# ---------- fast path: simple commands skip the LLM ----------

def fast_route(text: str) -> str | None:
    t = text.lower().strip().rstrip(".!?")
    if m := re.fullmatch(r"(?:please )?(?:open|launch|start) (?:the )?(.+)", t):
        target = m.group(1)
        # Only plain "open X"; anything with a profile, bookmark, etc. goes to the LLM.
        if len(target.split()) <= 3 and not re.search(
            r"\b(in|on|from|with|and|profile|tab|bookmark|mail|mails|email|emails|my)\b", target
        ):
            return mac_tools.open_app(target)
    if m := re.search(r"volume (?:to )?(\d{1,3})", t):
        return mac_tools.set_volume(int(m.group(1)))
    if t in {"mute", "mute volume"}:
        return mac_tools.set_volume(0)
    if re.fullmatch(r"(?:pause|play|resume)(?: the)?(?: music| song| spotify)?", t):
        return mac_tools.media_play_pause("Spotify")
    if re.fullmatch(r"what(?:'s| is) the time|what time is it", t):
        return mac_tools.get_time()
    if re.search(r"\bbattery\b", t) and len(t.split()) <= 8:
        return mac_tools.battery_status()
    return None


# ---------- LLM with tool calling ----------

_thinks: bool | None = None


def chat_options() -> dict:
    """Arguments for every ollama.chat call. `think` is only sent to models that support it."""
    global _thinks
    if _thinks is None:
        try:
            _thinks = "thinking" in (ollama.show(MODEL).capabilities or [])
        except Exception:
            _thinks = False
    opts = {"options": {"num_ctx": NUM_CTX}, "keep_alive": KEEP_ALIVE}
    if _thinks:
        opts["think"] = False
    return opts


def warm_up_llm() -> None:
    """Load the model and cache the system prompt + tools, so the first command is quick."""
    ollama.chat(
        model=MODEL, tools=TOOLS, **chat_options(),
        messages=[{"role": "system", "content": system_prompt()}, {"role": "user", "content": "hi"}],
    )


def ask_llm(history: list[dict], text: str, on_tool=None, on_sentence=None) -> str:
    """Ask the model; stream its words to on_sentence one sentence at a time."""
    history.append({"role": "user", "content": text})
    messages = [{"role": "system", "content": system_prompt()}] + history[-MAX_HISTORY:]

    for _ in range(5):  # allow a few tool rounds
        content, calls, pending = "", [], ""
        for chunk in ollama.chat(model=MODEL, messages=messages, tools=TOOLS, stream=True, **chat_options()):
            msg = chunk.message
            if msg.tool_calls:
                calls.extend(msg.tool_calls)
            if msg.content:
                content += msg.content
                if on_sentence and not calls:
                    pending += msg.content
                    done, pending = split_sentences(pending)
                    for sentence in done:
                        on_sentence(sentence)

        if not calls:
            if on_sentence and pending.strip():
                on_sentence(pending)
            reply = content.strip() or "Done."
            history.append({"role": "assistant", "content": reply})
            return reply

        messages.append(ollama.Message(role="assistant", content=content, tool_calls=calls))
        results = []
        for call in calls:
            name, args = call.function.name, call.function.arguments or {}
            print(f"🔧 {name}({args})")
            if on_tool:
                on_tool(name)
            try:
                result = TOOL_MAP[name](**args) if name in TOOL_MAP else f"Unknown tool {name}"
            except Exception as e:  # report tool errors back to the model
                result = f"Error: {e}"
            results.append(str(result))
            messages.append({"role": "tool", "content": str(result), "tool_name": name})

        if not any(c.function.name in NEEDS_SUMMARY for c in calls):
            reply = " ".join(results)
            history.append({"role": "assistant", "content": reply})
            return reply

    return "Sorry, I got stuck doing that."


TOOL_STATUS = {
    "check_email": "Reading your inbox…",
    "open_website": "Opening…",
    "open_app": "Opening…",
    "open_chrome_bookmark": "Opening bookmark…",
    "open_chrome_profile": "Opening Chrome…",
    "web_search": "Searching…",
    "find_file": "Looking for the file…",
    "run_shortcut": "Running shortcut…",
}


def respond(text: str, history: list[dict], hud, on_sentence=None) -> str:
    """Run one command and return the reply text (sentences may already have gone to on_sentence)."""
    hud.heard(text)
    try:
        return fast_route(text) or ask_llm(
            history, text,
            on_tool=lambda name: hud.thinking(TOOL_STATUS.get(name, "Working…")),
            on_sentence=on_sentence,
        )
    except Exception as e:
        return f"Something went wrong: {e}"


def reply_aloud(text: str, history: list[dict], hud, voice: Voice) -> str:
    """Answer a command out loud, starting to speak as soon as the first sentence is ready."""
    spoken: list[str] = []

    def on_sentence(sentence: str) -> None:
        spoken.append(sentence)
        hud.speaking(" ".join(spoken))
        voice.say(sentence)

    reply = respond(text, history, hud, on_sentence)
    if not spoken:  # fast path, tool result or error: speak it all now
        hud.speaking(reply)
        voice.speak(reply)
    print(f"🤖 {reply}")
    voice.wait()
    return reply


def load_detector():
    """The dedicated "Hey Mac" model, or None to fall back to Whisper-based wake detection."""
    if os.getenv("ASSISTANT_WAKE", "model") == "whisper":
        return None
    try:
        from wakeword import WakeWordDetector

        det = WakeWordDetector()
        print(f"Wake word model: {det.path} (threshold {det.threshold:.2f})")
        return det
    except Exception as e:
        print(f"(wake word model unavailable, using Whisper to spot “Hey Mac”: {e})")
        return None


def is_stop(text: str) -> bool:
    return text.lower().strip(" .!?,") in STOP_PHRASES


# ---------- wake-word mode ----------

class Assistant:
    def __init__(self, hud):
        self.hud = hud
        self.history: list[dict] = []
        self.lock = threading.Lock()  # one command at a time (voice or typed)
        self.listener = Listener(WHISPER, on_level=hud.level)
        self.voice = Voice()
        self.detector = load_detector()

    def handle(self, text: str) -> None:
        with self.lock:
            print(f"🧑 {text}")
            self.listener.mute()
            try:
                reply_aloud(text, self.history, self.hud, self.voice)
            finally:
                self.listener.unmute()

    def conversation(self, first: str) -> None:
        """Answer, then keep listening briefly for a follow-up without the wake word."""
        text = first
        while True:
            if is_stop(text):
                self.hud.hide()
                return
            self.handle(text)
            self.hud.listening("Anything else?")
            audio = self.listener.next_utterance(timeout=FOLLOW_UP_SECONDS)
            text = self._usable(audio)
            if not text:
                self.hud.hide()
                return

    def _usable(self, audio) -> str:
        if audio is None or self.hud.paused:
            return ""
        self.hud.thinking("…")
        text = self.listener.transcribe(audio)
        woke, rest = split_wake(text)
        return rest if woke else text

    def voice_loop(self) -> None:
        print("Loading speech and voice models…")
        self.listener.warm_up()
        self.voice.load()
        ensure_ollama()
        warm_up_llm()
        self.listener.start()
        print('✅ Ready. Say "Hey Mac" (or type a command below). Ctrl+C to quit.\n')

        while True:
            if self.detector:
                command = self._wait_dedicated()
            else:
                command = self._wait_whisper()
            if command is None:
                continue
            if not command:
                chime()
                self.hud.listening()
                command = self._usable(self.listener.next_utterance(timeout=FOLLOW_UP_SECONDS))
                if not command:
                    self.hud.hide()
                    continue
            self.conversation(command)

    def _wait_dedicated(self) -> str | None:
        """Wake-word model: nothing is transcribed until it hears "Hey Mac".

        Returns the command after the wake phrase ("" if there was none), or None for a false alarm.
        """
        wake_audio, score = self.listener.wait_for_wake(self.detector)
        if self.hud.paused or PAUSE_FILE.exists():  # paused from the menu, or while training the wake word
            return None
        self.hud.listening()
        audio = np.concatenate([wake_audio, self.listener.continue_speech()])
        text = self.listener.transcribe(audio)  # Whisper double-checks and reads the command
        woke, command = split_wake(text)
        if not woke and score >= STRONG_WAKE and len(text.split()) <= 2:
            woke, command = True, ""  # the model is sure; Whisper just misspelled "Hey Mac"
        if not woke:
            if DEBUG:
                print(dim(f"  · false alarm ({score:.2f}): “{text}”"))
            self.hud.hide()
            return None
        print(dim(f"  · wake word ({score:.2f})"))
        return command

    def _wait_whisper(self) -> str | None:
        """Fallback without a trained model: transcribe speech and look for "Hey Mac"."""
        audio = self.listener.next_utterance()
        if self.hud.paused or PAUSE_FILE.exists():
            return None
        text = self.listener.transcribe(audio)
        woke, command = split_wake(text)
        if not woke:
            if DEBUG:  # never record what people say unless debugging is switched on
                print(dim(f"  · heard “{text}” (no “Hey Mac”)"))
            return None
        print(dim("  · wake word"))
        return command

    def stdin_loop(self) -> None:
        while True:
            try:
                typed = input().strip()
            except (EOFError, KeyboardInterrupt):
                return
            if typed.lower() in {"quit", "exit"}:
                os._exit(0)
            if typed:
                self.handle(typed)
                self.hud.hide(after=4)


def ensure_ollama() -> None:
    """At login the assistant can start before Ollama: launch it and wait."""
    for attempt in range(90):
        try:
            ollama.list()
            return
        except Exception:
            if attempt == 0:
                print("Starting Ollama…")
                subprocess.run(["open", "-ga", "Ollama"])
            time.sleep(2)
    raise RuntimeError("Ollama isn't running; open the Ollama app.")


_lock_file = None


def single_instance() -> bool:
    """Only one copy may listen for "Hey Mac", or both would answer."""
    global _lock_file
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    _lock_file = open(LOCK, "w")
    try:
        fcntl.flock(_lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def run_wake(use_hud: bool) -> None:
    if not single_instance():
        print("Mac Assistant is already running in the background (◉ in the menu bar).\n"
              "Quit it from that menu first, or stop the login item: uv run assistant.py --uninstall")
        return
    hud = None
    if use_hud:
        try:
            from hud import HUD
            hud = HUD(login_item=(login_enabled, set_login))
        except Exception as e:  # keep working in the terminal if the overlay can't start
            print(f"(overlay unavailable: {e})")
    if hud is None:
        from hud import NullHUD
        hud = NullHUD()

    assistant = Assistant(hud)
    print(f"Mac assistant · model {MODEL}")
    if sys.stdin.isatty():
        threading.Thread(target=assistant.stdin_loop, daemon=True).start()

    if hasattr(hud, "run"):
        threading.Thread(target=_guard(assistant.voice_loop), daemon=True).start()
        hud.run()  # AppKit owns the main thread
        os._exit(0)
    else:
        try:
            assistant.voice_loop()
        except KeyboardInterrupt:
            pass


def _guard(fn):
    def run():
        try:
            fn()
        except Exception as e:
            print(f"Voice loop crashed: {e}")
            os._exit(1)
    return run


# ---------- push-to-talk mode ----------

def run_push() -> None:
    from hud import NullHUD

    hud = NullHUD()
    listener = Listener(WHISPER)
    history: list[dict] = []
    print(f"Mac assistant · model {MODEL}")
    print("Press Enter to talk, or type a command. Type 'quit' to exit.\n")
    voice = Voice()
    voice.load()
    warm_up_llm()

    while True:
        try:
            typed = input("› ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if typed.lower() in {"quit", "exit"}:
            break
        if typed:
            text = typed
        else:
            chunks: list[np.ndarray] = []
            with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                callback=lambda d, f, t, s: chunks.append(d[:, 0].copy())):
                input("🎙️  Listening… press Enter to stop.")
            text = listener.transcribe(np.concatenate(chunks) if chunks else np.zeros(0, np.float32))
        if not text:
            print("(didn't catch that)")
            continue
        print(f"🧑 {text}")
        reply_aloud(text, history, hud, voice)


# ---------- start at login (LaunchAgent) ----------

HERE = Path(__file__).resolve().parent
LABEL = "local.mac-assistant"
PLIST = Path.home() / "Library/LaunchAgents" / f"{LABEL}.plist"
LOG = Path.home() / "Library/Logs/mac-assistant.log"
LOCK = Path.home() / ".config/mac-assistant/run.lock"
DOMAIN = f"gui/{os.getuid()}"


def login_enabled() -> bool:
    return PLIST.exists()


def set_login(on: bool) -> None:
    """Menu switch: only adds/removes the login item; the running copy keeps running."""
    if not on:
        PLIST.unlink(missing_ok=True)
        return
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    env = {
        "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        "PYTHONUNBUFFERED": "1",
    }
    for key in ("ASSISTANT_MODEL", "ASSISTANT_WHISPER", "ASSISTANT_VOICE", "ASSISTANT_FOLLOW_UP",
                "ASSISTANT_VAD_THRESHOLD", "ASSISTANT_VOICE_SPEED", "ASSISTANT_TTS", "ASSISTANT_KEEP_ALIVE"):
        if os.getenv(key):
            env[key] = os.environ[key]
    with open(PLIST, "wb") as f:
        plistlib.dump({
            "Label": LABEL,
            "ProgramArguments": [str(HERE / ".venv/bin/python"), str(HERE / "assistant.py")],
            "WorkingDirectory": str(HERE),
            "RunAtLoad": True,
            "KeepAlive": {"SuccessfulExit": False},  # restart after a crash, not after Quit
            "ThrottleInterval": 15,
            "ProcessType": "Interactive",
            "EnvironmentVariables": env,
            "StandardOutPath": str(LOG),
            "StandardErrorPath": str(LOG),
        }, f)


def install() -> None:
    set_login(True)
    subprocess.run(["launchctl", "bootout", f"{DOMAIN}/{LABEL}"], capture_output=True)
    for _ in range(10):  # the old copy may take a few seconds to stop
        r = subprocess.run(["launchctl", "bootstrap", DOMAIN, str(PLIST)], capture_output=True, text=True)
        if r.returncode == 0:
            break
        time.sleep(1)
    else:
        sys.exit(f"launchctl failed: {r.stderr.strip()}")
    print("✅ Mac Assistant now runs in the background and starts at every login.\n"
          "   Say “Hey Mac” once ◉ appears in the menu bar (about 10 seconds).\n"
          f"   Log: {LOG}\n"
          "   Stop it for good: uv run assistant.py --uninstall")


def uninstall() -> None:
    subprocess.run(["launchctl", "bootout", f"{DOMAIN}/{LABEL}"], capture_output=True)
    PLIST.unlink(missing_ok=True)
    print("Removed: Mac Assistant no longer starts at login and has been stopped.")


# ---------- setup: email accounts ----------

def add_mail(address: str) -> None:
    address = address.strip().lower()
    print(f"Adding {address}.")
    if mac_tools.imap_host(address) == "imap.gmail.com":
        print(
            "Gmail needs an App Password (your normal password won't work):\n"
            "  1. Turn on 2-Step Verification for this Google account.\n"
            "  2. Open https://myaccount.google.com/apppasswords while signed in as this account.\n"
            "  3. Create one called 'Mac Assistant' and paste the 16 letters below.\n"
        )
    password = getpass.getpass("App password: ").replace(" ", "").strip()
    if not password:
        sys.exit("No password entered.")
    try:
        mac_tools.imap_login(address, password).logout()
    except Exception as e:
        sys.exit(f"Sign-in failed: {e}")
    mac_tools.keychain_set(address, password)
    cfg = mac_tools.load_config()
    accounts = cfg.setdefault("mail_accounts", [])
    if address not in accounts:
        accounts.append(address)
    mac_tools.save_config(cfg)
    print(f"✅ Signed in and saved to the macOS Keychain. Accounts: {', '.join(accounts)}")


def mic_test(seconds: int = 30) -> None:
    """Live meter: voice level and the "Hey Mac" model's score. Other speech is not transcribed."""
    import time
    from listener import VAD_ON

    listener = Listener(WHISPER)
    detector = load_detector()
    if detector is None:
        sys.exit("No wake word model. Train one: uv run train_wake.py")
    print(f"Mic: {sd.query_devices(kind='input')['name']}.")
    print(f"Say “Hey Mac” several times, and also talk normally. {seconds}s.\n")
    listener.start()
    end, last_hit = time.time() + seconds, 0.0
    peak = 0.0
    while time.time() < end:
        frame = listener.q.get()
        p = listener.speech_prob(frame)
        score = detector.process(frame)
        peak = max(peak * 0.9, score)
        mark = int(detector.threshold * 30)
        bar = ("█" * int(peak * 30)).ljust(30)
        print(f"\r voice {'▮' if p > VAD_ON else '▯'}   Hey Mac score {bar[:mark]}|{bar[mark + 1:]} {peak:.2f}",
              end="", flush=True)
        if score >= detector.threshold and time.time() - last_hit > 1.0:
            last_hit = time.time()
            print(f"\n  ✅ “Hey Mac” detected ({score:.2f})")
    print("\n\nIf it misses you, train with your own voice: uv run train_wake.py --record")


def main() -> None:
    ap = argparse.ArgumentParser(description="Local Mac voice assistant")
    ap.add_argument("--mic-test", action="store_true", help="show a live microphone level meter")
    ap.add_argument("--install", action="store_true", help="run in the background and start at login")
    ap.add_argument("--uninstall", action="store_true", help="stop the background copy and remove it from login")
    ap.add_argument("--push", action="store_true", help="push-to-talk instead of the wake word")
    ap.add_argument("--no-hud", action="store_true", help="no overlay or menu bar icon")
    ap.add_argument("--add-mail", metavar="EMAIL", help="save an email account for check_email")
    args = ap.parse_args()

    if args.install:
        install()
    elif args.uninstall:
        uninstall()
    elif args.mic_test:
        mic_test()
    elif args.add_mail:
        add_mail(args.add_mail)
    elif args.push:
        run_push()
    else:
        run_wake(use_hud=not args.no_hud)


if __name__ == "__main__":
    main()
