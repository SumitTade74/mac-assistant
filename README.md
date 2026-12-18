# mac-assistant

A local voice assistant for macOS (Apple Silicon). Speech recognition and the LLM run on the Mac; nothing is sent to a cloud AI.

**Pipeline:** "Hey Mac" wake phrase → mlx-whisper (speech-to-text) → keyword router for simple commands → Qwen3 4B Instruct via Ollama with tool calling → Kokoro neural voice (spoken sentence by sentence as the reply streams), with a red Siri-style overlay.

## Use
```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
uv sync
uv run assistant.py
```
- **"Hey Mac, open Chrome"** runs the command straight away.
- **"Hey Mac"** on its own plays a chime, then listens for the command.
- After an answer you have ~6 s to follow up without saying "Hey Mac" again. Say "stop" or "thanks" to end.
- You can also type commands in the terminal.
- A glowing orb panel appears top-right while it listens, works and talks. The **◉** menu bar icon can pause listening or quit.

**Run it always (like Siri):** `uv run assistant.py --install` starts it in the background now and at every login, with no terminal needed. Use the ◉ menu to pause it, untick **Start at login**, or quit. `--uninstall` stops and removes it. Log: `~/Library/Logs/mac-assistant.log`. Only one copy runs at a time.

Other modes: `--push` (old press-Enter-to-talk), `--no-hud` (terminal only), `--mic-test` (live meter showing whether it hears your voice and what Whisper transcribes).

## How "Hey Mac" works
A dedicated wake-word model listens for the *sound* of "Hey Mac" and nothing else. It uses openWakeWord's speech features and a small classifier trained by `train_wake.py`. Ordinary conversation is never turned into text. Only when the model fires does Whisper transcribe those few seconds, to double-check the wake phrase and read your command.

- `uv run train_wake.py --record` records you saying "Hey Mac" 20 times, plus 45 s of normal talk, and trains a **personal model**. Recommended, especially with an accent the synthetic voices don't cover. It is saved to `~/.config/mac-assistant/hey_mac.npz` and stays off GitHub.
- `uv run train_wake.py` retrains the bundled model (`models/hey_mac.npz`) from synthetic voices: 27 Kokoro voices and 26 macOS voices, including Indian English.
- `uv run assistant.py --mic-test` shows the live "Hey Mac" score.
- Without a model, or with `ASSISTANT_WAKE=whisper`, it falls back to transcribing speech to spot the phrase.

## Tools
| Tool | Example |
|---|---|
| `open_app` | "open VS Code", "open Outlook" (falls back to the web app if not installed) |
| `open_website` | "open YouTube in my work profile", "open github dot com" |
| `open_chrome_profile` | "open Chrome for jane doe 42 at gmail.com" |
| `open_chrome_bookmark` | "open my Gmail bookmark" (uses the last used Chrome profile unless you name one) |
| `check_email` | "what are the important mails from the last two days?" |
| `web_search`, `find_file` | "search for weather in Pune", "find my resume" |
| `set_volume`, `media_play_pause` | "volume 30", "pause" |
| `add_reminder`, `get_time`, `battery_status` | |
| `run_shortcut` | runs any Apple Shortcut by name, so you can add abilities without code |

## Email setup (for `check_email`)
Reading mail uses IMAP with a Gmail **App Password** stored in the macOS Keychain:
```bash
uv run assistant.py --add-mail you@gmail.com
```
It prints the steps (2-Step Verification on, then create an app password at myaccount.google.com/apppasswords). Repeat for each account. The first account added is the default. You can ask for another by address or Chrome profile name ("check my Work mail").

Microsoft 365 / Outlook work mail doesn't allow app-password IMAP, so "Outlook" opens Outlook on the web instead.

## Permissions
macOS asks the first time: **Microphone** (for your terminal app), **Reminders**, and **Spotify/Music** automation. Allow them. If the assistant never hears you, check System Settings › Privacy & Security › Microphone.

## Config (env vars)
| Var | Default |
|---|---|
| `ASSISTANT_USER_NAME` | your first name from your Mac account |
| `ASSISTANT_MODEL` | `qwen3:4b-instruct-2507-q4_K_M` |
| `ASSISTANT_WHISPER` | `mlx-community/whisper-small-mlx` |
| `ASSISTANT_VOICE` | `af_heart` Kokoro voice; also `af_bella`, `am_michael`, `bf_emma`, `bm_george` |
| `ASSISTANT_VOICE_SPEED` | `1.08` |
| `ASSISTANT_TTS` | `kokoro`; set to `say` for the macOS voice |
| `ASSISTANT_KEEP_ALIVE` | `2h` how long the model stays loaded |
| `ASSISTANT_FOLLOW_UP` | `6` seconds to keep listening after an answer |
| `ASSISTANT_WAKE_THRESHOLD` | set by training; lower = more sensitive |
| `ASSISTANT_VAD_THRESHOLD` | `0.5` voice-detector threshold; lower (e.g. `0.35`) if it misses you |

## Files
- `assistant.py`: entry point, LLM loop, modes, mail setup
- `mac_tools.py`: the tools
- `listener.py`: always-on mic, Silero voice detection, wake phrase
- `wakeword.py`, `train_wake.py`: the dedicated "Hey Mac" model and its training
- `hud.py`: overlay and menu bar icon
- `voice.py`: Kokoro speech, sentence by sentence
- `robot_server.py`, `robot_client.py`: Buddy, the brain for an ESP32 robot, and a test client
- `robot_firmware/`: PlatformIO project for the robot's ESP32 (face test so far)
- `robot_enclosure/`: Mickey, the robot's 3D-printable body (see its README)

## Roadmap
- [ ] Screen reading: `screencapture` + vision model
- [ ] Memory over notes with `nomic-embed-text`
- [ ] Start at login (LaunchAgent)

## Buddy: brain for an ESP32 desk robot
`robot_server.py` turns this Mac into the brain of a small robot friend (ESP32-S3 with mic, speaker and a TFT face) over local Wi-Fi. It reuses the same Whisper, Ollama and Kokoro pipeline, with a friendly "Buddy" personality instead of the Mac-control tools. The robot can't open apps or read email.

```bash
uv run robot_server.py      # prints ws://<mac-ip>:8765 and the robot's token
uv run robot_client.py      # talk to it from the Mac (stands in for the ESP32): Enter to talk, or type
uv run robot_client.py --face   # same, and show Buddy's emotions on the ESP32 face over USB
```
- **Speed:** replies start about 1 s after a typed message and 2–3 s after a spoken one, sentence by sentence.
- **Emotions:** every reply comes with an emotion for the eyes: `happy`, `sad`, `surprised`, `thinking`, `sleepy`, `angry`, `love` or `neutral`.
- **Memory:** after each chat, lasting facts ("has a sister named Priya", "favourite food is pav bhaji", achievements with dates) are extracted and saved with recent conversation history in `~/.config/mac-assistant/buddy.db`. Say "forget that I like cricket" to remove facts.
- **Token:** the robot must send a token, stored in `~/.config/mac-assistant/buddy_token`, so other devices on the Wi-Fi can't use it.
- **Mac must be on:** the Mac has to stay awake and on the same Wi-Fi as the robot.

The WebSocket protocol (JSON control messages plus 16 kHz 16-bit mono PCM audio) is documented at the top of `robot_server.py`.

| Var | Default |
|---|---|
| `BUDDY_PORT` | `8765` |
| `BUDDY_MODEL` | same as `ASSISTANT_MODEL` |
| `BUDDY_DB` | `~/.config/mac-assistant/buddy.db` |

### Mickey on the Arduino UNO Q (hands-free)
The face can also run on an Arduino UNO Q with the same 3.2" touch shield (that app lives in its own repo). The Mac does the listening, thinking, talking and camera; the board shows the face over Wi-Fi.

```bash
./mickey.sh        # starts Ollama and the brain if needed, then listens for "Hey Mickey"
```
- **"Hey Mickey"** wakes him (its own model: `uv run train_wake.py --word mickey`, add `--record` to train on your voice). After each answer he keeps listening for 20 s (`MICKEY_CHAT_WINDOW`), so you don't repeat the wake word; then he goes back to sleep.
- **Sounds:** his voice and mood chirps play on the Mac's current speaker, in a separate player process so unplugging a monitor or headphones can't crash him.
- **Camera:** "what do you see?" takes one photo with the Mac's built-in camera, describes it with Apple Vision in memory and never saves it. Build the helper once: `swiftc -O look.swift -o ~/.cache/mac-assistant/look`.
- **Weather** uses the city you name, else `BUDDY_CITY` or `~/.config/mac-assistant/home_city`.
- **Offline:** chat, voice and camera need no internet; weather and web search do.
- The board link needs the token from the board app's `data/link_token`, copied to `~/.config/mac-assistant/mickey_link_token`.

### Robot face (`robot_firmware/`)
A PlatformIO project with animated eyes for the 8 emotions. Tap the screen to step through them, or type an emotion name in the Serial Monitor. It runs at about 20 fps.

Hardware: ESP32-S3 DevKitC-1 **N8R8** and a Waveshare 3.2" TFT Touch Shield. The shield has an **ILI9341** display at **240×320**, even when the board is printed "320×480", plus XPT2046 touch.

| Shield (yellow header) | ESP32-S3 |
|---|---|
| SCLK | GPIO 12 |
| MISO | GPIO 13 |
| MOSI | GPIO 11 |
| LCD_CS | GPIO 10 |
| LCD_DC | GPIO 9 |
| LCD_RST | GPIO 14 |
| LCD_BL | GPIO 21 |
| TP_CS | GPIO 1 |
| 5V / GND (red header) | 5V / GND |

TP_IRQ, TP_BUSY and SD_CS stay unconnected.

**Gotchas:**
- **SPI Config switch:** on the back of the shield, it must be on **SCLK\D13 / MISO\D12 / MOSI\D11**. The factory setting, ICSP, disconnects the yellow SCLK/MISO/MOSI pins, and the screen stays white.
- **Board memory:** the N8R8 needs `memory_type = qio_opi`. The `opi_opi` setting for N32R8 boards makes it crash at boot with "Octal Flash option selected, but EFUSE not configured".
- **Display chip:** a 320×480 driver (ILI9488/ST7796) gives solid colours that look right but turns every image into stripes, because the rows are too long for this 240-wide panel.

```bash
cd robot_firmware && pio run -t upload && pio device monitor
```
Plug the board into the port labelled **UART**.
