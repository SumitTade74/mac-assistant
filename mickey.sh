#!/bin/zsh
# Mickey, hands-free: starts the brain (if it isn't running) and listens for "Hey Mickey".
# Voice and chirps play on this Mac; the face is the Arduino UNO Q (shakespeare.local) over Wi-Fi.
#   ./mickey.sh                 Ctrl+C to stop
#   MICKEY_HOST=192.168.1.50 ./mickey.sh   if the board has another name or address
# Works without internet: Whisper, the voice and the LLM all run on this Mac. Weather and web
# search need internet; the face needs the same Wi-Fi network as the board, but not internet.
cd "${0:A:h}"
unset VIRTUAL_ENV
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/.venvs/mac-assistant}" PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1   # the speech models are already on disk: don't wait for the internet
LOG="$HOME/Library/Logs/mickey-brain.log"

if ! curl -s -m 2 http://127.0.0.1:11434/api/version >/dev/null; then
  echo "Starting Ollama…"
  open -ga Ollama
  for i in {1..60}; do curl -s -m 2 http://127.0.0.1:11434/api/version >/dev/null && break; sleep 2; done
fi

brain_up() { lsof -nP -iTCP:8765 -sTCP:LISTEN >/dev/null 2>&1 }
if ! brain_up; then
  echo "Starting Mickey's brain (log: $LOG)…"
  uv run --frozen robot_server.py >"$LOG" 2>&1 &
  BRAIN=$!
  trap 'kill $BRAIN 2>/dev/null' EXIT
  until brain_up; do
    kill -0 $BRAIN 2>/dev/null || { echo "The brain stopped; see $LOG"; exit 1; }
    sleep 1
  done
fi

trap 'exit 0' INT TERM
while true; do   # if the listener ever crashes, start it again (the brain keeps running)
  uv run --frozen robot_client.py --face "mickey:${MICKEY_HOST:-shakespeare.local}" --wake
  code=$?
  [[ $code -eq 0 || $code -eq 130 ]] && break   # you stopped it (Ctrl+C)
  echo "⚠️  Mickey stopped (code $code); starting him again in 2 s…"
  sleep 2
done
