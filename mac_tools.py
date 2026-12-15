"""Tools the assistant can call. Docstrings and type hints become the LLM tool schema."""

from __future__ import annotations

import datetime
import difflib
import email
import email.policy
import imaplib
import json
import re
import subprocess
import urllib.parse
from email.header import decode_header, make_header
from pathlib import Path

CHROME_DIR = Path.home() / "Library/Application Support/Google/Chrome"
CONFIG_FILE = Path.home() / ".config/mac-assistant/config.json"
KEYCHAIN_SERVICE = "mac-assistant-mail"
APP_DIRS = [
    Path("/Applications"),
    Path("/Applications/Utilities"),
    Path("/System/Applications"),
    Path("/System/Applications/Utilities"),
    Path.home() / "Applications",
    Path.home() / "Applications/Chrome Apps.localized",
]

# Web apps people call "apps". Used when no native app matches, or by open_website.
WEB_APPS = {
    "gmail": "https://mail.google.com/mail/u/0/#inbox",
    "mail": "https://mail.google.com/mail/u/0/#inbox",
    "outlook": "https://outlook.office.com/mail/",
    "outlook mail": "https://outlook.office.com/mail/",
    "office": "https://www.office.com",
    "teams": "https://teams.microsoft.com",
    "google calendar": "https://calendar.google.com",
    "calendar": "https://calendar.google.com",
    "google drive": "https://drive.google.com",
    "drive": "https://drive.google.com",
    "google docs": "https://docs.google.com",
    "google sheets": "https://sheets.google.com",
    "google meet": "https://meet.google.com",
    "meet": "https://meet.google.com",
    "youtube": "https://www.youtube.com",
    "youtube music": "https://music.youtube.com",
    "whatsapp": "https://web.whatsapp.com",
    "linkedin": "https://www.linkedin.com",
    "github": "https://github.com",
    "chatgpt": "https://chatgpt.com",
    "claude": "https://claude.ai",
}

APP_ALIASES = {
    "vs code": "visual studio code",
    "vscode": "visual studio code",
    "code": "visual studio code",
    "chrome": "google chrome",
    "settings": "system settings",
    "terminal": "terminal",
}

IMAP_HOSTS = {
    "gmail.com": "imap.gmail.com",
    "googlemail.com": "imap.gmail.com",
    "icloud.com": "imap.mail.me.com",
    "me.com": "imap.mail.me.com",
    "yahoo.com": "imap.mail.yahoo.com",
}


# ---------- helpers ----------

def osascript(script: str) -> str:
    r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip() or "AppleScript failed")
    return r.stdout.strip()


def as_str(s: str) -> str:
    """Quote a Python string as an AppleScript string literal."""
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _bool(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in {"true", "yes", "1", "y"}
    return bool(v)


def _norm(s: str) -> str:
    """Lowercase alphanumerics only, so 'Jane Doe 42 at the rate gmail.com' ~ 'janedoe42'."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _best_match(query: str, options: dict[str, list[str]]) -> str | None:
    """Pick the option whose keys best match a spoken query.

    options maps a result to the strings it can be called by. The longest key
    found inside the query (or containing it) wins; difflib is the fallback.
    """
    q = _norm(query)
    if not q:
        return None
    best, best_score = None, 0
    for result, keys in options.items():
        for key in filter(None, map(_norm, keys)):
            if key == q:
                score = 1000 + len(key)
            elif len(key) >= 3 and key in q:
                score = len(key)
            elif len(q) >= 3 and q in key:
                score = len(q)
            else:
                continue
            if score > best_score:
                best, best_score = result, score
    if best:
        return best
    flat = {_norm(k): r for r, keys in options.items() for k in keys if _norm(k)}
    close = difflib.get_close_matches(q, list(flat), n=1, cutoff=0.6)
    return flat[close[0]] if close else None


def load_config() -> dict:
    try:
        return json.loads(CONFIG_FILE.read_text())
    except (OSError, ValueError):
        return {}


def save_config(cfg: dict) -> None:
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2))


# ---------- Chrome ----------

def chrome_profiles() -> dict[str, dict]:
    """Profile directory -> {'name', 'email'} from Chrome's Local State."""
    try:
        data = json.loads((CHROME_DIR / "Local State").read_text())
    except (OSError, ValueError):
        return {}
    cache = data.get("profile", {}).get("info_cache", {})
    return {d: {"name": v.get("name", ""), "email": v.get("user_name", "")} for d, v in cache.items()}


def last_used_chrome_profile() -> str:
    try:
        data = json.loads((CHROME_DIR / "Local State").read_text())
        return data.get("profile", {}).get("last_used") or "Default"
    except (OSError, ValueError):
        return "Default"


def resolve_chrome_profile(spoken: str) -> str | None:
    profiles = chrome_profiles()
    if not spoken or not profiles:
        return None
    options = {
        d: [p["name"], p["email"], p["email"].split("@")[0], d] for d, p in profiles.items()
    }
    return _best_match(spoken, options)


def _open_in_chrome(url: str, profile_dir: str | None) -> None:
    args = ["open", "-na", "Google Chrome", "--args"]
    if profile_dir:
        args.append(f"--profile-directory={profile_dir}")
    if url:
        args.append(url)
    subprocess.run(args, check=True)


def _profile_label(profile_dir: str | None) -> str:
    if not profile_dir:
        return ""
    profiles = chrome_profiles()
    p = profiles.get(profile_dir, {})
    name = p.get("name", "")
    # Say the profile's name ("Personal"); use the address only if the name is shared ("Work").
    if not name or sum(q["name"] == name for q in profiles.values()) > 1:
        name = (p.get("email") or profile_dir).split("@")[0]
    return f" in your {name} profile"


def _normalize_url(site: str) -> str | None:
    s = site.strip()
    key = s.lower().removeprefix("the ").strip()
    if key in WEB_APPS:
        return WEB_APPS[key]
    if re.match(r"https?://", s):
        return s
    # spoken domains: "github dot com"
    s2 = re.sub(r"\s+dot\s+", ".", s.lower()).replace(" ", "")
    if re.fullmatch(r"[a-z0-9-]+(\.[a-z0-9-]+)+(/\S*)?", s2):
        return "https://" + s2
    match = _best_match(key, {url: [name] for name, url in WEB_APPS.items()})
    return match


# ---------- tools ----------

def _installed_apps() -> dict[str, Path]:
    apps: dict[str, Path] = {}
    for d in APP_DIRS:
        try:
            for p in d.iterdir():
                if p.suffix == ".app":
                    apps.setdefault(p.stem, p)
        except OSError:
            pass
    return apps


def open_app(name: str) -> str:
    """Open a macOS application by name. Web apps like Gmail or Outlook open in the browser.

    Args:
        name: Application name, e.g. "Safari", "Spotify", "Google Chrome", "Outlook"
    """
    apps = _installed_apps()
    key = APP_ALIASES.get(name.strip().lower(), name.strip()).lower()
    match = next((a for a in apps if a.lower() == key), None)
    if not match and key not in WEB_APPS:
        match = _best_match(name, {a: [a] for a in apps})
    if match:
        subprocess.run(["open", "-a", str(apps[match])])
        return f"Opened {match}."
    url = _normalize_url(name)
    if url:
        subprocess.run(["open", url])
        return f"{name} isn't installed as an app, so I opened it in the browser."
    return f"Could not find an app called {name}."


def open_website(site: str, chrome_profile: str = "") -> str:
    """Open a website or web app (Gmail, Outlook, YouTube, any URL), optionally in a specific Google Chrome profile.

    Args:
        site: A URL, a domain like "github.com", or a web app name like "gmail", "outlook", "youtube"
        chrome_profile: Optional Chrome profile name or email, e.g. "janedoe42@gmail.com" or "Work"
    """
    url = _normalize_url(site)
    if not url:
        return f"I don't know the address for {site}."
    profile_dir = resolve_chrome_profile(chrome_profile) if chrome_profile else None
    if chrome_profile and not profile_dir:
        return f"I couldn't find a Chrome profile called {chrome_profile}."
    if profile_dir:
        _open_in_chrome(url, profile_dir)
    else:
        subprocess.run(["open", url])
    return f"Opened {site}{_profile_label(profile_dir)}."


def open_chrome_profile(chrome_profile: str) -> str:
    """Open a new Google Chrome window for a specific profile.

    Args:
        chrome_profile: Chrome profile name or email, e.g. "janedoe42@gmail.com" or "Work"
    """
    profile_dir = resolve_chrome_profile(chrome_profile)
    if not profile_dir:
        return f"I couldn't find a Chrome profile called {chrome_profile}."
    _open_in_chrome("", profile_dir)
    return f"Opened Chrome{_profile_label(profile_dir)}."


def _walk_bookmarks(node: dict, out: list[tuple[str, str]]) -> None:
    if node.get("type") == "url":
        out.append((node.get("name", ""), node.get("url", "")))
    for child in node.get("children", []):
        _walk_bookmarks(child, out)


def open_chrome_bookmark(bookmark: str, chrome_profile: str = "") -> str:
    """Open a saved Google Chrome bookmark by its name.

    Args:
        bookmark: The bookmark's name, e.g. "Gmail", "Jira board"
        chrome_profile: Optional Chrome profile name or email; empty uses the last used profile
    """
    profile_dir = resolve_chrome_profile(chrome_profile) if chrome_profile else last_used_chrome_profile()
    if not profile_dir:
        return f"I couldn't find a Chrome profile called {chrome_profile}."
    try:
        data = json.loads((CHROME_DIR / profile_dir / "Bookmarks").read_text())
    except (OSError, ValueError):
        return "I couldn't read the Chrome bookmarks for that profile."
    marks: list[tuple[str, str]] = []
    for root in data.get("roots", {}).values():
        if isinstance(root, dict):
            _walk_bookmarks(root, marks)
    by_url = {url: [title, urllib.parse.urlparse(url).netloc] for title, url in marks}
    url = _best_match(bookmark, by_url)
    if not url:
        return f"No bookmark called {bookmark}{_profile_label(profile_dir)}."
    title = next(t for t, u in marks if u == url)
    _open_in_chrome(url, profile_dir)
    return f"Opened the bookmark {title}{_profile_label(profile_dir)}."


def web_search(query: str) -> str:
    """Search the web in the browser.

    Args:
        query: What to search for
    """
    subprocess.run(["open", "https://www.google.com/search?q=" + urllib.parse.quote_plus(query)])
    return f"Searched the web for {query}."


def find_file(name: str) -> str:
    """Find a file or folder on this Mac by name and open the best match.

    Args:
        name: Part of the file name, e.g. "resume", "invoice march"
    """
    r = subprocess.run(
        ["mdfind", "-onlyin", str(Path.home()), "-name", name], capture_output=True, text=True
    )
    hits = [h for h in r.stdout.splitlines() if "/Library/" not in h and "/." not in h]
    if not hits:
        return f"No files named {name}."
    hits.sort(key=lambda h: (len(Path(h).parts), len(h)))
    subprocess.run(["open", hits[0]])
    more = f" There are {len(hits) - 1} other matches." if len(hits) > 1 else ""
    return f"Opened {Path(hits[0]).name}.{more}"


def set_volume(level: int) -> str:
    """Set the Mac's output volume.

    Args:
        level: Volume from 0 (mute) to 100 (max)
    """
    level = max(0, min(100, int(level)))
    osascript(f"set volume output volume {level}")
    return f"Volume set to {level} percent."


def media_play_pause(app: str = "Spotify") -> str:
    """Toggle play/pause in a music app.

    Args:
        app: "Spotify" or "Music"
    """
    app = "Music" if app.lower().startswith("music") or "apple" in app.lower() else "Spotify"
    running = osascript(f"application {as_str(app)} is running")
    if running != "true":
        return f"{app} is not running."
    osascript(f"tell application {as_str(app)} to playpause")
    return f"Toggled play/pause in {app}."


def add_reminder(text: str) -> str:
    """Add a reminder to the macOS Reminders app.

    Args:
        text: What to be reminded about
    """
    osascript(
        f'tell application "Reminders" to make new reminder with properties {{name:{as_str(text)}}}'
    )
    return f"Added reminder: {text}."


def get_time() -> str:
    """Get the current local date and time."""
    return datetime.datetime.now().strftime("It's %H:%M on %A, %d %B.")


def battery_status() -> str:
    """Get the battery percentage and whether the Mac is charging."""
    out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    m = re.search(r"(\d+)%;\s*([^;]+);\s*([^\n]*)", out)
    if not m:
        return "I couldn't read the battery."
    pct, state, rest = m.groups()
    left = re.search(r"(\d+):(\d+) remaining", rest)
    tail = ""
    if left and left.group(0) != "0:00 remaining":
        h, m = int(left.group(1)), int(left.group(2))
        tail = f", about {h} hours {m} minutes remaining" if h else f", about {m} minutes remaining"
    return f"Battery at {pct} percent, {state.strip()}{tail}."


def run_shortcut(name: str) -> str:
    """Run one of the user's Apple Shortcuts by name (from the Shortcuts app).

    Args:
        name: The shortcut's name
    """
    listed = subprocess.run(["shortcuts", "list"], capture_output=True, text=True).stdout.splitlines()
    match = _best_match(name, {s: [s] for s in listed if s.strip()})
    if not match:
        return f"No shortcut called {name}."
    r = subprocess.run(["shortcuts", "run", match], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        return f"The shortcut {match} failed: {r.stderr.strip()[:200]}"
    out = r.stdout.strip()
    return f"Ran {match}." + (f" It returned: {out[:500]}" if out else "")


# ---------- email over IMAP (password in the macOS Keychain) ----------

def mail_accounts() -> list[str]:
    return load_config().get("mail_accounts", [])


def _keychain_get(account: str) -> str | None:
    r = subprocess.run(
        ["security", "find-generic-password", "-s", KEYCHAIN_SERVICE, "-a", account, "-w"],
        capture_output=True, text=True,
    )
    return r.stdout.strip() if r.returncode == 0 else None


def keychain_set(account: str, password: str) -> None:
    # Fed through `security -i` on stdin so the password never appears in the process list.
    cmd = f'add-generic-password -U -s {KEYCHAIN_SERVICE} -a "{account}" -w "{password}"\n'
    r = subprocess.run(["security", "-i"], input=cmd, capture_output=True, text=True)
    if r.returncode != 0 or "error" in (r.stdout + r.stderr).lower():
        raise RuntimeError((r.stderr or r.stdout).strip() or "Keychain write failed")


def imap_host(account: str) -> str:
    domain = account.split("@")[-1].lower()
    return load_config().get("imap_hosts", {}).get(account) or IMAP_HOSTS.get(domain, f"imap.{domain}")


def imap_login(account: str, password: str) -> imaplib.IMAP4_SSL:
    conn = imaplib.IMAP4_SSL(imap_host(account), timeout=20)
    conn.login(account, password)
    return conn


def _header(msg, name: str) -> str:
    try:
        return str(make_header(decode_header(msg.get(name, "") or "")))
    except Exception:
        return msg.get(name, "") or ""


def _snippet(msg, limit: int = 200) -> str:
    try:
        part = msg.get_body(preferencelist=("plain", "html"))
        text = part.get_content() if part else ""
    except Exception:
        text = ""
    text = re.sub(r"<style.*?</style>|<[^>]+>", " ", text, flags=re.S)
    text = re.sub(r"&nbsp;|&#\d+;|&\w+;", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


def check_email(account: str = "", days: int = 1, unread_only: bool = False) -> str:
    """Read recent emails from the inbox (sender, subject, a snippet, and whether Gmail marks it important) so you can tell the user what matters.

    Args:
        account: Which mailbox: an email address or profile name; empty for the default account
        days: How many days back to look; 1 means today only, 2 means today and yesterday
        unread_only: Only include unread emails
    """
    accounts = mail_accounts()
    if not accounts:
        return (
            "Email isn't set up yet. The user needs to run: "
            "uv run assistant.py --add-mail their-address@gmail.com"
        )
    if account:
        options = {a: [a, a.split("@")[0]] for a in accounts}
        for d, p in chrome_profiles().items():  # let Chrome profile names ("Work") point at an address
            if p["email"] in options:
                options[p["email"]].append(p["name"])
        chosen = _best_match(account, options)
        if not chosen:
            return f"No email account matching {account}. Set up accounts are: {', '.join(accounts)}."
    else:
        chosen = accounts[0]

    password = _keychain_get(chosen)
    if not password:
        return f"No saved password for {chosen}. Run: uv run assistant.py --add-mail {chosen}"

    days = max(1, min(14, int(days)))
    since = (datetime.date.today() - datetime.timedelta(days=days - 1)).strftime("%d-%b-%Y")
    gmail = imap_host(chosen) == "imap.gmail.com"
    try:
        conn = imap_login(chosen, password)
    except Exception as e:
        return f"Couldn't sign in to {chosen}: {e}"
    try:
        conn.select("INBOX", readonly=True)
        criteria = ["SINCE", since] + (["UNSEEN"] if _bool(unread_only) else [])
        _, data = conn.search(None, *criteria)
        ids = data[0].split()
        if not ids:
            return f"No {'unread ' if _bool(unread_only) else ''}emails in {chosen} since {since}."
        newest = ids[-15:][::-1]
        fields = "(FLAGS X-GM-LABELS BODY.PEEK[]<0.40000>)" if gmail else "(FLAGS BODY.PEEK[]<0.40000>)"
        _, fetched = conn.fetch(b",".join(newest), fields)
    finally:
        try:
            conn.logout()
        except Exception:
            pass

    records: list[tuple[str, bytes]] = []
    for item in fetched:
        if isinstance(item, tuple):
            records.append((item[0].decode(errors="ignore"), item[1]))
        elif isinstance(item, bytes) and records:
            meta, raw = records[-1]
            records[-1] = (meta + item.decode(errors="ignore"), raw)

    lines = []
    important_count = 0
    for i, (meta, raw) in enumerate(records, 1):
        msg = email.message_from_bytes(raw, policy=email.policy.default)
        tags = []
        if "\\Important" in meta or "\\\\Important" in meta:
            tags.append("IMPORTANT")
            important_count += 1
        if "\\Seen" not in meta:
            tags.append("UNREAD")
        sender = re.sub(r"\s*<[^>]+>", "", _header(msg, "From")).strip('" ')
        tag = f"[{', '.join(tags)}] " if tags else ""
        lines.append(f"{i}. {tag}From {sender}: {_header(msg, 'Subject')} | {_snippet(msg)}")

    head = f"{len(ids)} emails in {chosen} since {since}"
    if len(ids) > len(records):
        head += f", showing the newest {len(records)}"
    if gmail:
        head += f"; {important_count} marked important by Gmail"
    return head + ":\n" + "\n".join(lines)


TOOLS = [
    open_app,
    open_website,
    open_chrome_profile,
    open_chrome_bookmark,
    web_search,
    check_email,
    find_file,
    set_volume,
    media_play_pause,
    add_reminder,
    get_time,
    battery_status,
    run_shortcut,
]
TOOL_MAP = {f.__name__: f for f in TOOLS}
