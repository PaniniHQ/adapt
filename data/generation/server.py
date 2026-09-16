#!/usr/bin/env python3
"""
Local recording studio for collecting personal voice data for ASR fine-tuning.

Pure standard-library HTTP server (no pip installs needed) that serves the
static frontend and a small JSON API for managing users/projects, handing
out text prompts, and saving recorded audio clips to disk as 16kHz mono WAV.

Run:
    python3 server.py [--port 8420]

Then open http://localhost:8420 in a browser (Chrome/Firefox recommended
for MediaRecorder + microphone support).

See README.md for the on-disk data format.
"""
import argparse
import json
import mimetypes
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
STATIC_DIR = ROOT / "static"
PROMPTS_DIR = ROOT / "prompts"
RECORDINGS_DIR = ROOT / "recordings"
RECORDINGS_DIR.mkdir(exist_ok=True)

WRITE_LOCK = threading.Lock()

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _-]{0,49}$")

LANGUAGES = [
    {"code": "en-in", "label": "English (India)", "enabled": True},
    {"code": "hi", "label": "Hindi • हिन्दी", "enabled": True},
    {"code": "hi-en", "label": "Hinglish • हिंग्लिश", "enabled": True},
    {"code": "bn", "label": "Bengali • বাংলা", "enabled": False},
    {"code": "mr", "label": "Marathi • मराठी", "enabled": False},
    {"code": "te", "label": "Telugu • తెలుగు", "enabled": False},
    {"code": "ta", "label": "Tamil • தமிழ்", "enabled": True},
    {"code": "gu", "label": "Gujarati • ગુજરાતી", "enabled": False},
    {"code": "kn", "label": "Kannada • ಕన్నడ", "enabled": False},
    {"code": "ml", "label": "Malayalam • മലയാളം", "enabled": False},
    {"code": "pa", "label": "Punjabi • ਪੰਜਾਬੀ", "enabled": False},
    {"code": "or", "label": "Odia • ଓଡ଼ିଆ", "enabled": False},
    {"code": "as", "label": "Assamese • অসমীয়া", "enabled": False},
    {"code": "ur", "label": "Urdu • اردو", "enabled": False},
]
LANG_BY_CODE = {l["code"]: l for l in LANGUAGES}

_prompt_cache = {}


def load_prompts(lang):
    if lang not in _prompt_cache:
        path = PROMPTS_DIR / f"{lang}.json"
        if path.exists():
            _prompt_cache[lang] = json.loads(path.read_text(encoding="utf-8"))
        else:
            _prompt_cache[lang] = []
    return _prompt_cache[lang]


def prompt_categories(lang):
    """Distinct category values tagged on this language's prompt bank, e.g.
    ["conversational", "instruction", "news", "question"], or [] for a
    language with no prompt bank yet."""
    return sorted({p["category"] for p in load_prompts(lang) if p.get("category")})


# ---------------------------------------------------------------------------
# Data types -- what a user actually picks when creating a dataset. Most
# languages get one data type per distinct prompt-bank category (each is
# already a coherent, single-purpose set of sentences). hi-en's prompt bank
# tags far more fine-grained categories than are useful to pick between
# individually (10 separate assistant-command categories alone), so
# DATA_TYPE_GROUPS collapses those into the two choices that actually
# matter -- see the train/eval rationale in README.md.
# ---------------------------------------------------------------------------

DATA_TYPE_GROUPS = {
    "hi-en": [
        {
            "slug": "assistant_commands",
            "label": "Assistant commands",
            "source": (
                "Hand-written Hindi-English code-switched commands to a voice "
                "assistant -- alarms, reminders, calendar, weather, music, "
                "messages, calls, navigation, smart home, general queries. "
                "This is the personalization training set."
            ),
            "categories": [
                "alarm", "reminder", "calendar", "weather", "music",
                "message", "call", "navigation", "smart_home", "general",
            ],
        },
        {
            "slug": "reading_eval",
            "label": "Reading benchmark (eval)",
            "source": (
                "Hand-written Hinglish conversational/news/question/instruction "
                "sentences -- a different register from the commands above, "
                "held out so a WER improvement can't be explained by memorized "
                "training phrasing."
            ),
            "categories": ["conversational", "news", "question", "instruction"],
        },
    ],
}


def _label_for_category(cat):
    return cat.replace("_", " ").title()


def data_type_examples(lang, categories, n=3):
    """A few sample prompt texts for a data type -- categories=None means
    the whole bank (used for "mixed"), otherwise only prompts tagged with
    one of the given categories."""
    prompts = load_prompts(lang)
    if categories is not None:
        return [p["text"] for p in prompts if p.get("category") in categories][:n]
    # "mixed": spread across categories rather than just the first n prompts
    seen = {}
    for p in prompts:
        c = p.get("category")
        if c not in seen:
            seen[c] = p["text"]
        if len(seen) >= n:
            break
    return list(seen.values())


def data_type_defs(lang):
    """The data-type choices offered when creating a dataset for this
    language: each a dict with a `slug` (also the on-disk dataset folder
    name), a `label`, a one-line `source` description of where the samples
    come from, a few `examples`, and a `pool_size` -- the number of
    distinct prompts available, i.e. how many prompted recordings are
    unique before this data type starts repeating text (None for "custom",
    which has no fixed pool). Everything the picker needs to show what a
    choice actually is before committing to it."""
    groups = DATA_TYPE_GROUPS.get(lang)
    defs = []
    if groups:
        for g in groups:
            defs.append({
                "slug": g["slug"],
                "label": g["label"],
                "source": g["source"],
                "examples": data_type_examples(lang, set(g["categories"])),
                "pool_size": data_type_pool_size(lang, g["slug"]),
            })
    else:
        cats = prompt_categories(lang)
        for c in cats:
            defs.append({
                "slug": c,
                "label": _label_for_category(c),
                "source": f"Hand-written {c}-register sentences from the {lang} prompt bank.",
                "examples": data_type_examples(lang, {c}),
                "pool_size": data_type_pool_size(lang, c),
            })
        if cats:
            defs.append({
                "slug": "mixed",
                "label": "Mixed",
                "source": "Round-robins the whole prompt bank above, no category filter.",
                "examples": data_type_examples(lang, None),
                "pool_size": data_type_pool_size(lang, "mixed"),
            })
    defs.append({
        "slug": "custom",
        "label": "Custom",
        "source": (
            "Paste your own text -- a news paragraph, a book excerpt, anything. "
            "It's split into sentences and saved as a queue you read one at a "
            "time, so you can add more text or come back later and pick up "
            "where you left off. You can also create several named custom "
            "datasets to keep different texts separate."
        ),
        "examples": [],
        "pool_size": None,
    })
    return defs


def valid_data_types(lang):
    """Just the slugs from data_type_defs(lang), for validating POST bodies."""
    return [d["slug"] for d in data_type_defs(lang)]


def data_type_categories(lang, data_type):
    """Raw prompt-bank categories a given data type pulls from, or None for
    an unfiltered pull ("mixed", or "custom" which has no bank at all)."""
    if data_type in ("mixed", "custom"):
        return None
    groups = DATA_TYPE_GROUPS.get(lang)
    if groups:
        for g in groups:
            if g["slug"] == data_type:
                return set(g["categories"])
    return {data_type}


def data_type_pool_size(lang, data_type):
    """How many distinct prompts are available for this data type -- the
    practical cap on how many prompted recordings are unique before the
    bank starts repeating. None for "custom" (pasted text, no bank, so no
    cap) or an unrecognised data type."""
    if data_type == "custom":
        return None
    if data_type is None:
        return None
    cats = data_type_categories(lang, data_type)
    prompts = load_prompts(lang)
    if cats is None:
        return len(prompts)
    return sum(1 for p in prompts if p.get("category") in cats)


def safe_name(name):
    name = (name or "").strip()
    if not NAME_RE.match(name):
        return None
    return name


DATA_TYPE_RE = re.compile(r"^[a-z0-9_-]{1,50}$")
CLIP_FILE_RE = re.compile(r"^[0-9]{4}\.wav$")


def safe_data_type(dt):
    dt = (dt or "").strip().lower()
    if not DATA_TYPE_RE.match(dt):
        return None
    return dt


CUSTOM_SLUG_STRIP_RE = re.compile(r"[^a-z0-9_-]+")


def slugify_custom_name(raw):
    """Turn a user-typed name ("My Book!") into a filesystem-safe slug
    ("my_book") for naming a custom dataset folder, or None if nothing
    usable was typed (falls back to the plain "custom" folder)."""
    s = (raw or "").strip().lower().replace(" ", "_")
    s = CUSTOM_SLUG_STRIP_RE.sub("", s).strip("_-")
    return s[:40] or None


SENT_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")


def split_into_chunks(text):
    """Split pasted custom text into one utterance per sentence (also
    breaking on blank lines / paragraph boundaries), for recording one at
    a time. । is the Hindi/Sanskrit danda sentence-terminator."""
    chunks = []
    for para in text.splitlines():
        para = para.strip()
        if not para:
            continue
        for sent in SENT_SPLIT_RE.split(para):
            sent = sent.strip()
            if sent:
                chunks.append(sent)
    return chunks


def user_dir(user):
    return RECORDINGS_DIR / user


def lang_dir(user, lang):
    return user_dir(user) / lang


def dataset_dir(user, lang, dataset):
    return lang_dir(user, lang) / dataset


def index_path(d):
    return d / ".index.json"


def load_index(d):
    p = index_path(d)
    if p.exists():
        idx = json.loads(p.read_text(encoding="utf-8"))
        idx.setdefault("note", "")
        idx.setdefault("data_type", None)
        idx.setdefault("skipped_prompt_ids", [])
        return idx
    return {"clips": [], "used_prompt_ids": [], "skipped_prompt_ids": [], "note": "", "data_type": None}


def save_index(d, idx):
    index_path(d).write_text(json.dumps(idx, ensure_ascii=False, indent=2), encoding="utf-8")


def list_dirs(p):
    if not p.exists():
        return []
    return sorted(
        [c.name for c in p.iterdir() if c.is_dir()],
        key=str.lower,
    )


def wav_duration_seconds(path):
    try:
        with wave.open(str(path), "rb") as w:
            frames = w.getnframes()
            rate = w.getframerate()
            return frames / float(rate) if rate else 0.0
    except Exception:
        return 0.0


def iter_lang_dataset_dirs(user, lang_code):
    """Yield (dataset_name, dir) for every dataset dir that exists on disk
    under this user/language."""
    d = lang_dir(user, lang_code)
    for dataset in list_dirs(d):
        yield dataset, d / dataset


def dataset_summary(d, lang=None):
    idx = load_index(d)
    secs = sum(c.get("duration_sec", 0.0) for c in idx["clips"])
    summary = {
        "data_type": idx.get("data_type"),
        "note": idx.get("note", ""),
        "clips": len(idx["clips"]),
        "minutes": round(secs / 60.0, 2),
        "seconds": secs,
    }
    if lang is not None:
        dt = idx.get("data_type") or d.name
        if dt == "custom":
            n = len(idx.get("custom_chunks", []))
            summary["pool_size"] = n or None
        else:
            summary["pool_size"] = data_type_pool_size(lang, dt)
    return summary


def aggregate_stats():
    """Walk recordings/ and sum durations from each dataset's .index.json."""
    total_seconds = 0.0
    total_clips = 0
    by_user = {}
    by_lang = {}
    by_lang_dataset = {}

    for user in list_dirs(RECORDINGS_DIR):
        u_seconds = 0.0
        for lang_code in list_dirs(user_dir(user)):
            for dataset, d in iter_lang_dataset_dirs(user, lang_code):
                idx = load_index(d)
                secs = sum(c.get("duration_sec", 0.0) for c in idx["clips"])
                n = len(idx["clips"])
                total_seconds += secs
                total_clips += n
                u_seconds += secs
                by_lang[lang_code] = by_lang.get(lang_code, 0.0) + secs
                by_lang_dataset[f"{lang_code}:{dataset}"] = by_lang_dataset.get(f"{lang_code}:{dataset}", 0.0) + secs
        by_user[user] = u_seconds

    return {
        "total_minutes": round(total_seconds / 60.0, 2),
        "total_clips": total_clips,
        "by_user_minutes": {k: round(v / 60.0, 2) for k, v in by_user.items()},
        "by_lang_minutes": {k: round(v / 60.0, 2) for k, v in by_lang.items()},
        "by_lang_dataset_minutes": {k: round(v / 60.0, 2) for k, v in by_lang_dataset.items()},
    }


def scope_stats(user, lang):
    total_seconds = 0.0
    total_clips = 0
    by_dataset = {}
    for dataset, d in iter_lang_dataset_dirs(user, lang):
        s = dataset_summary(d, lang)
        total_seconds += s["seconds"]
        total_clips += s["clips"]
        by_dataset[dataset] = s
    return {
        "lang_minutes": round(total_seconds / 60.0, 2),
        "lang_clips": total_clips,
        "datasets": by_dataset,
    }


def pick_prompt(user, lang, dataset):
    """Pick the next prompt to show. Lines the user has hit "skip" on are
    persisted in skipped_prompt_ids and set aside -- they don't come back
    around until every other not-yet-recorded line has been shown at least
    once, at which point they're served (flagged "skipped": True so the UI
    can say so) rather than dead-ending the session."""
    d = dataset_dir(user, lang, dataset)
    idx = load_index(d)
    data_type = idx.get("data_type") or dataset
    skipped = set(idx.get("skipped_prompt_ids", []))

    if data_type == "custom":
        chunks = idx.get("custom_chunks", [])
        used = set(idx.get("used_prompt_ids", []))
        fresh = [c for c in chunks if c["id"] not in used and c["id"] not in skipped]
        if fresh:
            return {"id": fresh[0]["id"], "text": fresh[0]["text"], "category": None, "skipped": False}
        held_back = [c for c in chunks if c["id"] not in used and c["id"] in skipped]
        if held_back:
            return {"id": held_back[0]["id"], "text": held_back[0]["text"], "category": None, "skipped": True}
        # no auto-relap here (unlike the prompt banks below) -- a
        # finished custom pool just waits for more pasted text
        return None

    prompts = load_prompts(lang)
    cats = data_type_categories(lang, data_type)
    if cats is not None:
        prompts = [p for p in prompts if p.get("category") in cats]
    if not prompts:
        return None
    used = set(idx.get("used_prompt_ids", []))
    fresh = [p for p in prompts if p["id"] not in used and p["id"] not in skipped]
    if fresh:
        return dict(fresh[0], skipped=False)
    held_back = [p for p in prompts if p["id"] not in used and p["id"] in skipped]
    if held_back:
        return dict(held_back[0], skipped=True)
    # exhausted the bank (including anything held back as skipped) --
    # start a fresh lap so recording can continue
    idx["used_prompt_ids"] = []
    idx["skipped_prompt_ids"] = []
    save_index(d, idx)
    return dict(prompts[0], skipped=False)


def ffmpeg_to_wav(src_path, dst_path):
    """Transcode whatever the browser recorded (webm/opus) to 16kHz mono PCM WAV."""
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(src_path),
        "-ac", "1", "-ar", "16000", "-sample_fmt", "s16",
        str(dst_path),
    ]
    subprocess.run(cmd, check=True)


class Handler(BaseHTTPRequestHandler):
    server_version = "VoiceStudio/1.0"

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    # -- helpers --------------------------------------------------------
    def send_json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_error_json(self, status, message):
        self.send_json({"error": message}, status=status)

    def read_body(self):
        length = int(self.headers.get("Content-Length", 0))
        return self.rfile.read(length) if length else b""

    def read_json(self):
        try:
            return json.loads(self.read_body().decode("utf-8") or "{}")
        except Exception:
            return {}

    # -- routing ----------------------------------------------------------
    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            return self.serve_static("index.html")
        if path.startswith("/static/"):
            return self.serve_static(path[len("/static/"):])

        if path == "/api/config":
            langs = [dict(l, data_types=data_type_defs(l["code"])) for l in LANGUAGES]
            return self.send_json({"languages": langs})

        if path == "/api/users":
            return self.send_json({"users": list_dirs(RECORDINGS_DIR)})

        if path == "/api/datasets":
            user = safe_name(qs.get("user", [""])[0])
            lang = qs.get("lang", [""])[0]
            if not user or lang not in LANG_BY_CODE:
                return self.send_error_json(400, "invalid user/lang")
            datasets = [
                dict(name=name, **dataset_summary(d, lang))
                for name, d in iter_lang_dataset_dirs(user, lang)
            ]
            return self.send_json({"datasets": datasets})

        if path == "/api/clips":
            user = safe_name(qs.get("user", [""])[0])
            lang = qs.get("lang", [""])[0]
            dataset = safe_data_type(qs.get("dataset", [""])[0])
            if not user or lang not in LANG_BY_CODE or not dataset:
                return self.send_error_json(400, "invalid user/lang/dataset")
            d = dataset_dir(user, lang, dataset)
            if not d.exists():
                return self.send_error_json(404, "dataset not found")
            idx = load_index(d)
            clips = []
            for i, c in enumerate(idx["clips"]):
                fname = Path(c["audio"]).name
                clips.append(dict(
                    c,
                    index=i + 1,
                    audio_url=(
                        "/api/clip-audio?user=" + urllib.parse.quote(user)
                        + "&lang=" + urllib.parse.quote(lang)
                        + "&dataset=" + urllib.parse.quote(dataset)
                        + "&file=" + urllib.parse.quote(fname)
                    ),
                ))
            return self.send_json({"clips": clips, "data_type": idx.get("data_type") or dataset})

        if path == "/api/clip-audio":
            user = safe_name(qs.get("user", [""])[0])
            lang = qs.get("lang", [""])[0]
            dataset = safe_data_type(qs.get("dataset", [""])[0])
            fname = qs.get("file", [""])[0]
            if not user or lang not in LANG_BY_CODE or not dataset or not CLIP_FILE_RE.match(fname):
                return self.send_error_json(400, "invalid user/lang/dataset/file")
            clip_path = dataset_dir(user, lang, dataset) / "clips" / fname
            if not clip_path.exists():
                return self.send_error_json(404, "clip not found")
            data = clip_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/api/prompt":
            user = safe_name(qs.get("user", [""])[0])
            lang = qs.get("lang", [""])[0]
            dataset = safe_data_type(qs.get("dataset", [""])[0])
            if not user or lang not in LANG_BY_CODE or not dataset:
                return self.send_error_json(400, "invalid user/lang/dataset")
            if not dataset_dir(user, lang, dataset).exists():
                return self.send_error_json(404, "dataset not found")
            prompt = pick_prompt(user, lang, dataset)
            return self.send_json({"prompt": prompt})

        if path == "/api/stats":
            user = qs.get("user", [None])[0]
            lang = qs.get("lang", [None])[0]
            result = {"global": aggregate_stats()}
            if user and lang:
                u = safe_name(user)
                if u and lang in LANG_BY_CODE:
                    result["scope"] = scope_stats(u, lang)
            return self.send_json(result)

        return self.send_error_json(404, "not found")

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/api/users":
            data = self.read_json()
            name = safe_name(data.get("name", ""))
            if not name:
                return self.send_error_json(400, "invalid name (letters/numbers/spaces/-/_, max 50 chars)")
            user_dir(name).mkdir(parents=True, exist_ok=True)
            return self.send_json({"users": list_dirs(RECORDINGS_DIR)})

        if path == "/api/datasets":
            data = self.read_json()
            user = safe_name(data.get("user", ""))
            lang = data.get("lang", "")
            data_type = safe_data_type(data.get("data_type", ""))
            note = (data.get("note") or "").strip()
            custom_name = data.get("name", "")
            if not user or lang not in LANG_BY_CODE or not data_type:
                return self.send_error_json(400, "invalid user/lang/data_type")
            if data_type not in valid_data_types(lang):
                return self.send_error_json(400, f"invalid data_type for {lang} -- must be one of {valid_data_types(lang)}")
            if data_type == "custom":
                # a name lets several custom (pasted-text) datasets coexist,
                # each its own folder/pool -- e.g. "custom_mybook", "custom_oct_news"
                slug = slugify_custom_name(custom_name)
                folder = f"custom_{slug}" if slug else "custom"
            else:
                folder = data_type
            d = dataset_dir(user, lang, folder)
            d.mkdir(parents=True, exist_ok=True)
            idx = load_index(d)
            idx["data_type"] = data_type
            if note:
                idx["note"] = note
            save_index(d, idx)
            datasets = [
                dict(name=name, **dataset_summary(dd, lang))
                for name, dd in iter_lang_dataset_dirs(user, lang)
            ]
            return self.send_json({"datasets": datasets, "created": folder})

        if path == "/api/dataset-note":
            data = self.read_json()
            user = safe_name(data.get("user", ""))
            lang = data.get("lang", "")
            dataset = safe_data_type(data.get("dataset", ""))
            note = (data.get("note") or "").strip()
            if not user or lang not in LANG_BY_CODE or not dataset:
                return self.send_error_json(400, "invalid user/lang/dataset")
            d = dataset_dir(user, lang, dataset)
            if not d.exists():
                return self.send_error_json(404, "dataset not found")
            idx = load_index(d)
            idx["note"] = note
            save_index(d, idx)
            return self.send_json({"note": note})

        if path == "/api/custom-text":
            data = self.read_json()
            user = safe_name(data.get("user", ""))
            lang = data.get("lang", "")
            dataset = safe_data_type(data.get("dataset", ""))
            text = (data.get("text") or "").strip()
            if not user or lang not in LANG_BY_CODE or not dataset or not text:
                return self.send_error_json(400, "invalid user/lang/dataset/text")
            d = dataset_dir(user, lang, dataset)
            if not d.exists():
                return self.send_error_json(404, "dataset not found")
            with WRITE_LOCK:
                idx = load_index(d)
                if (idx.get("data_type") or dataset) != "custom":
                    return self.send_error_json(400, "not a custom dataset")
                chunks = split_into_chunks(text)
                if not chunks:
                    return self.send_error_json(400, "no readable text found")
                next_id = idx.get("custom_next_id", 1)
                new_chunks = []
                for sent in chunks:
                    new_chunks.append({"id": f"custom-{next_id:04d}", "text": sent})
                    next_id += 1
                idx.setdefault("custom_chunks", []).extend(new_chunks)
                idx["custom_next_id"] = next_id
                save_index(d, idx)
            next_prompt = pick_prompt(user, lang, dataset)
            return self.send_json({"added": len(new_chunks), "next_prompt": next_prompt})

        if path == "/api/prompt-skip":
            data = self.read_json()
            user = safe_name(data.get("user", ""))
            lang = data.get("lang", "")
            dataset = safe_data_type(data.get("dataset", ""))
            prompt_id = (data.get("promptId") or "").strip()
            if not user or lang not in LANG_BY_CODE or not dataset or not prompt_id:
                return self.send_error_json(400, "invalid user/lang/dataset/promptId")
            d = dataset_dir(user, lang, dataset)
            if not d.exists():
                return self.send_error_json(404, "dataset not found")
            with WRITE_LOCK:
                idx = load_index(d)
                skipped = set(idx.get("skipped_prompt_ids", []))
                skipped.add(prompt_id)
                idx["skipped_prompt_ids"] = sorted(skipped)
                save_index(d, idx)
            return self.send_json({"next_prompt": pick_prompt(user, lang, dataset)})

        if path == "/api/prompt-unskip":
            data = self.read_json()
            user = safe_name(data.get("user", ""))
            lang = data.get("lang", "")
            dataset = safe_data_type(data.get("dataset", ""))
            prompt_id = (data.get("promptId") or "").strip()
            if not user or lang not in LANG_BY_CODE or not dataset or not prompt_id:
                return self.send_error_json(400, "invalid user/lang/dataset/promptId")
            d = dataset_dir(user, lang, dataset)
            if not d.exists():
                return self.send_error_json(404, "dataset not found")
            with WRITE_LOCK:
                idx = load_index(d)
                skipped = set(idx.get("skipped_prompt_ids", []))
                skipped.discard(prompt_id)
                idx["skipped_prompt_ids"] = sorted(skipped)
                save_index(d, idx)
            return self.send_json({"ok": True})

        if path == "/api/recording":
            return self.handle_recording(qs)

        return self.send_error_json(404, "not found")

    def do_DELETE(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/api/datasets":
            user = safe_name(qs.get("user", [""])[0])
            lang = qs.get("lang", [""])[0]
            dataset = safe_data_type(qs.get("dataset", [""])[0])
            if not user or lang not in LANG_BY_CODE or not dataset:
                return self.send_error_json(400, "invalid user/lang/dataset")
            d = dataset_dir(user, lang, dataset)
            if not d.exists():
                return self.send_error_json(404, "dataset not found")
            with WRITE_LOCK:
                shutil.rmtree(d)
            datasets = [
                dict(name=name, **dataset_summary(dd, lang))
                for name, dd in iter_lang_dataset_dirs(user, lang)
            ]
            return self.send_json({"datasets": datasets})

        return self.send_error_json(404, "not found")

    # -- recording upload --------------------------------------------------
    def handle_recording(self, qs):
        user = safe_name(qs.get("user", [""])[0])
        lang = qs.get("lang", [""])[0]
        dataset = safe_data_type(qs.get("dataset", [""])[0])
        prompt_id = qs.get("promptId", [""])[0] or None
        prompt_text = qs.get("promptText", [""])[0]
        category = qs.get("category", [""])[0] or None

        if not user or lang not in LANG_BY_CODE or not dataset or not prompt_text.strip():
            return self.send_error_json(400, "missing/invalid user, lang, dataset, or text")

        d = dataset_dir(user, lang, dataset)
        if not d.exists():
            return self.send_error_json(404, "dataset not found -- create it first via POST /api/datasets")

        audio_bytes = self.read_body()
        if not audio_bytes:
            return self.send_error_json(400, "empty audio body")

        clips_dir = d / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)

        with WRITE_LOCK:
            idx = load_index(d)
            data_type = idx.get("data_type") or dataset
            mode = "custom" if data_type == "custom" else "prompted"
            n = len(idx["clips"]) + 1
            wav_name = f"{n:04d}.wav"
            wav_path = clips_dir / wav_name

            tmp_path = clips_dir / f"_tmp_{n:04d}.upload"
            tmp_path.write_bytes(audio_bytes)
            try:
                ffmpeg_to_wav(tmp_path, wav_path)
            except (subprocess.CalledProcessError, FileNotFoundError) as e:
                tmp_path.unlink(missing_ok=True)
                return self.send_error_json(500, f"ffmpeg transcode failed: {e}")
            tmp_path.unlink(missing_ok=True)

            duration_sec = wav_duration_seconds(wav_path)
            rel_audio = f"clips/{wav_name}"

            # 1) clean training manifest: exactly {"audio", "text"} per line
            manifest_path = d / "metadata.jsonl"
            with manifest_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"audio": rel_audio, "text": prompt_text}, ensure_ascii=False) + "\n")

            # 2) internal bookkeeping index (durations, prompt tracking, timestamps)
            idx["clips"].append({
                "audio": rel_audio,
                "text": prompt_text,
                "duration_sec": round(duration_sec, 3),
                "prompt_id": prompt_id,
                "category": category,
                "mode": mode,
                "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            })
            if prompt_id:
                used = set(idx.get("used_prompt_ids", []))
                used.add(prompt_id)
                idx["used_prompt_ids"] = sorted(used)
                skipped = set(idx.get("skipped_prompt_ids", []))
                if prompt_id in skipped:
                    skipped.discard(prompt_id)
                    idx["skipped_prompt_ids"] = sorted(skipped)
            save_index(d, idx)

        next_prompt = pick_prompt(user, lang, dataset)
        return self.send_json({
            "ok": True,
            "audio": rel_audio,
            "duration_sec": round(duration_sec, 3),
            "next_prompt": next_prompt,
            "stats": {"global": aggregate_stats(), "scope": scope_stats(user, lang)},
        })

    # -- static files -------------------------------------------------------
    def serve_static(self, rel_path):
        rel_path = urllib.parse.unquote(rel_path)
        full = (STATIC_DIR / rel_path).resolve()
        if STATIC_DIR not in full.parents and full != STATIC_DIR:
            return self.send_error_json(403, "forbidden")
        if not full.exists() or not full.is_file():
            return self.send_error_json(404, "not found")
        ctype, _ = mimetypes.guess_type(str(full))
        data = full.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        # No validators (ETag/Last-Modified) were sent before, so Chrome would
        # happily serve app.js/app.css from disk cache on a plain reload with
        # no network request at all -- a code fix could land and a browser tab
        # would keep running the stale pre-fix JS indefinitely. This is a local
        # dev tool with a fast-moving frontend, so never cache it.
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8420)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    if not shutil.which("ffmpeg"):
        print("WARNING: ffmpeg not found on PATH -- recordings cannot be transcoded to WAV.", file=sys.stderr)

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Voice studio running at http://{args.host}:{args.port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
