#!/usr/bin/env python3
"""
Grow en-in's "news" data type pool with real Indian-English news sentences
pulled from Wikinews (https://en.wikinews.org/wiki/Category:India) --
genuine published writing, not LLM-generated, in a proper Indian-English
news register.

Licensing: Wikinews text is Creative Commons Attribution (CC BY 2.5 for
content published before 2024-12-16, CC BY 4.0 after) -- explicitly
licensed for reuse with attribution, which is why this is safe to bulk
-import unlike scraping a commercial news site. Each imported entry keeps
its source article title/URL/license for that attribution -- see the
"Where the news prompts come from" section of README.md.

This appends new, deduplicated entries to prompts/en-in.json's "news"
category -- it never touches or renumbers existing entries (some may
already be referenced by real recordings' used_prompt_ids).

Run:
    python3 fetch_en_in_news.py --target 1000
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
OUT_PATH = HERE / "en-in.json"
API = "https://en.wikinews.org/w/api.php"
CATEGORY = "Category:India"
USER_AGENT = (
    "adapt-voice-studio/1.0 "
    "(personal ASR fine-tuning prompt bank, non-commercial; "
    "https://github.com/PaniniHQ/adapt)"
)

STOP_SECTIONS = {
    "sources", "external links", "related news", "have your say",
    "categories", "see also", "related articles",
}
SECTION_HEADER_RE = re.compile(r'^=+\s*(.+?)\s*=+$')
DATELINE_RE = re.compile(
    r'^(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday),\s+\w+ \d{1,2},\s+\d{4}$'
)

ABBREV = [
    "Mr", "Mrs", "Ms", "Dr", "Sr", "Jr", "St", "vs", "etc", "No", "approx",
    "Prof", "Gen", "Sen", "Rep", "Ave", "Rd", "a.m", "p.m", "U.S", "U.K",
    "Ltd", "Co", "Inc", "Capt", "Lt", "Col", "Gov", "Maj", "Ph.D",
]
SENT_SPLIT_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"‘“])')

BAD_PATTERNS = [
    re.compile(r'^\('),
    re.compile(r'^\d'),
    re.compile(r'[\[\]{}|]'),
    re.compile(r'https?://'),
    re.compile(r'^(File|Image|thumb)[:|]'),
    re.compile(r'wikinews', re.I),
    re.compile(r'has more', re.I),
    re.compile(r'^—'),
]


def api_get(params):
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == 2:
                raise
            print(f"  retrying after error: {e}", file=sys.stderr)
            time.sleep(1.5)


def category_members(category, limit):
    titles = []
    cmcontinue = None
    while len(titles) < limit:
        params = {
            "action": "query", "list": "categorymembers", "cmtitle": category,
            "cmlimit": "500", "cmnamespace": "0", "format": "json",
        }
        if cmcontinue:
            params["cmcontinue"] = cmcontinue
        data = api_get(params)
        titles += [m["title"] for m in data["query"]["categorymembers"]]
        cont = data.get("continue", {}).get("cmcontinue")
        if not cont:
            break
        cmcontinue = cont
        time.sleep(0.1)
    return titles[:limit]


def fetch_extracts(titles):
    """One title per request -- MediaWiki's TextExtracts API silently
    returns a full plaintext extract for only the first title in a batch
    when explaintext is set without exintro/exlimit, so batching titles
    together drops nearly everything."""
    out = {}
    for i, title in enumerate(titles):
        params = {
            "action": "query", "prop": "extracts", "explaintext": "1",
            "titles": title, "format": "json", "formatversion": "2",
        }
        data = api_get(params)
        for page in data.get("query", {}).get("pages", []):
            if "extract" in page:
                out[page["title"]] = page["extract"]
        if (i + 1) % 25 == 0 or i + 1 == len(titles):
            print(f"  fetched {i + 1}/{len(titles)} articles", file=sys.stderr)
        time.sleep(0.15)
    return out


def clean_extract(text):
    """Drop the dateline, and everything from a Sources/External-links/etc
    section header onward."""
    lines = []
    for line in text.split("\n"):
        stripped = line.strip()
        header = SECTION_HEADER_RE.match(stripped)
        if header and header.group(1).lower() in STOP_SECTIONS:
            break
        if DATELINE_RE.match(stripped):
            continue
        lines.append(line)
    return "\n".join(lines)


INITIAL_RE = re.compile(r'\b([A-Z])\. (?=[A-Z])')  # single-letter name initials, e.g. "L. K. Advani"


def split_sentences(paragraph):
    protected = paragraph
    for ab in ABBREV:
        protected = protected.replace(f"{ab}. ", f"{ab}.<<SG>>")
    protected = INITIAL_RE.sub(r'\1.<<SG>>', protected)
    parts = SENT_SPLIT_RE.split(protected)
    return [p.replace("<<SG>>", " ").strip() for p in parts if p.strip()]


def is_good_sentence(s):
    words = s.split()
    if not (6 <= len(words) <= 28):
        return False
    if any(p.search(s) for p in BAD_PATTERNS):
        return False
    if not s[:1].isupper():
        return False
    if s.count('"') % 2 != 0:
        return False
    if not s.endswith((".", "!", "?", '"')):
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=1000, help="new sentences to collect")
    ap.add_argument("--max-articles", type=int, default=700)
    ap.add_argument("--dry-run", action="store_true", help="print a sample instead of writing the file")
    args = ap.parse_args()

    existing = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    seen = {p["text"] for p in existing}
    news_ids = [int(p["id"].rsplit("-", 1)[1]) for p in existing]
    max_idx = max(news_ids) if news_ids else 0

    print("Fetching article list from Wikinews Category:India...", file=sys.stderr)
    titles = category_members(CATEGORY, limit=args.max_articles)
    print(f"{len(titles)} article titles found", file=sys.stderr)

    print("Fetching plaintext extracts...", file=sys.stderr)
    extracts = fetch_extracts(titles)

    new_entries = []
    for title, extract in extracts.items():
        cleaned = clean_extract(extract)
        for para in cleaned.split("\n"):
            para = para.strip()
            if not para:
                continue
            for s in split_sentences(para):
                s = " ".join(s.split())
                if s in seen or not is_good_sentence(s):
                    continue
                seen.add(s)
                new_entries.append((s, title))
                if len(new_entries) >= args.target:
                    break
            if len(new_entries) >= args.target:
                break
        if len(new_entries) >= args.target:
            break

    print(f"Collected {len(new_entries)} new sentences from {len(extracts)} articles", file=sys.stderr)

    if args.dry_run:
        for s, title in new_entries[:20]:
            print(f"[{title}] {s}")
        return

    idx = max_idx
    for text, title in new_entries:
        idx += 1
        existing.append({
            "id": f"en-in-{idx:04d}",
            "text": text,
            "category": "news",
            "source": "wikinews",
            "source_title": title,
            "source_url": "https://en.wikinews.org/wiki/" + urllib.parse.quote(
                title.replace(" ", "_"), safe="/:(),'!*"
            ),
            "license": "CC BY",
        })

    OUT_PATH.write_text(json.dumps(existing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(existing)} total en-in prompts ({len(new_entries)} new) to {OUT_PATH}", file=sys.stderr)


if __name__ == "__main__":
    main()
