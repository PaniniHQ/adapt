#!/usr/bin/env python3
"""Generate a voice-cloned synthetic training corpus with Chatterbox TTS.

Why this exists: personal-voice fine-tuning data is bottlenecked by how much
a person is willing to record. This script clones a voice from a handful of
existing recordings, then synthesizes new text (news/internet register, on
purpose -- deliberately different from the conversational register of the
real recordings, which stay reserved for eval) to pad out a training set far
beyond what was actually recorded.

Self-contained uv project (see pyproject.toml) so chatterbox-tts's
torch==2.6.0 pin never fights the main project's newer torch pin. Run from
anywhere with:

    uv run --project data/synthetic data/synthetic/generate.py \\
        --reference "data/generation/recordings/Abhinav Tushar/adapt/en-in/clips/0001.wav" \\
        --reference "data/generation/recordings/Abhinav Tushar/adapt/en-in/clips/0005.wav" \\
        --reference "data/generation/recordings/Abhinav Tushar/adapt/en-in/clips/0006.wav" \\
        --output-dir data/synthetic/en-in \\
        --target-hours 1.1

Resumable: re-running with the same --output-dir picks up where the last
run left off (skips texts already present in metadata.jsonl) rather than
starting over.

See README.md for the method, caveats, and what to swap for a different
voice or domain.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import wave
from pathlib import Path


# ---------------------------------------------------------------------------
# Text corpus: news + internet register, templated with slot substitution so
# a modest number of hand-written templates expands into hundreds of
# distinct sentences. Generic placeholders ("a leading smartphone maker")
# instead of real named companies/people/scores -- this text only needs to
# exercise vocabulary and syntax, not be factually true, and generic phrasing
# avoids putting fabricated claims in a real entity's mouth.
# ---------------------------------------------------------------------------

CITIES = [
    "Mumbai", "Delhi", "Bangalore", "Chennai", "Hyderabad", "Pune", "Kolkata",
    "Jaipur", "Ahmedabad", "Lucknow", "Kochi", "Chandigarh", "Singapore",
    "London", "Tokyo", "Berlin", "Sydney", "New York", "Dubai", "Toronto",
]
NUMBERS = [
    "two", "three", "five", "seven", "ten", "twelve", "fifteen", "twenty",
    "thirty", "forty", "fifty", "sixty", "eighty", "a hundred",
    "two hundred", "five hundred", "a thousand", "ten thousand",
]
PERCENTAGES = [
    "twelve percent", "eighteen percent", "twenty five percent",
    "almost a third", "nearly half", "more than sixty percent",
    "about seventy percent", "just under ten percent", "close to forty percent",
]
YEARS = ["twenty twenty four", "twenty twenty five", "twenty twenty six"]
TOPICS = [
    "artificial intelligence", "electric vehicles", "cloud computing",
    "cybersecurity", "quantum computing", "renewable energy",
    "wearable devices", "foldable phones", "self driving cars",
    "space tourism", "cryptocurrency", "remote work", "online privacy",
    "video streaming", "mobile gaming", "online shopping", "telemedicine",
    "fifth generation networks", "data centers", "chatbots",
    "battery technology", "satellite internet", "digital payments",
    "augmented reality", "voice assistants",
]
ORGS = [
    "a leading smartphone maker", "a major ride hailing app",
    "the popular streaming platform", "a large social media company",
    "a well known food delivery app", "the country's biggest airline",
    "a major electric carmaker", "the state government",
    "a leading e-commerce firm", "the central bank",
    "a top cloud services provider", "the local transport authority",
    "a well funded startup", "the national cricket board",
    "a major chip manufacturer", "the health ministry",
    "a popular fitness app", "the telecom regulator",
    "a global consulting firm", "the city's traffic police",
]
SPORTS = [
    "cricket", "football", "tennis", "badminton", "hockey", "athletics",
    "Formula One racing", "chess", "kabaddi", "table tennis",
]
DEVICES = [
    "the new smartphone", "the latest laptop", "the updated app",
    "the redesigned website", "the new operating system update",
    "the latest browser version", "the new smartwatch",
    "the upgraded router", "the new streaming device", "the latest tablet",
]

NEWS_TEMPLATES = [
    "{org} announced a new initiative focused on {topic} this {year}.",
    "Officials in {city} confirmed that the project will be completed by {year}.",
    "The report showed a {pct} increase in demand for {topic} across the region.",
    "Analysts expect {org} to invest heavily in {topic} over the coming months.",
    "A new survey found that {pct} of residents in {city} now rely on {topic} daily.",
    "The government unveiled fresh guidelines around {topic} following weeks of debate.",
    "{org} reported a {pct} rise in revenue driven largely by growth in {topic}.",
    "Experts warn that {topic} could reshape how people in {city} work and travel.",
    "The city council in {city} approved funding worth {number} crore for {topic} research.",
    "A committee has been formed to review the impact of {topic} on local jobs.",
    "Regulators are examining whether {org} violated new rules around {topic}.",
    "The festival in {city} drew a crowd of over {number} thousand people this weekend.",
    "Weather officials predict heavy rain across {city} and nearby districts this week.",
    "The finance ministry revised its growth forecast for {year} amid concerns over {topic}.",
    "A new report links rising {topic} adoption to changing commute patterns in {city}.",
    "{org} is set to open a new office in {city} as part of its expansion plans.",
    "The court is expected to deliver its verdict on the {topic} case next month.",
    "Local authorities in {city} launched a pilot programme to test {topic} solutions.",
    "The {sport} board confirmed the schedule for the upcoming season in {city}.",
    "Ticket prices for the {sport} tournament in {city} rose by {pct} this year.",
    "A record crowd turned out for the {sport} final held in {city} on Sunday.",
    "The national {sport} team will begin its training camp in {city} next week.",
    "Health officials issued fresh advisories ahead of the monsoon season in {city}.",
    "Traffic congestion in {city} worsened after the new metro line was delayed.",
    "The airport in {city} reported a {pct} rise in passenger traffic this quarter.",
    "A new study links extended screen time to changing sleep patterns among teenagers.",
    "The central bank held interest rates steady for the third consecutive quarter.",
    "Farmers near {city} protested against new pricing rules introduced last month.",
    "The railway ministry announced {number} additional trains for the festive season.",
    "Scientists at a university in {city} published new findings on {topic} this week.",
]

INTERNET_TEMPLATES = [
    "{devices} just got a software update that improves battery life by {pct}.",
    "Reviewers say {devices} is one of the best releases in the {topic} space this {year}.",
    "The new update to {devices} adds support for {topic} out of the box.",
    "Users on social media are divided over {org}'s latest changes to its platform.",
    "A viral thread claimed that {devices} was rushed out before it was fully tested.",
    "The app added a new feature that lets people track {topic} in real time.",
    "Early reviews suggest {devices} outperforms its predecessor by roughly {pct}.",
    "{org} rolled out a redesign of its app that focuses heavily on {topic}.",
    "Tech blogs are comparing {devices} against rivals ahead of the holiday season.",
    "A leaked roadmap suggests {org} is preparing a major push into {topic} next {year}.",
    "The update fixes a long standing bug that affected {number} percent of users.",
    "Online forums lit up after {org} confirmed price changes to its subscription plans.",
    "The creator community praised the new tools for making {topic} content easier to edit.",
    "Downloads for {devices} crossed {number} within the first week of launch.",
    "A popular newsletter broke down what {org}'s pivot to {topic} means for users.",
    "Streaming numbers for the new season jumped {pct} compared to the previous one.",
    "The podcast episode about {topic} became one of the most shared clips this week.",
    "Developers welcomed the new toolkit that simplifies building apps around {topic}.",
    "A security researcher flagged a vulnerability affecting {devices} used by {number} thousand people.",
    "The comment section filled up with debate after the review of {devices} went live.",
    "Gamers praised the patch notes for finally fixing the matchmaking issues.",
    "The livestream about {topic} pulled in over {number} thousand concurrent viewers.",
    "A popular influencer switched to {devices} and documented the transition online.",
    "The startup behind {devices} raised a new funding round to expand into {city}.",
    "Subscribers were notified about upcoming changes to the platform's privacy settings.",
    "The browser extension for {topic} passed {number} thousand installs this month.",
    "A community poll found that {pct} of users preferred the older interface.",
    "The changelog for this release mostly focuses on performance around {topic}.",
    "Reddit threads about {devices} racked up thousands of comments overnight.",
    "The company's blog post explained why {topic} became a priority this {year}.",
]

STANDALONE = [
    "Good morning, here are today's top headlines from around the world.",
    "In business news, markets closed higher after a volatile trading session.",
    "That's all for this bulletin, stay tuned for more updates throughout the day.",
    "Coming up next, a closer look at how technology is changing everyday commutes.",
    "Thanks for tuning in, we'll be back with more headlines after the break.",
    "In sports, it was a close contest that went right down to the final minutes.",
    "On the tech front, several companies unveiled new products this week.",
    "Let's take a quick look at what's trending online right now.",
    "According to the latest report, growth in this sector has slowed slightly.",
    "Viewers have been sharing their reactions to the announcement all morning.",
    "This story is still developing and we will bring you updates as they come in.",
    "For more on this story, head over to our website for the full report.",
    "Subscribers can expect the new features to roll out gradually over the next few weeks.",
    "The full interview will be available online later this evening.",
    "Many are calling this one of the most significant updates in recent memory.",
    "Critics remain split on whether the changes will actually benefit users.",
    "It's been a busy week for announcements across the technology industry.",
    "Let's cross over now for more on this breaking story.",
    "Analysts will be watching closely to see how the market reacts tomorrow.",
    "That wraps up our coverage for today, thanks for reading.",
]


def _fill(template: str, rng: random.Random) -> str:
    return template.format(
        city=rng.choice(CITIES),
        number=rng.choice(NUMBERS),
        pct=rng.choice(PERCENTAGES),
        year=rng.choice(YEARS),
        topic=rng.choice(TOPICS),
        org=rng.choice(ORGS),
        sport=rng.choice(SPORTS),
        devices=rng.choice(DEVICES),
    )


def build_text_corpus(target_sentences: int, seed: int = 0) -> list[str]:
    """Expand the templates into ``target_sentences`` distinct sentences.

    Each template is instantiated repeatedly with different random slot
    fills until every template has contributed roughly evenly, then
    deduplicated. STANDALONE sentences (no slots) are included once each.
    """
    rng = random.Random(seed)
    templates = NEWS_TEMPLATES + INTERNET_TEMPLATES
    seen: set[str] = set()
    out: list[str] = []

    for s in STANDALONE:
        if s not in seen:
            seen.add(s)
            out.append(s)

    # Round-robin over templates, filling slots freshly each pass, until we
    # have enough distinct sentences or give up after a generous cap on
    # attempts (slot vocab is finite, so later passes will collide more).
    attempts = 0
    max_attempts = target_sentences * 30
    template_cycle = itertools.cycle(templates)
    while len(out) < target_sentences and attempts < max_attempts:
        template = next(template_cycle)
        sentence = _fill(template, rng)
        attempts += 1
        if sentence not in seen:
            seen.add(sentence)
            out.append(sentence)

    rng.shuffle(out)
    return out[:target_sentences]


# ---------------------------------------------------------------------------
# Reference audio: concatenate a few real clips into one longer reference,
# since most voice-cloning models want more context than a single ~3-4s clip
# gives. Cached so repeated runs don't redo this.
# ---------------------------------------------------------------------------


def build_reference(paths: list[str], out_path: Path) -> Path:
    if out_path.exists():
        return out_path
    frames = []
    params = None
    for p in paths:
        with wave.open(p, "rb") as w:
            params = w.getparams()
            frames.append(w.readframes(w.getnframes()))
            frames.append(b"\x00\x00" * int(0.2 * w.getframerate()))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as out:
        out.setparams(params)
        out.writeframes(b"".join(frames))
    return out_path


# ---------------------------------------------------------------------------
# Synthesis loop
# ---------------------------------------------------------------------------


def wav_duration_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", action="append", required=True, help="wav clip to include in the cloning reference (repeatable)")
    ap.add_argument("--output-dir", default="en-in", help="output dir (gets clips/ + metadata.jsonl)")
    ap.add_argument("--target-hours", type=float, default=1.15, help="stop once this many hours of audio have been generated")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-sentences", type=int, default=1200, help="upper bound on distinct text corpus size to draw from")
    args = ap.parse_args()

    import torch
    import torchaudio as ta
    from chatterbox.tts import ChatterboxTTS

    out_dir = Path(args.output_dir)
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = out_dir / "metadata.jsonl"

    reference_path = build_reference(args.reference, out_dir / "_reference.wav")
    print(f"reference: {reference_path} ({wav_duration_seconds(reference_path):.1f}s from {len(args.reference)} clips)")

    corpus = build_text_corpus(args.max_sentences, seed=args.seed)
    print(f"text corpus: {len(corpus)} distinct sentences available")

    # Resume support: figure out what's already done.
    done_texts: set[str] = set()
    total_seconds = 0.0
    next_idx = 0
    if metadata_path.exists():
        for line in metadata_path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            done_texts.add(row["text"])
            clip_path = out_dir / row["audio"]
            if clip_path.exists():
                total_seconds += wav_duration_seconds(clip_path)
            idx = int(Path(row["audio"]).stem.split("_")[-1])
            next_idx = max(next_idx, idx + 1)
        print(f"resuming: {len(done_texts)} clips already done, {total_seconds / 60:.1f} min so far")

    target_seconds = args.target_hours * 3600
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    if total_seconds < target_seconds:
        model = ChatterboxTTS.from_pretrained(device=device)
    else:
        print("target already reached, nothing to do")
        return

    with open(metadata_path, "a") as sink:
        for text in corpus:
            if total_seconds >= target_seconds:
                break
            if text in done_texts:
                continue
            wav = model.generate(text, audio_prompt_path=str(reference_path))
            clip_name = f"clips/synth_{next_idx:04d}.wav"
            ta.save(str(out_dir / clip_name), wav, model.sr)
            seconds = wav.shape[-1] / model.sr
            total_seconds += seconds
            next_idx += 1
            sink.write(json.dumps({"audio": clip_name, "text": text}) + "\n")
            sink.flush()
            print(f"[{total_seconds / 60:6.1f} / {args.target_hours * 60:.0f} min] {clip_name}: {text[:70]}")

    print(f"done: {total_seconds / 60:.1f} minutes across {next_idx} clips in {out_dir}")


if __name__ == "__main__":
    main()
