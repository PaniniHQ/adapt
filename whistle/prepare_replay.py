#!/usr/bin/env python3
"""Turn moonshine_voice.lora's cached general-domain replay corpus
(lora_work/replay.i16 + replay_index.json, ~6.2h of yodas-en audio) into
something whistle/train.py can use: the cache stores Moonshine token ids,
not text, so this decodes them back to text once. The int16 audio blob is
reused in place (offsets unchanged), nothing is re-downloaded.

Runs in the *main* repo env (needs Moonshine's tokenizer), not whistle/'s:

    uv run whistle/prepare_replay.py
"""

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WORK = REPO_ROOT / "lora_work"


def main():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("moonshine-ai/moonshine-streaming-tiny")
    index = json.loads((WORK / "replay_index.json").read_text())
    entries = [
        {"offset": e["offset"], "samples": e["samples"],
         "text": tokenizer.decode(e["tokens"], skip_special_tokens=True).strip()}
        for e in index["entries"]
    ]
    out = WORK / "replay_text_index.json"
    out.write_text(json.dumps({"samples": index["samples"], "hours": index["hours"], "entries": entries}))
    print(f"wrote {out}: {len(entries)} utts / {index['hours']:.2f} h, e.g. {entries[0]['text']!r}")


if __name__ == "__main__":
    main()
