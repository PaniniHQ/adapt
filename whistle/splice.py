"""Transplant the voice layers of one .cact into another, no training.

    uv run --project whistle whistle/splice.py BASE.cact DONOR.cact OUT.cact

Overwrites BASE's records for encoder layers 0-2 and the stacked lane-mixing tensors with DONOR's (an
encoder_bottom_full --n 3 run). Records are matched by index, offset by the record-count difference so a
decoder-pruned BASE still lines up; shape and byte size must agree. Scored with `shrink.py transcribe`;
results in experiments/results/eval_whistle_splice.json.
"""
from __future__ import annotations

import struct
import sys

# record indices in the published layout: encoder layers 0-2, then the stacked mhc tensors at the end
RANGE = list(range(319, 448)) + list(range(663, 672))


def table(raw):
    from needle.model import export as X

    hdr = struct.unpack_from(X._HDR_FMT, raw, 0)
    off = struct.calcsize(X._HDR_FMT) + hdr[2] * 4
    out = []
    for _ in range(hdr[1]):
        out.append(struct.unpack(X._REC_FMT, raw[off:off + X.REC_SIZE]))
        off += X.REC_SIZE
    return out


def splice(base, donor):
    tb, td = table(base), table(donor)
    shift = len(td) - len(tb)
    buf = bytearray(base)
    for i in RANGE:
        a, b = tb[i - shift], td[i]
        assert a[:5] == b[:5] and a[8] == b[8], (i, a, b)
        buf[a[7]:a[7] + a[8]] = donor[b[7]:b[7] + b[8]]
    return bytes(buf)


if __name__ == "__main__":
    base, donor, out = sys.argv[1:4]
    raw = splice(open(base, "rb").read(), open(donor, "rb").read())
    open(out, "wb").write(raw)
    print(f"wrote {out} ({len(raw) / 1e6:.2f} MB)")
