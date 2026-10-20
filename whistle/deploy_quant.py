"""Whistle's *published* deploy quantization -- what cactus-needle 3.2.7's own
fine-tune/build path does not do.

The published whistle.cact (Cactus-Compute/whistle 2.0.0, 16.9 MB) stores
every CQ weight at 2 bits except the token embedding and the lane-mixing
mhc_phi_* matrices (decoder and encoder), which are 4-bit. cactus-needle's
fine-tuner trains through, and `needle whistle build` exports, *everything*
at 4 bits (quantize.WEIGHT_BITS, and export._cq_pack refuses any other
width). The float checkpoint is the latent weights of the 2-bit-trained
model, so a W4 export of it is a different and much worse model (29.3 MB,
far higher WER on our eval sets -- see whistle/README.md).

This module restores the published scheme:
- leaf_bits()/ste_params(): per-leaf bit width + straight-through fake
  quantization for QAT, mirroring quantize._map_quant_leaves.
- export(): .cact export with the same per-tensor widths. Exporting the
  untouched float checkpoint this way reproduces the published archive
  (same size; 645/681 tensor records byte-identical, the rest differ in
  1-3 bytes from nearest-codeword ties) -- checked by `train.py --variant base`.
"""

from __future__ import annotations

import numpy as np

HIGH_BITS, LOW_BITS = 4, 2
TERNARY = 5  # the .cact record width for ternary (3-level) CQ; quantize.TERNARY_BITS is its codebook key

# Per-group width overrides for shrink experiments, e.g. {"embedding": 2, "engram_tables": 1}. Groups are
# "embedding" and "engram_tables" (the n-gram hash tables, not their key/value projections). Empty = published.
BIT_OVERRIDES: dict[str, int] = {}


def leaf_group(name: str) -> str | None:
    if name in ("embedding/embedding", "embedding"):
        return "embedding"
    if name.endswith(".tables") or (name.startswith("engrams_") and name.endswith("/embedding")):
        return "engram_tables"
    return None


def leaf_bits(name: str, overrides=None) -> int:
    """Bits for a quantized leaf, by its '/'-joined param path (or export tensor name).
    overrides defaults to BIT_OVERRIDES; pass {} for the published widths (e.g. the distillation teacher)."""
    group = leaf_group(name)
    overrides = BIT_OVERRIDES if overrides is None else overrides
    if group in overrides:
        return overrides[group]
    last = name.replace(".", "/").split("/")
    if group == "embedding" or any(p.startswith("mhc_phi") for p in last):
        return HIGH_BITS
    return LOW_BITS


def ste_params(params, group_size=128, overrides=None):
    """Fake-quantize every CQ leaf at its published width, straight-through gradients."""
    import jax
    import jax.numpy as jnp
    from needle.model.quantize import TERNARY_BITS, _is_quant_leaf, _reduces_second_last, cq_ste, leaf_name

    def q(path, leaf):
        if not _is_quant_leaf(path, leaf):
            return leaf
        bits = leaf_bits(leaf_name(path), overrides)
        bits = TERNARY_BITS if bits == TERNARY else bits
        if _reduces_second_last(path):
            return jnp.swapaxes(cq_ste(jnp.swapaxes(leaf, -1, -2), bits, group_size), -1, -2)
        return cq_ste(leaf, bits, group_size)

    return jax.tree_util.tree_map_with_path(q, params)


def _cq_pack(w, bits, group):
    # export._cq_pack with its `bits != WEIGHT_BITS` guard removed; everything else is bit-width generic.
    # Ternary (bits=TERNARY) is stored as signed 2-bit crumbs: trit indices 0, 1, 2 -> codes 3, 0, 1.
    from needle.model.export import _nearest_idx, _pack_lsb
    from needle.model.quantize import TERNARY_BITS, _cq_codebook_np, _cq_hadamard_np

    cb, H = _cq_codebook_np(TERNARY_BITS if bits == TERNARY else bits, group), _cq_hadamard_np(group)
    out, D = w.shape
    pad = (-D) % group
    wp = np.pad(w, ((0, 0), (0, pad))) if pad else w
    g = wp.reshape(out, wp.shape[1] // group, group).astype(np.float32)
    rot = g @ H
    norm = np.sqrt((rot ** 2).sum(-1, keepdims=True))
    idx = _nearest_idx(rot / np.maximum(norm, 1e-12), cb).reshape(out, wp.shape[1])
    if bits == TERNARY:
        return _pack_lsb(np.array([3, 0, 1], np.uint8)[idx], 2), norm[:, :, 0].astype(np.float16)
    return _pack_lsb(idx, bits), norm[:, :, 0].astype(np.float16)


def export(params, cfg, tokenizer, out_path):
    """needle's whistle_finetune.build(), but with the published per-tensor bit widths."""
    from dataclasses import replace

    from needle.model import export as X

    def q(name, mat, bits, group):
        bits = leaf_bits(name)
        packed, norms = _cq_pack(np.asarray(mat, np.float32), bits, group)
        return X._Tensor(name, X.CQ, mat.shape, packed.tobytes() + norms.tobytes(), group, bits)

    original = X._q
    X._q = q
    try:
        cfg = replace(cfg, text=tokenizer.text, languages=tokenizer.languages)
        return X.write_export(params, cfg.needle(), str(out_path), bits=HIGH_BITS,
                              tokenizer=tokenizer.blob(), audio=cfg)
    finally:
        X._q = original


def compare_to_published(path, published):
    """(identical_records, total_records, same_size) between two .cact files."""
    import struct

    from needle.model import export as X

    def records(raw):
        hdr = struct.unpack_from(X._HDR_FMT, raw, 0)
        off = struct.calcsize(X._HDR_FMT) + hdr[2] * 4
        for _ in range(hdr[1]):
            r = struct.unpack(X._REC_FMT, raw[off:off + X.REC_SIZE])
            off += X.REC_SIZE
            yield raw[r[7]:r[7] + r[8]]

    a, b = open(path, "rb").read(), open(published, "rb").read()
    pairs = list(zip(records(a), records(b)))
    return sum(x == y for x, y in pairs), len(pairs), len(a) == len(b)
