"""Variant-selectable LoRA site placement for Moonshine Streaming.

moonshine_voice.lora.adapter.add_lora only wraps decoder self-attention
q/k/v in a LoRA adapter -- encoder self-attention (the part that actually
processes raw audio) and cross-attention (the audio->text bridge) stay
frozen. That means the shipped recipe can only reshape the decoder's
language-model prior; it cannot correct a case where the encoder itself
mis-heard a phoneme. See its docstring: "Encoder self-attention is left
alone for the same reason the runtime recipe ships a decoder-only adapter."

This module adds the same rank-r LoRA (shared per-layer down-projection,
zero-initialized up-projection -- identical LoRALinear class, reused as-is)
to encoder self-attention q/k/v too, under three selectable ``variant``s:

- "decoder": the shipped recipe, decoder self-attention only (all layers).
- "decoder_encoder": decoder (all layers) + encoder (all layers).
- "encoder_bottom": ONLY the bottom ``encoder_bottom_n`` encoder layers,
  decoder left untouched. This is the Euphonia-style arm: Google's
  on-device disordered-speech personalization found fine-tuning just the
  bottom few encoder layers recovers ~91% of the gain from fine-tuning the
  whole encoder, with less overfitting risk on a small personal dataset.
  See README.org's on-device-fine-tuning-research discussion for the
  citation.
- "full": no LoRA at all -- every model parameter is trainable and the
  "adapter" checkpoint is a full state_dict snapshot rather than a few
  rank-8 tensors. Added for the tiny-only full-finetune arm of the
  voice-vs-domain isolation experiment (see experiments/README.md):
  tiny is small enough (44M params) that full finetuning on a few minutes
  of speaker audio is cheap on a rented GPU, and it's the natural upper
  bound to compare LoRA against. In practice this arm regressed the
  conversational eval badly (~42% -> ~57% WER, best_step=100 for every
  seed -- diverging almost immediately, not slowly overfitting): no LoRA
  subspace constraint and no replay anchor on a 44M-param model given free
  rein over ~17 minutes of data is enough to actively damage general ASR
  competence, not just fail to help it.
- "encoder_bottom_full": the middle ground "full" turned out to need --
  full-rank (not LoRA-restricted) fine-tuning of ONLY the bottom
  ``encoder_bottom_n`` encoder layers (same site "full" touches, LoRA's
  rank-8 restriction just removed). Keeps the small "destructible surface"
  that likely kept encoder_bottom's LoRA variant from also diverging, while
  giving those few layers real full-rank capacity instead of a rank-8
  bottleneck -- worth trying since tiny's LoRA ceiling (~36% best case)
  looked capacity-limited, not recipe-limited.
- "cross_full": full-rank fine-tuning of decoder cross-attention
  (``encoder_attn`` -- the audio->text bridge) only, every decoder layer,
  decoder self-attention and everything else left frozen. Never touched by
  any earlier variant here: "decoder"/"decoder_encoder" only ever wrapped
  self-attention q/k/v (this module's own docstring above notes cross-
  attention is "the expensive site"), and "encoder_bottom_full" leaves the
  decoder untouched entirely. Round 3 of the voice-vs-domain isolation
  experiment (experiments/README.md) exists to test cross-attention
  directly, on the theory that it -- not decoder self-attention -- is the
  site that would let the decoder make better use of an already voice-tuned
  encoder's output.
- "encoder_full_cross_full": "encoder_bottom_full" (full-rank bottom
  ``encoder_bottom_n`` encoder layers) plus "cross_full" (full-rank decoder
  cross-attention) together -- decoder self-attention still frozen. The
  main round-3 hypothesis: encoder-only full-rank tuning already beat every
  LoRA variant (see "encoder_bottom_full" above), but a small LoRA decoder
  self-attention adapter added on top of it measured no further gain
  (encoder_full_decoder_lora, round 2) -- this tries the other decoder site
  instead of giving up on the decoder side entirely.

Not meant to be imported by moonshine_voice itself -- see
train_lora_encoder.py for how this gets spliced into the packaged training
loop without duplicating it.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from moonshine_voice.lora.adapter import (  # noqa: F401 -- re-exported for callers
    QKV,
    LoRALinear,
    adapter_parameters as _base_adapter_parameters,
    freeze_backbone as _base_freeze_backbone,
)

VARIANTS = (
    "decoder", "decoder_encoder", "encoder_bottom", "full", "encoder_bottom_full",
    "encoder_full_decoder_lora", "cross_full", "encoder_full_cross_full",
)
_FULL_KEY = "full"
_LAYERS_KEY = "layers"
_CROSS_KEY = "cross_layers"
# {sites key -> adapter_state()/checkpoint key prefix} for every full-rank
# "layer group" this module supports -- as opposed to _FULL_KEY (whole
# model) or a LoRA tuple key (("module", layer_idx) -> [q,k,v LoRALinear]).
# _LAYERS_KEY's "layer." prefix is unchanged from before _CROSS_KEY existed,
# so already-saved encoder_bottom_full/encoder_full_decoder_lora checkpoints
# stay loadable as-is.
_LAYER_GROUP_PREFIXES = {_LAYERS_KEY: "layer.", _CROSS_KEY: "cross."}


def _add_lora_to_module(model, module_name, rank, alpha, gen, layer_indices=None):
    """Wrap self-attn q/k/v of the given layers (default: all) of
    model.model.<module_name>."""
    sites = {}
    layers = getattr(model.model, module_name).layers
    indices = range(len(layers)) if layer_indices is None else layer_indices
    for i in indices:
        attn = layers[i].self_attn
        bases = [getattr(attn, role) for role in QKV]
        down = nn.Linear(
            bases[0].in_features,
            rank,
            bias=False,
            device=bases[0].weight.device,
            dtype=bases[0].weight.dtype,
        )
        weight = torch.empty(rank, bases[0].in_features)
        nn.init.kaiming_uniform_(weight, a=5**0.5, generator=gen)
        with torch.no_grad():
            down.weight.copy_(weight.to(down.weight.device, down.weight.dtype))
        group = []
        for role, base in zip(QKV, bases):
            wrapped = LoRALinear(base, down, rank, alpha / rank)
            setattr(attn, role, wrapped)
            group.append(wrapped)
        sites[i] = group
    return sites


def add_lora(model, rank=8, alpha=None, seed=0, variant="decoder", encoder_bottom_n=2):
    """LoRA-adapt the sites selected by ``variant`` (see module docstring).

    Returns a flat {(module, layer_idx): [q, k, v LoRALinear]} dict -- this
    shape is deliberate: moonshine_voice.lora.adapter.adapter_parameters and
    freeze_backbone only ever do `for group in sites.values(): for module in
    group: ...`, so they work unmodified on this dict too (imported above,
    not reimplemented here).

    ``variant="full"``/``"encoder_bottom_full"`` are the odd ones out: they
    don't touch the model's architecture at all and return a sentinel dict
    (``{_FULL_KEY: model}`` / ``{_LAYERS_KEY: {layer_idx: module}}``)
    instead, shapes the rest of this module's functions (and the
    freeze_backbone/adapter_parameters overrides below) special-case.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    if variant == "full":
        return {_FULL_KEY: model}
    if variant == "encoder_bottom_full":
        n_layers = len(model.model.encoder.layers)
        bottom = range(min(encoder_bottom_n, n_layers))
        return {_LAYERS_KEY: {i: model.model.encoder.layers[i] for i in bottom}}
    if variant == "cross_full":
        return {_CROSS_KEY: {i: layer.encoder_attn for i, layer in enumerate(model.model.decoder.layers)}}
    if variant == "encoder_full_cross_full":
        n_layers = len(model.model.encoder.layers)
        bottom = range(min(encoder_bottom_n, n_layers))
        return {
            _LAYERS_KEY: {i: model.model.encoder.layers[i] for i in bottom},
            _CROSS_KEY: {i: layer.encoder_attn for i, layer in enumerate(model.model.decoder.layers)},
        }
    alpha = float(rank if alpha is None else alpha)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if variant == "encoder_full_decoder_lora":
        # The round-1 finding this exists to test: encoder_bottom_full at
        # full depth (--encoder-bottom-n = every encoder layer) beat every
        # LoRA-only variant, suggesting tiny's ceiling there was LoRA-rank
        # capacity, not model capacity -- but that arm leaves the decoder
        # completely frozen. This combines the two: full-rank (not
        # LoRA-restricted) fine-tuning of the bottom encoder_bottom_n
        # encoder layers, same site "encoder_bottom_full" touches, plus a
        # LoRA decoder adapter (same site the "decoder" variant touches) so
        # the language-model side isn't left out entirely. A small, rank-8
        # bounded decoder addition is a much smaller "destructible surface"
        # than the "full" (whole-model) variant that diverged, so this
        # shouldn't reintroduce that failure mode.
        n_layers = len(model.model.encoder.layers)
        bottom = range(min(encoder_bottom_n, n_layers))
        sites = {_LAYERS_KEY: {i: model.model.encoder.layers[i] for i in bottom}}
        sites.update(
            {("decoder", i): g for i, g in _add_lora_to_module(model, "decoder", rank, alpha, gen).items()}
        )
        return sites
    sites = {}
    if variant in ("decoder", "decoder_encoder"):
        sites.update(
            {("decoder", i): g for i, g in _add_lora_to_module(model, "decoder", rank, alpha, gen).items()}
        )
    if variant == "decoder_encoder":
        sites.update(
            {("encoder", i): g for i, g in _add_lora_to_module(model, "encoder", rank, alpha, gen).items()}
        )
    if variant == "encoder_bottom":
        n_layers = len(model.model.encoder.layers)
        bottom = list(range(min(encoder_bottom_n, n_layers)))
        sites.update(
            {
                ("encoder", i): g
                for i, g in _add_lora_to_module(
                    model, "encoder", rank, alpha, gen, layer_indices=bottom
                ).items()
            }
        )
    return sites


def _lora_items(sites):
    """The ("module", layer_idx) -> [q, k, v LoRALinear] entries of ``sites``,
    excluding the "full"/layer-group sentinel keys -- so callers can handle a
    dict that mixes a full-rank layer group with LoRA entries, as
    "encoder_full_decoder_lora" does (full-rank encoder + decoder LoRA)."""
    return {k: v for k, v in sites.items() if isinstance(k, tuple)}


def _layer_groups(sites):
    """The present full-rank layer groups of ``sites`` as [(prefix, {layer_idx:
    module}), ...] -- zero, one, or (for "encoder_full_cross_full") two of
    them can coexist in one sites dict alongside LoRA entries."""
    return [(prefix, sites[key]) for key, prefix in _LAYER_GROUP_PREFIXES.items() if key in sites]


def adapter_state(sites):
    if _FULL_KEY in sites:
        return {k: v.detach().cpu().clone() for k, v in sites[_FULL_KEY].state_dict().items()}
    state = {}
    for prefix, layers in _layer_groups(sites):
        for i, layer in layers.items():
            for k, v in layer.state_dict().items():
                state[f"{prefix}{i}.{k}"] = v.detach().cpu().clone()
    for (module, i), group in _lora_items(sites).items():
        state[f"{module}.{i}.down"] = group[0].down.weight.detach().cpu().clone()
        for role, m in zip(QKV, group):
            state[f"{module}.{i}.{role}.up"] = m.up.weight.detach().cpu().clone()
    return state


def load_adapter_state(sites, state, device):
    if _FULL_KEY in sites:
        sites[_FULL_KEY].load_state_dict({k: v.to(device) for k, v in state.items()})
        return
    for prefix, layers in _layer_groups(sites):
        for i, layer in layers.items():
            p = f"{prefix}{i}."
            sub = {k[len(p):]: v.to(device) for k, v in state.items() if k.startswith(p)}
            layer.load_state_dict(sub)
    with torch.no_grad():
        for (module, i), group in _lora_items(sites).items():
            group[0].down.weight.copy_(state[f"{module}.{i}.down"].to(device))
            for role, m in zip(QKV, group):
                m.up.weight.copy_(state[f"{module}.{i}.{role}.up"].to(device))


def merge_and_restore(model, sites):
    """Fold the side paths in and put the plain nn.Linear back -- same
    contract as the packaged version, generalized over module name.

    No-op for "full": there's no side path to fold, the model's architecture
    was never touched. "encoder_bottom_full"/"encoder_full_decoder_lora"
    have no encoder side path either (full-rank, not LoRA), but still need
    to fold any LoRA entries (e.g. the decoder LoRA in
    "encoder_full_decoder_lora").
    """
    if _FULL_KEY in sites:
        return
    for (module, i), group in _lora_items(sites).items():
        attn = getattr(model.model, module).layers[i].self_attn
        for role, m in zip(QKV, group):
            m.merge_()
            setattr(attn, role, m.base)


def freeze_backbone(model, sites):
    """Same contract as moonshine_voice.lora.adapter.freeze_backbone, plus
    a "full" case: every parameter trainable instead of just the adapter's.

    train_lora_encoder.py monkeypatches this name into
    moonshine_voice.lora.train's namespace alongside add_lora/adapter_state/
    etc. (it isn't enough to just re-export the packaged version here, the
    way the non-"full" variants can: the packaged freeze_backbone assumes
    every ``sites`` value is a list of LoRALinear-like modules with a
    ``.down``/``.up``, which "full"'s single {_FULL_KEY: model} entry isn't).
    """
    if _FULL_KEY in sites:
        for param in sites[_FULL_KEY].parameters():
            param.requires_grad_(True)
        return sum(p.numel() for p in sites[_FULL_KEY].parameters() if p.requires_grad)
    layer_groups = _layer_groups(sites)
    if layer_groups:
        for param in model.parameters():
            param.requires_grad_(False)
        count = 0
        for _, layers in layer_groups:
            for layer in layers.values():
                for param in layer.parameters():
                    param.requires_grad_(True)
                    count += param.numel()
        # any LoRA entries mixed in (e.g. "encoder_full_decoder_lora"'s
        # decoder LoRA) -- enable them directly rather than routing through
        # _base_freeze_backbone, which would re-freeze the whole model
        # (including the full-rank layers just unfrozen above) before
        # re-enabling only its own sites.
        for param in _base_adapter_parameters(_lora_items(sites)):
            param.requires_grad_(True)
            count += param.numel()
        return count
    return _base_freeze_backbone(model, sites)


def adapter_parameters(sites):
    """Same contract as moonshine_voice.lora.adapter.adapter_parameters,
    plus "full" (every model parameter) and "encoder_bottom_full" (every
    parameter of the selected layers only) cases. See freeze_backbone's
    docstring for why this needs to be monkeypatched too, not just re-used.
    """
    if _FULL_KEY in sites:
        yield from sites[_FULL_KEY].parameters()
        return
    layer_groups = _layer_groups(sites)
    if layer_groups:
        for _, layers in layer_groups:
            for layer in layers.values():
                yield from layer.parameters()
        yield from _base_adapter_parameters(_lora_items(sites))
        return
    yield from _base_adapter_parameters(sites)
