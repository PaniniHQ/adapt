"""Encoder-covering variant of moonshine_voice.lora.adapter.add_lora.

moonshine_voice.lora.adapter.add_lora only wraps decoder self-attention
q/k/v in a LoRA adapter -- encoder self-attention (the part that actually
processes raw audio) and cross-attention (the audio->text bridge) stay
frozen. That means the shipped recipe can only reshape the decoder's
language-model prior; it cannot correct a case where the encoder itself
mis-heard a phoneme. See its docstring: "Encoder self-attention is left
alone for the same reason the runtime recipe ships a decoder-only adapter."

This module adds the same rank-r LoRA (shared per-layer down-projection,
zero-initialized up-projection -- identical LoRALinear class, reused as-is)
to encoder self-attention q/k/v too, so decoder-only vs decoder+encoder
personalization can be compared on the same data. Cross-attention is still
left alone (not asked for; also the most expensive site to touch per the
original docstring).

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
    adapter_parameters,
    freeze_backbone,
)

MODULES = ("decoder", "encoder")


def _add_lora_to_module(model, module_name, rank, alpha, gen):
    """Wrap self-attn q/k/v of every layer in model.model.<module_name>."""
    sites = {}
    for i, layer in enumerate(getattr(model.model, module_name).layers):
        attn = layer.self_attn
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


def add_lora(model, rank=8, alpha=None, seed=0, include_encoder=False):
    """Decoder self-attention LoRA (matches the shipped recipe), plus
    encoder self-attention when include_encoder=True.

    Returns a flat {(module, layer_idx): [q, k, v LoRALinear]} dict -- this
    shape is deliberate: moonshine_voice.lora.adapter.adapter_parameters and
    freeze_backbone only ever do `for group in sites.values(): for module in
    group: ...`, so they work unmodified on this dict too (imported above,
    not reimplemented here).
    """
    alpha = float(rank if alpha is None else alpha)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    sites = {("decoder", i): g for i, g in _add_lora_to_module(model, "decoder", rank, alpha, gen).items()}
    if include_encoder:
        sites.update(
            {("encoder", i): g for i, g in _add_lora_to_module(model, "encoder", rank, alpha, gen).items()}
        )
    return sites


def adapter_state(sites):
    state = {}
    for (module, i), group in sites.items():
        state[f"{module}.{i}.down"] = group[0].down.weight.detach().cpu().clone()
        for role, m in zip(QKV, group):
            state[f"{module}.{i}.{role}.up"] = m.up.weight.detach().cpu().clone()
    return state


def load_adapter_state(sites, state, device):
    with torch.no_grad():
        for (module, i), group in sites.items():
            group[0].down.weight.copy_(state[f"{module}.{i}.down"].to(device))
            for role, m in zip(QKV, group):
                m.up.weight.copy_(state[f"{module}.{i}.{role}.up"].to(device))


def merge_and_restore(model, sites):
    """Fold the side paths in and put the plain nn.Linear back -- same
    contract as the packaged version, generalized over module name."""
    for (module, i), group in sites.items():
        attn = getattr(model.model, module).layers[i].self_attn
        for role, m in zip(QKV, group):
            m.merge_()
            setattr(attn, role, m.base)
