"""The policy with its encoder in 8-bit integers, for the worlds of the search on a CPU (docs/03 section 61).

Most of a world's time is the encoder's matrix products. In 8-bit integers they take about a third of the time on a CPU
with VNNI (Intel from 2019, AMD from Zen 4) and somewhat less than before on an older one. The outputs change a little,
so this network only plays the worlds; the votes that choose the moves stay as they are.

PyTorch has several engines for them, and which is the quickest depends on the CPU (only onednn uses AMX: section 70), so
they are timed once; AZ_INT8 names one instead. A CPU without AVX2 can be slower with all of them than without: there the
network stays as it is ("float").
"""
import copy
import functools
import os
import time
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.layers import FastSelfAttention

ENGINES = ("x86", "onednn", "fbgemm", "qnnpack")
FLOAT, CLEARLY = "float", 0.8   # no 8-bit integers, if that takes at most so much of the quickest engine's time


class _Attention(nn.Module):
    """FastSelfAttention whose input projection is an nn.Linear, which the quantization knows."""

    def __init__(self, a):
        super().__init__()
        d = a.in_proj_weight.shape[1]
        self.h, self.dh, self.into, self.out_proj = a.h, a.dh, nn.Linear(d, 3 * d), a.out_proj
        self.into.weight, self.into.bias = a.in_proj_weight, a.in_proj_bias

    def forward(self, x, pad):
        n, length, d = x.shape
        q, k, v = self.into(x).view(n, length, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=~pad[:, None, None, :])
        return self.out_proj(o.transpose(1, 2).reshape(n, length, d))


def _dynamic(net, of, name):
    torch.backends.quantized.engine = name
    with warnings.catch_warnings():   # (each of the search's processes would show the player that a later PyTorch drops this)
        warnings.filterwarnings("ignore", message=".*deprecated")
        return torch.ao.quantization.quantize_dynamic(net, of, dtype=torch.qint8, inplace=True)


def _time(m, x):
    """The seconds of the quickest of some calls m(x)."""
    times = []
    with torch.no_grad():
        for _ in range(12):
            t = time.perf_counter()
            m(x)
            times.append(time.perf_counter() - t)
    return min(times[2:])


@functools.lru_cache(maxsize=None)
def engine():
    """The engine that is the quickest here at a product of the encoder's size, or FLOAT (AZ_INT8: this one)."""
    here = [e for e in ENGINES if e in torch.backends.quantized.supported_engines]
    if (name := os.environ.get("AZ_INT8")) in (*here, FLOAT):
        return name
    if not here:
        raise RuntimeError("this PyTorch has no 8-bit integers")
    x, best = torch.randn(64 * 32, 384), {}
    for name in here:
        try:
            best[name] = _time(_dynamic(nn.Sequential(nn.Linear(384, 1536)), {"0": torch.ao.quantization.default_dynamic_qconfig}, name), x)
        except RuntimeError:   # (listed, but not for this CPU)
            continue
    if not best:
        raise RuntimeError("this PyTorch has no 8-bit integers for this CPU")
    name = min(best, key=best.get)
    return FLOAT if _time(nn.Linear(384, 1536), x) < CLEARLY * best[name] else name


def int8(net):
    """A copy of `net` (on the CPU) with the encoder's linear layers in 8-bit integers (or, by engine(), without); `net` stays as it is."""
    net = copy.deepcopy(net).eval()
    if engine() == FLOAT:
        return net
    for m in list(net.modules()):
        for name, child in list(m.named_children()):
            if isinstance(child, FastSelfAttention):
                setattr(m, name, _Attention(child))
    of = {k: torch.ao.quantization.default_dynamic_qconfig for k, m in net.named_modules()
          if k.startswith("enc.") and isinstance(m, nn.Linear)}
    if not of:
        raise RuntimeError("the network has no encoder")
    return _dynamic(net, of, engine())
