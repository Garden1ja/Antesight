"""The no-search policy. One state at a time, with the same rounding and thresholds as cb-r1."""

import math

import numpy as np
import torch
from torch.nn import functional as F

from ..env import ACTIONS
from . import dev_eval
from .shop_play import MOVES

HANDS = [ACTIONS.index(name) for name in ("PLAY", "DISCARD")]
ALLOWED = torch.tensor([i not in MOVES and not name.startswith("SELL_JOKER") for i, name in enumerate(ACTIONS)])
_names = [name.rstrip("0123456789").rstrip("_") for name in ACTIONS]
_verbs = sorted(set(_names))
VERB = np.eye(len(_verbs), dtype=np.float32)[[_verbs.index(name) for name in _names]]
ANTE = np.eye(10, dtype=np.float32)


def _precise(layer):
    # The advisor's unit is a percentage point. Rounding its final scores to bfloat16
    # before subtracting two of them can move the difference across the threshold.
    def forward(x):
        with torch.autocast(x.device.type, enabled=False):
            return F.linear(x.float(), layer.weight, layer.bias)
    layer.forward = forward


def _half(t):
    # Both the probabilities and readouts were stored in float16 in the calibration data.
    return t.detach().float().cpu().numpy().astype(np.float16).astype(np.float32)


class Solo:
    """Inside a blind use the inner policy. Else use the outer policy, with a calibrated second opinion."""

    def __init__(self, inner, checkpoint, advisor, fit, cfg, dev):
        self.inner = inner
        self.outer = dev_eval.load_net(checkpoint, cfg, dev)
        self.outer.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["outside"])
        self.advisor = dev_eval.load_net(advisor, cfg, dev)
        for net in (self.inner, self.outer, self.advisor):
            net.len_buckets = net.len_round = 4
        _precise(self.advisor.verb_head)
        _precise(self.advisor.glob_head)
        with np.load(fit, allow_pickle=False) as weights:
            self.w1 = weights["W1"].astype(np.float32)
            self.w2 = weights["W2_1_1000000"].astype(np.float32)
        if self.w1.shape != (inner.d + 13,) or self.w2.shape != (2 * inner.d + 5 * VERB.shape[1] + 30,):
            raise ValueError("cb-r1 calibration does not match the policy and action list")

    def gain(self, ante, value, a, b, delta, probs, ro, rp):
        """Estimated gain in percentage points. The columns follow the fit, including its intercepts."""
        an = ANTE[np.clip(ante, 0, 9)]
        v = np.float32(value)
        q = np.concatenate((rp, an, np.array([v, v * v, 1], np.float32))) @ self.w1
        pa, pb = probs[a], np.log(np.maximum(probs[b], np.float32(1e-6)))
        s = np.minimum(np.float32(delta), np.float32(3))
        scalars = np.array([s, max(delta - 3, 0), pa, pb, q, q * q, s * q, s * pa, s * pb], np.float32)
        features = np.concatenate((VERB[a], VERB[b], an, scalars, s * VERB[b], s * VERB[a],
                                   s * an, pb * VERB[b], np.ones(1, np.float32), ro, rp))
        return float(features @ self.w2)

    @torch.no_grad()
    def choose(self, x, mask, spec, hctx, hnp):
        inside = bool(mask[0, HANDS].any())
        policy = self.inner if inside else self.outer
        # Match the evaluator's bfloat16 passes, including the greedy card picker.
        with torch.autocast(x.device.type, dtype=torch.bfloat16):
            action, lp, value, picks, _, _ = policy.act(x, mask, spec, hctx, hnp, greedy=True)
            a = int(action[0])
            if not inside:
                legal = mask[0] & ALLOWED.to(mask.device)
                if int(legal.sum()) > int(legal[a]):
                    advice = self.advisor(x, extra=True)
                    scores = advice[0][0].float()
                    b = int(scores.masked_fill(~legal, -1e9).argmax())
                    delta = float(scores[b] - scores[a])
                    if b != a and delta >= 0.5:
                        own = policy(x, extra=True)
                        with torch.autocast(x.device.type, enabled=False):
                            logp = policy.action_dist(own[0].float(), own[3].float(), mask)[0]
                        worth = self.gain(round(float(x[0, 10])), float(value[0]), a, b, delta,
                                          _half(logp[0].exp()), _half(advice[3].flatten()[:policy.d]),
                                          _half(own[3].flatten()[:policy.d]))
                        if worth > 1:
                            # A change of action may also mean a different set of cards.
                            only = torch.zeros_like(mask)
                            only[0, b] = True
                            _, card_lp, _, picks, _, _ = policy.act(x, only, spec, hctx, hnp, greedy=True)
                            a, lp = b, card_lp + logp[:, b]
        return a, [c for c in picks[0].tolist() if c >= 0], math.exp(float(lp[0]))
