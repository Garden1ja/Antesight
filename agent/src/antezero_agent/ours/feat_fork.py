"""OURS (Balatro model, docs/03 section 15): a training checkpoint ready for the play-score features.

The features go into observation slots that were always 0 in training. Hand-row columns 20 and 21 reach the network
only through `num` (its inputs 14 and 15), whose weights there start at 0 and never move while the input is 0; this
checks they are exactly 0. Selection entries 0..2 reach it through `glob.0`, whose weights there kept their random
initial values; this sets them to 0. The policy then computes exactly what it computed before, with or without the
features, until training changes those weights. Everything else of the checkpoint (optimizer, counters) is kept.

With --score (docs/03 section 37) the features are those of `score_feats` and the network gets `skip_tag`.

    python -m antezero_agent.ours.feat_fork SRC.pt OUT.pt [--score]
"""
import argparse

import torch

from ..env import SEL_FEATURES

CARD_COLS = (20, 21)      # hand-row columns written by the features
NUM_FROM = 6              # card-row columns 6.. are num's inputs
SEL_ENTRIES = (0, 1, 2)   # selection entries written by the features
SCORE_ENTRIES = (0, 1, 2, 3, 4, 5, 6, *range(8, 44))  # by score_feats
SCORE_COL = 8             # and this hand-row column, which num has weights for although it was always 0


def add_skip_gate(ck):
    """The network part of config skip_tag, at zero: its weight, last of the parameters, and a place for it in the
    Adam that has the rest of the vectors (its first group; the state of the parameters after it moves up one)."""
    if ck["config"].get("skip_tag"):
        raise SystemExit("the checkpoint already has skip_tag")
    if ck["config"].get("win_head"):
        raise SystemExit("a win head comes between the parameters and the gate: not handled")
    ck["config"]["skip_tag"] = True
    ck["model"]["skip_gate.weight"] = torch.zeros(ck["config"]["d_model"])
    adam = ck["opt"][-1]
    first = adam["param_groups"][0]["params"]
    new = len(first)
    if first != list(range(new)):
        raise SystemExit("unexpected optimizer layout")
    adam["state"] = {k + (k >= new): v for k, v in adam["state"].items()}
    for g in adam["param_groups"][1:]:
        g["params"] = [k + 1 for k in g["params"]]
    first.append(new)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--score", action="store_true", help="for score_feats")
    a = ap.parse_args(argv)
    entries = SCORE_ENTRIES if a.score else SEL_ENTRIES
    ck = torch.load(a.src, map_location="cpu", weights_only=False)
    sd = ck["model"]
    num = sd["num.weight"]
    for c in CARD_COLS:
        if num[:, c - NUM_FROM].abs().max().item() != 0.0:
            raise SystemExit(f"num.weight input {c - NUM_FROM} (card column {c}) is not 0")
    if a.score:
        num[:, SCORE_COL - NUM_FROM] = 0
        add_skip_gate(ck)
    g = sd["glob.0.weight"]
    cols = [g.shape[1] - len(SEL_FEATURES) + e for e in entries]
    before = g[:, cols].abs().mean().item()
    g[:, cols] = 0
    torch.save(ck, a.out)
    print(f"{a.src} -> {a.out}: num inputs {[c - NUM_FROM for c in CARD_COLS]} already 0; glob.0 columns {cols} "
          f"set to 0 (mean |w| was {before:.4f}); update {ck.get('state', {}).get('update')}")


if __name__ == "__main__":
    main()
