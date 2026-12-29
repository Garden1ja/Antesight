"""OURS (Balatro model, docs/01): greedy evaluation on our own seed pools, one record per game.

Game k of deck j (its index in DECKS) at the given stake uses seed BASE + 1_000_000 * j + k, so every model plays the
same games and two models can be compared game by game. Games end at the ante-8 win or the loss (no endless play),
greedy (most likely action and card picks), no search; the policy sees what the training policy sees.

Pools (configs/seeds/README.md of the Balatro model project): dev BASE = 7_000_000_000_000; the sealed base is in
sealed_base.txt and is used only at a milestone. Training seeds are cfg.seed * 1e9 + n (n below ~1e7), AnteZero's
evaluation uses 900,000,000 + k: no overlap.

    python -m antezero_agent.ours.dev_eval RUN_DIR_OR_CKPT --stake 8 --games 1024 --decks all --out games.jsonl
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from .. import models
from ..algorithms.collector import obs_tensor, policy_inputs
from ..env import CARD_FEATURES, SEL_FEATURES, BalatroVecEnv, env_kwargs
from .feat_fork import CARD_COLS, NUM_FROM, SCORE_COL, SCORE_ENTRIES

DECKS = ["b_red", "b_blue", "b_yellow", "b_green", "b_black", "b_magic", "b_nebula", "b_ghost", "b_abandoned",
         "b_checkered", "b_zodiac", "b_painted", "b_anaglyph", "b_plasma", "b_erratic"]
DEV_BASE = 7_000_000_000_000
VIEW = ("score_feats", "build_preview")   # config options that only fill observation columns which are 0 without them
PREVIEW_CARD = ("preview_gain", "preview_ratio", "preview_clear", "previewed")   # build_preview's columns of a card row
PREVIEW_CTX = 7                                                                  # and the last ones of the round context


def several(path):
    """The paths that `path` joins by "+"; one that exists as it stands is that one, whatever its folders are called."""
    return [str(path)] if os.path.exists(path) else str(path).split("+")


def run_config(path):
    """config.json of the run that `path` (a run directory or a checkpoint inside it) belongs to. Of several paths joined
    by "+" (an ensemble, docs/03 section 50) the first one's, with every observation option (VIEW) one of them has."""
    cfgs = []
    for one in several(path):
        p = Path(one)
        d = next((d for d in (p, p.parent, p.parent.parent) if (d / "config.json").exists()), None)
        if d is None:
            raise SystemExit(f"no config.json next to {one}")
        cfgs.append(json.loads((d / "config.json").read_text()))
    return {**cfgs[0], **{k: True for k in VIEW if any(c.get(k) for c in cfgs)}}


def load_net(path, cfg, dev):
    if len(several(path)) > 1:  # several checkpoints: their mean policy
        from .ensemble_eval import Ensemble
        return Ensemble([member(p, cfg, dev) for p in several(path)])
    env = BalatroVecEnv(1, threads=1, **env_kwargs(cfg))
    model, _ = models.load(path, env.groups, dev)
    model.len_buckets = cfg.get("len_buckets", 1)
    model.len_round = cfg.get("len_round") or (8 if model.len_buckets > 1 else 1)
    model.eval()
    return model


@torch.no_grad()
def member(path, cfg, dev):
    """The network of checkpoint `path` for an environment with the settings of cfg. That one may have observation options
    (VIEW) the network was trained without: their columns were 0 in its own environment, so its input weights there are
    set to 0 and it computes what it computed (docs/03 section 53)."""
    c = run_config(path)
    own, here = ({k: v for k, v in env_kwargs(x).items() if k not in VIEW} for x in (c, cfg))
    if own != here or any(c.get(k) and not cfg.get(k) for k in VIEW):
        raise SystemExit(f"{path} was trained with other environment settings")
    m = load_net(path, c, dev)
    if cfg.get("score_feats") and not c.get("score_feats"):
        g = m.glob[0].weight
        m.num.weight[:, [k - NUM_FROM for k in (*CARD_COLS, SCORE_COL)]] = 0
        g[:, [g.shape[1] - len(SEL_FEATURES) + e for e in SCORE_ENTRIES]] = 0
    if cfg.get("build_preview") and not c.get("build_preview"):
        m.num.weight[:, [CARD_FEATURES.index(k) - NUM_FROM for k in PREVIEW_CARD]] = 0
        m.glob_ctx.weight[:, -PREVIEW_CTX:] = 0
    return m


def games_list(decks, stake, games, base):
    return [(d, stake, base + 1_000_000 * DECKS.index(d) + k) for d in decks for k in range(games)]


@torch.no_grad()
def play(model, cfg, games, dev, batch=1024, threads=16):
    """Plays every (deck, stake, seed) of `games`; returns one dict per game, in the order of `games`."""
    G = len(games)
    E = min(batch, G)
    env = BalatroVecEnv(E, threads=threads, **env_kwargs({**cfg, "endless_ante": 8, "disable_softlocks": False}))
    obs = obs_tensor(env, dev)
    amp = dev.type == "cuda" and cfg.get("bf16", True)
    cur, nxt = np.arange(E), np.arange(E, 2 * E)
    pad = lambda k: games[k] if k < G else games[k % G]   # noqa: E731  (games past the end are played, not counted)
    for i in range(E):
        env.set_deck(i, pad(cur[i])[0], pad(cur[i])[1])
    o, info = env.reset(seeds=np.array([pad(k)[2] for k in cur], dtype=np.uint64))
    for i in range(E):
        env.set_deck(i, pad(nxt[i])[0], pad(nxt[i])[1])
    out, left, queue = [None] * G, G, 2 * E
    # Illegal steps of each slot's game so far: the environment only counts a step and goes on, so the last step's
    # flag alone would miss an earlier one. A game with any illegal step is a loss.
    ill = np.zeros(E, dtype=np.int64)
    while left:
        x, mask, spec_t, hctx_t, hctx_np = policy_inputs(obs, o, info, dev)
        a, _, _, pk, _, _ = model.act(x, mask, spec_t, hctx_t, hctx_np, amp=amp, pick_fn=model.pick_cards, greedy=True)
        apk = torch.cat([a[:, None], pk], 1).cpu().numpy()
        o, _, term, trunc, info = env.step(apk[:, 0], np.ascontiguousarray(apk[:, 1:], dtype=np.int32),
                                           reset_seeds=np.array([pad(k)[2] for k in nxt], dtype=np.uint64))
        ill += np.asarray(info["illegal"], dtype=np.int64)
        for i in np.flatnonzero(term | trunc):
            k = cur[i]
            if k < G and out[k] is None:
                d, s, seed = games[k]
                out[k] = {"deck": d, "stake": s, "seed": int(seed), "won": bool(info["won"][i] and ill[i] == 0),
                          "ante": int(info["ante"][i]), "steps": int(info["steps"][i]), "truncated": bool(trunc[i]),
                          "illegal": int(ill[i]), "dead_end": bool(info["dead_end"][i])}
                left -= 1
            ill[i] = 0
            cur[i], nxt[i], queue = nxt[i], queue, queue + 1
            env.set_deck(i, pad(nxt[i])[0], pad(nxt[i])[1])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoint", help="run directory (its ckpt.pt / model.pt) or a checkpoint file")
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--games", type=int, default=1024, help="games per deck")
    ap.add_argument("--decks", default="all", help="'all' or comma-separated deck keys")
    ap.add_argument("--base", type=int, default=DEV_BASE, help="seed pool base (default: the dev pool)")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True, help="JSON lines, one per game")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    cfg = run_config(a.checkpoint)
    decks = DECKS if a.decks == "all" else a.decks.split(",")
    model = load_net(a.checkpoint, cfg, dev)
    t0 = time.time()
    recs = play(model, cfg, games_list(decks, a.stake, a.games, a.base), dev, a.batch, a.threads)
    with open(a.out, "w") as f:
        for r in recs:
            f.write(json.dumps({**r, "checkpoint": str(a.checkpoint)}) + "\n")
    won = sum(r["won"] for r in recs)
    print(f"{len(recs)} games, {won} won ({won / len(recs):.4f}), {time.time() - t0:.0f} s -> {a.out}")
    for d in decks:
        rs = [r for r in recs if r["deck"] == d]
        print(f"  {d:13s} {sum(r['won'] for r in rs):5d}/{len(rs)}")


if __name__ == "__main__":
    main()
