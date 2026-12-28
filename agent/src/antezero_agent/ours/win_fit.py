"""OURS (Balatro model docs/03 section 23, docs/06 3.2 step 1): fit the win head on a frozen network.

The win head (config win_head) reads the network's readout and gives the chance that the sampling policy wins the
run (beats the ante-8 boss) from here. This script fits it before training uses it:

1. Plays games with the sampling policy, as training does (sampled actions and card picks, the run's env settings),
   until the ante-8 win or the loss (no endless play). Of each game it keeps one random step per ante the game
   reached: the readout there (the head's input), the deck and the ante. The game's outcome is each row's target: won
   (1), or lost, stuck or truncated (0).
2. Splits the games 80 / 20 (rows stay with their game). On the 80 it fits the head (its architecture in Policy,
   cross-entropy, Adam, the epoch with the best Brier score on a tenth of those games held back) and a deck x ante
   table of win rates. On the 20 it compares their Brier scores (mean squared error of the chance per row), with a
   95% bootstrap interval of the difference that resamples whole games.

Writes the rows (--rows, .npz; --refit fits again from them without playing), the head (--out, the .pt that config
win_init loads) and a summary (--summary, JSON).

Seeds: game k of deck j (ours/dev_eval.py's DECKS order) uses BASE + 1_000_000 * j + k with BASE = 9e12, the win-head
fit pool of configs/seeds/README.md (training data only, never an evaluation).

    python -m antezero_agent.ours.win_fit RUN_OR_CKPT --games 1334 --rows rows.npz --out whead.pt --summary fit.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import models
from ..algorithms.collector import obs_tensor, policy_inputs
from ..env import BalatroVecEnv, env_kwargs
from .dev_eval import DECKS, run_config

FIT_BASE = 9_000_000_000_000
MAX_ANTE = 8


def checkpoint_file(path):
    p = Path(path)
    if p.is_dir():
        p = p / "model.pt" if (p / "model.pt").exists() else p / "ckpt.pt"
    return p


def load_with_head(path, cfg, dev):
    """The network of `path` with a win head (its own, or one as built if the checkpoint has none), in eval mode."""
    env = BalatroVecEnv(1, threads=1, **env_kwargs(cfg))
    ck = torch.load(checkpoint_file(path), map_location=dev, weights_only=True)
    model = models._make({**ck["config"], "win_head": True}, env.groups).to(dev)
    models.load_checkpoint_model(model, ck["model"], "", dev)
    model.len_buckets = cfg.get("len_buckets", 1)
    model.len_round = cfg.get("len_round") or (8 if model.len_buckets > 1 else 1)
    model.eval()
    return model


@torch.no_grad()
def play_rows(model, cfg, games, dev, batch, threads, seed):
    """Plays every (deck, seed) of `games` at Gold stake with the sampling policy. Returns (rows: readouts (n, d)
    float16, deck index (n,), ante (n,), game index (n,)), and per game: won, ante reached, steps, truncated."""
    rng = np.random.default_rng(seed)
    G = len(games)
    E = min(batch, G)
    env = BalatroVecEnv(E, threads=threads, **env_kwargs({**cfg, "endless_ante": 8}))
    obs = obs_tensor(env, dev)
    amp = dev.type == "cuda" and cfg.get("bf16", True)
    grab = {}
    hook = model.w.register_forward_pre_hook(lambda m, inp: grab.__setitem__("ro", inp[0]))
    cur, nxt = np.arange(E), np.arange(E, 2 * E)
    pad = lambda k: games[k] if k < G else games[k % G]   # noqa: E731  (games past the end are played, not kept)
    for i in range(E):
        env.set_deck(i, pad(cur[i])[0], 8)
    o, info = env.reset(seeds=np.array([pad(k)[1] for k in cur], dtype=np.uint64))
    for i in range(E):
        env.set_deck(i, pad(nxt[i])[0], 8)
    d = model.d
    keep = torch.zeros(E, MAX_ANTE + 1, d, dtype=torch.float16, device=dev)   # each slot's kept readout per ante
    seen = np.zeros((E, MAX_ANTE + 1), np.int64)                                # steps seen per ante (reservoir)
    ante = np.ones(E, np.int64)                                                 # the ante of each slot's state
    ill = np.zeros(E, np.int64)
    rows, out, left, queue = [], [None] * G, G, 2 * E
    slots = np.arange(E)
    while left:
        x, mask, spec_t, hctx_t, hctx_np = policy_inputs(obs, o, info, dev)
        a, _, _, pk, _, _, _ = model.act(x, mask, spec_t, hctx_t, hctx_np, amp=amp, pick_fn=model.pick_cards,
                                         win=True)
        an = np.clip(ante, 1, MAX_ANTE)
        seen[slots, an] += 1
        take = rng.random(E) * seen[slots, an] < 1.0   # (keeps each step of an ante with chance 1 / steps so far)
        ti = torch.from_numpy(np.flatnonzero(take)).to(dev)
        keep[ti, torch.from_numpy(an[take]).to(dev)] = grab["ro"][ti].half()
        apk = torch.cat([a[:, None], pk], 1).cpu().numpy()
        o, _, term, trunc, info = env.step(apk[:, 0], np.ascontiguousarray(apk[:, 1:], dtype=np.int32),
                                           reset_seeds=np.array([pad(k)[1] for k in nxt], dtype=np.uint64))
        ill += np.asarray(info["illegal"], dtype=np.int64)
        done = term | trunc
        for i in np.flatnonzero(done):
            k = cur[i]
            if k < G and out[k] is None:
                won = bool(info["won"][i]) and ill[i] == 0
                out[k] = {"won": won, "ante": int(info["ante"][i]), "steps": int(info["steps"][i]),
                          "truncated": bool(trunc[i])}
                reached = np.flatnonzero(seen[i] > 0)
                rows.append((keep[i, torch.from_numpy(reached).to(dev)].cpu().numpy(),
                             np.full(len(reached), DECKS.index(games[k][0])), reached, np.full(len(reached), k)))
                left -= 1
            seen[i], ill[i] = 0, 0
            cur[i], nxt[i], queue = nxt[i], queue, queue + 1
            env.set_deck(i, pad(nxt[i])[0], 8)
        ante = np.where(done, 1, np.asarray(info["ante"], dtype=np.int64))
    hook.remove()
    R = np.concatenate([r[0] for r in rows])
    deck, an, gk = (np.concatenate([r[j] for r in rows]) for j in (1, 2, 3))
    return (R, deck, an, gk), out


def table_fit(deck, ante, y, n_decks=len(DECKS)):
    """A deck x ante table of mean targets (a cell no row reached falls back to its ante's mean, then to the mean)."""
    t = np.full((n_decks, MAX_ANTE + 1), np.nan)
    for j in range(n_decks):
        for a in range(1, MAX_ANTE + 1):
            m = (deck == j) & (ante == a)
            if m.any():
                t[j, a] = y[m].mean()
    for a in range(1, MAX_ANTE + 1):
        m = ante == a
        t[np.isnan(t[:, a]), a] = y[m].mean() if m.any() else y.mean()
    t[:, 0] = y.mean()
    return t


def head_fit(Rtr, ytr, Rva, yva, d, dev, seed, epochs, lr, batch=4096):
    """The win head (Policy's architecture) fitted by cross-entropy on (Rtr, ytr): the epoch's weights with the best
    Brier score on (Rva, yva). Returns (state dict, best validation Brier, best epoch)."""
    torch.manual_seed(seed)
    head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1)).to(dev)
    opt = torch.optim.Adam(head.parameters(), lr=lr, eps=1e-5)
    Xt, Yt = torch.from_numpy(Rtr).float().to(dev), torch.from_numpy(ytr).float().to(dev)
    Xv, Yv = torch.from_numpy(Rva).float().to(dev), torch.from_numpy(yva).float().to(dev)
    best = (float("inf"), None, -1)
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(Xt), batch):
            j = perm[i:i + batch]
            loss = F.binary_cross_entropy_with_logits(head(Xt[j]).squeeze(-1), Yt[j])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 0.5)
            opt.step()
        head.eval()
        with torch.no_grad():
            brier = float(((torch.sigmoid(head(Xv).squeeze(-1)) - Yv) ** 2).mean())
        if brier < best[0]:
            best = (brier, {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}, ep)
    return best[1], best[0], best[2]


def head_predict(state, R, d, dev):
    head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1)).to(dev)
    head.load_state_dict(state)
    with torch.no_grad():
        return torch.sigmoid(head(torch.from_numpy(R).float().to(dev)).squeeze(-1)).cpu().numpy()


def game_bootstrap(diff, gk, n=2000, seed=0):
    """95% interval of the mean of `diff` (per row) resampling whole games (gk: each row's game)."""
    rng = np.random.default_rng(seed)
    ids, inv = np.unique(gk, return_inverse=True)
    s, c = np.bincount(inv, weights=diff), np.bincount(inv)
    means = [s[b].sum() / c[b].sum() for b in (rng.integers(0, len(ids), len(ids)) for _ in range(n))]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def fit(rows, won, d, dev, seed, epochs, lr):
    """The fit and the comparison (see the module docstring). Returns (head state dict, summary)."""
    R, deck, ante, gk = rows
    y = won[gk].astype(np.float64)
    rng = np.random.default_rng(seed)
    games = np.unique(gk)
    rng.shuffle(games)
    n_hold, n_val = len(games) // 5, len(games) // 10
    hold, val = set(games[:n_hold].tolist()), set(games[n_hold:n_hold + n_val].tolist())
    is_hold = np.array([g in hold for g in gk])
    is_val = np.array([g in val for g in gk])
    tr, va = ~is_hold & ~is_val, is_val
    state, val_brier, ep = head_fit(R[tr], y[tr], R[va], y[va], d, dev, seed, epochs, lr)
    t = table_fit(deck[~is_hold], ante[~is_hold], y[~is_hold])
    ph, pt, yh = head_predict(state, R[is_hold], d, dev), t[deck[is_hold], ante[is_hold]], y[is_hold]
    eh, et = (ph - yh) ** 2, (pt - yh) ** 2
    lo, hi = game_bootstrap(eh - et, gk[is_hold], seed=seed)
    per_ante = {int(a): {"rows": int((ante[is_hold] == a).sum()), "head": float(eh[ante[is_hold] == a].mean()),
                         "table": float(et[ante[is_hold] == a].mean())}
                for a in range(1, MAX_ANTE + 1) if (ante[is_hold] == a).any()}
    bins = np.clip((ph * 10).astype(int), 0, 9)
    calib = [{"bin": b / 10, "rows": int((bins == b).sum()), "mean_chance": float(ph[bins == b].mean()),
              "win_rate": float(yh[bins == b].mean())} for b in range(10) if (bins == b).any()]
    summary = {"games": int(len(games)), "rows": int(len(R)), "won": float(won.mean()),
               "holdout_games": n_hold, "holdout_rows": int(is_hold.sum()), "epochs": epochs, "lr": lr,
               "best_epoch": ep, "val_brier": val_brier,
               "brier_head": float(eh.mean()), "brier_table": float(et.mean()),
               "brier_diff": float((eh - et).mean()), "brier_diff_95": [lo, hi],
               "head_beats_table": bool(hi < 0), "per_ante": per_ante, "calibration": calib}
    return state, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoint", help="run directory (its ckpt.pt / model.pt) or a checkpoint file")
    ap.add_argument("--games", type=int, default=1334, help="games per deck")
    ap.add_argument("--first", type=int, default=0, help="first k of each deck in the fit pool")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0, help="the reservoir sampling, the split and the fit")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--rows", required=True, help=".npz of the rows (written, or read with --refit)")
    ap.add_argument("--refit", action="store_true", help="fit from --rows without playing")
    ap.add_argument("--out", required=True, help="the head (.pt for config win_init)")
    ap.add_argument("--summary", required=True, help="JSON summary")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    t0 = time.time()
    if a.refit:
        z = np.load(a.rows)
        rows, won = (z["R"], z["deck"], z["ante"], z["game"]), z["won"]
        meta = json.loads(str(z["meta"]))
    else:
        cfg = run_config(a.checkpoint)
        model = load_with_head(a.checkpoint, cfg, dev)
        games = [(dk, FIT_BASE + 1_000_000 * DECKS.index(dk) + a.first + k) for dk in DECKS for k in range(a.games)]
        rows, out = play_rows(model, cfg, games, dev, a.batch, a.threads, a.seed)
        won = np.array([g["won"] for g in out])
        meta = {"checkpoint": str(a.checkpoint), "games_per_deck": a.games, "first": a.first, "base": FIT_BASE,
                "stake": 8, "seconds_play": round(time.time() - t0), "d": int(model.d),
                "truncated": int(sum(g["truncated"] for g in out)),
                "ante_reached": np.bincount([min(g["ante"], 9) for g in out], minlength=10).tolist()}
        np.savez(a.rows, R=rows[0], deck=rows[1], ante=rows[2], game=rows[3], won=won, meta=json.dumps(meta))
    state, summary = fit(rows, won, meta["d"], dev, a.seed, a.epochs, a.lr)
    summary = {**meta, **summary, "seconds": round(time.time() - t0)}
    torch.save({"w": state, "meta": {k: summary[k] for k in ("checkpoint", "games", "brier_head", "brier_table",
                                                                "head_beats_table")}}, a.out)
    Path(a.summary).write_text(json.dumps(summary, indent=1))
    print(f"{summary['games']} games ({summary['won']:.2%} won by the sampling policy), {summary['rows']} rows; "
          f"held-out Brier: head {summary['brier_head']:.4f}, deck x ante {summary['brier_table']:.4f}, head - table "
          f"{summary['brier_diff']:+.4f} [{summary['brier_diff_95'][0]:+.4f}, {summary['brier_diff_95'][1]:+.4f}] "
          f"-> head beats table: {summary['head_beats_table']}; {summary['seconds']} s")


if __name__ == "__main__":
    main()
