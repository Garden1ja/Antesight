"""OURS (Balatro model docs/03 section 55): a win head for the states right after a blind is beaten, which are the
leaves of the search outside the blinds (ours/shop_play.py).

--play  games of the checkpoint's sampling policy (as in training: sampled actions and card picks) to the ante-8 win or
        the loss. Every blind beaten gives a row: the network's readout at the next decision, the deck, the ante and
        the number of blinds beaten; the game's outcome is the row's target. --workers processes of one core each;
        parts (--first) run as separate jobs. --swerve P (docs/03 section 77): games as the bot and the labels' worlds play
        them, the likeliest action every time, but with chance P any other legal one (no play, discard or joker move) and
        with chance 2P one drawn from the policy: so the head also sees what follows choices that the policy hardly makes.
--fit   the rows of all parts. The games are split 80 / 20 (rows stay with their game); on the 80 the head (Policy's
        win head, cross-entropy, the epoch with the best Brier score on a tenth of the games held back) and a table of
        win rates per deck and blinds beaten; on the 20 their Brier scores and the 95% interval of the difference that
        resamples whole games, for all rows and for one deck. --other HEAD: also another head's scores on the same 20.

Seeds: the win-head fit pool of configs/seeds/README.md (training data only, never an evaluation).

    python -m antezero_agent.ours.win_leaf CKPT --play --decks all --games 400 --first 0 --out rows_0.npz
    python -m antezero_agent.ours.win_leaf --fit rows_*.npz --out head.pt --summary fit.json
"""
import argparse
import contextlib
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..algorithms.collector import obs_tensor, policy_inputs
from ..env import ACTIONS, BalatroVecEnv, env_kwargs
from .dev_eval import DECKS, load_net, run_config
from .win_fit import FIT_BASE, game_bootstrap, head_fit, head_predict

MAX_BLINDS = 24
SWERVES = np.array([not a.startswith(("PLAY", "DISCARD", "JOKER_", "REORDER")) for a in ACTIONS])   # what --swerve P may take


def new_head(d):
    return nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))


def attach(net, path, dev):
    """Gives `net` the win head saved at `path` (its forward then returns the readout last)."""
    s = torch.load(path, map_location=dev, weights_only=True)
    head = new_head(net.d).to(dev)
    head.load_state_dict(s["w"])
    net.w = head.eval()
    return s["meta"]


class Joint:
    """A win head on the readouts of two networks, one after the other (docs/03 section 100): one number, the run is won; or
    one for every blind of the run in order, it is got past (the chance is their product from the ante's first blind on)."""

    def __init__(self, w, meta):
        self.nets, layers, d = list(meta["nets"]), [], w["0.weight"].shape[1]   # (nets: the names of the networks' runs)
        for h in meta["hidden"]:
            layers += [nn.Linear(d, h), nn.GELU()]
            d = h
        self.net = nn.Sequential(*layers, nn.Linear(d, meta["out"]))
        self.net.load_state_dict(w)
        self.net.eval()

    @classmethod
    def load(cls, path):
        """The head of the file, or None if it is one on a single network's readout."""
        s = torch.load(path, map_location="cpu", weights_only=True)
        return cls(s["w"], s["meta"]) if len(s["meta"].get("nets", [])) == 2 else None

    @torch.no_grad()
    def chance(self, both, x):
        """(n,): the chance to win from the states x, whose readouts are `both`."""
        from .judge_data import PLACES, S_ANTE
        h = self.net(both).double()
        if h.shape[1] == 1:
            return torch.sigmoid(h[:, 0])
        first = 3 * (x[:, S_ANTE].round().long() - 1).clamp(0, 7)
        return torch.where(torch.arange(PLACES)[None] >= first[:, None], F.logsigmoid(h), 0.0).sum(1).exp()


def swerve_mask(mask, u, p, rng):
    """Where u < p (one number per game) the mask leaves one legal action that is no play, discard or joker move, at
    random (as it was if there is none). In place."""
    for i in np.flatnonzero(u < p):
        ops = np.flatnonzero(mask[i].cpu().numpy() & SWERVES)
        if len(ops):
            mask[i] = False
            mask[i, int(rng.choice(ops))] = True


@torch.no_grad()
def play(net, cfg, games, dev, batch, threads, bf16=False, swerve=None, seed=0):
    """Plays every (deck, seed) of `games` with the sampling policy (swerve P: with the likeliest actions but for the
    swerves). Returns the rows (readouts (n, d) float16, deck index, ante, blinds beaten, game index) and per game: won,
    ante, steps, truncated. bf16: bfloat16 on the CPU."""
    rng = np.random.default_rng([77, seed])
    net.w = net.w or new_head(net.d).to(dev)   # (only so that the forward hands out the readout)
    G = len(games)
    E = min(batch, G)
    env = BalatroVecEnv(E, threads=threads, **env_kwargs({**cfg, "endless_ante": 8, "disable_softlocks": False}))
    obs = obs_tensor(env, dev)
    amp = dev.type == "cuda" and cfg.get("bf16", True)
    grab = {}
    hook = net.w.register_forward_pre_hook(lambda m, inp: grab.__setitem__("ro", inp[0]))
    cur, nxt = np.arange(E), np.arange(E, 2 * E)
    pad = lambda k: games[k] if k < G else games[k % G]   # noqa: E731  (games past the end are played, not kept)
    for i in range(E):
        env.set_deck(i, pad(cur[i])[0], 8)
    o, info = env.reset(seeds=np.array([pad(k)[1] for k in cur], dtype=np.uint64))
    for i in range(E):
        env.set_deck(i, pad(nxt[i])[0], 8)
    ill = np.zeros(E, np.int64)
    beaten = np.zeros(E, np.int64)       # blinds beaten in the slot's game
    fresh = np.zeros(E, bool)            # the slot's state is the first after a blind was beaten
    ante = np.ones(E, np.int64)
    held = [[] for _ in range(E)]
    rows, out, left, queue = [], [None] * G, G, 2 * E
    while left:
        x, mask, spec_t, hctx_t, hctx_np = policy_inputs(obs, o, info, dev)
        with torch.autocast("cpu", torch.bfloat16) if bf16 else contextlib.nullcontext():
            if swerve is None:
                a, _, _, pk, _, _, _ = net.act(x, mask, spec_t, hctx_t, hctx_np, amp=amp, pick_fn=net.pick_cards, win=True)
            else:
                u = rng.random(E)
                mask = mask.clone()
                swerve_mask(mask, u, swerve, rng)
                a, _, _, pk, _, _, _ = net.act(x, mask, spec_t, hctx_t, hctx_np, amp=amp, pick_fn=net.pick_cards, win=True, greedy=True)
        at = np.flatnonzero(fresh)
        if len(at):
            ro = grab["ro"][torch.from_numpy(at).to(dev)].float().cpu().numpy().astype(np.float16)
            for j, i in enumerate(at):
                held[i].append((ro[j], int(ante[i]), int(beaten[i])))
        if swerve is not None and len(q := np.flatnonzero((u >= swerve) & (u < 3 * swerve))):
            i = torch.from_numpy(q)
            with torch.autocast("cpu", torch.bfloat16) if bf16 else contextlib.nullcontext():
                b = net.act(x[i], mask[i], spec_t[i], hctx_t[i], hctx_np[q], amp=amp, pick_fn=net.pick_cards)
            a[i], pk[i] = b[0], b[3]
        apk = torch.cat([a[:, None], pk], 1).cpu().numpy()
        o, _, term, trunc, info = env.step(apk[:, 0], np.ascontiguousarray(apk[:, 1:], dtype=np.int32),
                                           reset_seeds=np.array([pad(k)[1] for k in nxt], dtype=np.uint64))
        ill += np.asarray(info["illegal"], dtype=np.int64)
        done = np.asarray(term) | np.asarray(trunc)
        won_now = np.asarray(info["blinds"], dtype=np.int64)
        beaten += won_now
        fresh = (won_now > 0) & ~done
        ante = np.asarray(info["ante"], dtype=np.int64).copy()
        for i in np.flatnonzero(done):
            k = cur[i]
            if k < G and out[k] is None:
                out[k] = {"won": bool(info["won"][i]) and ill[i] == 0, "ante": int(info["ante"][i]),
                          "steps": int(info["steps"][i]), "truncated": bool(trunc[i])}
                dk = DECKS.index(games[k][0])
                rows += [(r, dk, an, b, k) for r, an, b in held[i]]
                left -= 1
            held[i], ill[i], beaten[i] = [], 0, 0
            cur[i], nxt[i], queue = nxt[i], queue, queue + 1
            env.set_deck(i, pad(nxt[i])[0], 8)
    hook.remove()
    R = np.stack([r[0] for r in rows]) if rows else np.zeros((0, net.d), np.float16)
    deck, an, b, gk = (np.array([r[j] for r in rows], np.int64) for j in (1, 2, 3, 4))
    return (R, deck, an, b, gk), out


def _play_share(job):
    """One process's share of the games on one core."""
    ckpt, games, batch, bf16, seed, swerve = job
    os.environ["RAYON_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    cfg, cpu = run_config(ckpt), torch.device("cpu")
    return play(load_net(ckpt, cfg, cpu), cfg, games, cpu, batch, 1, bf16, swerve, seed)


def table(deck, beaten, y, n_decks=len(DECKS)):
    """Win rates per deck and blinds beaten (an empty cell: the rate of all decks there, then of everything)."""
    t = np.full((n_decks, MAX_BLINDS + 1), np.nan)
    b = np.clip(beaten, 0, MAX_BLINDS)
    for k in range(MAX_BLINDS + 1):
        m = b == k
        base = y[m].mean() if m.any() else y.mean()
        for j in range(n_decks):
            c = m & (deck == j)
            t[j, k] = y[c].mean() if c.sum() >= 20 else base
    return t


def fit(R, deck, beaten, gk, y, d, dev, seed, epochs, lr, focus, other=None):
    """(head state, summary); see the module docstring. other: another head's state, scored on the held-out games too."""
    rng = np.random.default_rng(seed)
    games = np.unique(gk)
    rng.shuffle(games)
    n_hold, n_val = len(games) // 5, len(games) // 10
    part = np.zeros(int(gk.max()) + 1, np.int8)
    part[games[:n_hold]], part[games[n_hold:n_hold + n_val]] = 2, 1
    p = part[gk]
    state, val, ep = head_fit(R[p == 0], y[p == 0], R[p == 1], y[p == 1], d, dev, seed, epochs, lr)
    h = p == 2
    t = table(deck[~h], beaten[~h], y[~h])
    ph, pt, yh = head_predict(state, R[h], d, dev), t[deck[h], np.clip(beaten[h], 0, MAX_BLINDS)], y[h]
    eh, et = (ph - yh) ** 2, (pt - yh) ** 2
    po = None if other is None else head_predict(other, R[h], d, dev)
    out = {"games": int(len(games)), "rows": int(len(R)), "row_win_rate": float(y.mean()),
           "holdout_rows": int(h.sum()), "best_epoch": ep, "val_brier": val}
    for name, m in (("all", np.ones(len(yh), bool)), (DECKS[focus], deck[h] == focus)):
        if m.sum() < 2:
            continue
        lo, hi = game_bootstrap(eh[m] - et[m], gk[h][m], seed=seed)
        bins = np.clip((ph[m] * 10).astype(int), 0, 9)
        out[name] = {"rows": int(m.sum()), "brier_head": float(eh[m].mean()), "brier_table": float(et[m].mean()),
                     "diff": float((eh - et)[m].mean()), "diff_95": [lo, hi],
                     "calibration": [[b / 10, int((bins == b).sum()), round(float(ph[m][bins == b].mean()), 3),
                                      round(float(yh[m][bins == b].mean()), 3)] for b in range(10) if (bins == b).any()]}
        if po is not None:
            eo = (po - yh) ** 2
            out[name].update(brier_other=float(eo[m].mean()), diff_other=float((eh - eo)[m].mean()),
                             diff_other_95=list(game_bootstrap(eh[m] - eo[m], gk[h][m], seed=seed)))
    return state, out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoint", nargs="?")
    ap.add_argument("--play", action="store_true")
    ap.add_argument("--fit", nargs="+")
    ap.add_argument("--decks", default="all")
    ap.add_argument("--games", type=int, default=400, help="games per deck")
    ap.add_argument("--first", type=int, default=0, help="first k of each deck in the fit pool")
    ap.add_argument("--batch", type=int, default=64, help="games at once in a process")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--bf16", type=int, default=0)
    ap.add_argument("--swerve", type=float, help="play the likeliest actions, with this chance of another one (see above)")
    ap.add_argument("--other", default="", help="another head, scored on the held-out games of --fit")
    ap.add_argument("--threads", type=int, default=24, help="of the fit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--focus", default="b_blue")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", default="")
    a = ap.parse_args(argv)
    dev, t0 = torch.device(a.device), time.time()
    if a.play:
        decks = DECKS if a.decks == "all" else a.decks.split(",")
        games = [(dk, FIT_BASE + 1_000_000 * DECKS.index(dk) + a.first + k) for dk in decks for k in range(a.games)]
        at = [np.arange(len(games))[i::a.workers] for i in range(a.workers)]
        jobs = [(a.checkpoint, [games[k] for k in ix], a.batch, a.bf16, 1_000_003 * a.first + i, a.swerve) for i, ix in enumerate(at)]
        with mp.get_context("fork" if hasattr(os, "fork") else "spawn").Pool(a.workers) as pool:
            res = pool.map(_play_share, jobs, chunksize=1)
        R, deck, an, b = (np.concatenate([r[0][j] for r in res]) for j in range(4))
        gk = np.concatenate([ix[r[0][4]] for ix, r in zip(at, res)])
        out = [None] * len(games)
        for ix, r in zip(at, res):
            for k, g in zip(ix, r[1]):
                out[k] = g
        won = np.array([g["won"] for g in out])
        meta = {"checkpoint": str(a.checkpoint), "decks": a.decks, "games": len(games), "first": a.first,
                "won": float(won.mean()), "d": int(R.shape[1]), "truncated": int(sum(g["truncated"] for g in out)),
                "swerve": a.swerve, "seconds": round(time.time() - t0)}
        tmp = str(a.out) + ".tmp.npz"
        np.savez(tmp, R=R, deck=deck, ante=an, beaten=b, game=gk, won=won, meta=json.dumps(meta))
        Path(tmp).replace(a.out)
        print(json.dumps({**meta, "rows": len(R)}))
        return
    if dev.type == "cpu":
        torch.set_num_threads(a.threads)
    Rs, dk, bt, gk, y, base, metas = [], [], [], [], [], 0, []
    for f in a.fit:
        z = np.load(f)
        Rs.append(z["R"]), dk.append(z["deck"]), bt.append(z["beaten"]), gk.append(z["game"] + base)
        y.append(z["won"][z["game"]].astype(np.float64))
        base += len(z["won"])
        metas.append(json.loads(str(z["meta"])))
    if len({m["checkpoint"] for m in metas}) != 1:
        raise SystemExit("the parts are of different checkpoints")
    R, dk, bt, gk, y = (np.concatenate(v) for v in (Rs, dk, bt, gk, y))
    other = torch.load(a.other, map_location=dev, weights_only=True)["w"] if a.other else None
    state, s = fit(R, dk, bt, gk, y, metas[0]["d"], dev, a.seed, a.epochs, a.lr, DECKS.index(a.focus), other)
    s = {"checkpoint": metas[0]["checkpoint"], "parts": len(metas), **s, "seconds": round(time.time() - t0)}
    torch.save({"w": state, "meta": {"checkpoint": metas[0]["checkpoint"], "rows": s["rows"], "games": s["games"],
                                     "brier_head": s["all"]["brier_head"], "brier_table": s["all"]["brier_table"]}}, a.out)
    if a.summary:
        Path(a.summary).write_text(json.dumps(s, indent=1))
    for name in ("all", a.focus):
        if name in s:
            v = s[name]
            print(f"{name}: held-out Brier head {v['brier_head']:.4f}, table {v['brier_table']:.4f}, difference "
                  f"{v['diff']:+.4f} [{v['diff_95'][0]:+.4f}, {v['diff_95'][1]:+.4f}], rows {v['rows']}"
                  + (f"; the other head {v['brier_other']:.5f}, difference {v['diff_other']:+.5f} "
                     f"[{v['diff_other_95'][0]:+.5f}, {v['diff_other_95'][1]:+.5f}]" if "brier_other" in v else ""))
    print(f"{s['games']} games, {s['rows']} rows, best epoch {s['best_epoch']}, {s['seconds']} s")


if __name__ == "__main__":
    main()
