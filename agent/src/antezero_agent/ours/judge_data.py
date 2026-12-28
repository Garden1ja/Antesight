"""OURS (Balatro model docs/03 section 83): games for the judge (ours/judge.py), the network that says from any state how far
the run gets.

CKPT plays by its likeliest actions, as in the worlds of the searches. In part of the games one decision goes another way,
so that the judge also sees what follows from actions that the policy hardly ever takes:
  plain    no such decision (--plain of the games)
  outside  one decision outside the blinds (--outside of them), in an ante drawn from 1 to 8: every legal verb has the same
           chance, then every action of it
  inside   the same inside a blind (the rest)
(No action that moves jokers; the cards are drawn from the policy given the action.) Rows are only taken after that
decision, where the likeliest actions follow to the end: the state it led to, up to --beaten of the states right after a
beaten blind, and up to --any others, all drawn evenly.

A row: the network's input; where the run stands (blinds in order, 0 to 23: ante 1's small blind to ante 8's boss), and the
furthest place it got to from there (24: won).

Every process plays --games games to their end and writes one file (a time limit would lose the long games, mostly won
ones). Game g of process w of part i has seed JUDGE_BASE + 1e9 deck + k with k = (i * --workers + w) * --games + g.
Seeds: the judge pool of configs/seeds/README.md (training data only, never an evaluation).

    python -m antezero_agent.ours.judge_data CKPT --part 0 --games 800 --workers 8 --out DIR/j_0
"""
import argparse
import contextlib
import json
import multiprocessing as mp
import os
import time
from collections import Counter
from types import SimpleNamespace

import numpy as np
import torch

from ..algorithms.collector import obs_tensor, policy_inputs
from ..env import ACTIONS, BalatroVecEnv, env_kwargs
from .dev_eval import DECKS, load_net, run_config
from .int8 import int8
from .last_hand import DISCARD, PLAY

JUDGE_BASE = 15_000_000_000_000
PLACES = 24                               # ante 1's small blind to ante 8's boss
BEATEN, LED_TO, ANY = 0, 1, 2             # the kinds of rows
PLANS = ("plain", "outside", "inside")
KEYS = ("place", "far", "kind", "deck", "ante", "step", "seed", "plan", "op", "chance")
S_STATE, S_ANTE, S_NEXT = 10, 10, 26      # the observation's scalars: the first 10 are the screen; the ante; the blind to come


def verb(name):
    """An action's verb: every play is one, and an action's place in its row does not count."""
    return "PLAY" if name.startswith("PLAY") else name.rstrip("0123456789").rstrip("_")


VERB = np.array([-1 if a.startswith(("JOKER_", "REORDER")) else i for a, i in zip(ACTIONS, np.unique([verb(a) for a in ACTIONS], return_inverse=True)[1])])


def other_action(mask, rng):
    """A legal action: every verb with the same chance, then every action of it (-1: none that moves no joker)."""
    ops = np.flatnonzero(mask & (VERB >= 0))
    return int(rng.choice(ops[VERB[ops] == rng.choice(np.unique(VERB[ops]))])) if len(ops) else -1


def place_of(scalars, ante, before):
    """Where the run stands: the place of the blind to come (or being played). In a shop or pack the observation does not
    say whether the blind it names is beaten already: `before` stands then."""
    if scalars[:S_STATE].argmax() < 2:   # (choosing a blind, or in it)
        return min(max(3 * (ante - 1) + int(scalars[S_NEXT]) - 1, 0), PLACES - 1)
    return before


class Slot:
    """One running game."""

    def __init__(self, k, a, seed):
        rng = self.rng = np.random.default_rng([83, seed])
        self.k, self.seed, u = k, seed, rng.random()
        self.plan = 0 if u < a.plain else 1 if u < a.plain + a.outside else 2
        self.ante0 = int(rng.integers(1, 9))
        self.due = self.plan > 0         # (the other decision is still to come)
        self.op, self.chance, self.led = -1, 0.0, False
        self.place, self.ante, self.fresh, self.step, self.ill = 0, 1, False, 0, 0
        self.kept, self.seen = {BEATEN: [], LED_TO: [], ANY: []}, Counter()

    def moved(self, place):
        """The run stands at `place` now."""
        if place != self.place:
            self.place = place
            for rows in self.kept.values():
                for r in rows:
                    r[2]["far"] = max(r[2]["far"], place)

    def look(self, x, a):
        """Keeps the state x (a row of the network's inputs) if it is drawn."""
        kind = LED_TO if self.led else BEATEN if self.fresh else ANY
        self.led = False
        most = {BEATEN: a.beaten, LED_TO: 1, ANY: a.any}[kind]
        self.seen[kind] += 1
        n = self.seen[kind]
        at = n - 1 if n <= most else int(self.rng.integers(n))
        if at >= most:
            return
        c = np.flatnonzero(x)
        row = (c.astype(np.uint16), x[c].astype(np.float32), dict(place=self.place, far=self.place, kind=kind, ante=self.ante, step=self.step))
        if n <= most:
            self.kept[kind].append(row)
        else:
            self.kept[kind][at] = row


@torch.no_grad()
def play(net, cfg, games, a, counts):
    """The rows of `games` = [(deck, seed)], played side by side."""
    cpu, E = torch.device("cpu"), min(a.batch, len(games))
    env = BalatroVecEnv(E, threads=1, **env_kwargs({**cfg, "endless_ante": 8, "disable_softlocks": False}))
    obs, G = obs_tensor(env, cpu), len(games)
    pad = lambda k: games[k % G]   # noqa: E731  (games past the end are played, not kept)
    slots, nxt, queue = [Slot(k, a, pad(k)[1]) for k in range(E)], np.arange(E, 2 * E), 2 * E
    for i in range(E):
        env.set_deck(i, pad(i)[0], a.stake)
    o, info = env.reset(seeds=np.array([pad(k)[1] for k in range(E)], dtype=np.uint64))
    for i in range(E):
        env.set_deck(i, pad(nxt[i])[0], a.stake)
    out, left = [], G
    while left:
        x, mask, spec_t, hctx_t, hctx_np = policy_inputs(obs, o, info, cpu)
        X, M = x.numpy(), mask.numpy()
        for i, s in enumerate(slots):
            if s.k < G:
                s.moved(place_of(X[i], s.ante, s.place))
                if not s.due:
                    s.look(X[i], a)
        with torch.autocast("cpu", torch.bfloat16) if a.bf16 else contextlib.nullcontext():
            op, _, _, pk, _, _ = net.act(x, mask, spec_t, hctx_t, hctx_np, amp=False, pick_fn=net.pick_cards, greedy=True)
            turn = []
            for i, s in enumerate(slots):
                if s.due and s.k < G and s.ante >= s.ante0 and M[i].sum() > 1 and (s.plan == 2) == bool(M[i, PLAY] or M[i, DISCARD]) and s.rng.random() < a.hazard:
                    if (c := other_action(M[i], s.rng)) >= 0:
                        s.op = c
                        turn.append(i)
            if turn:
                t, only = torch.tensor(turn), torch.zeros(len(turn), M.shape[1], dtype=torch.bool)
                ops = torch.tensor([slots[i].op for i in turn])
                only[torch.arange(len(turn)), ops] = True
                p = net.action_dist(*(lambda z: (z[0], z[3]))(net(x[t], extra=True)), mask[t])[0].exp()
                b = net.act(x[t], only, spec_t[t], hctx_t[t], hctx_np[turn], amp=False, pick_fn=net.pick_cards)
                op[t], pk[t] = b[0], b[3]
                for j, i in enumerate(turn):
                    s = slots[i]
                    s.due, s.led, s.chance = False, True, float(p[j, ops[j]])
        apk = torch.cat([op[:, None], pk], 1).numpy()
        o, _, term, trunc, info = env.step(apk[:, 0], np.ascontiguousarray(apk[:, 1:], dtype=np.int32), reset_seeds=np.array([pad(k)[1] for k in nxt], dtype=np.uint64))
        done, blinds, ante, illegal = term | trunc, np.asarray(info["blinds"]), np.asarray(info["ante"]), np.asarray(info["illegal"])
        for i, s in enumerate(slots):
            s.step += 1
            s.ill += int(illegal[i])
            s.fresh = bool(blinds[i]) and not done[i]
            if not done[i]:
                here = s.place + 1 if blinds[i] else s.place + 3 * (int(ante[i]) - s.ante)   # (a voucher takes an ante back)
                s.ante = int(ante[i])
                if s.k < G:
                    s.moved(min(max(here, 0), PLACES - 1))
                continue
            if s.k < G:
                left -= 1
                won, dk = bool(info["won"][i]) and not trunc[i], DECKS.index(games[s.k][0])
                counts.update({"games": 1, "won": int(won), f"{PLANS[s.plan]}_games": 1, f"{PLANS[s.plan]}_won": int(won), "illegal": s.ill, "truncated": int(trunc[i]),
                               "no_turn": int(s.due), "steps": s.step})
                for r in (r for rows in s.kept.values() for r in rows):
                    r[2].update(deck=dk, seed=s.seed, plan=s.plan, op=s.op, chance=s.chance, **({"far": PLACES} if won else {}))
                    out.append(r)
            slots[i], nxt[i], queue = Slot(int(nxt[i]), a, pad(nxt[i])[1]), queue, queue + 1
            env.set_deck(i, pad(nxt[i])[0], a.stake)
    return out, len(X[0])


def deck_of(k, blue):
    rng = np.random.default_rng([831, k])
    return "b_blue" if rng.random() < blue else [d for d in DECKS if d != "b_blue"][int(rng.integers(len(DECKS) - 1))]


def work(job):
    w, a = job
    path = f"{a.out}_w{w}.npz"
    if os.path.exists(path):
        return Counter(), 0
    os.environ["RAYON_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    cfg, t0, n = run_config(a.checkpoint), time.time(), Counter()
    net = load_net(a.checkpoint, cfg, torch.device("cpu"))
    if a.int8:
        net = int8(net)
    first = (a.part * a.workers + w) * a.games
    torch.manual_seed(first)
    games = [(d := deck_of(k, a.blue), JUDGE_BASE + 1_000_000_000 * DECKS.index(d) + k) for k in range(first, first + a.games)]
    rows, dim = play(net, cfg, games, a, n)
    n["seconds"] = round(time.time() - t0)
    cols = {k: np.array([r[2][k] for r in rows], dict(seed=np.int64, chance=np.float32, step=np.int16, op=np.int16).get(k, np.int8)) for k in KEYS}
    with open(path + ".tmp", "wb") as f:
        np.savez_compressed(f, dim=dim, meta=json.dumps({"checkpoint": a.checkpoint, "counts": dict(n), "options": {k: v for k, v in vars(a).items() if k != "out"}}),
                            nnz=np.array([len(r[0]) for r in rows], np.int32), col=np.concatenate([r[0] for r in rows]), val=np.concatenate([r[1] for r in rows]), **cols)
    os.replace(path + ".tmp", path)
    return n, len(rows)


def options(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoint")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--games", type=int, default=800, help="games of every process")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64, help="games side by side in a process")
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--blue", type=float, default=0.6, help="share of Blue games")
    ap.add_argument("--plain", type=float, default=0.35)
    ap.add_argument("--outside", type=float, default=0.45)
    ap.add_argument("--hazard", type=float, default=0.08, help="chance of each decision of the right kind, from the drawn ante on, to be the one")
    ap.add_argument("--beaten", type=int, default=6)
    ap.add_argument("--any", type=int, default=5)
    ap.add_argument("--bf16", type=int, default=1)
    ap.add_argument("--int8", type=int, default=0)
    ap.add_argument("--out", required=True)
    return SimpleNamespace(**vars(ap.parse_args(argv)))


def main(argv=None):
    a, t0 = options(argv), time.time()
    with mp.get_context("fork" if hasattr(os, "fork") else "spawn").Pool(a.workers) as pool:
        res = pool.map(work, [(w, a) for w in range(a.workers)], chunksize=1)
    n = Counter()
    for c, _ in res:
        n.update(c)
    print(f"{sum(r for _, r in res)} rows in {time.time() - t0:.0f} s; " + ", ".join(f"{k} {v}" for k, v in sorted(n.items())))


if __name__ == "__main__":
    main()
