"""OURS (Balatro model, docs/03 section 43): the bot with a search inside a blind, paired with the bot without it.
Every game is played twice from the same seed: `search` (greedy policy + guard `odds` + the search) and `none`
(greedy policy + guard `odds`, the bot as it is).

The search (section 41's worlds and candidates, `blind_search`): at a decision with PLAY or DISCARD legal, not forced,
two or more hands left, nothing that scores face down, and the policy's choice not a play certain to clear the blind
at once, the choice is played out in --screen worlds (the decision's script replayed, then `dbg_resample` draws again
everything the player cannot see; world names from a stream of their own). All beaten: the choice stays. Else the
other candidates in the same worlds; the one beating the blind in the most worlds is taken if it beats it in at least
--margin more worlds than the choice (ties keep the choice).

    python -m antezero_agent.ours.blind_play CKPT --decks all --games 64 --k0 921000 --workers 16 --out FILE
    python -m antezero_agent.ours.blind_play --read FILE [FILE ...]
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import time
from collections import Counter, defaultdict

import numpy as np
import torch

from ..env import ACTIONS, BalatroEnv, _split
from . import blind_search as BS
from . import dev_eval as DE
from .branch_gain import A_REORDER, forced
from .branch_labels import _script_lines, _single_inputs
from .last_hand import DISCARD, PLAY, guard

_W = BS._W


def eligible(env, act, n):
    """Whether the search looks at the policy's choice `act`: PLAY or DISCARD legal, not forced, two or more hands
    left, nothing that scores face down, and not a play certain to clear the blind at once."""
    m = env.action_masks()
    if not (m[PLAY] or m[DISCARD]) or forced(m):
        return False
    if env.deck_stats()["hands_left"] < 2:
        return False
    is_play = BS._is_play(act[0])
    res = env._core.last_hand_clear([c for c in act[1] if c >= 0] if is_play else [])
    if res is None:
        n["hidden"] += 1
        return False
    need, chosen, _ = res
    if is_play and chosen is not None and not chosen[1] and chosen[0] >= need:
        n["certain"] += 1
        return False
    return True


def choose(env, act, n, make, salt, t=None):
    """The search at an eligible decision: the action to take instead of `act` (or None) and the decision's record.
    make(tag, K, cands) -> (beaten[c, k], illegal) plays the worlds."""
    a = _W["a"]
    t0 = time.time()
    ds = env.deck_stats()
    greedy = (int(act[0]), tuple(int(c) for c in act[1]))
    b0, ill = make(f"S{salt}", a.screen, [greedy])
    n["screened"] += 1
    n["illegal_forced"] += ill
    s0 = int(b0[0].sum())
    if s0 == a.screen:
        return None, {"t": t, "secs": round(time.time() - t0, 3), "searched": False}
    cands, _ = BS.candidates(env, greedy, f"D{salt}", a)
    rec = {"t": t, "ante": int(ds["ante"]), "hands": int(ds["hands_left"]), "verb": ACTIONS[greedy[0]], "screen0": s0,
           "boss": bool(_split(env._buf, env.groups)["scalars"].reshape(-1)[18])}
    if len(cands) == 1:
        n["no_other"] += 1
        return None, {**rec, "secs": round(time.time() - t0, 3), "searched": False}
    b, ill = make(f"S{salt}", a.screen, [c for _, c in cands[1:]])
    n["searched"] += 1
    n["illegal_forced"] += ill
    wins = b.sum(1)
    c = int(np.argmax(wins))
    rec.update(searched=True, best=int(wins[c]), best_src=cands[c + 1][0], best_verb=ACTIONS[cands[c + 1][1][0]])
    take = wins[c] >= s0 + a.margin
    rec["switch"] = bool(take)
    rec["secs"] = round(time.time() - t0, 3)
    if not take:
        return None, rec
    n["switched"] += 1
    op, picks = cands[c + 1][1]
    return (int(op), [int(x) for x in picks]), rec


def search(env, act, seed, t, prev, n):
    """The search in a simulated game (worlds from the game's script): the action to take instead of `act`, or None;
    and the decision's record (None if not looked at)."""
    if not eligible(env, act, n):
        return None, None
    a = _W["a"]
    header, lines = _script_lines(env.script())
    base, n_lines = "\n".join([header, *lines]) + "\n", len(lines)
    re = "dbg_reordered\n" if prev == A_REORDER else ""
    if _W["checked"] < a.check:
        _W["checked"] += 1
        n["replay_checked"] += 1
        n["replay_bad"] += int(not BS.check_replay(env, base, n_lines, re))
    salt = int(np.random.SeedSequence([43, seed, t]).generate_state(1, np.uint64)[0])
    return choose(env, act, n, lambda tag, K, cands: BS.worlds(base, n_lines, re, tag, K, cands), salt, t)


def search_loaded(env, act, n, salt):
    """The search in the in-game bot, whose env is loaded from the game's state dump (worlds drawn from it with
    `resample_from`): the action to take instead of `act`, or None; and the decision's record (None if not looked
    at)."""
    if not eligible(env, act, n):
        return None, None
    dev = _W.get("dev", torch.device("cpu"))
    with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
        torch.manual_seed(salt % 2 ** 63)  # the policy's draws too: a decision is replayed from its dump and salt
        return choose(env, act, n, lambda tag, K, cands: BS.worlds_from(env, tag, K, cands), salt)


@torch.no_grad()
def play(deck, stake, seed, mode):
    model = _W["model"]
    env = BalatroEnv(**{**_W["kw"], "record": True})
    env.set_deck(deck, stake)
    env.reset(seed=seed)
    t0, done, steps, ill, prev = time.time(), False, 0, 0, -1
    n, recs, beaten = Counter(), [], []
    while not done:
        a, _, _, pk, _, _ = model.act(*_single_inputs(env, torch.device("cpu"))[:5], amp=False,
                                      pick_fn=model.pick_cards, greedy=True)
        act = (int(a[0]), [int(c) for c in pk[0].tolist()])
        if mode == "search":
            new, rec = search(env, act, seed, steps, prev, n)
            if rec is not None:
                recs.append(rec)
            if new is not None:
                act = new
        act, _ = guard(env, act, "odds", f"{seed}~{steps}")
        ds = env.deck_stats()
        boss = bool(_split(env._buf, env.groups)["scalars"].reshape(-1)[18])  # read before the step writes the next
        _, _, term, trunc, info = env.step(act)
        done, steps, prev = term or trunc, steps + 1, int(act[0])
        if prev == A_REORDER and env.free_codes():
            prev = -1   # as in blind_search: a free step after the reorder cleared the reorder mark
        ill += int(info["illegal"])
        if info["blinds"] or info["won"]:
            beaten.append([int(ds["ante"]), boss])
    secs = [r["secs"] for r in recs]
    return {"won": bool(info["won"] and ill == 0), "ante": int(info["ante"]), "steps": steps, "illegal": ill,
            "truncated": bool(trunc), "dead_end": bool(info["dead_end"]), "beaten": beaten, "n": dict(n),
            "switches": [r for r in recs if r.get("switch")], "searched_secs": [r["secs"] for r in recs
                                                                                if r.get("searched")],
            "screen_secs": round(sum(secs), 1), "seconds": round(time.time() - t0, 1)}


def play_job(job):
    deck, stake, seed = job
    return {"deck": deck, "stake": stake, "seed": seed, **{m: play(deck, stake, seed, m) for m in ("search", "none")}}


def _paired(rs):
    d = np.array([r["search"]["won"] - r["none"]["won"] for r in rs], float)
    mu = float(d.mean())
    h = 1.96 * float(d.std(ddof=1)) / math.sqrt(len(d)) if len(d) > 1 else 0.0
    return mu, h, int((d > 0).sum()), int((d < 0).sum())


def read(files):
    recs = [json.loads(ln) for f in files for ln in open(f)]
    groups = defaultdict(list)
    for r in recs:
        groups[r.get("checkpoint", "?").split("/runs/")[-1]].append(r)
    groups["pooled"] = recs
    groups["blue"] = [r for r in recs if r["deck"] == "b_blue"]
    for name, rs in groups.items():
        if not rs:
            continue
        mu, h, p, q = _paired(rs)
        ws, wn = (sum(r[m]["won"] for r in rs) / len(rs) for m in ("search", "none"))
        print(f"== {name}: {len(rs)} games, search {100 * ws:.2f}%, none {100 * wn:.2f}%, search - none "
              f"{100 * mu:+.2f} points [{100 * (mu - h):+.2f}, {100 * (mu + h):+.2f}] (+{p} / -{q})")
    n = Counter()
    for r in recs:
        n.update(r["search"]["n"])
    print("counts (search arm): " + ", ".join(f"{k} {v}" for k, v in sorted(n.items())))
    ill = sum(r[m]["illegal"] for r in recs for m in ("search", "none"))
    secs = np.array([s for r in recs for s in r["search"]["searched_secs"]] or [0.0])
    print(f"illegal steps {ill}; switches per game {sum(len(r['search']['switches']) for r in recs) / len(recs):.2f}; "
          f"seconds per searched decision mean {secs.mean():.1f}, p95 {np.percentile(secs, 95):.1f}, max {secs.max():.1f};"
          f" search seconds per game {np.mean([r['search']['screen_secs'] for r in recs]):.0f}; game seconds search "
          f"{np.mean([r['search']['seconds'] for r in recs]):.0f}, none {np.mean([r['none']['seconds'] for r in recs]):.0f}"
          f"; core hours {sum(r[m]['seconds'] for r in recs for m in ('search', 'none')) / 3600:.1f}")
    rows = Counter()
    for r in recs:
        for x in r["search"]["switches"]:
            rows[f"{x['verb']} -> {x['best_verb']}"] += 1
            rows[f"from {x['best_src']}"] += 1
            rows[f"boss {x['boss']}"] += 1
            rows[f"hands {min(x['hands'], 4)}"] += 1
    for k, v in rows.most_common(20):
        print(f"    {k:32s} {v}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoint", nargs="?")
    ap.add_argument("--read", nargs="+")
    ap.add_argument("--random-net", type=int, help="local checks: an untrained net of this seed, no checkpoint")
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--games", type=int, default=64, help="games per deck")
    ap.add_argument("--k0", type=int, default=0)
    ap.add_argument("--decks", default="all")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--screen", type=int, default=32)
    ap.add_argument("--margin", type=int, default=2)
    ap.add_argument("--draws", type=int, default=64)
    ap.add_argument("--others", type=int, default=7)
    ap.add_argument("--check", type=int, default=20, help="decisions per worker whose script replay is checked")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.read:
        return read(a.read)
    decks = DE.DECKS if a.decks == "all" else a.decks.split(",")
    jobs = DE.games_list(decks, a.stake, a.games, DE.DEV_BASE + a.k0)
    t0 = time.time()
    ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
    with ctx.Pool(a.workers, initializer=BS._init, initargs=(a.checkpoint, a.random_net, a)) as pool, \
            open(a.out, "w") as f:
        for r in pool.imap_unordered(play_job, jobs, chunksize=1):
            r.update(checkpoint=str(a.checkpoint or f"random{a.random_net}"), screen=a.screen, margin=a.margin)
            f.write(json.dumps(r) + "\n")
            f.flush()
    print(f"{time.time() - t0:.0f} s -> {a.out}")
    read([a.out])


if __name__ == "__main__":
    main()
