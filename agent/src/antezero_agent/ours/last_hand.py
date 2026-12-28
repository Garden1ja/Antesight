"""OURS (Balatro model, docs/03 section 35): the last-hand guard. On the last hand of a blind, with nothing that scores
face down, a play that clears the blind for certain (a score without randomness, worked out from what is in view) is
played when the policy chose to discard or chose a play that does not clear for certain. Every other decision is the
policy's.

    python -m antezero_agent.ours.last_hand CKPT --decks b_blue --games 1024 --k0 910000 --workers 24 --out FILE

plays every game with the first of --modes, and each game the guard changed again with the others. A game it never
changed is the same without it. One JSON line per game; the summary is paired. Modes: `guard` (the rule above),
`keep_discards` (on plays only), `short` (only on a play whose score is certain and does not clear), `odds` (section 36:
`short`, and where no play or only a play by chance clears, the play or discard that clears the blind most often, if
that is clearly more often than the policy's choice), `none`. A mode with `+richer` behind it (section 66) also takes
the play that leaves more money where the chosen one clears for certain and nothing else would differ.
"""
import argparse
import itertools
import json
import math
import multiprocessing as mp
import os
import random
import time

import torch

from ..env import ACTIONS, SEL_VERBS, BalatroEnv, _split, env_kwargs
from . import dev_eval as DE
from .branch_labels import _script_lines, _single_inputs
from .richer import UNSEEN, richer

PLAY, DISCARD, REORDER = (ACTIONS.index(a) for a in ("PLAY", "DISCARD", "REORDER_JOKERS"))
SCREEN, CONFIRM, DISCARDS = 32, 64, 240   # worlds that choose a discard, that measure it; discards tried of a big hand
STAGES = ()   # (worlds, discards that go on) per stage of the screening; empty: one stage of SCREEN worlds
MARGIN = 0.1                              # how much more often `odds` must clear than a choice that may clear itself
_W = {}


def stages(text):
    """STAGES from an option's text: `worlds:discards worlds:discards ...`."""
    return tuple(tuple(int(x) for x in part.split(":")) for part in text.split())


def worlds(env, n):
    return n if env.deck_stats()["hand_size"] <= 9 else n // 4


def screen(env, every, key, how=()):
    """The likely best of the discards `every`. With STAGES each stage draws new worlds for the discards that did best
    so far, so most of the work goes to those (docs/03 section 61); without, all are tried in the same worlds. `how`: stages
    in the place of STAGES."""
    if not (how or STAGES):
        return max(env._core.discard_chances(every, worlds(env, SCREEN), f"A{key}"), key=lambda x: x[1])[0]
    total, left = {}, every
    for i, (n, keep) in enumerate(how or STAGES):
        n = worlds(env, n)
        for d, p in env._core.discard_chances(left, n, f"A{key}~{i}"):
            total[tuple(d)] = total.get(tuple(d), 0.0) + n * p
        left = sorted(left, key=lambda d: -total[tuple(d)])[:keep]
    return left[0]


def best_discard(env, key, how=()):
    """The discard that leaves a clearing play most often, and how often it does in other worlds (what the player
    cannot see drawn again, named `key`). Of a big hand's discards a random sample is tried, in fewer worlds."""
    lo, hi, cards = env.sel_specs()[SEL_VERBS.index("DISCARD")]
    cards = [i for i in range(24) if int(cards) >> i & 1]
    every = [list(c) for k in range(max(int(lo), 1), int(hi) + 1) for c in itertools.combinations(cards, k)]
    if len(every) > DISCARDS:
        every = random.Random(key).sample(every, DISCARDS)
    picks = screen(env, every, key, how)
    return picks, env._core.discard_chances([picks], worlds(env, CONFIRM), f"B{key}")[0][1]


def best_discards(env, key, n):
    """The n discards after which a play most often beats the blind (`screen`, whose last stage keeps n), the best first;
    none while something that scores is face down."""
    if env._core.clear_chances([], 1) is None:
        return []
    lo, hi, cards = env.sel_specs()[SEL_VERBS.index("DISCARD")]
    cards = [i for i in range(24) if int(cards) >> i & 1]
    every = [list(c) for k in range(max(int(lo), 1), int(hi) + 1) for c in itertools.combinations(cards, k)]
    if len(every) > DISCARDS:
        every = random.Random(key).sample(every, DISCARDS)
    total, left = {}, every
    for i, (k, keep) in enumerate(STAGES or ((SCREEN, 1),)):
        k = worlds(env, k)
        for d, p in env._core.discard_chances(left, k, f"A{key}~{i}"):
            total[tuple(d)] = total.get(tuple(d), 0.0) + k * p
        left = sorted(left, key=lambda d: -total[tuple(d)])[:max(keep, n)]
    return [d for d in left[:n] if total[tuple(d)] > 0]


def odds(env, act, is_play, res, key, how=()):
    """Mode `odds` where the policy's choice is not certain to clear and the rule `short` does not hold."""
    picks, (need, chosen, best) = [c for c in act[1] if c >= 0], res
    if is_play:
        if chosen is None:
            return act, None
        own = env._core.clear_chances([picks], 256)[0][1] if chosen[1] else 0.0
    elif best is not None:
        return act, None
    else:
        own = env._core.discard_chances([picks], worlds(env, CONFIRM), f"B{key}")[0][1]
    if best is not None:
        options = [(1.0, PLAY, best[0])]
    else:
        options = []
        plays = env._core.clear_chances([], 64)
        if plays:
            top = max(plays, key=lambda x: x[1])[0]
            options.append((env._core.clear_chances([top], 256)[0][1], PLAY, top))
        if env.action_masks()[DISCARD]:
            top, p = best_discard(env, key, how)
            options.append((p, DISCARD, top))
    p, a, cards = max(options, key=lambda x: x[0], default=(0.0, None, None))
    if p <= own or (own > 0 and p - own < MARGIN):
        return act, None
    why = "discard" if not is_play else "chance" if chosen[1] else "doomed"
    return (a, cards + [-1] * (len(act[1]) - len(cards))), {
        "why": why, "need": need, "policy": ACTIONS[act[0]], "policy_score": chosen[0] if chosen else None, "own": own,
        "p": p, "to": ACTIONS[a]}


def guard(env, act, mode="guard", key="", how=()):
    """The action to take instead of the policy's `act` = (action, picks), and the reason; (act, None) if it stays.
    `key` names the worlds mode `odds` draws, `how` are the stages in which it chooses a discard (STAGES)."""
    name = ACTIONS[act[0]]
    is_play = name == "PLAY" or name.startswith("PLAY_")
    if not is_play and (name != "DISCARD" or mode not in ("guard", "odds")):
        return act, None
    if env.deck_stats()["hands_left"] != 1:
        return act, None
    picks = [c for c in act[1] if c >= 0]
    res = env._core.last_hand_clear(picks if is_play else [])
    if res is None or (res[2] is None and mode != "odds"):
        return act, None
    need, chosen, best = res
    if chosen is not None and not chosen[1] and chosen[0] >= need:
        return act, None
    if mode == "odds" and (best is None or chosen is None or chosen[1]):
        return odds(env, act, is_play, res, key, how)
    best, score = best
    if mode == "short" and (chosen is None or chosen[1]):
        return act, None
    why = "discard" if not is_play else "chance" if chosen is not None and chosen[1] else "short"
    return (PLAY, best + [-1] * (len(act[1]) - len(best))), {"why": why, "need": need, "score": score, "policy": name,
                                                             "policy_score": chosen[0] if chosen else None}


def _init(ckpt, modes):
    _W["modes"] = modes
    os.environ["RAYON_NUM_THREADS"] = "1"  # discard_chances: the workers are the cores
    torch.set_num_threads(1)
    cfg = DE.run_config(ckpt)
    _W["model"] = DE.load_net(ckpt, cfg, torch.device("cpu"))
    _W["kw"] = env_kwargs({**cfg, "endless_ante": 8, "disable_softlocks": False})
    _W["env"], _W["copies"] = BalatroEnv(**_W["kw"]), []
    if any(m.endswith("+richer") for m in modes) and not hasattr(_W["env"]._core, "resample_from"):
        _W["env"] = BalatroEnv(**_W["kw"], record=True)   # an older simulator: the worlds start from the game's script


def _copies(env, reordered):
    """copies(tag, n) for `richer`: n envs with env's game in its redrawn world `tag`."""
    from . import blind_search as BS, shop_play as SP   # (they import this module)
    if BS._W.get("kw") != _W["kw"]:
        BS._W.update(kw=_W["kw"], envs=[])
    if hasattr(env._core, "resample_from"):
        def copies(tag, n):
            pool = _W["copies"]
            pool += [BalatroEnv(**{**_W["kw"], **UNSEEN}) for _ in range(n - len(pool))]
            for e in pool[:n]:
                e.resample_from(env, tag)
            return pool[:n]
        return copies
    header, lines = _script_lines(env.script())
    return lambda tag, n: SP.scripted("\n".join([header, *lines]) + "\n", len(lines),
                                      "dbg_reordered\n" if reordered else "", tag, n)


@torch.no_grad()
def play(deck, stake, seed, mode):
    """One greedy game; mode "none" is the policy alone."""
    model, env = _W["model"], _W["env"]
    env.set_deck(deck, stake)
    env.reset(seed=seed)
    done, steps, ill, fires, prev = False, 0, 0, [], None
    mode, more = mode.removesuffix("+richer"), mode.endswith("+richer")
    while not done:
        a, _, _, pk, _, _ = model.act(*_single_inputs(env, torch.device("cpu")), amp=False, pick_fn=model.pick_cards,
                                      greedy=True)
        act, why = (int(a[0]), [int(c) for c in pk[0].tolist()]), None
        if mode != "none":
            act, why = guard(env, act, mode, f"{seed}~{steps}")
        if more:
            t0 = time.time()
            act, found = richer(env, act, f"{seed}~{steps}", _copies(env, prev == REORDER))
            if found:
                fires.append({**found, "ante": int(env.deck_stats()["ante"]), "step": steps, "secs": round(time.time() - t0, 2)})
        prev = act[0]
        before = env.deck_stats()
        _, _, term, trunc, info = env.step(act)
        done, steps = term or trunc, steps + 1
        ill += int(info["illegal"])
        if why:
            # Cleared: the run was won or the blind is over (the chips needed are back to a fresh round's, the state
            # is no longer the same round's hand selection) and the run goes on.
            s = _split(env._buf, env.groups)["scalars"].reshape(-1)
            same = s[1] == 1 and env.deck_stats()["round"] == before["round"]
            fires.append({**why, "ante": int(before["ante"]), "step": steps, "got": float(info["hand_score"]),
                          "cleared": bool(info["won"]) if done else not same})
    return {"won": bool(info["won"] and ill == 0), "ante": int(info["ante"]), "steps": steps, "illegal": ill,
            "dead_end": bool(info["dead_end"]), "truncated": bool(trunc), "fires": fires}


def play_job(job):
    deck, stake, seed = job
    first, *others = _W["modes"]
    r = {"deck": deck, "stake": stake, "seed": seed, first: play(deck, stake, seed, first)}
    # A game that the first mode's own rule never touched is the same with the next mode.
    if any(first != f"{others[0]}+richer" or f["why"] == "richer" for f in r[first]["fires"] if others):
        r.update({m: play(deck, stake, seed, m) for m in others})
    return r


def paired(recs, a, b):
    d, n = [a(r)["won"] - b(r)["won"] for r in recs], len(recs)
    mu = sum(d) / n
    se = math.sqrt(sum((x - mu) ** 2 for x in d) / max(n - 1, 1) / n)
    return (f"{100 * mu:+.2f} pp [{100 * (mu - 1.96 * se):+.2f}, {100 * (mu + 1.96 * se):+.2f}], "
            f"only with {sum(x > 0 for x in d)}, only without {sum(x < 0 for x in d)}")


def summary(recs, modes):
    n, first = len(recs), modes[0]
    arm = lambda r, m: r.get(m, r[first])  # noqa: E731
    f = [x for r in recs for x in r[first]["fires"] if x["why"] != "richer"]
    own = [r[m] for r in recs for m in modes if m in r]
    every = [x for g in own for x in g["fires"] if "score" in x]
    byodds = [x for g in own for x in g["fires"] if x.get("to") == "PLAY"]
    out = [f"{n} games; {first} acted {len(f)} times in {sum(bool(r[first]['fires']) for r in recs)} games; reasons " +
           str({w: sum(x["why"] == w for x in f) for w in ("short", "doomed", "chance", "discard")}),
           f"  checks, every guarded arm: {len(every)} plays, cleared {sum(x['cleared'] for x in every)}, scored as worked "
           f"out {sum(math.floor(x['score']) == x['got'] for x in every)}; illegal steps {sum(g['illegal'] for g in own)}"]
    if rich := [x for r in recs for x in r[first]["fires"] if x["why"] == "richer"]:
        out.append(f"  richer: {len(rich)} plays in {sum(any(x['why'] == 'richer' for x in r[first]['fires']) for r in recs)} "
                   f"games, ${sum(x['more'] for x in rich) / n:.2f} a game, {sum(x['secs'] for x in rich) / len(rich):.2f} s each")
    for m in modes:
        w = sum(arm(r, m)["won"] for r in recs)
        out.append(f"  {m:13s} {w}/{n} = {100 * w / n:.2f}%")
    if byodds:
        out.append(f"  plays by odds {len(byodds)}: expected to clear {sum(x['p'] for x in byodds):.1f}, cleared "
                   f"{sum(x['cleared'] for x in byodds)}; moves by odds, every guarded arm: " +
                   str({f"{w} -> {a}": sum(x["why"] == w and x.get("to") == a for g in own for x in g["fires"])
                        for w in ("doomed", "chance", "discard") for a in ("PLAY", "DISCARD")}))
    pairs = [(m, "none") for m in modes if m != "none" and "none" in modes] + ([("odds", "short")] if {"odds", "short"} <= set(modes) else [])
    pairs += [(m, m.removesuffix("+richer")) for m in modes if m.endswith("+richer") and m.removesuffix("+richer") in modes]
    for a, b in pairs:
        out.append(f"  {a} - {b} " + paired(recs, lambda r: arm(r, a), lambda r: arm(r, b)))
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoint")
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--games", type=int, default=1024, help="games per deck")
    ap.add_argument("--k0", type=int, default=0, help="first game of each deck in the dev pool")
    ap.add_argument("--decks", default="all")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--modes", default="guard,none,keep_discards", help="the first is played in every game")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    modes = a.modes.split(",")
    decks = DE.DECKS if a.decks == "all" else a.decks.split(",")
    jobs = DE.games_list(decks, a.stake, a.games, DE.DEV_BASE + a.k0)
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers, initializer=_init, initargs=(a.checkpoint, modes)) as pool:
        recs = pool.map(play_job, jobs, chunksize=1)
    with open(a.out, "w") as f:
        for r in recs:
            f.write(json.dumps({**r, "checkpoint": str(a.checkpoint)}) + "\n")
    print(f"{time.time() - t0:.0f} s -> {a.out}\n{summary(recs, modes)}")


if __name__ == "__main__":
    main()
