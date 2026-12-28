"""OURS (Balatro model, docs/03 section 41): how much a search inside a blind could add while two or more hands are
left. A diagnostic: every game is the bot's (greedy policy, last-hand guard `odds`) and goes on unchanged.

A decision is looked at when PLAY or DISCARD is legal, it is not forced, two or more hands are left, nothing that
scores is face down, and the policy's choice is not a play certain to clear the blind at once. Worlds restart the game
at the decision from its script, then `dbg_resample` draws again everything the player cannot see (deck order and
every later random outcome; Game::resample_hidden), named from a stream of its own, so the true future is never used.
In a world a candidate is taken, then the greedy policy (and the guard `short`) plays to the end of the blind: the
world counts whether the blind was beaten.
  screen   the policy's choice in --screen worlds. All beaten: nothing to gain, done. Else the other candidates in the
           same worlds: the --others actions the policy draws most often in --draws draws (same verb and same cards =
           one action), the play most likely to beat the blind at once, and the discard after which one play most
           often beats it (the guard's measure). The challenger beats the blind most often; ties keep the choice.
  confirm  the choice and the challenger in --confirm fresh worlds (the same for both): their difference measures the
           challenger without the screen's selection.
The record of every game has dev_eval's fields, the blinds it beat, and the decisions looked at.

    python -m antezero_agent.ours.blind_search CKPT --decks all --games 64 --k0 918000 --workers 48 --out FILE
    python -m antezero_agent.ours.blind_search --read FILE [FILE ...]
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

from ..env import ACTIONS, BalatroEnv, StartPool, _split, env_kwargs
from . import dev_eval as DE
from .branch_gain import A_REORDER, canon, forced
from .branch_labels import _script_lines, _single_inputs
from .ensemble_eval import Ensemble
from .last_hand import DISCARD, PLAY, best_discard, guard
from .search_play import batch_inputs

MAX_STEPS = 60      # a world that has not ended its blind by then counts as not beaten
_W = {}


def _init(ckpt, random_seed, a):
    os.environ["RAYON_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    if ckpt:
        cfg = DE.run_config(ckpt)
        model = DE.load_net(ckpt, cfg, torch.device("cpu"))
    else:  # local checks: an untrained net of the checkpoints' inputs
        from .bot_check import check_config, random_net
        cfg = {**check_config(), "score_feats": True}
        model = random_net(cfg, random_seed)
    kw = env_kwargs({**cfg, "endless_ante": 8, "disable_softlocks": False})
    _W.update(model=model, kw=kw, envs=[], a=a, checked=0, scratch=BalatroEnv(**kw))


def _envs(n):
    envs = _W["envs"]
    while len(envs) < n:
        envs.append(BalatroEnv(**_W["kw"]))
    return envs[:n]


def _is_play(op):
    name = ACTIONS[op]
    return name == "PLAY" or name.startswith("PLAY_")


@torch.no_grad()
def worlds(base, n_lines, re, tag, K, cands):
    """beaten[c, k]: candidate c, taken in world k (`tag`, k), then the greedy policy and the guard `short` to the end
    of the blind. Also the number of candidates refused as illegal."""
    pool = StartPool()
    ids = [pool.add(base + f"dbg_resample {tag}x{k}\n" + re, n_lines + 1 + bool(re)) for k in range(K)]
    if min(ids) < 0:
        raise RuntimeError(f"start scripts did not load: {pool.error()}")
    C = len(cands)
    envs = _envs(C * K)
    for c in range(C):
        for k in range(K):
            e = envs[c * K + k]
            e.set_start(pool, ids[k], reseed=False)
            e.reset(seed=0)
    return roll(envs, C, K, cands)


def worlds_from(source, tag, K, cands):
    """As `worlds`, for an env loaded from a state dump (no script): world k is a copy of `source`'s game with
    everything the player cannot see drawn again, named (`tag`, k) as `worlds` names its `dbg_resample` (docs/03
    section 43, the in-game bot)."""
    C = len(cands)
    envs = _envs(C * K)
    for c in range(C):
        for k in range(K):
            envs[c * K + k].resample_from(source, f"{tag}x{k}")
    return roll(envs, C, K, cands)


@torch.no_grad()
def roll(envs, C, K, cands):
    """beaten[c, k] for the worlds in envs[c * K + k] (candidate c taken first), and the illegal candidates. Of several
    voting models (docs/03 section 50) the first alone plays the worlds: that is nearly all the time a search takes."""
    model, dev = _W["model"], _W.get("dev", torch.device("cpu"))
    model = model.m[0] if isinstance(model, Ensemble) else model
    beaten = np.zeros((C, K), bool)
    illegal = 0
    live = list(range(C * K))
    acts = {j: cands[j // K] for j in live}
    for step in range(MAX_STEPS):
        if "tick" in _W:   # the in-game advice: gives a search up that the player did not wait for
            _W["tick"]()
        if step:
            es = [envs[j] for j in live]
            op, _, _, pk, _, _ = model.act(*batch_inputs(es, dev), amp=False, pick_fn=model.pick_cards, greedy=True)
            op, pk = op.cpu().numpy(), pk.cpu().numpy()
            acts = {j: guard(envs[j], (int(op[i]), [int(c) for c in pk[i]]), "short")[0] for i, j in enumerate(live)}
        nxt = []
        for j in live:
            _, _, term, trunc, info = envs[j].step(acts[j])
            if step == 0 and info["illegal"]:
                illegal += 1
            if info["blinds"] or info["won"]:
                beaten[j // K, j % K] = True
            elif not (term or trunc):
                nxt.append(j)
        live = nxt
        if not live:
            break
    return beaten, illegal


@torch.no_grad()
def draws(env, n):
    """n sampled actions of the policy, exact (op, picks)."""
    model = _W["model"]
    op, _, _, pk, _, _ = model.act(*_single_inputs(env, _W.get("dev", torch.device("cpu")), n)[:5], amp=False,
                                   pick_fn=model.pick_cards)
    return [(int(o), tuple(int(c) for c in p)) for o, p in zip(op.cpu().numpy(), pk.cpu().numpy())]


def candidates(env, greedy, key, a):
    """[(source, (op, picks))], the policy's choice first; one entry per canon action."""
    seen, out = {canon(*greedy)}, [("choice", greedy)]
    groups = {}
    for d in draws(env, a.draws):
        groups.setdefault(canon(*d), Counter())[d] += 1
    share = sum(groups.get(canon(*greedy), Counter()).values()) / a.draws
    others = sorted(((-sum(c.values()), i, c.most_common(1)[0][0]) for i, (k, c) in enumerate(groups.items())
                     if k not in seen))
    for _, _, d in others[:a.others]:
        seen.add(canon(*d))
        out.append(("drawn", d))
    width = len(greedy[1])
    plays = env._core.clear_chances([], 64) or []
    if plays:
        top, p = max(plays, key=lambda x: x[1])
        cand = (PLAY, tuple(list(top) + [-1] * (width - len(top))))
        if p > 0 and canon(*cand) not in seen:
            seen.add(canon(*cand))
            out.append(("now", cand))
    if env.action_masks()[DISCARD]:
        top, _ = best_discard(env, key)
        cand = (DISCARD, tuple(list(top) + [-1] * (width - len(top))))
        if canon(*cand) not in seen:
            out.append(("discard", cand))
    return out, share


def check_replay(env, base, n_lines, re):
    """The decision's script replayed without a resample must give the same policy inputs."""
    pool = StartPool()
    pid = pool.add(base + re, n_lines + bool(re))
    if pid < 0:
        return False
    s = _W["scratch"]
    s.set_start(pool, pid, reseed=False)
    s.reset(seed=0)
    return (np.array_equal(s.obs_buffer, env.obs_buffer) and np.array_equal(s._selbuf, env._selbuf)
            and np.array_equal(s.action_masks(), env.action_masks()) and np.array_equal(s.sel_specs(), env.sel_specs())
            and np.array_equal(s.hand_ctx(), env.hand_ctx()))


def look(env, act, seed, t, prev, n):
    """The record of decision t (the policy's choice act), or a reason it was not looked at."""
    a = _W["a"]
    m = env.action_masks()
    if not (m[PLAY] or m[DISCARD]) or forced(m):
        return None
    ds = env.deck_stats()
    if ds["hands_left"] < 2:
        return None
    is_play = _is_play(act[0])
    res = env._core.last_hand_clear([c for c in act[1] if c >= 0] if is_play else [])
    if res is None:
        n["hidden"] += 1
        return None
    need, chosen, _ = res
    if is_play and chosen is not None and not chosen[1] and chosen[0] >= need:
        n["certain"] += 1
        return None
    header, lines = _script_lines(env.script())
    base, n_lines = "\n".join([header, *lines]) + "\n", len(lines)
    re = "dbg_reordered\n" if prev == A_REORDER else ""
    if _W["checked"] < a.check:
        _W["checked"] += 1
        n["replay_checked"] += 1
        n["replay_bad"] += int(not check_replay(env, base, n_lines, re))
    salt = int(np.random.SeedSequence([41, seed, t]).generate_state(1, np.uint64)[0])
    greedy = (int(act[0]), tuple(int(c) for c in act[1]))
    b0, ill = worlds(base, n_lines, re, f"S{salt}", a.screen, [greedy])
    n["screened"] += 1
    n["illegal_forced"] += ill
    s = _split(env._buf, env.groups)["scalars"].reshape(-1)
    r = {"t": t, "ante": int(ds["ante"]), "boss": bool(s[18]), "hands": int(ds["hands_left"]),
         "discards": int(ds["discards_left"]), "need": float(need), "verb": ACTIONS[greedy[0]],
         "screen0": int(b0[0].sum())}
    if b0.all():
        return r
    cands, share = candidates(env, greedy, f"D{salt}", a)
    if len(cands) == 1:
        n["no_other"] += 1
        r.update(share=round(share, 3), n_cands=1)
        return r
    b, ill = worlds(base, n_lines, re, f"S{salt}", a.screen, [c for _, c in cands[1:]])
    n["searched"] += 1
    n["illegal_forced"] += ill
    wins = b.sum(1)
    c = int(np.argmax(wins))
    r.update(share=round(share, 3), n_cands=len(cands), sources=[s for s, _ in cands[1:]],
             screen=[int(x) for x in wins])
    if wins[c] <= r["screen0"]:
        return r
    src, chal = cands[c + 1]
    d, ill = worlds(base, n_lines, re, f"C{salt}", a.confirm, [greedy, chal])
    n["confirmed"] += 1
    n["illegal_forced"] += ill
    r.update(chal_src=src, chal_verb=ACTIONS[chal[0]], chal_screen=int(wins[c]), conf0=int(d[0].sum()),
             conf1=int(d[1].sum()), only1=int((d[1] & ~d[0]).sum()), only0=int((d[0] & ~d[1]).sum()))
    return r


@torch.no_grad()
def play(job):
    deck, stake, seed = job
    model = _W["model"]
    env = BalatroEnv(**{**_W["kw"], "record": True})
    env.set_deck(deck, stake)
    env.reset(seed=seed)
    t0, done, steps, ill, prev = time.time(), False, 0, 0, -1
    looks, n, beaten = [], Counter(), []
    while not done:
        a, _, _, pk, _, _ = model.act(*_single_inputs(env, torch.device("cpu"))[:5], amp=False,
                                      pick_fn=model.pick_cards, greedy=True)
        act = (int(a[0]), [int(c) for c in pk[0].tolist()])
        r = look(env, act, seed, steps, prev, n)
        if r is not None:
            looks.append(r)
        act, _ = guard(env, act, "odds", f"{seed}~{steps}")
        ds = env.deck_stats()
        # a copy: the env writes the next observation into the same buffer at the step
        s = _split(env._buf, env.groups)["scalars"].reshape(-1).copy()
        _, _, term, trunc, info = env.step(act)
        done, steps, prev = term or trunc, steps + 1, int(act[0])
        if prev == A_REORDER and env.free_codes():
            # a step the env took by itself after the reorder (the forced blind select once the reorder is spent)
            # cleared the reorder mark, so the next decision's script must not end with dbg_reordered
            prev = -1
        ill += int(info["illegal"])
        if info["blinds"] or info["won"]:
            beaten.append([int(ds["ante"]), bool(s[18])])
    return {"deck": deck, "stake": stake, "seed": seed, "won": bool(info["won"] and ill == 0),
            "ante": int(info["ante"]), "steps": steps, "illegal": ill, "truncated": bool(trunc),
            "dead_end": bool(info["dead_end"]), "beaten": beaten, "looks": looks, "n": dict(n),
            "seconds": round(time.time() - t0, 1)}


def _ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()) if len(x) else 0.0, 0.0
    return float(x.mean()), 1.96 * float(x.std(ddof=1)) / math.sqrt(len(x))


def read(files):
    recs = [json.loads(ln) for f in files for ln in open(f)]
    by_ck = defaultdict(list)
    for r in recs:
        by_ck[r.get("checkpoint", "?")].append(r)
    for ck, rs in by_ck.items():
        G = len(rs)
        # W: of the games that beat a blind of this ante (boss or not), the share that won
        beat, won = Counter(), Counter()
        for r in rs:
            for key in {tuple(b) for b in r["beaten"]}:
                beat[key] += 1
                won[key] += r["won"]
        W = {k: won[k] / beat[k] for k in beat}
        n = Counter()
        for r in rs:
            n.update(r["n"])
        print(f"{ck}: {G} games, won {sum(r['won'] for r in rs) / G:.2%}, illegal steps "
              f"{sum(r['illegal'] for r in rs)}, {sum(r['seconds'] for r in rs) / G:.0f} s per game")
        print("  " + ", ".join(f"{k} {v}" for k, v in sorted(n.items())))
        thresholds = (1, 2, 4, 8)
        per_game = {th: np.zeros(G) for th in thresholds}
        raw = np.zeros(G)   # blinds beaten more per game (margin >= 1), before W
        rows = defaultdict(lambda: [0, 0.0])
        for g, r in enumerate(rs):
            for x in r["looks"]:
                if "conf1" not in x:
                    continue
                w = W.get((x["ante"], x["boss"]), 0.0)
                gain = (x["conf1"] - x["conf0"]) / x["confirm_worlds"] * w
                margin = x["chal_screen"] - x["screen0"]
                for th in thresholds:
                    if margin >= th:
                        per_game[th][g] += gain
                raw[g] += (x["conf1"] - x["conf0"]) / x["confirm_worlds"]
                for key in (f"hands {min(x['hands'], 4)}{'+' if x['hands'] >= 4 else ''}",
                            f"{x['verb']} -> {x['chal_verb']}", f"from {x['chal_src']}",
                            f"ante {'1-4' if x['ante'] <= 4 else '5-8'}", f"deck {r['deck']}"):
                    rows[key][0] += 1
                    rows[key][1] += gain
        for th in thresholds:
            m, h = _ci(per_game[th])
            print(f"  switch when the screen margin >= {th}/{rs[0]['screen_worlds']}: "
                  f"{100 * m:+.2f} points [{100 * (m - h):+.2f}, {100 * (m + h):+.2f}] per game")
        m, h = _ci(raw)
        print(f"  blinds beaten more per game (margin >= 1, before W): {m:+.4f} [{m - h:+.4f}, {m + h:+.4f}]")
        for key in sorted(rows):
            c, s = rows[key]
            print(f"    {key:28s} {c:6d} confirmed, {100 * s / G:+.3f} points")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoint", nargs="?")
    ap.add_argument("--read", nargs="+")
    ap.add_argument("--random-net", type=int, help="local checks: an untrained net of this seed, no checkpoint")
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--games", type=int, default=64, help="games per deck")
    ap.add_argument("--k0", type=int, default=0)
    ap.add_argument("--decks", default="all")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--screen", type=int, default=32)
    ap.add_argument("--confirm", type=int, default=128)
    ap.add_argument("--draws", type=int, default=64)
    ap.add_argument("--others", type=int, default=7)
    ap.add_argument("--check", type=int, default=20, help="decisions per worker whose script replay is checked")
    ap.add_argument("--only", nargs="+", help="play just these games, given as deck:seed (full seeds, as recorded)")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.read:
        return read(a.read)
    decks = DE.DECKS if a.decks == "all" else a.decks.split(",")
    jobs = DE.games_list(decks, a.stake, a.games, DE.DEV_BASE + a.k0)
    if a.only:
        jobs = [(g.split(":")[0], a.stake, int(g.split(":")[1])) for g in a.only]
    t0 = time.time()
    ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
    with ctx.Pool(a.workers, initializer=_init, initargs=(a.checkpoint, a.random_net, a)) as pool, \
            open(a.out, "w") as f:
        for r in pool.imap_unordered(play, jobs, chunksize=1):
            r.update(checkpoint=str(a.checkpoint or f"random{a.random_net}"), screen_worlds=a.screen,
                     confirm_worlds=a.confirm)
            for x in r["looks"]:
                x["confirm_worlds"] = a.confirm
            f.write(json.dumps(r) + "\n")
            f.flush()
    print(f"{time.time() - t0:.0f} s -> {a.out}")
    read([a.out])


if __name__ == "__main__":
    main()
