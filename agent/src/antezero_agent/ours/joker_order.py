"""OURS (Balatro model, docs/03 section 42): the joker-order rule. Before the play the policy (and the guard `odds`)
chose, one reorder may put the jokers in another order; the cards played and their order stay. With 2 to 6 jokers and
nothing that scores face down, every order is played out in the same chance scenarios
(`BalatroCoreEnv.joker_orders`).
  score    the current order is not sure to clear the blind: on the last hand, the order most likely to clear it (any
           order: a lost blind ends the run), only if that chance rises; with hands left, among the orders whose hand
           leaves everything but its score as the current order would (money, cards, joker states, ...), the best
           chance to clear, then the best mean score, only if better.
  develop  the current order is sure to clear (modes `develop` and `take`): among the orders also sure to clear whose
           hand and round's end leave everything but the money as the current order would, the most money, if $1 more.
  take     as `develop`, and in a round the policy may not reorder the jokers (that action is masked when it chooses):
           the rule orders them before every play. The env allows no two reorders in a row, so a reorder of the
           policy's own just before a play keeps the rule out of that play in the other modes.
After the round, the policy's order from before the rule's first reorder in it comes back (at the first decision with
a reorder legal outside the round: the shop), unless the jokers changed or the policy reordered them itself meanwhile.
In the round the rule's order stays: the env allows no two reorders in a row.
Paired games (as last_hand.py): the first mode and `take` play every game; the others only games where the first
acted.
    python -m antezero_agent.ours.joker_order CKPT --modes develop,score,none,take --games 256 --k0 919000 --out FILE
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import time
from collections import Counter

import torch

from ..env import ACTIONS, BalatroEnv, env_kwargs
from . import dev_eval as DE
from .branch_labels import _single_inputs
from .last_hand import guard

A_REORDER = ACTIONS.index("REORDER_JOKERS")
SCENARIOS = 8
_W = {}


def _is_play(op):
    name = ACTIONS[op]
    return name == "PLAY" or name.startswith("PLAY_")


def decide(env, act, mode, n):
    """The new order (the jokers' current places) for the play `act`, or None; counts what it saw in `n`; and the
    record of an action."""
    if mode == "none" or not _is_play(act[0]):
        return None, None
    ds = env.deck_stats()
    nj = int(ds["n_jokers"])
    if nj < 2:
        return None, None
    if nj > 6:
        n["many_jokers"] += 1
        return None, None
    if not env.action_masks()[A_REORDER]:
        n["reorder_spent"] += 1  # the policy has just reordered: no second reorder in a row
        return None, None
    res = env._core.joker_orders([c for c in act[1] if c >= 0], SCENARIOS)
    if res is None:
        n["not_previewed"] += 1
        return None, None
    chance, orders = res
    cur = orders[0]
    hands = int(ds["hands_left"])
    n["plays"] += 1
    base = {"ante": int(ds["ante"]), "hands": hands, "jokers": list(ds["jokers"]), "chance": bool(chance),
            "cur_p": cur[1], "cur_m": cur[2]}
    if cur[1] < 1:
        pool = orders if hands == 1 else [o for o in orders if o[3]]
        best = max(pool, key=lambda o: (o[1], o[2]))
        better = best[1] > cur[1] or (hands > 1 and best[1] == cur[1] and best[2] > cur[2] * (1 + 1e-9) + 1e-9)
        if hands > 1:
            top = max(orders, key=lambda o: (o[1], o[2]))
            if (top[1], top[2]) > (best[1], best[2]):
                n["score_blocked"] += 1
                n["blocked_p_gain"] += top[1] - cur[1]
        if better:
            kind = "last" if hands == 1 else "score"
            n[kind] += 1
            return list(best[0]), {**base, "kind": kind, "p": best[1], "m": best[2]}
        return None, None
    n["sure"] += 1
    if cur[4] is None:
        return None, None
    money = cur[4][0]
    ends = [o for o in orders if o[4] is not None and o[4][1]]
    best = max(ends, key=lambda o: o[4][0])
    if any(abs(o[4][0] - money) >= 1 for o in ends):
        n["sure_choice"] += 1
    if best[4][0] < money + 1:
        if any(abs(o[4][0] - money) >= 1 for o in ends):
            n["sure_model_best"] += 1
        return None, None
    n["sure_missed"] += 1
    n["sure_missed_money"] += best[4][0] - money
    if mode not in ("develop", "take"):
        return None, None
    n["develop"] += 1
    return list(best[0]), {**base, "kind": "develop", "money": money, "new_money": best[4][0], "m": best[2]}


def _reorder(env, places, width):
    k = min(5, len(places))
    return (A_REORDER, list(places[:k]) + [-1] * (width - k))


def _init(ckpt, random_seed, modes):
    _W["modes"] = modes
    os.environ["RAYON_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    if ckpt:
        cfg = DE.run_config(ckpt)
        _W["model"] = DE.load_net(ckpt, cfg, torch.device("cpu"))
    else:  # local checks: an untrained net of the checkpoints' inputs
        from .bot_check import check_config, random_net
        cfg = {**check_config(), "score_feats": True}
        _W["model"] = random_net(cfg, random_seed)
    _W["env"] = BalatroEnv(**env_kwargs({**cfg, "endless_ante": 8, "disable_softlocks": False}))


@torch.no_grad()
def play(deck, stake, seed, mode, start=None):
    """One greedy game with the guard `odds`, and the joker-order rule unless mode is "none". `start`: a state dump to
    go on from instead (local checks)."""
    model, env = _W["model"], _W["env"]
    env.set_deck(deck, stake)
    env.reset(seed=seed)
    if start is not None:
        env.load_state(start)
    done, steps, ill, fires, n, back = False, 0, 0, [], Counter(), None
    info = {}
    while not done:
        # The policy's own order comes back once the round is over (in a round the env allows no two reorders in a
        # row, so a restore there would keep the rule from the next hand).
        if back is not None and env.action_masks()[A_REORDER] and not env.deck_stats()["selecting_hand"]:
            ids = list(env._core.joker_ids())
            if sorted(ids) == sorted(back) and ids != back:
                act = _reorder(env, [ids.index(i) for i in back], 5)
                _, _, term, trunc, info = env.step(act)
                done, steps = term or trunc, steps + 1
                ill += int(info["illegal"])
                n["restored"] += 1
                n["restore_bad"] += int(list(env._core.joker_ids()) != back)
                back = None
                continue
            n["restore_skipped"] += int(sorted(ids) != sorted(back))
            back = None
        inp = _single_inputs(env, torch.device("cpu"))
        if mode == "take" and env.deck_stats()["selecting_hand"] and inp[1][0, A_REORDER] and inp[1][0].sum() > 1:
            mask = inp[1].clone()
            mask[0, A_REORDER] = False
            inp = (inp[0], mask, *inp[2:])
            n["policy_reorder_masked"] += 1
        a, _, _, pk, _, _ = model.act(*inp, amp=False, pick_fn=model.pick_cards, greedy=True)
        act = (int(a[0]), [int(c) for c in pk[0].tolist()])
        act, _ = guard(env, act, "odds", f"{seed}~{steps}")
        if back is not None and act[0] == A_REORDER:
            back = None  # the policy orders the jokers itself again: its order stays
            n["policy_took_over"] += 1
        places, rec = decide(env, act, mode, n)
        if places is not None:
            before = list(env._core.joker_ids())
            _, _, term, trunc, info = env.step(_reorder(env, places, len(act[1])))
            done, steps = term or trunc, steps + 1
            ill += int(info["illegal"])
            n["reorder_illegal"] += int(info["illegal"])
            if done:
                break
            n["order_bad"] += int(list(env._core.joker_ids()) != [before[p] for p in places])
            if back is None:
                back = before
        _, _, term, trunc, info = env.step(act)
        done, steps = term or trunc, steps + 1
        ill += int(info["illegal"])
        if rec is not None:
            fires.append({**rec, "step": steps, "got": float(info["hand_score"])})
    return {"won": bool(info.get("won") and ill == 0), "ante": int(info["ante"]), "steps": steps, "illegal": ill,
            "dead_end": bool(info["dead_end"]), "truncated": bool(trunc), "fires": fires, "n": dict(n)}


def play_job(job):
    deck, stake, seed = job
    first, *others = _W["modes"]
    r = {"deck": deck, "stake": stake, "seed": seed, first: play(deck, stake, seed, first)}
    acted = bool(r[first]["fires"] or r[first]["n"].get("restored"))
    r.update({m: play(deck, stake, seed, m) for m in others if acted or m == "take"})
    return r


def paired(recs, a, b):
    d, n = [a(r)["won"] - b(r)["won"] for r in recs], len(recs)
    mu = sum(d) / n
    se = math.sqrt(sum((x - mu) ** 2 for x in d) / max(n - 1, 1) / n)
    return mu, se, sum(x > 0 for x in d), sum(x < 0 for x in d)


def summary(recs, modes):
    first = modes[0]
    arm = lambda r, m: r.get(m, r[first])  # noqa: E731
    second = [m for m in modes[1:] if m != "take"][:1]
    out = [f"{len(recs)} games; {first} acted in {sum(m in r for r in recs for m in second)} games"]
    for m in modes:
        g = [arm(r, m) for r in recs]
        n = Counter()
        for x in g:
            n.update(x["n"])
        w = sum(x["won"] for x in g)
        out.append(f"  {m:8s} {w}/{len(g)} = {100 * w / len(g):.2f}%, illegal steps {sum(x['illegal'] for x in g)}, "
                   f"counts {dict(sorted(n.items()))}")
    for a, b in [(x, y) for x, y in (("score", "none"), ("develop", "score"), ("develop", "none"), ("take", "none"),
                                     ("take", "develop"))
                 if x in modes and y in modes]:
        mu, se, p, q = paired(recs, lambda r: arm(r, a), lambda r: arm(r, b))
        out.append(f"  {a} - {b} {100 * mu:+.2f} pp [{100 * (mu - 1.96 * se):+.2f}, {100 * (mu + 1.96 * se):+.2f}], "
                   f"only with {p}, only without {q}")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoint", nargs="?")
    ap.add_argument("--random-net", type=int, help="local checks: an untrained net of this seed, no checkpoint")
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--games", type=int, default=256, help="games per deck")
    ap.add_argument("--k0", type=int, default=0, help="first game of each deck in the dev pool")
    ap.add_argument("--decks", default="all")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--modes", default="develop,score,none", help="the first is played in every game")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    modes = a.modes.split(",")
    decks = DE.DECKS if a.decks == "all" else a.decks.split(",")
    jobs = DE.games_list(decks, a.stake, a.games, DE.DEV_BASE + a.k0)
    t0 = time.time()
    ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
    with ctx.Pool(a.workers, initializer=_init, initargs=(a.checkpoint, a.random_net, modes)) as pool, \
            open(a.out, "w") as f:
        recs = []
        for r in pool.imap_unordered(play_job, jobs, chunksize=1):
            r["checkpoint"] = str(a.checkpoint or f"random{a.random_net}")
            f.write(json.dumps(r) + "\n")
            f.flush()
            recs.append(r)
    print(f"{time.time() - t0:.0f} s -> {a.out}\n{summary(recs, modes)}")


if __name__ == "__main__":
    main()
