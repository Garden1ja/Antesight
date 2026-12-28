"""OURS (Balatro model, docs/03 revised step 0.7): does a branch teacher know a better action than the policy, how
often, and by how much in worlds it did not choose on?

1. points: one decision point per source game. Game g (deck g % 15) is played greedily by the checkpoint from
   seed DEV_BASE + 1e6 * deck + 600,000 + g // 15; its stratum is fixed in advance (round / shop / other, cycling
   with g // 15, so every deck meets every stratum), and one decision of that stratum is drawn uniformly from the
   game (reservoir sampling); the game always takes the policy's own action (card picks in its order). Every step of
   every game is also counted by stratum: the natural rates. Steps with one legal action and no cards to choose
   ("forced") are counted apart and never sampled.
2. candidates (at most 3): the greedy action; the most likely other full action among --samples policy draws; the
   most likely drawn action whose verb differs from the greedy verb (if the second one does not already).
3. worlds: branch k of a point restarts from the point after `dbg_resample p<point>_<k>` (every candidate of the
   point meets the same hidden world k), takes the candidate, and the policy plays on greedily to the ante-8 win or
   the loss (a stuck run is a loss). K worlds, split into halves A (k < K/2) and B.
4. cross-fitted gain: choose the candidate with the most wins in A, score (its wins - greedy's wins) / (K/2) in B;
   choose in B, score in A; the point's gain is the mean of the two. Unchanged choices score 0. Reported per
   stratum: share of changed choices, mean gain given a change, mean gain over all points (with a 95% interval
   over points; one point per game, so points are independent), and the split-half reliability as a diagnostic.
5. control (--indep-share of the points): the same candidates in independent worlds `q<point>_<cand>_<k>`; the
   variance of the per-world paired difference (candidate - greedy) under shared vs independent worlds.

    python -m antezero_agent.ours.branch_gain CKPT --games 1000 --worlds 32 --out gain.npz
"""
import argparse
import json
import time
from collections import Counter

import numpy as np
import torch

from ..env import ACTIONS, SEL_VERBS, BalatroEnv, StartPool, env_kwargs
from .branch_labels import _script_lines, _single_inputs, reliability, rollouts
from .dev_eval import DECKS, DEV_BASE, load_net, run_config

STRATA = ("round", "shop", "other")
SET_VERBS = {i for i, n in enumerate(ACTIONS) if n in ("PLAY", "DISCARD") or n.startswith("PLAY_")}
A_PLAY, A_END_SHOP = ACTIONS.index("PLAY"), ACTIONS.index("END_SHOP")
A_DISCARD = ACTIONS.index("DISCARD")
A_REORDER = ACTIONS.index("REORDER_JOKERS")
PICKS = {i for i, n in enumerate(ACTIONS) if n in SEL_VERBS}


def forced(mask):
    """One legal action and no cards to choose: not a decision."""
    legal = np.flatnonzero(mask)
    return len(legal) == 1 and int(legal[0]) not in PICKS


def stratum(mask):
    if mask[A_PLAY] or mask[A_DISCARD]:
        return 0
    if mask[A_END_SHOP]:
        return 1
    return 2


def canon(op, picks):
    """A full action as a hashable key; the card picks of PLAY/DISCARD are a set."""
    p = [int(c) for c in picks]
    if op in SET_VERBS:
        real = sorted(c for c in p if c >= 0)
        p = real + [-1] * (len(p) - len(real))
    return int(op), tuple(p)


@torch.no_grad()
def collect(model, cfg, dev, games, stake, n_samples, rng_seed):
    kw = {**env_kwargs({**cfg, "endless_ante": 8, "disable_softlocks": False}), "record": True}
    env = BalatroEnv(**kw)
    amp = dev.type == "cuda" and cfg.get("bf16", True)
    points, natural, no_alt = [], {}, Counter()   # natural: game -> step counts by stratum, then forced steps
    for g in games:
        rng = np.random.default_rng([rng_seed, g])
        natural[g] = [0, 0, 0, 0]
        # OURS fix (docs/03 section 20): the stratum cycles within every deck ((g // 15) % 3; g % 3 tied each deck to
        # one stratum, 15 being a multiple of 3), and the game takes the policy's own action, picks in its order
        # (canon() sorted the picks of PLAY, which sets the scoring order); canon() only compares actions.
        j, want = g % len(DECKS), (g // len(DECKS)) % 3
        seed = DEV_BASE + 1_000_000 * j + 600_000 + g // len(DECKS)
        env.set_deck(DECKS[j], stake)
        env.reset(seed=seed)
        done, seen, keep, prev = False, 0, None, -1
        while not done:
            inp = _single_inputs(env, dev)
            a, _, _, pk, _, _ = model.act(*inp, amp=amp, pick_fn=model.pick_cards, greedy=True)
            raw = (int(a[0]), tuple(int(c) for c in pk[0].tolist()))
            greedy = canon(*raw)
            mask = env.action_masks()
            s = 3 if forced(mask) else stratum(mask)
            natural[g][s] += 1
            if s == want:
                seen += 1
                if rng.random() < 1.0 / seen:   # reservoir: a uniform decision of the wanted stratum
                    header, lines = _script_lines(env.script())
                    keep = {"script": "\n".join([header, *lines]) + "\n", "n": len(lines), "greedy": raw,
                            "ante": int(env.deck_stats()["ante"]), "step": seen, "reordered": prev == A_REORDER}
                    sa, slp, _, spk, _, _ = model.act(*_single_inputs(env, dev, n_samples), amp=amp,
                                                      pick_fn=model.pick_cards)
                    best = {}   # canonical action -> (best log-prob, the exact action drawn with it)
                    for x, lp, p in zip(sa.tolist(), slp.float().tolist(), spk.tolist()):
                        c = canon(x, p)
                        if lp > best.get(c, (-1e9, None))[0]:
                            best[c] = (lp, (int(x), tuple(int(v) for v in p)))
                    ranked = [c for c, _ in sorted(best.items(), key=lambda kv: -kv[1][0]) if c != greedy]
                    keys = [greedy] + ranked[:1]
                    if keys[1:] and keys[1][0] == greedy[0]:
                        other = [c for c in ranked[1:] if c[0] != greedy[0]]
                        keys += other[:1]
                    elif len(ranked) > 1:
                        keys.append(ranked[1])
                    keep["cands"] = [raw] + [best[c][1] for c in keys[1:]]
                    keep["lp"] = [best.get(c, (float("nan"),))[0] for c in keys]
            _, _, term, trunc, _ = env.step(raw)
            prev = raw[0]
            done = term or trunc
        if keep is None:
            no_alt["no_point_of_stratum"] += 1
            continue
        if len(keep["cands"]) < 2:
            no_alt[STRATA[want]] += 1
            continue
        keep.update({"game": g, "seed": seed, "deck": DECKS[j], "stratum": want, "op": keep["greedy"][0]})
        points.append(keep)
    return points, natural, dict(no_alt)


def play_worlds(model, cfg, dev, points, C, K, seed_fn, keyed_by_cand, batch, threads, chunk):
    """Wins (P, C, K) of every candidate in every world; seed_fn(p, c, k) names world k."""
    P = len(points)
    W = len(points[0]["cands"][0][1])
    valid = np.zeros((P, C), bool)
    ca, cpk = np.zeros((P, C), np.int32), np.full((P, C, W), -1, np.int32)
    for p, pt in enumerate(points):
        for c, (op, pk) in enumerate(pt["cands"]):
            valid[p, c], ca[p, c], cpk[p, c] = True, op, pk
    jobs = [(p, c, k) for p in range(P) for c in range(C) if valid[p, c] for k in range(K)]
    V = np.zeros((P, C, K), bool)
    ill = 0
    for s0 in range(0, len(jobs), chunk):
        part = jobs[s0:s0 + chunk]
        keys, starts, start_of = {}, [], []
        for p, c, k in part:
            key = (p, c, k) if keyed_by_cand else (p, k)
            if key not in keys:
                keys[key] = len(starts)
                tail = f"dbg_resample {seed_fn(p, c, k)}\n" + ("dbg_reordered\n" if points[p]["reordered"] else "")
                starts.append((points[p]["script"] + tail, points[p]["n"] + 1 + points[p]["reordered"]))
            start_of.append(keys[key])
        idx = np.array(part)
        won, _, illegal = rollouts(model, cfg, dev, starts, np.array(start_of), ca[idx[:, 0], idx[:, 1]],
                                   cpk[idx[:, 0], idx[:, 1]], batch, threads)
        V[idx[:, 0], idx[:, 1], idx[:, 2]] = won
        ill += int(illegal.sum())
    return V, valid, ill


def cross_fit(V, valid):
    """Per point: changed share (of the two folds) and the cross-fitted gain over greedy (candidate 0)."""
    K = V.shape[2]
    h = K // 2
    halves = (slice(0, h), slice(h, 2 * h))
    gain, changed = np.zeros(len(V)), np.zeros(len(V))
    for sel, ev in (halves, halves[::-1]):
        w_sel = np.where(valid, V[:, :, sel].sum(2), -1)
        pick = w_sel.argmax(1)          # ties go to the lower index, so greedy keeps a tie
        w_ev = V[:, :, ev].mean(2)
        gain += (w_ev[np.arange(len(V)), pick] - w_ev[:, 0]) / 2
        changed += (pick != 0) / 2
    return gain, changed


def summary(gain, changed):
    n = len(gain)
    if n == 0:
        return {"points": 0}
    se = gain.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    ch = changed > 0
    return {"points": n, "changed_share": float(changed.mean()),
            "mean_gain_if_changed": float(gain[ch].sum() / changed[ch].sum()) if ch.any() else 0.0,
            "mean_gain": float(gain.mean()), "ci95": [float(gain.mean() - 1.96 * se), float(gain.mean() + 1.96 * se)]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoint")
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--worlds", type=int, default=32)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--indep-share", type=float, default=0.25, help="0: no control")
    ap.add_argument("--world-offset", type=int, default=0, help="worlds are p<point>_<offset + k>: fresh worlds")
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=32768)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--rng", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--part", type=int, default=-1, help="only collect games g %% parts == part into --points-out")
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--points-out", default="")
    ap.add_argument("--points-from", nargs="*", default=[], help="part files: skip collecting, play their points")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    cfg = run_config(a.checkpoint)
    model = load_net(a.checkpoint, cfg, dev)
    t0 = time.time()
    if a.part >= 0:
        torch.set_num_threads(1)
        pts, nat, noa = collect(model, cfg, dev, range(a.part, a.games, a.parts), a.stake, a.samples, a.rng)
        with open(a.points_out, "w") as f:
            json.dump({"points": pts, "natural": {str(g): c for g, c in nat.items()}, "no_alt": noa,
                       "seconds": time.time() - t0}, f)
        print(f"part {a.part}: {len(pts)} points, {time.time() - t0:.0f} s", flush=True)
        return
    if a.points_from:
        points, natural, no_alt, t_collect = [], {}, Counter(), 0.0
        for fn in a.points_from:
            d = json.load(open(fn))
            points += d["points"]
            natural.update({int(g): c for g, c in d["natural"].items()})
            no_alt.update(d["no_alt"])
            t_collect += d["seconds"]
        for pt in points:   # JSON turned the action tuples into lists
            pt["cands"] = [(int(op), tuple(pk)) for op, pk in pt["cands"]]
            pt["greedy"] = (int(pt["greedy"][0]), tuple(pt["greedy"][1]))
        points.sort(key=lambda pt: pt["game"])
        no_alt = dict(no_alt)
    else:
        points, natural, no_alt = collect(model, cfg, dev, range(a.games), a.stake, a.samples, a.rng)
        t_collect = time.time() - t0
    natural = np.array([natural[g] for g in sorted(natural)], np.int32)
    C, K = 3, a.worlds
    t1 = time.time()
    off = a.world_offset
    V, valid, ill = play_worlds(model, cfg, dev, points, C, K, lambda p, c, k: f"p{p}_{off + k}", False,
                                a.batch, a.threads, a.chunk)
    t_crn = time.time() - t1
    gain, changed = cross_fit(V.astype(float), valid)
    strat = np.array([pt["stratum"] for pt in points])
    res = {"all": summary(gain, changed)}
    for s, name in enumerate(STRATA):
        res[name] = summary(gain[strat == s], changed[strat == s])
        r, sb = reliability(V[strat == s].astype(float), valid[strat == s]) if (strat == s).sum() > 2 else (None, None)
        res[name]["split_half_r"], res[name]["reliability"] = r, sb
        n_no = no_alt.get(name, 0)   # sampled points with one candidate: unchanged, gain 0
        res[name]["no_alternative"] = n_no
        if res[name]["points"]:
            res[name]["mean_gain_incl_no_alt"] = res[name]["mean_gain"] * res[name]["points"] / (res[name]["points"] + n_no)
    # control: independent worlds on a share of the points
    n_ind = int(round(a.indep_share * len(points)))
    ind = sorted(np.random.default_rng(a.rng + 1).choice(len(points), n_ind, replace=False).tolist())
    t2 = time.time()
    if n_ind:
        Vi, valid_i, ill_i = play_worlds(model, cfg, dev, [points[p] for p in ind], C, K // 2,
                                         lambda p, c, k: f"q{ind[p]}_{c}_{off + k}", True, a.batch, a.threads,
                                         a.chunk)
        nz_c = valid[ind].copy(); nz_c[:, 0] = False
        nz_i = valid_i.copy(); nz_i[:, 0] = False
        var_crn = float(((V[ind][:, :, :K // 2].astype(float) - V[ind][:, :1, :K // 2])[nz_c]).var())
        var_ind = float(((Vi.astype(float) - Vi[:, :1])[nz_i]).var())
        res["control"] = {"points": n_ind, "var_paired_diff_crn": var_crn, "var_paired_diff_indep": var_ind,
                          "ratio": var_crn / var_ind if var_ind else None}
    else:
        Vi, valid_i, ill_i = np.zeros((0, C, 0), bool), np.zeros((0, C), bool), 0
    t_ind = time.time() - t2
    meta = {"games": a.games, "points": len(points), "no_alternative": no_alt, "worlds": K, "world_offset": off,
            "natural_share": {n: float(natural[:, s].sum() / natural.sum())
                              for s, n in enumerate((*STRATA, "forced"))},
            "results": res, "illegal_forced": ill + ill_i,
            "seconds": {"collect": t_collect, "crn": t_crn, "indep": t_ind},
            "rollouts": {"crn": int(valid.sum()) * K, "indep": int(valid_i.sum()) * (K // 2)},
            "checkpoint": str(a.checkpoint)}
    np.savez_compressed(a.out, V=V, valid=valid, Vi=Vi, valid_i=valid_i, ind=np.array(ind), gain=gain,
                        changed=changed, natural=natural, stratum=strat,
                        game=np.array([pt["game"] for pt in points]), seed=np.array([pt["seed"] for pt in points]),
                        ante=np.array([pt["ante"] for pt in points]), op=np.array([pt["op"] for pt in points]),
                        cand_op=np.array([[c[0] for c in pt["cands"]] + [-1] * (C - len(pt["cands"]))
                                          for pt in points]))
    out_json = a.out[:-4] + ".json" if a.out.endswith(".npz") else a.out + ".json"
    with open(out_json, "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
