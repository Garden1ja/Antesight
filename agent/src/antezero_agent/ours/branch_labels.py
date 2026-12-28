"""OURS (Balatro model, docs/01 step 0.7): how noisy are branch labels, and do common random numbers help?

1. collect: a policy plays greedy games from the dev pool (deck j, game g: seed DEV_BASE + 1e6 j + 500,000 + g) and
   at random decision points keeps the game's script and up to `--cands` candidate actions: the greedy one and the
   most frequent other actions in `--samples` draws from the policy.
2. rollouts: for every point, candidate and branch k, the game restarts from the point after `dbg_resample <seed>`
   (everything the player cannot see is drawn again), takes the candidate, and the policy plays it out greedily to
   the ante-8 win or the loss. Two seed schemes:
     crn:   seed "c<point>_<k>"            (every candidate of a point meets the same hidden world in branch k)
     indep: seed "i<point>_<cand>_<k>"     (each candidate its own worlds)
3. analysis: per point, a candidate's advantage is its mean win over branches minus the point's mean over
   candidates. Split-half reliability: the correlation of advantages from even and odd branches (pooled over
   points and candidates), stepped up to all K with Spearman-Brown, for K = 8, 16, 32.

    python -m antezero_agent.ours.branch_labels CKPT --points 1000 --branches 32 --out labels.npz
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from ..algorithms.collector import obs_tensor, policy_inputs
from ..env import BalatroEnv, BalatroVecEnv, StartPool, env_kwargs
from .dev_eval import DECKS, DEV_BASE, load_net, run_config


def _script_lines(script):
    lines = [ln for ln in (raw.split("#", 1)[0].strip() for raw in script.splitlines()) if ln]
    return lines[0], lines[1:]


def _single_inputs(env, dev, n=1):
    x = np.concatenate([env.obs_buffer, env._selbuf])[None].repeat(n, 0)
    hctx = env.hand_ctx()[None].repeat(n, 0)
    return (torch.from_numpy(x).to(dev), torch.from_numpy(env.action_masks()[None].repeat(n, 0)).to(dev),
            torch.from_numpy(env.sel_specs()[None].repeat(n, 0)).to(dev).long(), torch.from_numpy(hctx).to(dev), hctx)


@torch.no_grad()
def collect(model, cfg, dev, n_points, stake, every, n_samples, max_cands, rng, check=50):
    """Decision points: dicts with the script, the action count, candidates (op, picks) and metadata."""
    kw = {**env_kwargs({**cfg, "endless_ante": 8, "disable_softlocks": False}), "record": True}
    env, scratch = BalatroEnv(**kw), BalatroEnv(**kw)
    amp = dev.type == "cuda" and cfg.get("bf16", True)
    points, game, checked, mismatched = [], 0, 0, 0
    while len(points) < n_points:
        j = game % len(DECKS)
        env.set_deck(DECKS[j], stake)
        env.reset(seed=DEV_BASE + 1_000_000 * j + 500_000 + game // len(DECKS))
        game += 1
        done = False
        while not done and len(points) < n_points:
            inp = _single_inputs(env, dev)
            a, _, _, pk, _, _ = model.act(*inp, amp=amp, pick_fn=model.pick_cards, greedy=True)
            greedy = (int(a[0]), tuple(int(c) for c in pk[0].tolist()))
            if rng.random() < 1.0 / every:
                inp_n = _single_inputs(env, dev, n_samples)
                sa, _, _, spk, _, _ = model.act(*inp_n, amp=amp, pick_fn=model.pick_cards)
                draws = Counter((int(x), tuple(int(c) for c in p)) for x, p in zip(sa.tolist(), spk.tolist()))
                others = [c for c, _ in draws.most_common() if c != greedy][: max_cands - 1]
                if others:
                    header, lines = _script_lines(env.script())
                    script = "\n".join([header, *lines]) + "\n"
                    if checked < check:   # replaying the script must give the same observation
                        tmp = StartPool()
                        pid = tmp.add(script, len(lines))
                        scratch.set_start(tmp, pid, reseed=False)
                        scratch.reset(seed=0)
                        checked += 1
                        mismatched += int(not (np.array_equal(scratch.obs_buffer, env.obs_buffer)
                                               and np.array_equal(scratch.action_masks(), env.action_masks())))
                    ds = env.deck_stats()
                    points.append({"script": script, "n": len(lines), "cands": [greedy, *others],
                                   "freq": [draws.get(greedy, 0), *(draws[c] for c in others)],
                                   "op": greedy[0], "deck": DECKS[j], "ante": int(ds["ante"])})
            _, _, term, trunc, _ = env.step(greedy)
            done = term or trunc
    return points, {"games": game, "replay_checked": checked, "replay_mismatched": mismatched}


@torch.no_grad()
def rollouts(model, cfg, dev, starts, start_idx, acts, picks, batch, threads):
    """Plays every job: restart from start script starts[start_idx[j]] ((script, action count)), take action
    (acts[j], picks[j]), then greedy to the end. Returns won (bool), ante, forced-action illegal flags, per job."""
    R = len(acts)
    pool = StartPool()
    ids = np.array([pool.add(s, n) for s, n in starts], dtype=np.int64)
    if (ids < 0).any():
        raise RuntimeError(f"{int((ids < 0).sum())} start scripts did not load: {pool.error()}")
    job_start = ids[start_idx]
    E = min(batch, R)
    env = BalatroVecEnv(E, threads=threads, **env_kwargs({**cfg, "endless_ante": 8, "disable_softlocks": False}))
    obs = obs_tensor(env, dev)
    amp = dev.type == "cuda" and cfg.get("bf16", True)
    sid = lambda k: int(job_start[k % R])   # noqa: E731  (jobs past R are played, not counted)
    cur, nxt = np.arange(E), np.arange(E, 2 * E)
    for i in range(E):
        env.set_start(i, pool, sid(cur[i]), reseed=False)
    zeros = np.zeros(E, dtype=np.uint64)
    o, info = env.reset(seeds=zeros)
    for i in range(E):
        env.set_start(i, pool, sid(nxt[i]), reseed=False)
    won, ante, illegal = np.zeros(R, bool), np.zeros(R, np.int16), np.zeros(R, bool)
    fresh = np.ones(E, bool)
    left, queue = R, 2 * E
    while left:
        x, mask, spec_t, hctx_t, hctx_np = policy_inputs(obs, o, info, dev)
        a, _, _, pk, _, _ = model.act(x, mask, spec_t, hctx_t, hctx_np, amp=amp, pick_fn=model.pick_cards,
                                      greedy=True)
        A, PK = a.cpu().numpy().astype(np.int32), pk.cpu().numpy().astype(np.int32)
        f = np.flatnonzero(fresh)
        A[f], PK[f] = acts[cur[f] % R], picks[cur[f] % R]
        o, _, term, trunc, info = env.step(A, np.ascontiguousarray(PK), reset_seeds=zeros)
        bad = info["illegal"][f].astype(bool)
        illegal[cur[f][(cur[f] < R) & bad]] = True
        fresh[:] = False
        for i in np.flatnonzero(term | trunc):
            k = cur[i]
            if k < R:
                won[k], ante[k] = bool(info["won"][i]) and not trunc[i], info["ante"][i]
                left -= 1
            cur[i], nxt[i], queue = nxt[i], queue, queue + 1
            env.set_start(i, pool, sid(nxt[i]), reseed=False)
            fresh[i] = True
    return won, ante, illegal


def reliability(V, valid):
    """V: (points, cands, K) wins; valid: (points, cands). Split-half correlation of advantages (even vs odd
    branches), and its Spearman-Brown step-up to all K."""
    def adv(W):
        m = np.where(valid[:, :, None], W, np.nan).mean(2)
        return m - np.nanmean(m, 1, keepdims=True)
    a, b = adv(V[:, :, 0::2]), adv(V[:, :, 1::2])
    ok = valid & (valid.sum(1, keepdims=True) >= 2)
    r = float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 else float("nan")
    return r, 2 * r / (1 + r) if r == r else r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoint")
    ap.add_argument("--points", type=int, default=1000)
    ap.add_argument("--cands", type=int, default=4)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--every", type=float, default=25.0, help="a step becomes a point with probability 1/every")
    ap.add_argument("--branches", type=int, default=32)
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=32768, help="rollouts per start pool")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--rng", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    cfg = run_config(a.checkpoint)
    model = load_net(a.checkpoint, cfg, dev)
    t0 = time.time()
    points, cinfo = collect(model, cfg, dev, a.points, a.stake, a.every, a.samples, a.cands,
                            np.random.default_rng(a.rng))
    t_collect = time.time() - t0
    P, C, K = len(points), a.cands, a.branches
    W = len(points[0]["cands"][0][1])
    valid = np.zeros((P, C), bool)
    cand_a, cand_pk = np.zeros((P, C), np.int32), np.full((P, C, W), -1, np.int32)
    for p, pt in enumerate(points):
        for c, (op, pk) in enumerate(pt["cands"]):
            valid[p, c], cand_a[p, c], cand_pk[p, c] = True, op, pk
    res = {}
    timing = {}
    for mode in ("crn", "indep"):
        # one start script per (point, k) for crn, per (point, cand, k) for indep
        jobs = [(p, c, k) for p in range(P) for c in range(C) if valid[p, c] for k in range(K)]
        Vw = np.zeros((P, C, K), bool)
        Va = np.zeros((P, C, K), np.int16)
        ill = 0
        t1 = time.time()
        for s0 in range(0, len(jobs), a.chunk):
            chunk = jobs[s0:s0 + a.chunk]
            keys, starts, start_of = {}, [], []
            for p, c, k in chunk:
                key = (p, k) if mode == "crn" else (p, c, k)
                if key not in keys:
                    seed = f"c{p}_{k}" if mode == "crn" else f"i{p}_{c}_{k}"
                    keys[key] = len(starts)
                    starts.append((points[p]["script"] + f"dbg_resample {seed}\n", points[p]["n"] + 1))
                start_of.append(keys[key])
            idx = np.array(chunk)
            won, ante, illegal = rollouts(model, cfg, dev, starts, np.array(start_of), cand_a[idx[:, 0], idx[:, 1]],
                                          cand_pk[idx[:, 0], idx[:, 1]], a.batch, a.threads)
            Vw[idx[:, 0], idx[:, 1], idx[:, 2]] = won
            Va[idx[:, 0], idx[:, 1], idx[:, 2]] = ante
            ill += int(illegal.sum())
        timing[mode] = {"seconds": time.time() - t1, "rollouts": len(jobs), "illegal_forced": ill}
        rel = {}
        for k in (8, 16, 32):
            if k <= K:
                r, sb = reliability(Vw[:, :, :k].astype(float), valid)
                rel[str(k)] = {"split_half_r": r, "reliability": sb}
        res[mode] = {"V_won": Vw, "V_ante": Va, "reliability": rel}
        print(mode, json.dumps({"reliability": rel, **timing[mode]}), flush=True)
    meta = {"points": P, "cands": C, "branches": K, "collect": cinfo, "t_collect": t_collect, "timing": timing,
            "reliability": {m: res[m]["reliability"] for m in res}, "checkpoint": str(a.checkpoint)}
    np.savez_compressed(a.out, valid=valid, cand_a=cand_a, cand_pk=cand_pk,
                        crn_won=res["crn"]["V_won"], crn_ante=res["crn"]["V_ante"],
                        indep_won=res["indep"]["V_won"], indep_ante=res["indep"]["V_ante"],
                        op=np.array([pt["op"] for pt in points]), ante=np.array([pt["ante"] for pt in points]),
                        deck=np.array([pt["deck"] for pt in points]), freq=np.array(
                            [pt["freq"] + [0] * (C - len(pt["freq"])) for pt in points]))
    Path(a.out).with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
