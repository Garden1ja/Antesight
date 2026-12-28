"""OURS (Balatro model, docs/03 section 12): greedy dev-pool evaluation of an ensemble of policies.

At every decision the action is the argmax of the members' mean action probabilities; card picks are made one by one,
each the argmax of the members' mean conditional pick probabilities given the cards picked so far (each member reads
the same picks). With one member it is the same computation as Policy.act(greedy=True): it compares log-probs, and
its pick loop mirrors Policy.pick_cards' sampling branch line by line, so its games must equal ours/dev_eval's on the
same hardware (the self-check of docs/03 section 12).

    python -m antezero_agent.ours.ensemble_eval CKPT_A [CKPT_B ...] --games 256 --out games.jsonl

Games, seeds and records are those of ours/dev_eval (same pool, same order, same fields).

Section 50: `Ensemble` stands in for a Policy wherever only `act` is used (guard, search, in-game bot): it can also sample
(actions and picks from the mean probabilities), and ours/dev_eval.load_net builds one from paths joined by "+".

Section 51: the members may read different observations (score features, build preview). `play` below then steps one copy
of the environments per observation with the same actions and stops if the copies ever differ in what is legal, in the
rewards or in how a game ends. With --one-view they all read the observation that has every member's options.
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..algorithms.collector import obs_tensor, policy_inputs
from ..env import BalatroVecEnv, env_kwargs
from ..models import hand_select as HS
from ..models.policy import MAX_HAND
from . import dev_eval as DE

ENV_KEYS = ("obs_hide_face_down", "endless_ante", "all_stakes", "stake_only", "reorder_mask", "len_buckets", "len_round")


class Ensemble:
    def __init__(self, members, reads=None):
        """reads: per member the index of its observation in the list `act` gets as x (default: all read the one x)."""
        self.m = members
        self.reads = reads or [0] * len(members)
        self.pick_cards = None   # dev_eval.play passes it on; unused

    def _setup(self, m, out, verb, hi, elig):
        """Policy.pick_cards' set-up for member m (its lines before the pick loop)."""
        hand_h, ro, hand_info, joker_h = out[2].float(), out[3].float(), out[4], out[5].float()
        Bn, dev = hand_h.shape[0], hand_h.device
        vh = ro[torch.arange(Bn, device=dev), verb.clamp(min=0)] if ro.dim() == 3 else ro
        q0 = m.sel_q(torch.cat([vh, m.sel_verb(verb.clamp(min=0))], 1))
        tgt = torch.where(verb >= 0, m.sel_ht[verb.clamp(min=0)], -1)
        q0 = q0 + m.hand_emb(tgt.clamp(0, 11)) * ((tgt >= 0) & (tgt < 12))[:, None]
        is_joker = (verb == m.sel_verb_reorder_jokers)[:, None, None]
        joker_h_24 = F.pad(joker_h, (0, 0, 0, MAX_HAND - joker_h.shape[1]))
        items_h = torch.where(is_joker, joker_h_24, hand_h)
        keys = m.sel_k(items_h)
        use_he = (verb >= 0) & m.sel_he[verb.clamp(min=0)]
        prep = m._prep_hand_info(hand_info) if hand_info is not None else None
        return {"q0": q0, "items": items_h, "keys": keys, "use_he": use_he, "prep": prep,
                "scale": m.d ** -0.5, "cond": torch.zeros_like(q0)}

    def _picks(self, outs, verb, lo, hi, elig, masker, greedy=True):
        """The picks and the log-probability of each row's picks under the members' mean."""
        dev = verb.device
        Bn = verb.shape[0]
        S = [self._setup(m, o, verb, hi, elig) for m, o in zip(self.m, outs)]
        active = (verb >= 0) & (hi >= 0)
        ok = ((elig[:, None] >> torch.arange(MAX_HAND, device=dev)) & 1).bool()
        chosen = torch.zeros(Bn, MAX_HAND, dtype=torch.bool, device=dev)
        count = torch.zeros(Bn, dtype=torch.long, device=dev)
        done = ~active
        picks = []
        lp_sum = torch.zeros(Bn, device=dev)
        for k in range(5):
            allow = torch.cat([ok & ~chosen & (count < hi)[:, None], (count >= lo)[:, None]], 1)
            if masker is not None:
                card_ok, stop_ok = masker.card_stop(chosen)
                allow = torch.where(masker.active[:, None], torch.cat([card_ok, stop_ok[:, None]], 1), allow)
            allow[:, MAX_HAND] |= done | ~allow[:, :MAX_HAND].any(1)
            score = None
            for m, s in zip(self.m, S):
                q = s["q0"] + m.sel_cond(s["cond"])
                if s["prep"] is not None:
                    he = m.hand_emb.weight[12] if k == 0 else m.hand_emb(m._eval_hand(chosen, s["prep"]))
                    q = q + he * s["use_he"][:, None]
                lg = torch.cat([(s["keys"] * q[:, None, :]).sum(-1), (q * m.sel_stop).sum(-1, keepdim=True)],
                               1).float() * s["scale"]
                lp_all = F.log_softmax(lg.masked_fill(~allow, -1e9), -1)
                if len(self.m) == 1:
                    score = lp_all
                else:
                    score = lp_all.exp() if score is None else score + lp_all.exp()
            p = score.exp() if len(self.m) == 1 else score / len(self.m)
            c = score.argmax(1) if greedy else torch.multinomial(p, 1, True).squeeze(1)
            live = ~done
            lp_sum = lp_sum + p.gather(1, c[:, None]).squeeze(1).clamp(min=1e-30).log() * live
            card = live & (c < MAX_HAND)
            picks.append(torch.where(card, c, -1))
            if k < 4:
                cc = c.clamp(max=MAX_HAND - 1)
                chosen = chosen | (F.one_hot(cc, MAX_HAND).bool() & card[:, None])
                count = count + card.long()
                for s in S:
                    it = s["items"]
                    s["cond"] = s["cond"] + it.gather(1, cc[:, None, None].expand(-1, 1, it.shape[2])).squeeze(1) \
                        * card[:, None]
                done = done | (c == MAX_HAND)
        return torch.stack(picks, 1), lp_sum

    @torch.no_grad()
    def act(self, x, mask, spec_t, hctx_t, hctx_np=None, amp=False, pick_fn=None, greedy=False):
        """As Policy.act; the values and the pick masks it returns for training are None."""
        outs, score = [], None
        xs = x if isinstance(x, (list, tuple)) else [x]
        for m, r in zip(self.m, self.reads):
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                out = m(xs[r], extra=True)
                lp_a, _ = m.action_dist(out[0], out[3], mask)
            outs.append(out)
            if len(self.m) == 1:
                score = lp_a
            else:
                score = lp_a.exp() if score is None else score + lp_a.exp()
        p = score.exp() if len(self.m) == 1 else score / len(self.m)
        a = score.argmax(1) if greedy else torch.multinomial(p, 1, True).squeeze(1)
        m0 = self.m[0]
        vi = m0.sel_vmap[a]
        lo_, hi_, el_ = spec_t.gather(1, vi.clamp(min=0)[:, None, None].expand(-1, 1, 3)).squeeze(1).unbind(1)
        hi_ = torch.where(vi >= 0, hi_, torch.full_like(hi_, -1))
        tgt = torch.where((vi >= 0) & (hi_ >= 0), m0.sel_ht[vi.clamp(min=0)], -1)
        msk = HS.HandMasker(hctx_t, tgt, boss=True, ctx_host=hctx_np)
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            pk, lp = self._picks(outs, vi, lo_, hi_, el_, msk, greedy)
        return a, lp + p.gather(1, a[:, None]).squeeze(1).clamp(min=1e-30).log(), None, pk, None, None


def same(a, b):
    return all(np.array_equal(a[k], b[k]) for k in ("action_mask", "sel_spec", "hand_ctx"))


@torch.no_grad()
def play(model, cfgs, games, dev, batch=1024, threads=16):
    """dev_eval.play for an ensemble whose members read len(cfgs) different observations: the first copy of the
    environments is the one that counts, the others follow it."""
    G = len(games)
    E = min(batch, G)
    envs = [BalatroVecEnv(E, threads=threads, **env_kwargs({**c, "endless_ante": 8, "disable_softlocks": False})) for c in cfgs]
    obs = [obs_tensor(e, dev) for e in envs]
    amp = dev.type == "cuda" and cfgs[0].get("bf16", True)
    cur, nxt = np.arange(E), np.arange(E, 2 * E)
    pad = lambda k: games[k] if k < G else games[k % G]   # noqa: E731  (games past the end are played, not counted)
    decks = lambda i, k: [e.set_deck(i, pad(k)[0], pad(k)[1]) for e in envs]   # noqa: E731
    for i in range(E):
        decks(i, cur[i])
    now = [e.reset(seeds=np.array([pad(k)[2] for k in cur], dtype=np.uint64)) for e in envs]
    for i in range(E):
        decks(i, nxt[i])
    out, left, queue = [None] * G, G, 2 * E
    ill = np.zeros(E, dtype=np.int64)
    while left:
        ins = [policy_inputs(b, o, info, dev) for b, (o, info) in zip(obs, now)]
        if not all(same(now[0][1], n[1]) for n in now[1:]):
            raise RuntimeError("the copies of the environments differ in what is legal")
        a, _, _, pk, _, _ = model.act([i[0] for i in ins], *ins[0][1:], amp=amp, greedy=True)
        apk = torch.cat([a[:, None], pk], 1).cpu().numpy()
        seeds = np.array([pad(k)[2] for k in nxt], dtype=np.uint64)
        res = [e.step(apk[:, 0], np.ascontiguousarray(apk[:, 1:], dtype=np.int32), reset_seeds=seeds) for e in envs]
        now = [(r[0], r[4]) for r in res]
        _, rew, term, trunc, info = res[0]
        for r in res[1:]:
            if not (np.array_equal(rew, r[1]) and np.array_equal(term, r[2]) and np.array_equal(trunc, r[3])
                    and all(np.array_equal(info[k], r[4][k]) for k in ("illegal", "won", "ante", "steps"))):
                raise RuntimeError("the copies of the environments differ in a step's outcome")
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
            decks(i, nxt[i])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--games", type=int, default=256, help="games per deck")
    ap.add_argument("--decks", default="all")
    ap.add_argument("--base", type=int, default=DE.DEV_BASE)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lockstep", action="store_true", help="use this module's `play` for one observation too (check)")
    ap.add_argument("--one-view", action="store_true", help="all members read one observation with every member's options "
                    "(dev_eval.member) instead of one copy of the environments per observation: the same games, faster")
    ap.add_argument("--only", type=int, default=-1, help="all copies of the games run, but only member number ONLY (from "
                    "0) decides: its games must be those of its own evaluation (check)")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    cfgs = [DE.run_config(p) for p in a.checkpoints]
    for p, c in zip(a.checkpoints, cfgs):
        diff = [k for k in ENV_KEYS if c.get(k) != cfgs[0].get(k)]
        if diff:
            raise SystemExit(f"{p}: env settings differ from the first member's: {diff}")
    members = [DE.load_net(p, c, dev) for p, c in zip(a.checkpoints, cfgs)]
    decks = DE.DECKS if a.decks == "all" else a.decks.split(",")
    kinds = []   # the different observations, in the order the members bring them
    for c in cfgs:
        if env_kwargs(c) not in [env_kwargs(k) for k in kinds]:
            kinds.append(c)
    reads = [[env_kwargs(k) for k in kinds].index(env_kwargs(c)) for c in cfgs]
    t0 = time.time()
    games = DE.games_list(decks, a.stake, a.games, a.base)
    if a.one_view:
        cfgs[0] = DE.run_config("+".join(a.checkpoints))
        members, kinds, reads = [DE.member(p, cfgs[0], dev) for p in a.checkpoints], [cfgs[0]], [0] * len(cfgs)
    if a.only >= 0:
        members, reads = [members[a.only]], [reads[a.only]]
    if len(kinds) == 1 and not a.lockstep:
        recs = DE.play(Ensemble(members), cfgs[0], games, dev, a.batch, a.threads)
    else:
        print(f"{len(kinds)} observations, read by the members: {reads}")
        recs = play(Ensemble(members, reads), kinds, games, dev, a.batch, a.threads)
    with open(a.out, "w") as f:
        for r in recs:
            f.write(json.dumps({**r, "checkpoint": "+".join(a.checkpoints)}) + "\n")
    won = sum(r["won"] for r in recs)
    print(f"{len(members)} members, {len(recs)} games, {won} won ({won / len(recs):.4f}), {time.time() - t0:.0f} s "
          f"-> {a.out}")
    for d in decks:
        rs = [r for r in recs if r["deck"] == d]
        print(f"  {d:13s} {sum(r['won'] for r in rs):5d}/{len(rs)}")


if __name__ == "__main__":
    main()
