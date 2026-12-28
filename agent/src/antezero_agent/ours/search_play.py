"""OURS (Balatro model, docs/03 section 20): greedy play with rollout search at chosen decisions.

Every game of the pool (dev_eval's seeds: deck j, game k -> BASE + 1e6 j + k) is played by the checkpoint. At each
decision the policy's greedy action is computed (most likely verb, then card picks in the policy's own order: the
order is part of the action, it sets the scoring order of a played hand). A decision is searched when --trigger says:
  none       never: plain greedy play through the same code (the paired baseline of a searched run)
  uncertain  fewer than --tau of --samples policy draws are the greedy action, and another action is drawn
  all        another action is drawn
Forced decisions (one legal action, no cards to choose) are never searched; --strata limits the searched kinds
(round: PLAY/DISCARD legal; shop: END_SHOP legal; other).
Candidates: the greedy action and the --cands - 1 other actions drawn most often. PLAY and DISCARD actions that use
the same cards count as one action (drawn in the order drawn most often for it; the greedy action keeps its order).
Worlds: the game restarts from the decision after `dbg_resample <world seed>`, which draws again everything the
player cannot see (deck order, face-down hand cards and jokers, every future random outcome: shops, packs, bosses,
tags, chance effects; Game::resample_hidden), so the search never uses the true future. The world takes the
candidate, and the policy plays greedily to the ante-8 win or the loss. All candidates of a decision meet the same
worlds (common random numbers).
  screen   --screen worlds for every candidate; the challenger is the non-greedy candidate with the most wins (ties:
           the one drawn more often). No challenger with more wins than greedy: keep greedy.
  confirm  --confirm fresh worlds, greedy and the challenger; switch only if the mean paired difference (challenger
           - greedy, per world) is > 0 and > --z standard errors.
Records: dev_eval's fields per game (paired_dev.py pairs a searched run with any run of the same pool) and the
game's search counters; a summary JSON next to --out.

    python -m antezero_agent.ours.search_play CKPT --decks b_blue --games 256 --trigger uncertain --out s.jsonl
"""
import argparse
import json
import time
from collections import Counter

import numpy as np
import torch

from ..env import BalatroEnv, StartPool, env_kwargs
from .branch_gain import A_REORDER, STRATA, canon, forced, stratum
from .branch_labels import _script_lines, rollouts
from .dev_eval import DECKS, DEV_BASE, games_list, load_net, run_config


def batch_inputs(envs, dev, n=1):
    """Policy inputs of several scalar envs, each repeated n times (consecutive rows)."""
    x = np.stack([np.concatenate([e.obs_buffer, e._selbuf]) for e in envs])
    m = np.stack([e.action_masks() for e in envs])
    sp = np.stack([e.sel_specs() for e in envs])
    h = np.stack([e.hand_ctx() for e in envs])
    if n > 1:
        x, m, sp, h = (np.repeat(v, n, 0) for v in (x, m, sp, h))
    return (torch.from_numpy(x).to(dev), torch.from_numpy(m).to(dev), torch.from_numpy(sp).to(dev).long(),
            torch.from_numpy(h).to(dev), h)


def candidates(greedy, draws, n_cands, trigger, tau):
    """[greedy, others...] for a searched decision, else None. draws: exact (op, picks) actions drawn."""
    key_g = canon(*greedy)
    groups = {}
    for d in draws:
        groups.setdefault(canon(*d), Counter())[d] += 1
    share = sum(groups.get(key_g, Counter()).values()) / max(1, len(draws))
    others = sorted(((sum(c.values()), i, c.most_common(1)[0][0]) for i, (k, c) in enumerate(groups.items())
                     if k != key_g), key=lambda x: (-x[0], x[1]))
    if not others or (trigger == "uncertain" and share >= tau):
        return None, share
    return [greedy] + [x for _, _, x in others[:n_cands - 1]], share


class Searcher:
    def __init__(self, model, cfg, dev, games, a):
        self.model, self.cfg, self.dev, self.games, self.a = model, cfg, dev, games, a
        self.kw = {**env_kwargs({**cfg, "endless_ante": 8, "disable_softlocks": False}), "record": True}
        self.amp = dev.type == "cuda" and cfg.get("bf16", True)
        self.out = [None] * len(games)
        self.total = Counter()
        self.by_stratum = {s: Counter() for s in STRATA}
        self.replay = Counter()
        self.share_hist = {s: [0] * 11 for s in STRATA}   # greedy's share of the draws, in tenths
        self.margin_hist = Counter()                      # screen: best challenger's wins - greedy's wins
        self.confirms = []                                # confirm: (stratum, mean difference, standard error)
        self.scratch = BalatroEnv(**self.kw)
        self.t0 = time.time()

    # ---- games -------------------------------------------------------------------------------------------------
    def start(self, k):
        env = BalatroEnv(**self.kw)
        d, s, seed = self.games[k]
        env.set_deck(d, s)
        env.reset(seed=int(seed))
        return {"k": k, "env": env, "t": 0, "prev": -1, "wait": None, "n": Counter()}

    def step(self, sl, act):
        """Takes act in slot sl's game; True if the game ended (its record is written)."""
        _, _, term, trunc, info = sl["env"].step(act)
        sl["prev"], sl["t"] = int(act[0]), sl["t"] + 1
        if not (term or trunc):
            return False
        d, s, seed = self.games[sl["k"]]
        self.out[sl["k"]] = {"deck": d, "stake": s, "seed": int(seed), "won": bool(info["won"]),
                             "ante": int(info.get("ante", sl["env"].deck_stats()["ante"])),
                             "steps": int(info.get("steps", sl["t"])), "truncated": bool(trunc),
                             "illegal": int(info["illegal"]), "dead_end": bool(info["dead_end"]),
                             **{f"n_{k}": int(v) for k, v in sorted(sl["n"].items())}}
        return True

    # ---- phase A: greedy steps until every slot waits for a search ----------------------------------------------
    @torch.no_grad()
    def advance(self, slots):
        a = self.a
        while True:
            ready = [sl for sl in slots if sl["wait"] is None and self.out[sl["k"]] is None]
            if not ready:
                return
            envs = [sl["env"] for sl in ready]
            act, _, _, pk, _, _ = self.model.act(*batch_inputs(envs, self.dev), amp=self.amp,
                                                 pick_fn=self.model.pick_cards, greedy=True)
            act, pk = act.cpu().numpy(), pk.cpu().numpy()
            masks = [e.action_masks().copy() for e in envs]
            need = [i for i, m in enumerate(masks)
                    if a.trigger != "none" and not forced(m) and STRATA[stratum(m)] in a.strata]
            draws = {}
            if need:
                sa, _, _, spk, _, _ = self.model.act(*batch_inputs([envs[i] for i in need], self.dev, a.samples),
                                                     amp=self.amp, pick_fn=self.model.pick_cards)
                sa = sa.cpu().numpy().reshape(len(need), a.samples)
                spk = spk.cpu().numpy().reshape(len(need), a.samples, -1)
                for j, i in enumerate(need):
                    draws[i] = [(int(x), tuple(int(c) for c in p)) for x, p in zip(sa[j], spk[j])]
            for i, sl in enumerate(ready):
                g = (int(act[i]), tuple(int(c) for c in pk[i]))
                m = masks[i]
                if forced(m):
                    self.step(sl, g)
                    continue
                st = STRATA[stratum(m)]
                sl["n"]["decisions"] += 1
                self.total["decisions"] += 1
                self.by_stratum[st]["decisions"] += 1
                cands = None
                if i in draws:
                    cands, share = candidates(g, draws[i], a.cands, a.trigger, a.tau)
                    self.share_hist[st][int(share * 10 + 1e-9)] += 1
                if cands:
                    sl["wait"] = {"cands": cands, "stratum": st}
                else:
                    self.step(sl, g)

    # ---- phase B: search the waiting decisions ------------------------------------------------------------------
    def _jobs(self, waiting, tag, K, pick_cands):
        """Rollout jobs: for every waiting slot w, world k < K and candidate index c in pick_cands(w)."""
        starts, start_of, acts, picks, owner = [], [], [], [], []
        for w, sl in enumerate(waiting):
            W = sl["wait"]
            seed = self.games[sl["k"]][2]
            for k in range(K):
                starts.append((W["base"] + f"dbg_resample {tag}{seed}x{sl['t']}x{k}\n" + W["re"],
                               W["n"] + 1 + bool(W["re"])))
                for c in pick_cands(w):
                    op, pk = W["cands"][c]
                    start_of.append(len(starts) - 1)
                    acts.append(op)
                    picks.append(pk)
                    owner.append((w, c, k))
        return starts, start_of, acts, picks, owner

    def _run(self, starts, start_of, acts, picks):
        won, _, illegal = rollouts(self.model, self.cfg, self.dev, starts, np.array(start_of),
                                   np.array(acts, np.int32), np.array(picks, np.int32), self.a.batch,
                                   self.a.threads)
        self.total["rollouts"] += len(acts)
        self.total["illegal_forced"] += int(illegal.sum())
        return won

    def check_replay(self, sl):
        """Replaying the decision's script (no resample) must give the same policy inputs."""
        W, e = sl["wait"], sl["env"]
        pool = StartPool()
        pid = pool.add(W["base"] + W["re"], W["n"] + bool(W["re"]))
        self.replay["checked"] += 1
        if pid < 0:
            self.replay["not_loaded"] += 1
            self.replay["mismatched"] += 1
            return
        self.scratch.set_start(pool, pid, reseed=False)
        self.scratch.reset(seed=0)
        s = self.scratch
        same = (np.array_equal(s.obs_buffer, e.obs_buffer) and np.array_equal(s._selbuf, e._selbuf)
                and np.array_equal(s.action_masks(), e.action_masks()) and np.array_equal(s.sel_specs(), e.sel_specs())
                and np.array_equal(s.hand_ctx(), e.hand_ctx()))
        self.replay["mismatched"] += int(not same)

    def search(self, waiting):
        a = self.a
        for sl in waiting:
            W = sl["wait"]
            header, lines = _script_lines(sl["env"].script())
            W["base"], W["n"] = "\n".join([header, *lines]) + "\n", len(lines)
            W["re"] = "dbg_reordered\n" if sl["prev"] == A_REORDER else ""
            if self.replay["checked"] < a.check:
                self.check_replay(sl)
            sl["n"]["searched"] += 1
            self.total["searched"] += 1
            self.by_stratum[W["stratum"]]["searched"] += 1
        # screen: every candidate in the same a.screen worlds
        jobs = self._jobs(waiting, "S", a.screen, lambda w: range(len(waiting[w]["wait"]["cands"])))
        won = self._run(*jobs[:4])
        V1 = [np.zeros((len(sl["wait"]["cands"]), a.screen)) for sl in waiting]
        for (w, c, k), x in zip(jobs[4], won):
            V1[w][c, k] = x
        chal = {}
        for w, sl in enumerate(waiting):
            wins = V1[w].sum(1)
            c = 1 + int(np.argmax(wins[1:]))
            self.margin_hist[int(wins[c] - wins[0])] += 1
            if wins[c] > wins[0]:
                chal[w] = c
        # confirm: greedy and the challenger in a.confirm fresh worlds
        conf = [w for w in range(len(waiting)) if w in chal]
        choice = {w: 0 for w in range(len(waiting))}
        if conf:
            sub = [waiting[w] for w in conf]
            jobs = self._jobs(sub, "C", a.confirm, lambda i: (0, chal[conf[i]]))
            won = self._run(*jobs[:4])
            D = np.zeros((len(conf), 2, a.confirm))
            for (i, c, k), x in zip(jobs[4], won):
                D[i, 0 if c == 0 else 1, k] = x
            for i, w in enumerate(conf):
                d = D[i, 1] - D[i, 0]
                m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
                st = waiting[w]["wait"]["stratum"]
                self.confirms.append((st, round(float(m), 4), round(float(se), 4)))
                waiting[w]["n"]["confirmed"] += 1
                self.total["confirmed"] += 1
                self.by_stratum[st]["confirmed"] += 1
                if m > 0 and m > a.z * se:
                    choice[w] = chal[w]
                    waiting[w]["n"]["switched"] += 1
                    self.total["switched"] += 1
                    self.by_stratum[st]["switched"] += 1
                    self.total["switch_gain_sum"] += m
        for w, sl in enumerate(waiting):
            act = sl["wait"]["cands"][choice[w]]
            sl["wait"] = None
            self.step(sl, act)

    # ---- driver -------------------------------------------------------------------------------------------------
    def run(self):
        a = self.a
        queue = list(range(len(self.games)))
        slots = []
        last = 0.0
        while True:
            slots = [sl for sl in slots if self.out[sl["k"]] is None]
            while len(slots) < a.concurrent and queue:
                slots.append(self.start(queue.pop(0)))
            if not slots:
                break
            self.advance(slots)
            waiting = [sl for sl in slots if sl["wait"] is not None]
            if waiting:
                self.search(waiting)
            if time.time() - last > a.log_every:
                last = time.time()
                done = [r for r in self.out if r is not None]
                won = sum(r["won"] for r in done)
                print(f"{time.time() - self.t0:7.0f} s  games {len(done)}/{len(self.games)} won {won}  "
                      f"{dict(self.total)} switched {self.total['switched']} replay {dict(self.replay)}", flush=True)
                self.write_summary()
        return self.out

    def write_summary(self):
        """The summary of the games finished so far (also written during the run, so a run cut short keeps one)."""
        a, recs = self.a, [r for r in self.out if r is not None]
        n = max(1, len(recs))
        secs = time.time() - self.t0
        won = sum(r["won"] for r in recs)
        tot = dict(self.total)
        summ = {"games": len(recs), "of": len(self.games), "won": won, "win_rate": won / n, "seconds": secs,
                "per_game_seconds": secs / n, "totals": tot,
                "by_stratum": {s: dict(c) for s, c in self.by_stratum.items()}, "replay": dict(self.replay),
                "share_hist_tenths": self.share_hist,
                "screen_margin_hist": dict(sorted(self.margin_hist.items())), "confirms": self.confirms,
                "rates": {"searched_per_decision": tot.get("searched", 0) / max(1, tot.get("decisions", 0)),
                          "switched_per_game": tot.get("switched", 0) / n,
                          "rollouts_per_game": tot.get("rollouts", 0) / n},
                "args": {k: (sorted(v) if isinstance(v, set) else v) for k, v in vars(a).items()},
                "checkpoint": str(a.checkpoint)}
        with open(a.out.rsplit(".", 1)[0] + ".summary.json", "w") as f:
            json.dump(summ, f, indent=1)
        return summ


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoint")
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--games", type=int, default=64, help="games per deck")
    ap.add_argument("--first", type=int, default=0, help="first game index k of every deck")
    ap.add_argument("--decks", default="b_blue", help="'all' or comma-separated deck keys")
    ap.add_argument("--base", type=int, default=DEV_BASE)
    ap.add_argument("--trigger", choices=("none", "uncertain", "all"), default="uncertain")
    ap.add_argument("--strata", default="round,shop,other")
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--cands", type=int, default=3)
    ap.add_argument("--screen", type=int, default=16)
    ap.add_argument("--confirm", type=int, default=32)
    ap.add_argument("--z", type=float, default=2.0)
    ap.add_argument("--concurrent", type=int, default=128, help="games played at once")
    ap.add_argument("--batch", type=int, default=2048, help="rollout envs")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--check", type=int, default=50, help="searched decisions whose replay is checked")
    ap.add_argument("--log-every", type=float, default=300.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    a.strata = set(a.strata.split(","))
    dev = torch.device(a.device)
    cfg = run_config(a.checkpoint)
    model = load_net(a.checkpoint, cfg, dev)
    decks = DECKS if a.decks == "all" else a.decks.split(",")
    games = [(d, s, seed + a.first) for d, s, seed in games_list(decks, a.stake, a.games, a.base)]
    srch = Searcher(model, cfg, dev, games, a)
    recs = srch.run()
    with open(a.out, "w") as f:
        for r in recs:
            f.write(json.dumps({**r, "checkpoint": str(a.checkpoint), "search": a.trigger}) + "\n")
    summ = srch.write_summary()
    print(json.dumps({k: v for k, v in summ.items() if k != "confirms"}, indent=1))


if __name__ == "__main__":
    main()
