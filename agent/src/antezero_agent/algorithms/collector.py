"""The rollout: every env plays num_steps steps with the current policy (sampled actions and card picks), stored in
the algorithm's buffer. Finished games feed the trackers and pick each env's next game (the curriculum)."""
import json

import numpy as np
import torch

from ..logging.games import GameRecords


def obs_tensor(env, dev):
    """The envs' observation buffer as a tensor, which each step refills in place. On CUDA it is pinned memory that
    the envs write into, so it reaches the GPU in one copy."""
    if dev.type != "cuda":
        return torch.from_numpy(env.obs_buffer)
    obs = torch.zeros(env.obs_buffer.shape, dtype=torch.float32, pin_memory=True)
    env._obs = obs.numpy()
    return obs


def policy_inputs(obs, o, info, dev):
    """The policy's inputs after a step: (observation + selection features, action mask, card-pick specs, hand
    context) on dev, and the hand context on the host. obs: obs_tensor of the envs."""
    return (torch.cat([obs.to(dev), torch.from_numpy(o["selection"]).to(dev)], 1),
            torch.from_numpy(info["action_mask"]).to(dev), torch.from_numpy(info["sel_spec"]).to(dev).long(),
            torch.from_numpy(info["hand_ctx"]).to(dev), info["hand_ctx"])


class Collector:
    def __init__(self, cfg, env, net, dev, plan, tally, run_dir):
        """plan: the Curriculum; tally: the Trackers; run_dir: where non-finite observations are dumped."""
        self.cfg, self.env, self.net, self.dev, self.plan, self.tr, self.run = cfg, env, net, dev, plan, tally, run_dir
        self.amp = cfg.bf16 and (dev.type == "cuda" or cfg.cpu_bf16)
        self.obs = obs_tensor(env, dev)
        self.records = None
        self.prev_round, self.prev_ante = np.zeros(env.n, np.int32), np.zeros(env.n, np.int32)
        self.win = bool(getattr(cfg, "win_head", False))   # OURS (docs/03 section 23): the win head's inputs
        self.won = np.zeros(env.n, bool)                    # each env's game is already won (past the ante-8 boss)

    def reset(self, state):
        """Start every env's first game; returns the first policy inputs."""
        self.o, self.info = self.env.reset()
        self.won[:] = False
        self.plan.after_reset()
        self.records = GameRecords(self.env, self.cfg.max_steps)
        self.inputs = self._inputs(self.o, self.info, state)
        return self.inputs

    @property
    def last_x(self):
        """The observations after the last rollout step (the value bootstrap)."""
        return self.inputs[0]

    def _check_obs(self, sel, state):
        """Stop on inf/NaN observation features, after dumping the games that show them (seed, combo, actions, picks,
        columns, values) to nonfinite_obs.jsonl. Columns past the observation's are the selection features `sel`.
        No checkpoint is saved, so the last ckpt.pt stays the resume point."""
        if np.isfinite(self.env.obs_buffer).all() and np.isfinite(sel).all():
            return
        buf = np.concatenate([self.env.obs_buffer, sel], 1)
        bad = ~np.isfinite(buf)
        rows = np.flatnonzero(bad.any(1))
        rec = {"update": state.update, "steps": state.steps, "envs": rows.tolist(),
               "cols": {int(i): np.flatnonzero(bad[i]).tolist() for i in rows},
               "vals": {int(i): [str(v) for v in buf[i][bad[i]]] for i in rows}}
        if self.records is not None:
            rec["games"] = {int(i): {**self.records.game(i), "combo": list(map(str, self.plan.combos.cur[i]))}
                            for i in rows}
        path = self.run / "nonfinite_obs.jsonl"
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        raise RuntimeError(f"non-finite observation features in the rollout after update {state.update}: env {int(rows[0])} columns "
                           f"{rec['cols'][int(rows[0])][:8]}" + (f" (and {len(rows) - 1} more envs)" if len(rows) > 1
                                                                  else "") + f"; the games are dumped to {path}")

    def _inputs(self, o, info, state):
        self._check_obs(o["selection"], state)
        return policy_inputs(self.obs, o, info, self.dev)

    def collect(self, buffer, state):
        """num_steps steps of every env into `buffer` (state: the RunState, read only); returns the rollout's counts."""
        cfg, env, model, tr, plan, records = self.cfg, self.env, self.net.model, self.tr, self.plan, self.records
        x, mask, spec_t, hctx_t, hctx_np = self.inputs
        o = self.o
        model.eval()
        roll = {"illegal": 0, "dead_ends": 0, "softlocks_avoided": 0, "games": 0, "blinds": 0, "post_win": 0,
                "timeouts": 0, "reorders_unneeded": 0}
        for t in range(cfg.num_steps):
            a, lp, v, pk, sp, pm, *w = model.act(x, mask, spec_t, hctx_t, hctx_np, amp=self.amp,
                                                 pick_fn=self.net.pick_roll, **({"win": True} if self.win else {}))
            if self.win:
                buffer.store_step(t, x, mask, a, lp, v, pk, sp, pm, w[0], ~self.won)
            else:
                buffer.store_step(t, x, mask, a, lp, v, pk, sp, pm)
            apk = torch.cat([a[:, None], pk], 1).cpu().numpy()
            a_np, pk_np = apk[:, 0], np.ascontiguousarray(apk[:, 1:], dtype=np.int32)
            records.step(a_np, pk_np)
            fresh = plan.fresh()
            tr.before_step(o, a_np, fresh)
            o, r, term, trunc, info = env.step(a_np, pk_np)
            done = term | trunc
            ok = ~info["illegal"]
            tr.after_step(r, info, ok, fresh)
            roll["illegal"] += int((~ok).sum())
            roll["post_win"] += int((self.prev_ante > 8).sum())
            roll["timeouts"] += int(trunc.sum())
            roll["dead_ends"] += int(info["dead_end"].sum())
            roll["softlocks_avoided"] += int(info["softlocks_avoided"].sum())
            roll["reorders_unneeded"] += int(info["reorder_unneeded"].sum())
            roll["blinds"] += int(np.maximum(0, info["round"] - self.prev_round).sum())
            self.prev_round, self.prev_ante = np.where(done, 0, info["round"]), np.where(done, 0, info["ante"])
            for i in np.flatnonzero(done):
                won, combo = bool(info["won"][i]), plan.combos.cur[i]
                start_ante = plan.game_over(i, won, info["ante"][i])
                tr.game_over(i, won, info, combo, start_ante, records, state.update)
                records.game_over(i, env.reset_seeds[i])
            roll["games"] += int(done.sum())
            if self.win:
                buffer.store_outcome(t, r, done, info["cleared"])
                self.won = (self.won | info["cleared"]) & ~done
            else:
                buffer.store_outcome(t, r, done)
            x, mask, spec_t, hctx_t, hctx_np = self.inputs = self._inputs(o, info, state)
        self.o, self.info = o, info
        return roll


class FastCollector(Collector):
    """OURS (Balatro model docs/03 section 10; config fast_rollout): Collector's rollout, the same bit for bit, with
    less waiting on the host.

    1. The non-finite check of the observations runs at the same point as Collector's (before the inputs reach the
       device, so before the policy reads them), split by rows over a few threads (numpy lets go of the GIL). If it
       finds anything, Collector._check_obs runs on the same buffers, so the dump and the error are the original's.
    2. The policy inputs reach the device without blocking: the observation buffer is already pinned; the other
       arrays go through pinned copies (torch's pinned-memory cache keeps each until its copy is done). The
       observation buffer is refilled only by the next env.step, which comes after that step's copy of the actions
       to the host (a sync), so the copy from it is finished by then.

    On the CPU only (1) applies. collect() is Collector.collect's, statement for statement."""

    CHECK_THREADS = 8

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        from concurrent.futures import ThreadPoolExecutor
        self._pool = ThreadPoolExecutor(max_workers=self.CHECK_THREADS)
        n = self.env.n
        cuts = np.linspace(0, n, self.CHECK_THREADS + 1).astype(int)
        self._parts = [slice(int(a), int(b)) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]

    def _inputs(self, o, info, state):
        buf, sel = self.env.obs_buffer, o["selection"]
        ok = all(self._pool.map(lambda s: bool(np.isfinite(buf[s]).all()), self._parts)) and bool(np.isfinite(sel).all())
        if not ok:
            self._check_obs(sel, state)
            raise RuntimeError(f"non-finite observation after update {state.update} (threaded check; "
                               f"Collector._check_obs found none)")
        dev = self.dev
        if dev.type != "cuda":
            return policy_inputs(self.obs, o, info, dev)

        def put(a):
            return torch.from_numpy(a).pin_memory().to(dev, non_blocking=True)

        return (torch.cat([self.obs.to(dev, non_blocking=True), put(sel)], 1),
                put(info["action_mask"]), put(info["sel_spec"]).long(), put(info["hand_ctx"]), info["hand_ctx"])
