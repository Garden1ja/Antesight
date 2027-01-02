"""Time-limited lookahead for the AnteZero client, with a separate worker pool for simulation."""
from __future__ import annotations

import math
import time
from concurrent.futures import wait
from statistics import fmean, stdev

LIMITS = {"light": 5.0, "medium": 20.0}
WINDOWS = {"light": (4, 8, 12), "medium": (6, 12, 18, 30, 48)}
WIDTH = {"light": 4, "medium": 8}


def rank(samples, active, risky):
    """Use paired differences. An uncertain lead does not displace the original action."""
    order = []
    for candidate in active[1:]:
        d = samples[candidate]
        error = stdev(d) / math.sqrt(len(d))
        gain = fmean(d)
        threshold = max(0.0001, error * (1.55 if risky[candidate] else 0.85))
        order.append((gain - threshold, gain + error, -candidate))
    best = max(order)
    pick = -best[2] if best[0] > 0 else 0
    # Keep the most promising alternatives, including one tied candidate on the first pass.
    order.sort(key=lambda item: (-item[1], -item[0], -item[2]))
    keep = [0]
    if pick:
        keep.append(pick)
    for _, upper, neg in order:
        if len(keep) >= 1 + (len(order) + 1) // 2:
            break
        if -neg != pick and upper >= 0:
            keep.append(-neg)
    return pick, keep


def race(level, actions, risky, get_values, end):
    if level not in LIMITS or not actions or len(actions) != len(risky):
        raise ValueError("invalid timed search")
    active = list(range(len(actions)))
    logs, sums, pick = [], [[] for _ in actions], 0
    for stage, count in enumerate(WINDOWS[level]):
        if len(active) < 2:
            break
        if time.monotonic() >= end:
            return pick, logs, "limit"
        block = get_values(stage, count, [actions[i] for i in active], end)
        if block is None or time.monotonic() >= end:
            return pick, logs, "limit"
        values, invalid = block
        if invalid or len(values) != len(active) or any(len(row) != count for row in values):
            return pick, logs, "invalid"
        if not all(math.isfinite(float(v)) and 0 <= v <= 1 for row in values for v in row):
            return pick, logs, "invalid"
        for idx, arr in zip(active[1:], values[1:]):
            sums[idx].extend(float(a) - float(b) for a, b in zip(arr, values[0]))
        new_pick, keep = rank(sums, active, risky)
        if time.monotonic() >= end:
            return pick, logs, "limit"
        logs.append({"count": count, "actions": active, "pick": new_pick})
        active, pick = keep, new_pick
    return pick, logs, "done"


def candidates(pilot, original, salt, level):
    """Form proposals from visible policy inputs, including different card subsets."""
    import torch
    from . import shop_play as sp
    from ..env import ACTIONS
    inp = pilot.inputs()
    inside = bool(inp[1][0, sp.PLAY] or inp[1][0, sp.DISCARD])
    vote = sp._W["vote"]
    outs, probs = sp.look(vote, inp)
    ops = [k for k in probs.argsort(descending=True, stable=True).tolist()
           if bool(inp[1][0, k]) and k not in sp.MOVES and probs[k] > 0]
    if not ops or original[0] in sp.MOVES:
        return []
    proposals = sp.with_picks(vote, inp, outs, ops[:WIDTH[level]])
    width = len(proposals[0][1])
    if len(original[1]) > width:
        return []
    base = (original[0], tuple(original[1]) + (-1,) * (width - len(original[1])))
    if inside:
        ops = [a for a in ops if a in (sp.PLAY, sp.DISCARD)]
        if ops:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(salt % (1 << 63))
                proposals.extend(sp.with_picks(vote, inp, outs, ops * WIDTH[level], greedy=False))
    else:
        # Leaving the shop is a useful control even when the network ranks it low.
        if "END_SHOP" in ACTIONS:
            leave = ACTIONS.index("END_SHOP")
            if bool(inp[1][0, leave]):
                proposals.insert(0, (leave, (-1,) * width))
    actions = [base]
    used = {sp.canon(*base)}
    for proposal in proposals:
        key = sp.canon(*proposal)
        if key not in used:
            used.add(key)
            actions.append(proposal)
            if len(actions) == WIDTH[level]:
                break
    return actions


def dispatch(team, loaded, salt, stage, count, choices, end):
    """Late workers cannot vote, start a new batch or update the live game."""
    from . import shop_play as sp
    outstanding = getattr(team, "_timed_pending", ())
    if outstanding:
        # Let an earlier batch drain within this decision's own budget. Discard its scores.
        waiting = [f for f in outstanding if not f.done()]
        if waiting and wait(waiting, timeout=max(0., end - time.monotonic()))[1]:
            return None
        for future in outstanding:
            if not future.cancelled():
                future.result()
        team._timed_pending = []
    group = []
    lanes = min(team.procs, count)
    name = f"az{salt}r{stage}"
    try:
        for lane in range(lanes):
            if time.monotonic() >= end:
                return None
            task = (loaded, name, list(range(lane, count, lanes)), choices)
            group.append(team.pool.submit(sp._worker_worlds, task))
        _, pending = wait(group, timeout=max(0., end - time.monotonic()))
        if pending or time.monotonic() >= end:
            return None
        values = [[] for _ in choices]
        invalid = 0
        for future in group:
            part, bad = future.result()
            invalid += bad
            for dest, row in zip(values, part, strict=True):
                dest.extend(row)
        return values, invalid
    finally:
        for future in group:
            future.cancel()
        team._timed_pending = [f for f in group if not f.done()]


def select(pilot, action, picks, started):
    from ..env import ACTIONS
    level = pilot.search
    end = started + LIMITS[level] - 0.10
    base = (action, picks)
    if pilot.workers is None or time.monotonic() >= end:
        return base, None
    salt = pilot.salt + pilot.decided
    options = candidates(pilot, base, salt, level)
    if len(options) < 2 or time.monotonic() >= end:
        return base, None
    team = pilot.workers.timed_team()
    if team is None:
        return base, None
    ops = [ACTIONS[a] for a, _ in options]
    risky = [name.startswith(("SELL_", "BUY_", "REROLL")) for name in ops]
    def evaluate(stage, count, active, deadline):
        return dispatch(team, pilot.loaded, salt, stage, count, active, deadline)
    index, stages, reason = race(level, options, risky, evaluate, end)
    rec = dict(ops=ops, take=index, stages=stages, reason=reason, timed=level,
               secs=round(time.monotonic() - started, 4))
    pilot.looked = rec
    pilot.search_n["timed_decisions"] += 1
    pilot.search_n["timed_changes"] += int(index != 0)
    pilot.search_n["timed_limit"] += int(reason == "limit")
    verb, slots = options[index]
    return ((verb, [x for x in slots if x >= 0]), rec) if index else (base, None)

