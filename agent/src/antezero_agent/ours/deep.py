"""OURS (Balatro model, docs/03 section 94): a second level of the search inside a blind.

ours/shop_play.py plays every candidate on with the policy's first choices to the end of the blind. Where the blind may
still be lost, that says too little: the bot will search its next moves as well, and some moves are only good if what
follows is played well. There (`--deep`) the best candidates of the search are played on once more, in new worlds in
which every later decision of the blind is looked at by a small search:
  safe     the policy's choice in SAFE worlds; if none of them loses the blind, it is played
  screen   else its other ideas (a few draws) and the play most likely to beat the blind at once, in the same worlds
  confirm  the choice and the best two others in CONFIRM more; the best by all its worlds, held back by a prior
           (another move is worse on average: PRIOR), is played
On the last hand the guard `odds` decides, as in the bot. No decision sees its world's hidden cards: the small search
draws them again (`resample_from`: the simulator of 12-24 or later).

What a candidate is worth is then what the first level's worlds say (many, the policy plays on) plus how much more it
was worth in the worlds of the second level, where the same worlds are played on by both.
"""
from collections import Counter

import numpy as np
import torch

from ..env import ACTIONS, BalatroEnv
from ..models import hand_select as HS
from . import blind_search as BS
from . import last_hand as LH
from . import shop_play as SP
from .branch_gain import A_REORDER, canon, forced
from .ensemble_eval import Ensemble

_W = BS._W
SAFE, CONFIRM = 8, 16       # worlds of the small search
DRAWS, IDEAS = 16, 3        # the policy's draws there, and how many different ones are tried
PRIOR = (-0.03, 0.06)       # what another move is worth against the choice, before it is tried: mean, standard deviation
SPREAD, COUNT = 0.15, 4     # a world's noise in such a difference as if seen COUNT times before
LOT = 512                   # worlds played as one batch
STEPS = 40                  # decisions after which a world is judged where it is


def _take(o, at):
    return tuple(_take(x, at) for x in o) if isinstance(o, tuple) else o[at]


@torch.no_grad()
def picks(net, outs, inp, at, ops, greedy):
    """The card picks of the actions `ops` (n,), each in the state at[i] of the batch `inp` with the outputs `outs`."""
    _, _, spec, hctx, host = inp
    vi = net.sel_vmap[ops]
    lo, hi, el = spec[at].gather(1, vi.clamp(min=0)[:, None, None].expand(-1, 1, 3)).squeeze(1).unbind(1)
    hi = torch.where(vi >= 0, hi, torch.full_like(hi, -1))
    tgt = torch.where((vi >= 0) & (hi >= 0), net.sel_ht[vi.clamp(min=0)], -1)
    masker = HS.HandMasker(hctx[at], tgt, boss=True, ctx_host=host[at.numpy()])
    return Ensemble([net])._picks([_take(outs[:6], at)], vi, lo, hi, el, masker, greedy)[0].tolist()


def play_on(sources, acts, names, ks):
    """value[i, k]: acts[i] taken in the world (names[i], ks[k]) of the env sources[i], then the policy to the end of
    the blind (SP.leaves). The same source and name give the same worlds."""
    val, some = np.zeros((len(acts), len(ks))), max(1, LOT // len(ks))
    for i in range(0, len(acts), some):
        part = range(i, min(i + some, len(acts)))
        envs = BS._envs(len(part) * len(ks))
        for r, j in enumerate(part):
            for q, k in enumerate(ks):
                envs[r * len(ks) + q].resample_from(sources[j], f"{names[j]}x{k}")
        val[part.start:part.stop] = SP.leaves(envs[:len(part) * len(ks)], len(part), len(ks), [acts[j] for j in part])[0]
    return val


def shrunk(d):
    """The mean of the paired differences `d` (n,) from the choice, held back by PRIOR."""
    n, (mu, tau) = len(d), PRIOR
    var = (((d - d.mean()) ** 2).sum() + COUNT * SPREAD ** 2) / (n + COUNT) / n
    return (d.mean() / var + mu / tau ** 2) / (1 / var + 1 / tau ** 2)


@torch.no_grad()
def small(envs, name, n):
    """The small search at the decision of each of `envs` (inside a blind): [(op, picks)]. Envs in the same state get the
    same action. name: of its worlds and draws. n: a Counter."""
    net, cpu = _W["net"], torch.device("cpu")
    inp, row = SP.different(SP.batch_inputs(envs, cpu))
    first = {}
    for i, u in enumerate(row):
        first.setdefault(u, i)
    E = [envs[first[u]] for u in range(len(first))]
    with SP._fast():
        outs = net(inp[0], extra=True)
    p = net.action_dist(outs[0], outs[3], inp[1])[0].exp()
    best = p.argmax(1)
    acts = [(int(o), tuple(c)) for o, c in zip(best, picks(net, outs, inp, torch.arange(len(E)), best, True))]
    look = []
    for u, e in enumerate(E):
        m, hands = e.action_masks(), e.deck_stats()["hands_left"]
        if forced(m):
            continue
        if hands == 1:
            act = LH.guard(e, acts[u], "odds", f"{name}u{u}")[0]
            acts[u] = (act[0], tuple(act[1]))
        elif acts[u][0] not in SP.MOVES:
            look.append(u)
    n["deep_small"] += len(look)
    if not look:
        return [acts[u] for u in row]
    tag = lambda u: f"{name}u{u}"   # noqa: E731
    own = play_on([E[u] for u in look], [acts[u] for u in look], [tag(u) for u in look], range(SAFE))
    open_ = [(u, v) for u, v in zip(look, own) if (v == 0).any()]
    n["deep_open"] += len(open_)
    if not open_:
        return [acts[u] for u in row]
    us = [u for u, _ in open_]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(np.random.SeedSequence([94, *name.encode()]).generate_state(1, np.uint64)[0] % 2 ** 63))
        ops = torch.multinomial(p[us], DRAWS, True)
        at = torch.tensor(us).repeat_interleave(DRAWS)
        drawn = picks(net, outs, inp, at, ops.reshape(-1), False)
    tries = []   # (which of open_, action)
    for r, (u, _) in enumerate(open_):
        groups, seen = {}, {canon(*acts[u])}
        for o, c in zip(ops[r].tolist(), drawn[r * DRAWS:(r + 1) * DRAWS]):
            groups.setdefault(canon(o, c), Counter())[(o, tuple(c))] += 1
        for key in sorted((k for k in groups if k not in seen), key=lambda k: -sum(groups[k].values()))[:IDEAS]:
            seen.add(key)
            tries.append((r, groups[key].most_common(1)[0][0]))
        top, q = max(E[u]._core.clear_chances([], 32) or [((), 0.0)], key=lambda x: x[1])
        act = (LH.PLAY, tuple(list(top) + [-1] * (len(acts[u][1]) - len(top))))
        if q > 0 and canon(*act) not in seen:
            tries.append((r, act))
    if not tries:
        return [acts[u] for u in row]
    val = play_on([E[us[r]] for r, _ in tries], [a for _, a in tries], [tag(us[r]) for r, _ in tries], range(SAFE))
    n["deep_tries"] += len(tries)
    go = []   # (which of open_, its action, its values so far)
    for r, (_, v0) in enumerate(open_):
        mine = sorted(((val[i].mean() - v0.mean(), i) for i, (q, _) in enumerate(tries) if q == r), reverse=True)[:2]
        go += [(r, tries[i][1], val[i]) for d, i in mine if d > 0]
    if not go:
        return [acts[u] for u in row]
    left = sorted({r for r, _, _ in go})
    more = range(SAFE, SAFE + CONFIRM)
    val = play_on([E[us[r]] for r in left] + [E[us[r]] for r, _, _ in go], [acts[us[r]] for r in left] + [a for _, a, _ in go],
                  [tag(us[r]) for r in left] + [tag(us[r]) for r, _, _ in go], more)
    base = {r: np.concatenate([open_[r][1], val[i]]) for i, r in enumerate(left)}
    top = {}
    for (r, act, v), w in zip(go, val[len(left):]):
        x = shrunk(np.concatenate([v, w]) - base[r])
        if x > top.get(r, (0.0,))[0]:
            top[r] = (x, act)
    n["deep_other"] += len(top)
    for r, (_, act) in top.items():
        acts[us[r]] = act
    return [acts[u] for u in row]


def _pool(n):
    envs = _W.setdefault("deep", [])
    while len(envs) < n:
        envs.append(BalatroEnv(**_W["kw"]))
    return envs[:n]


@torch.no_grad()
def worth(source, cands, name, ks, n):
    """value[c, k]: cands[c] taken in the world (name, ks[k]) of the env `source`, then the small search to the end of the
    blind; as SP.leaves, which gives the value of the same worlds when the policy plays on."""
    C, K, net = len(cands), len(ks), _W["net"]
    envs, val = _pool(C * K), np.zeros(C * K)
    for j in range(C * K):
        envs[j].resample_from(source, f"{name}x{ks[j % K]}")
    live, at, acts = list(range(C * K)), [], {j: cands[j // K] for j in range(C * K)}
    for step in range(STEPS):
        if step:
            acts = dict(zip(live, small([envs[j] for j in live], f"{name}s{step}", n)))
        nxt = []
        for j in live:
            _, _, term, trunc, info = envs[j].step(acts[j])
            if info["won"]:
                val[j] = 1.0
            elif info["blinds"]:
                at.append(j)
            elif not (term or trunc):
                nxt.append(j)
        live = nxt
        if not live:
            break
    at += live
    if at:
        val[at] = SP.chances([envs[j] for j in at])
    return val.reshape(C, K)


def stages(text):
    """--deep "RISK WORLDS OTHERS": the least share of the worlds in which the blind is lost (by the better of the choice and
    the best other), the worlds of the second level, and how many others than the choice go there."""
    risk, k, others = text.split()
    return float(risk), int(k), int(others)


def halve(make, cands, salt, n, gain, plan, deep, source):
    """SP.halve, and the second level where it is called for: the index to take and the record. source: the env."""
    risk, K, others = deep
    left, seen, rec = list(range(1, len(cands))), 0, {}
    val = [[] for _ in cands]
    for i, (k, keep) in enumerate(plan):
        last = i + 1 == len(plan)
        v, ill = make(f"{'Q' if last else 'P'}{salt}" + (f"~{i}" if i and not last else ""), k, [cands[j] for j in (0, *left)])
        n["illegal_forced"] += ill
        n["worlds"] += v.size
        for j, w in zip((0, *left), v):
            val[j].append(w)
        seen += k
        if not i:
            rec["m1"] = [round(float(x), 4) for x in v.mean(1)]
        total = {j: float(sum(w.sum() for w in val[j]) - sum(w.sum() for w in val[0])) / seen for j in left}
        order = sorted(left, key=lambda j: -total[j])
        if last:
            c = int(np.argmax(v[1:].mean(1))) + 1
            d = v[c] - v[0]
            mu, se = float(d.mean()), float(d.std(ddof=1)) / k ** 0.5
            n["out_confirmed"] += 1
            rec.update(c=left[c - 1], v0=round(float(v[0].mean()), 4), d2=round(mu, 5), se2=round(se, 5))
            pick = left[c - 1] if mu > gain and mu > _W["a"].z * se else 0
            break
        rec["c"] = order[0]
        left = [j for j in order[:keep] if total[j] > 0]
        if not left:
            pick = 0
            break
    rec["first"] = pick
    lost = {j: float(np.mean(np.concatenate(val[j]) == 0)) for j in range(len(cands))}
    # (every candidate has its first worlds; those that went on have more)
    far = sorted(range(1, len(cands)), key=lambda j: (-len(val[j]), -(np.concatenate(val[j]).mean() - np.concatenate(val[0])[:sum(map(len, val[j]))].mean())))
    go = [0, *far[:others]]
    rec["lost"] = round(min(lost[0], lost[pick]), 4)
    if rec["lost"] < risk or len(go) < 2 or source.deck_stats()["hands_left"] < 2:
        return pick, rec
    n["deep"] += 1
    name = f"R{salt}"
    v = worth(source, [cands[j] for j in go], name, range(K), n)
    g = play_on([source] * len(go), [cands[j] for j in go], [name] * len(go), range(K))
    # the first level's difference from the choice over all worlds both had, and the second level's correction in paired worlds
    base = np.concatenate(val[0])
    one = [np.concatenate([*val[j]]) - base[:sum(map(len, val[j]))] for j in go]
    one = [np.concatenate([o, x - g[0]]) for o, x in zip(one, g)]
    two = (v - g) - (v - g)[0]
    est = [float(o.mean() + t.mean()) for o, t in zip(one, two)]
    err = [float((o.var(ddof=1) / len(o) + t.var(ddof=1) / K) ** 0.5) + 1e-6 for o, t in zip(one, two)]
    held = [0.0] + [(x / e ** 2 + PRIOR[0] / PRIOR[1] ** 2) / (1 / e ** 2 + 1 / PRIOR[1] ** 2) for x, e in zip(est[1:], err[1:])]   # (as `shrunk`)
    best = int(np.argmax(held))
    rec["deep"] = {"go": go, "est": [round(x, 5) for x in est], "err": [round(x, 5) for x in err], "one": [round(float(o.mean()), 5) for o in one],
                   "own": [round(float(g[0].mean()), 4), round(float(v[0].mean()), 4)], "beat": [round(float((g[0] > 0).mean()), 3), round(float((v[0] > 0).mean()), 3)]}
    return (go[best] if held[best] > gain else 0), rec
