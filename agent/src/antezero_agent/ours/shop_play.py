"""OURS (Balatro model docs/03 section 55): the bot with a search OUTSIDE the blinds (shops, packs, the choice of a
blind) on top of the search inside a blind (ours/blind_play.py).

At a decision outside a blind that is not forced and whose choice does not move jokers, the candidates are the
policy's choice and its likeliest other actions (chance at least --pmin, at most --alts, none that moves jokers;
the card picks are the likeliest given the action). A world is the game with everything the player cannot see drawn
again (`dbg_resample`, names from a stream of their own). A candidate is taken in it, then the first voting network
plays greedily (guard `short` on a last hand) until a blind is beaten, where the win head (ours/win_leaf.py) gives
the chance to win the run from there; a run won on the way counts 1, a run lost 0.
  screen   all candidates in the same --k1 worlds; the challenger is the other action with the highest mean.
  confirm  a challenger above the choice there: both in --k2 fresh worlds. It is taken if its mean is higher by more
           than --gain and by more than --z standard errors of the paired difference.

--inner 2 searches inside a blind the same way (instead of blind_play's search, which counts beaten blinds): decisions
with two or more hands left whose choice does not move jokers; candidates are the choice, the --alts-in actions the
policy draws most often (--draws draws, a share of --pmin at least), the play most likely to beat the blind at once and
the discard after which one play most often beats it. --rich N (docs/03 section 64): where plays beat the blind for
certain, all of them (N at most) are first tried in one world, and the one after which the win head likes the game best
and the one with the most money (a consumable counts as $3) are candidates in place of the former, on the last hand too;
and so is the discard that pays most at once, if one does.

--use 1 (docs/03 section 79): every consumable in hand that can be used is a candidate too, on the cards the policy finds
likeliest: it uses them too late, and the win head is right about that (section 76).

--order 1 (docs/03 section 82): where the choice is a play, putting the jokers in the order in which it scores most is a
candidate too, and in the best order that changes nothing but the score, if that is another one.

--add verbs,most,plan (docs/03 sections 88 and 91): inside a blind, plays the policy may never think of are candidates too:
  verbs    its likeliest cards for every legal kind of play
  most     where no play beats the blind at once, the one that scores most now, with as few cards as that takes; the same
           with cards on top that the policy would rather be rid of, while they cost nothing; the policy's own cards for it
  plan     where two plays in hand beat the blind together, both of them (the pair with the fewest cards)
--pmin-in, --halving-in: --pmin and --halving inside the blinds, where they differ.

--more VERB,VERB (docs/03 section 80): outside the blinds every legal action with one of these verbs (SELECT_BLIND,
SKIP_BLIND, REROLL, OPEN, ...) is a candidate too, however unlikely the policy finds it.

--again "0 10 25" (docs/03 section 125): REROLL is a candidate a few times more, as the start of a search through the shops:
in its worlds, where the policy would leave this shop, it rerolls once more while so many dollars stay. Best in --danger's
options, for a run that is weak and has money.

--halving "16:4 32:2 96:2" (docs/03 section 83): in place of screen and confirm, 16 worlds for all candidates, 32 new ones
for the choice and the 4 best others so far, ..., and the last 96 decide alone: as good at a quarter to a third less work.

--settle "SLACK KAPPA Z FLOOR WORLDS,WORLDS [ERRORS,POINTS]" (docs/03 section 97; with --halving): no world is thrown away: every stage's
count for the decision. An action goes on while its mean over the choice's plus SLACK standard errors is above 0. It is
taken where its mean difference, less KAPPA times its squared standard error (both in points: a small difference that is
mostly noise is worth less than it says), is the highest and above 0. Where the two best are closer than Z standard errors
of their difference after the last stage, and that error is above FLOOR points, they are played in WORLDS more, and so on.
ERRORS,POINTS (docs/03 section 151): the policy's own choice is left only for what is better by so many errors and points.

--sell "SWAPS MARGIN" (docs/03 sections 95 and 99), outside the blinds: selling each joker is compared too, and so are the
SWAPS likeliest pairs of a sale and the thing to buy or pick that it makes room or money for, as one candidate of two steps; if
it is taken the second step follows without a search. The head overrates sales a little where the next blind is beaten: one is
taken only where it raises the odds by the share MARGIN.

--far "KA MOST KB W1,W2,W3" (docs/03 section 104), outside the blinds: the next beaten blind is too near to tell what a joker is
worth, so what the search took is asked again. All candidates in KA worlds that go on until 3 blinds are beaten; the choice, what
the search took and the best others by the mean of the three chances there, MOST at most, in KB new worlds until as many blinds are
beaten as there are weights W. What counts is the sum of the chances after each of them, times its weight. KA 0: no first round,
the choice, what the search took, its best other and then the best of its first round (docs/03 section 143). KB "256:3,256:2,512":
256 worlds for all of them, 256 more for the choice and the 3 best others, 512 more for it and the 2 best; all worlds count.
With ~3 behind them who is clearly worse than the best so far, by 3 errors of the difference, does not go on, and nobody if all are.
A fifth part "S,T": in the place of --sell's margin a sale has S v (1 - v) added, a sale with something for it T v (1 - v), v
being the choice's chance after one blind.
--far-in, inside the blinds: the same, written the same way (docs/03 section 151), for what --halving-in or --last's stages took
where the plan (--plan) has no say. For --danger's and --last's options: "far-in=0 4 256:3,256:2,512~3 0,0,1".

--last "N STAGES" (docs/03 section 102): on the last hand of a blind that no play in hand beats for certain, compare as inside a
blind otherwise, in STAGES of its own (worlds are short there, and all or nothing), with the N discards after which one play most
often beats it as candidates too. The rule of ours/last_hand.py then acts only where no world was won. With ;OPTION=VALUE behind
the stages (as for --danger) these options take the place of the others there.

--judge J.pt (docs/03 section 83): a network of its own (ours/judge.py) says the chance to win where a world ends.

--lift "A B C D" (docs/03 section 99): the head's chance p is the policy's that plays on by itself; what counts is the chance
when the rest is searched too, logit g = A + B logit p + (8 - ante) (C + D logit p), fitted on games that the search played.
A fifth number E adds E min(dollars, 25) / 10 (section 118): the search makes more of its money than the policy does.
The numbers of --sure are then in these chances.
--bend FILE.npz (section 119): and w . (readout - m) / s more in logit g, from the readout that the win head sees: what the head,
which knows the policy's games only, does not know about how runs end that are searched on; fitted on games that the search played.
--saves "OUT IN0 IN1 ...": the policy that plays a world out loses the blind more often than the search that will really go on;
of the worlds it loses, only this share counts as lost: OUT for an action outside the blinds, INh for one inside that leaves h
hands (the last number: as many or more), measured on games that the search played.

--deep "0.03 48 2" (docs/03 section 94): a second level inside a blind that may be lost, in which the worlds' later moves are
searched too (ours/deep.py).

--sure X (docs/03 section 70): before all that, the policy's choice alone is tried in SURE_WORLDS worlds of their own. Where
its mean is X or more the run is as good as won, and the choice is played without a search. X,Y,Z: inside the blinds, in
shops and elsewhere.

--danger "X;OPTION=VALUE;..." (docs/03 section 107): where that mean is below X the run is in danger. Most of what a search gains
is gained there and little of its time goes there, so these options take the place of the others for the decision, such as
"0.95;halving_in=64:6 128:3 192:2;settle=1 0.18 2 0.05 384,768". Several levels can be given, with a | between them: the one
with the least chance that is above the mean counts, alone. The last hand of a blind keeps its own options (--last).

--every N (docs/03 section 107): inside a blind compare all cards that can be played and all that can be discarded (N of each
drawn at random where there are more): hundreds of candidates, for --danger.

--aims N (docs/03 section 109): and all cards that a consumable in hand can be used on.

--second "CHANCE MOST STAGES;VERB,VERB;PART,PART" (docs/03 section 150): where the policy's own choice wins with less than CHANCE, what the
search took is asked again, in STAGES like --last's with worlds of their own, against what no other option compares: inside a blind
every set of cards (MOST a consumable) that a consumable in hand can be used on, and the jokers in the order in which the play that
was taken beats the blind likeliest or scores most, together with that play; outside the blinds, where a consumable was taken that is
used on cards, every other set of them, and the legal actions with one of the VERBs. A play's cards are then put in the order in
which they beat the blind likeliest, or score most where no order does: that costs nothing and needs no worlds. PART: aim (the
other cards), order (of the jokers), tidy (a play's cards), or none; without the word all three.

--follow odds (docs/03 section 109): in the worlds, too, the rule `odds` of ours/last_hand.py chooses on the last hand of a blind
where no play is certain to beat it, in place of the rule `short`: what will really be done there is a search.

--plan "600 12 36 0.003 3 3 0 0.997;0:32 64:128 16:512 8:4000" (docs/03 section 113), inside the blinds: the simulator's plan of
the blind says how likely each candidate is to lead to a beaten blind when it is played on well, and the worlds only what the run is
worth then (ours/plan.py).

--plan-out "300 24 30 0.6 1.1" (docs/03 section 115), outside the blinds: how likely a world beats the blind it enters is what the plan
says of that blind before a hand is seen, not whether the policy beat it there (ours/plan.py).

--points FILE (one random decision per stratum of a game: section 49's, or those of --collect, inside the blinds) does
the same at recorded decisions and measures every challenger in --full worlds played to the end of the run: how much of
the difference the leaves show is real (--read-points).

    python -m antezero_agent.ours.shop_play CKPT --head H.pt --decks b_blue --games 64 --k0 923000 --out FILE
    python -m antezero_agent.ours.shop_play CKPT --collect --games 3000 --k0 935000 --out points.json
    python -m antezero_agent.ours.shop_play CKPT --head H.pt --points points.json --part 0 --parts 8 --out FILE
    python -m antezero_agent.ours.shop_play --read FILE [FILE ...] --base BASEFILE [BASEFILE ...]
    python -m antezero_agent.ours.shop_play --read-points FILE [FILE ...]
"""
import argparse
import contextlib
import ctypes
import errno
import functools
import glob
import hashlib
import itertools
import json
import math
import multiprocessing as mp
import multiprocessing.connection
import os
import pickle
import random
import shutil
import signal
import threading
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ..env import ACTIONS, SEL_VERBS, BalatroEnv, StartPool, _split, env_kwargs
from ..models import hand_select as HS
from . import blind_play as BP
from . import blind_search as BS
from . import joker_order as JO
from . import last_hand as LH
from . import shift as SH
from . import dev_eval as DE
from . import win_leaf as WL
from .branch_gain import A_REORDER, canon, forced, stratum
from .branch_labels import _script_lines, _single_inputs
from .ensemble_eval import Ensemble
from .int8 import engine, int8
from .last_hand import DISCARD, PLAY, best_discard, guard
from .search_play import batch_inputs

_W = BS._W
MOVES = frozenset(i for i, a in enumerate(ACTIONS) if a.startswith("JOKER_") or a == "REORDER_JOKERS")
LEAF_STEPS, END_STEPS = 150, 1500   # a world still going then is judged where it is
AT_ONCE = 256                       # worlds x candidates played as one batch
PART = 24                           # so many of them at least are worth a helper (--helpers)
ADD = ("verbs", "most", "plan")     # what --add can name
AS_MUCH = 0.999                     # a play scores as much as another from this share of it on
BIG_HAND, PAIRED = 10, 150          # --add scores every play of a hand of at most so many cards; the best plays tried in pairs
FAR_FIRST = 3                       # blinds of --far's first round
SURE_WORLDS = 16                    # of the policy's choice alone, for --sure
GIFTS = 120                         # discards tried for what they pay at once
KIND = {0: "blind", 1: "shop", 2: "other"}
A_END_SHOP, A_REROLL = ACTIONS.index("END_SHOP"), ACTIONS.index("REROLL")


def add_head(net, head, ckpt):
    """Gives the worlds' network, the first of `ckpt`, the win head fitted on it (run/ckpts/file must be the same)."""
    name = lambda p: DE.several(p)[0].replace("\\", "/").split("/")[-3:]   # noqa: E731
    meta = WL.attach(net, head, torch.device("cpu"))
    if name(meta["checkpoint"]) != name(ckpt):
        raise SystemExit(f"the win head was fitted on {meta['checkpoint']}, the worlds' network is another")


def add_judge(a, fast):
    """--judge: that network says the chances in place of the worlds' network with its win head."""
    if getattr(a, "judge", ""):
        from .judge import load   # (which needs this module)
        _W["judge"] = load(a.judge)
        _W["judge"].net = fast(_W["judge"].net)


def add_also(a, fast, worlds):
    """--also: a second network with a win head of its own, whose chances are averaged with the first's (docs/03 section 99);
    or with heads on the readouts of both networks, whose mean stands alone (section 100)."""
    _W.pop("also", None)
    _W.pop("joint", None)
    if getattr(a, "also", ""):
        ckpt, *heads = a.also.split("+")
        net = DE.member(ckpt, DE.run_config(ckpt), torch.device("cpu"))
        joint = [h for h in (WL.Joint.load(p) for p in heads) if h]
        if not joint:
            add_head(net, *heads, ckpt)
        elif len(joint) < len(heads) or any(h.nets != [Path(c.split("+")[0]).parts[-3] for c in (worlds, ckpt)] for h in joint):
            raise SystemExit(f"--also: the heads {heads} are for other networks")
        elif getattr(a, "small", ""):
            raise SystemExit("--also: heads on both networks' readouts do not go with --small")
        else:
            net.w = WL.new_head(net.d).eval()   # (only so that the forward hands out the readout)
            _W["joint"] = joint
        _W["also"] = fast(net)


def owning(how, small):
    """--own's head and share."""
    x = how.split()
    if len(x) != 2 or not small:
        raise SystemExit('--own takes "HEAD.pt SHARE" and goes with --small')
    return x[0], float(x[1])


def add_bend(a):
    """--bend: the readout's mean and spread, and the numbers that times it are added to logit p (so that --lift makes them w)."""
    _W.pop("bend", None)
    _W.pop("both", None)
    if getattr(a, "bend", ""):
        if not getattr(a, "lift", "") or getattr(a, "also", "") or getattr(a, "judge", ""):
            raise SystemExit("--bend goes with --lift, and neither with --also nor with --judge")
        z = np.load(a.bend)
        _W["bend"] = tuple(torch.from_numpy(np.asarray(v, np.float64)) for v in (z["m"], z["s"], z["w"] / lifting(a.lift)[1]))
        _W["both"] = "feats" in z and len(z["feats"]) > 1   # (section 126: --small's readout stands behind the first network's)
        if _W["both"] and not getattr(a, "small", ""):
            raise SystemExit("--bend: these numbers go with --small")


def _init(ckpt, head, a):
    LH.STAGES = LH.stages(getattr(a, "stages", ""))
    BS._init(ckpt, a.random_net, a)
    if know := getattr(a, "know", 0):   # (the game and its worlds: the worlds are made with the same options)
        _W["kw"] = {**_W["kw"], "know_jokers": know}
        _W["scratch"] = BalatroEnv(**_W["kw"])
    model = _W["model"]
    net = model.m[0] if isinstance(model, Ensemble) else model
    if head:
        add_head(net, head, ckpt)
    else:
        torch.manual_seed(1)
        net.w = WL.new_head(net.d).eval()
    fast = int8 if a.int8 else lambda m: m   # noqa: E731
    if getattr(a, "small", ""):   # the smaller network plays the worlds; the one with the win head judges where they end
        _W["judge"] = fast(net)
        if getattr(a, "small_from", 1) > 1:   # (before that ante the first network plays them too)
            _W["early"] = _W["judge"]
        net = DE.member(a.small, DE.run_config(ckpt), torch.device("cpu"))
        net.w = WL.new_head(net.d).eval()   # (only so that the forward hands out the readout)
    _W.pop("own", None)
    if getattr(a, "own", ""):
        head, _W["own"] = owning(a.own, getattr(a, "small", ""))
        add_head(net, head, a.small)
    add_judge(a, fast)
    add_also(a, fast, ckpt)
    add_retry(a, fast, ckpt)
    add_bend(a)
    _W.update(net=fast(net), vote=model if isinstance(model, Ensemble) else Ensemble([model]))
    _W.pop("voters", None)
    if getattr(a, "voter", ""):
        new = Ensemble([DE.member(a.voter, DE.run_config(ckpt), torch.device("cpu"))])
        _W["voters"] = (_W["vote"] if getattr(a, "voter_where", "all") == "in" else new, new)   # (outside the blinds, inside)
    _W["helpers"] = None
    if n := getattr(a, "helpers", 0):
        _W["helpers"] = Helpers(n)
        os.environ["RAYON_NUM_THREADS"] = str(n)   # (the tables of the simulator's plan are made side by side here)


def _fast():
    """bfloat16 inference in the worlds (--bf16: about the same choices, quicker on CPUs with AMX)."""
    return torch.autocast("cpu", torch.bfloat16) if _W["a"].bf16 else contextlib.nullcontext()


def _rows(o, n):
    return tuple(_rows(x, n) for x in o) if isinstance(o, tuple) else o.expand(n, *o.shape[1:])


@torch.no_grad()
def look(vote, inp):
    """Every voting network's outputs at one decision and the chance of every action (A,)."""
    outs, p = [], 0.0
    for m in vote.m:
        out = m(inp[0], extra=True)
        p = p + m.action_dist(out[0], out[3], inp[1])[0].exp()
        outs.append(out)
    return outs, (p / len(vote.m))[0]


@torch.no_grad()
def with_picks(vote, inp, outs, ops, greedy=True):
    """[(op, picks)]: the actions `ops` at that decision with their card picks (the likeliest, or drawn)."""
    _, _, spec_t, hctx_t, hctx_np = inp
    n, m0 = len(ops), vote.m[0]
    vi = m0.sel_vmap[torch.tensor(ops)]
    lo, hi, el = spec_t.expand(n, -1, -1).gather(1, vi.clamp(min=0)[:, None, None].expand(-1, 1, 3)).squeeze(1).unbind(1)
    hi = torch.where(vi >= 0, hi, torch.full_like(hi, -1))
    tgt = torch.where((vi >= 0) & (hi >= 0), m0.sel_ht[vi.clamp(min=0)], -1)
    masker = HS.HandMasker(hctx_t.expand(n, *hctx_t.shape[1:]), tgt, boss=True, ctx_host=np.repeat(hctx_np, n, 0))
    pk, _ = vote._picks([_rows(o[:6], n) for o in outs], vi, lo, hi, el, masker, greedy)
    return [(o, tuple(int(c) for c in row)) for o, row in zip(ops, pk.tolist())]


def verbs(a):
    """The verbs of --more."""
    return tuple(v for v in getattr(a, "more", "").split(",") if v)


def top_actions(vote, inp, alts, pmin, more=()):
    """[(chance, (op, picks))] at one decision: the policy's choice, then its `alts` likeliest other actions of
    chance >= pmin that do not move jokers, then every other legal action whose verb is in `more`."""
    outs, p = look(vote, inp)
    order = torch.sort(p, descending=True, stable=True)[1].tolist()
    ops = [int(p.argmax())]
    ops += [o for o in order if o != ops[0] and float(p[o]) >= pmin and o not in MOVES][:alts]
    if more:
        ops += [o for o, ok in enumerate(inp[1][0].tolist()) if ok and o not in ops and ACTIONS[o].rstrip("0123456789").rstrip("_") in more]
    return [(float(p[o]), act) for o, act in zip(ops, with_picks(vote, inp, outs, ops))]


@functools.lru_cache
def selling(how):
    """--sell's numbers: how many swaps are compared, and by how much a sale has to raise the odds."""
    x = how.split()
    if len(x) != 2 or int(x[0]) < 0:
        raise SystemExit('--sell takes "SWAPS MARGIN"')
    return int(x[0]), float(x[1])


def sales(env, vote, inp, have, swaps):
    """--sell, outside the blinds: [(chance, (op, picks))] of every joker that can be sold (verbs in `have` left out), and
    [(chance, (op, picks, (op, picks)))], the `swaps` things that the policy would likeliest buy or pick of those which
    only the sale of a joker makes room or money for: both steps at once."""
    m = env.action_masks()
    ops = [int(o) for o in np.flatnonzero(m) if ACTIONS[o].startswith("SELL_JOKER")]
    if not ops:
        return [], []
    outs, p = look(vote, inp)
    acts, two = dict(zip(ops, with_picks(vote, inp, outs, ops))), []
    peek = _W.setdefault("peek", BalatroEnv(**_W["kw"]))
    for o in ops if swaps else ():
        peek.resample_from(env, "peek")   # (what the player sees stays as it is)
        _, _, term, trunc, info = peek.step(acts[o])
        if info["illegal"] or term or trunc:
            continue
        new = [int(x) for x in np.flatnonzero(peek.action_masks() & ~m) if ACTIONS[x].startswith(("BUY", "PICK"))]
        if new:
            then = _single_inputs(peek, torch.device("cpu"))
            outs2, p2 = look(vote, then)
            two += [(float(p2[a[0]]), (*acts[o], a)) for a in with_picks(vote, then, outs2, new)]
    return [(float(p[o]), acts[o]) for o in ops if o not in have], sorted(two, key=lambda x: -x[0])[:swaps]


def unseen(env, tag):
    """env's game with everything the player cannot see drawn again (`tag`): what a decision may look at. Before, the plan's
    table took the game's own next random numbers for what jokers and cards do by chance (docs/03 section 149)."""
    e = _W.setdefault("unseen", BalatroEnv(**_W["kw"]))
    e.resample_from(env, tag)
    for k in ("holds", "shifted"):
        if hasattr(env, k):
            setattr(e, k, getattr(env, k))
    return e


class Loaded(tuple):
    """What the worlds of a decision start from in the in-game bot, whose env is loaded from the game's state dump and has no script:
    in the place of `base` below. (state, steamodded, reordered, last): what BalatroEnv.load_state takes, and the same with the action
    of the run's last hand (None: not known), whose score a dump does not hold and the policy sees."""


def told(env, prev):
    """(base, n_lines, re) of the decision env is at, `prev` its last action: what `worlds`, `scripted` and `mender` start from."""
    if (loaded := getattr(env, "loaded", None)) is not None:
        return Loaded(loaded), 0, ""
    header, lines = _script_lines(env.script())
    return "\n".join([header, *lines]) + "\n", len(lines), "dbg_reordered\n" if prev == A_REORDER else ""


def source(base):
    """An env with the game that `base` (Loaded) says."""
    if _W.get("loaded") != base:
        *now, last = base
        if last is None or _W.get("last") != last:   # (an env goes on with the last hand it knows)
            _W["source"] = BalatroEnv(**_W["kw"])
            if last is not None:
                *before, act = last
                _W["source"].load_state(*before)
                _W["source"].step(act)
        _W["source"].load_state(*now)
        _W.update(loaded=base, last=last)
    return _W["source"]


def copied(env, tag, n):
    """n copies of env's game in its world `tag` (everything the player cannot see drawn again)."""
    envs = BS._envs(n)
    for e in envs:
        e.resample_from(env, tag)
    return envs


def scripted(base, n_lines, re, tag, n):
    """As `copied`, from the game's script (as `worlds`)."""
    if isinstance(base, Loaded):
        return copied(source(base), tag, n)
    pool, envs = StartPool(), BS._envs(n)
    pid = pool.add(base + f"dbg_resample {tag}\n" + re, n_lines + 1 + bool(re))
    if pid < 0:
        raise RuntimeError(f"the start script did not load: {pool.error()}")
    for e in envs:
        e.set_start(pool, pid, reseed=False)
        e.reset(seed=0)
    return envs


def paid(envs, acts):
    """The money after each of `acts` (a consumable counts as $3; -inf: illegal), one in each of `envs`."""
    out = np.full(len(acts), -np.inf)
    for j, (e, act) in enumerate(zip(envs, acts)):
        if not e.step(act)[4]["illegal"]:
            ds = e.deck_stats()
            out[j] = ds["dollars"] + 3 * ds["n_consumables"]
    return out


def scored(env, n):
    """(the chips the blind still needs, [(score, cards)] of every legal play of the n cards in hand, in the hand's order,
    the highest first; fewer cards first where they score the same); (None, []) while something that scores is face down."""
    need, table = None, []
    for k in range(1, 6):
        for cards in itertools.combinations(range(n), k):
            res = env._core.last_hand_clear(list(cards))
            if res is None:
                return None, []
            need = res[0]
            if res[1] is not None:   # (None: not a legal play)
                table.append((res[1][0], cards))
    return need, sorted(table, key=lambda x: (-x[0], len(x[1])))


def added(env, vote, inp, outs, add):
    """--add's candidates inside a blind (see the module docstring): [(what, op, cards)]."""
    m, ds, out = env.action_masks(), env.deck_stats(), []
    cut = lambda cards: [int(c) for c in cards if c >= 0]   # noqa: E731
    ops = [o for o in np.flatnonzero(m).tolist() if ACTIONS[o].startswith("PLAY")]
    verbs = [(o, cut(c)) for o, c in with_picks(vote, inp, outs, ops)] if ops else []
    if "verbs" in add:
        out += [("verbs", o, c) for o, c in verbs]
    n = int(ds["n_hand"])
    if not ops or n > BIG_HAND or not {"most", "plan"} & set(add):
        return out
    need, table = scored(env, n)
    if not table or table[0][0] >= need:   # (a play that beats the blind at once is a candidate anyway)
        return out
    if "most" in add:
        top, score = table[0][0], {cards: s for s, cards in table}
        same = lambda cards: score.get(tuple(sorted(cards)), 0.0) >= AS_MUCH * top   # noqa: E731
        core = min((c for s, c in table if s >= AS_MUCH * top), key=len)
        rank = ds["cards"][ds["n_deck"]:ds["n_deck"] + n, 0]
        rid = cut(with_picks(vote, inp, outs, [DISCARD if m[DISCARD] else PLAY])[0][1])
        more = list(core)
        for c in [*rid, *sorted(range(n), key=lambda i: int(rank[i]))]:
            if len(more) < 5 and c not in more and same([*more, c]):
                more.append(c)
        out += [("most", PLAY, list(core)), ("most", PLAY, sorted(more))]
        out += [("most", o, c) for o, c in verbs if same(c)][:1]
    if "plan" in add and ds["hands_left"] > 1:
        best = [x for x in table if x[0] > 0][:PAIRED]
        two = [(len(a) + len(b), -(x + y), a, b) for (x, a), (y, b) in itertools.combinations(best, 2) if x + y >= need and not set(a) & set(b)]
        if two:
            out += [("plan", PLAY, list(c)) for c in min(two, key=lambda x: x[:2])[2:]]
    return out


def inside_actions(env, vote, inp, alts, pmin, draws, salt, make=None, rich=0, copies=None, use=0, extra=(), every=0, aims=0):
    """As top_actions, inside a blind (see --inner 2, --rich, --use, --add (`extra`) and --every in the module docstring): [(share of
    the draws, (op, picks), what it is)]; the candidates the policy did not propose have share 0. make: as `compare`'s;
    copies: copies(tag, n), n envs with the game in its world `tag` (default: `copied`)."""
    copies = copies or (lambda tag, n: copied(env, tag, n))
    outs, p = look(vote, inp)
    choice = with_picks(vote, inp, outs, [int(p.argmax())])[0]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(salt % 2 ** 63)   # (a decision's draws depend on nothing before it)
        drawn = with_picks(vote, inp, outs, torch.multinomial(p, draws, True).tolist(), greedy=False)
    groups = {}
    for d in drawn:
        groups.setdefault(canon(*d), Counter())[d] += 1
    size = {k: sum(c.values()) / draws for k, c in groups.items()}
    seen, out = {canon(*choice)}, [(size.get(canon(*choice), 0.0), choice, "choice")]
    for k in sorted((k for k in groups if k not in seen and size[k] >= pmin), key=lambda k: -size[k])[:alts]:
        seen.add(k)
        out.append((size[k], groups[k].most_common(1)[0][0], "drawn"))
    width = len(choice[1])
    full = lambda cards: tuple(list(cards) + [-1] * (width - len(cards)))   # noqa: E731

    def add(what, op, cards):
        act = (op, full(cards))
        if canon(*act) not in seen:
            seen.add(canon(*act))
            out.append((0.0, act, what))

    plays = env._core.clear_chances([], 64)   # None while a card or joker that scores is face down: no odds then
    rng, certain = random.Random(salt), [c for c, q in plays or [] if q == 1.0] if rich else []
    if certain:
        certain = rng.sample(certain, rich) if len(certain) > rich else certain
        acts = [(PLAY, full(c)) for c in certain]
        v = make(f"T{salt}", 1, acts)[0][:, 0]
        add("best", PLAY, certain[int(np.argmax(v))])
        if v.max() < 1.0:   # (else the run is won there: nothing more to get)
            add("richest", PLAY, certain[int(np.argmax(paid(copies(f"T{salt}x0", len(acts)), acts)))])
    elif plays:
        top, q = max(plays, key=lambda x: x[1])
        if q > 0:
            add("now", PLAY, top)
    if plays is not None and env.action_masks()[DISCARD]:
        add("discard", DISCARD, best_discard(env, f"D{salt}")[0])
    if rich and env.action_masks()[DISCARD]:
        lo, hi, el = env.sel_specs()[SEL_VERBS.index("DISCARD")]
        el = [i for i in range(24) if int(el) >> i & 1]
        some = [list(c) for k in range(max(int(lo), 1), int(hi) + 1) for c in itertools.combinations(el, k)]
        some = rng.sample(some, GIFTS) if len(some) > GIFTS else some
        ds, money = env.deck_stats(), paid(copies(f"G{salt}x0", len(some)), [(DISCARD, full(c)) for c in some])
        if len(some) and money.max() > ds["dollars"] + 3 * ds["n_consumables"]:
            add("gift", DISCARD, some[int(np.argmax(money))])
    if use:
        there = {act[0] for _, act, _ in out}
        ops = [o for o in np.flatnonzero(env.action_masks()).tolist() if ACTIONS[o].startswith("USE_CONS") and o not in there]
        for op, cards in with_picks(vote, inp, outs, ops) if ops else ():
            add("use", op, [c for c in cards if c >= 0])
    if extra:   # (the same cards again, by another verb: only in an order that scores more)
        worth = lambda cards: ((env._core.last_hand_clear(cards) or (0, None))[1] or (0.0,))[0]   # noqa: E731
        sets = {}
        for cards in [[int(c) for c in act[1] if c >= 0] for _, act, _ in out if ACTIONS[act[0]].startswith("PLAY")]:
            sets[frozenset(cards)] = max(worth(cards), sets.get(frozenset(cards), -1.0))
        for what, op, cards in added(env, vote, inp, outs, extra):
            if (q := worth(cards)) > sets.get(frozenset(cards), -1.0):
                sets[frozenset(cards)] = q
                add(what, op, cards)
    if aims:
        for op, cards in unused(env, [act for _, act, _ in out], subsets(env, aims, rng, [v for v in SEL_VERBS if v.startswith("USE_CONS")])):
            add("aim", op, cards)
    if every:
        played = {frozenset(int(c) for c in act[1] if c >= 0) for _, act, _ in out if ACTIONS[act[0]].startswith("PLAY")}   # (by whatever verb)
        for op, cards in subsets(env, every, rng):
            if op != PLAY or frozenset(cards) not in played:
                add("every", op, cards)
    if aims or every:   # (what a boss forbids goes, as a play of fewer than five cards against The Psychic: the game would refuse it)
        new = [i for i, x in enumerate(out) if x[2] in ("aim", "every")]
        gone = {i for i, x in zip(new, paid(copies(f"V{salt}x0", len(new)), [out[i][1] for i in new])) if x == -np.inf} if new else set()
        out = [x for i, x in enumerate(out) if i not in gone]
    return out


def subsets(env, most, rng, what=("PLAY", "DISCARD")):
    """All cards that can be played and all that can be discarded (or that a verb of `what` can take), `most` of each drawn at
    random where there are more."""
    for op in (ACTIONS.index(v) for v in what):
        if env.action_masks()[op]:
            lo, hi, el = env.sel_specs()[SEL_VERBS.index(ACTIONS[op])]
            el = [i for i in range(24) if int(el) >> i & 1]
            sets = [c for k in range(max(int(lo), 1), int(hi) + 1) for c in itertools.combinations(el, k)]
            if op not in (PLAY, DISCARD) and lo == hi == 2:   # (Death makes one of the two into the other)
                sets += [c[::-1] for c in sets]
            yield from ((op, c) for c in (rng.sample(sets, most) if len(sets) > most else sets))


def unused(env, have, sets):
    """Those of `sets`, [(op, cards)], that none of the actions `have` is: in whatever order, but for two cards of which one becomes
    the other."""
    spec = env.sel_specs()
    ordered = lambda op: (lambda x: x[0] == x[1] == 2)(spec[SEL_VERBS.index(ACTIONS[op])])   # noqa: E731
    key = lambda op, cards: (op, tuple(cards) if ordered(op) else frozenset(cards))   # noqa: E731
    there = {key(act[0], [int(c) for c in act[1] if c >= 0]) for act in have if ACTIONS[act[0]] in SEL_VERBS}
    return [(op, cards) for op, cards in sets if key(op, cards) not in there]


def inside_set(a):
    """The settings of `inside_actions` that a searched decision inside a blind takes from the options: alts, pmin, draws."""
    pmin = getattr(a, "pmin_in", None)
    return a.alts_in, a.pmin if pmin is None else pmin, a.draws


def extras(a):
    """What --add names."""
    names = tuple(x for x in getattr(a, "add", "").split(",") if x)
    if set(names) - set(ADD):
        raise SystemExit(f"--add takes {', '.join(ADD)}")
    return names


@functools.lru_cache
def danger(how):
    """--danger: the chances below which a run is in danger, the least first, each with the options there as they were written."""
    levels = []
    for level in how.split("|"):
        x, *rest = level.split(";")
        if not rest:
            raise SystemExit('--danger takes "CHANCE;OPTION=VALUE;..."')
        levels.append((float(x), options(rest)))
    return sorted(levels, key=lambda x: x[0])


def options(texts):
    """{option: value as it was written} of "OPTION=VALUE" texts."""
    if any("=" not in r for r in texts):
        raise SystemExit("options for some decisions are written OPTION=VALUE")
    return {k.strip().replace("-", "_"): v for k, v in (r.split("=", 1) for r in texts)}


def instead(a, new):
    """The options `a` with those of `new` in their place."""
    old = vars(a)
    return SimpleNamespace(**{**old, **{k: (float if old[k] is None else type(old[k]))(v) for k, v in new.items()}})


def in_danger(a, chance):
    """The options for a decision after which the policy alone wins with `chance` (None: not asked)."""
    if not getattr(a, "danger", ""):
        return a
    new = next((o for x, o in danger(a.danger) if chance is not None and chance < x), None)
    return a if new is None else instead(a, new)


@functools.lru_cache
def following(text):
    """--follow: the rule for the last hands in the worlds, and the stages in which `odds` chooses a discard."""
    rule, *of = (text or "short").split()
    if rule not in ("short", "odds"):
        raise SystemExit("--follow takes short or odds")
    return rule, LH.stages(" ".join(of))


def lasting(how):
    """--last's numbers: the discards by the odds, and the stages; and the options for those decisions."""
    numbers, *rest = how.split(";")
    first, *of = numbers.split()
    return int(first), LH.stages(" ".join(of)), options(rest)


def last_look(a, env, mask):
    """--last: whether this is the last hand of a blind that no play in hand beats for certain."""
    if not getattr(a, "last", "") or forced(mask) or env.deck_stats()["hands_left"] != 1:
        return False
    res = env._core.last_hand_clear([])
    return res is None or res[2] is None


def orders(env, act, n, always=False):
    """The candidates of --order (or, `always`, of --second) for the play `act`: the reorders of the jokers (at most two)."""
    if not (always or getattr(_W["a"], "order", 0)) or not JO._is_play(act[0]):
        return []
    found = [JO.decide(env, act, "take", n)[0]]   # (None: too few jokers, too many, just reordered, or nothing better)
    ds = env.deck_stats()
    if 2 <= ds["n_jokers"] <= 6 and env.action_masks()[A_REORDER]:
        res = env._core.joker_orders([c for c in act[1] if c >= 0], JO.SCENARIOS)
        if res and res[1][0][1] < 1:
            top = max(res[1], key=lambda o: (o[1], o[2]))
            if (top[1], top[2]) > (res[1][0][1], res[1][0][2] * (1 + 1e-9) + 1e-9):
                found.append(list(top[0]))
    out = []
    for places in found:
        if places is not None and (move := JO._reorder(env, places, len(act[1]))) not in out:
            out.append(move)
    return [(0.0, (op, tuple(cards)), "order") for op, cards in out]


@functools.lru_cache
def asking(how):
    """--second's parts: the chance, the most sets of cards of a consumable, the stages, the verbs outside the blinds, and
    what else is asked."""
    numbers, verbs, parts = (how + ";;").split(";")[:3]
    x, parts = numbers.split(), tuple(v for v in parts.split(",") if v) or ("aim", "order", "tidy")
    if len(x) < 3 or not set(parts) <= {"aim", "order", "tidy", "none"}:
        raise SystemExit('--second takes "CHANCE MOST STAGES;VERB,VERB;PART,PART", PART: aim, order, tidy or none')
    return float(x[0]), int(x[1]), LH.stages(" ".join(x[2:])), tuple(v for v in verbs.split(",") if v), parts


def tidied(env, act):
    """The play `act` with its cards in the order in which they beat the blind likeliest, or score most where no order can
    beat it; None: they are, or it is no play of several cards, or something that scores is face down."""
    cards = [int(c) for c in act[1] if c >= 0]
    if not JO._is_play(act[0]) or not 2 <= len(cards) <= 5:
        return None
    ways = [list(p) for p in itertools.permutations(cards)]   # (the first is as they are)
    odds = env._core.clear_chances(ways, 128)
    if odds is None:
        return None
    p = [q for _, q in odds]
    best = int(np.argmax(p))
    if p[best] <= p[0] + 0.03:   # (the same 128 draws of luck for all)
        said = [(env._core.last_hand_clear(w) or (0, None))[1] for w in ways] if p[best] == 0 else [None]
        if any(x is None or x[1] for x in said):   # (luck: one draw says too little)
            return None
        best = int(np.argmax([x[0] for x in said]))
        if said[best][0] <= said[0][0] * (1 + 1e-3):
            return None
    return (act[0], tuple(ways[best] + [-1] * (len(act[1]) - len(cards))))


def second(env, make, act, have, salt, n, blind):
    """--second (see the module docstring): the action to take where the search took `act` of the actions `have`, and what the
    record says of it. env: the game or a copy of it, make: as `compare`'s."""
    chance, most, stages, verbs, parts = asking(_W["a"].second)
    if len(act) > 2 or act[0] in MOVES or _W.get("chance") is not None and _W["chance"] >= chance:
        return act, {}
    width, rng, name = len(act[1]), random.Random(salt + 1), ACTIONS[act[0]]
    full = lambda cards: tuple([int(c) for c in cards] + [-1] * (width - len(cards)))   # noqa: E731
    what = [] if "aim" not in parts else [v for v in SEL_VERBS if v.startswith("USE_CONS")] if blind else [name] if name.startswith(("USE_CONS", "PICK")) and max(act[1], default=-1) >= 0 else []
    new = [("aim", (op, full(cards))) for op, cards in unused(env, [act, *have], subsets(env, most, rng, what))]
    new += [("order", (op, cards, (act[0], tuple(act[1])))) for _, (op, cards), _ in (orders(env, act, n, True) if blind and "order" in parts else ())]
    if not blind and verbs:
        ops, there = np.flatnonzero(env.action_masks()).tolist(), {x[0] for x in have}
        new += [("verb", (o, full(()))) for o in ops if o not in there and ACTIONS[o].rstrip("0123456789").rstrip("_") in verbs]
    out, rec = act, {}
    if new:
        n["second_asked"] += 1
        i, r = compare(make, [act, *(x for _, x in new)], f"{salt}s", n, 0.0, True, None, stages)
        rec = {"asked": len(new), "c": r["c"], **{k: r[k] for k in ("v0", "d2", "se2", "k") if k in r}}
        if i:
            n["second_other"] += 1
            out = new[i - 1][1]
            rec["what"] = new[i - 1][0]
    if blind and "tidy" in parts and len(out) == 2 and (better := tidied(env, out)):
        n["tidied"] += 1
        out, rec["tidy"] = better, 1
    if out is not act:
        rec.update(was=[name, _cards(act[1])], now=[ACTIONS[out[0]], _cards(out[1])])
    return out, {"second": rec} if rec else {}


def different(inp):
    """`batch_inputs`' answer with each different row once, and where every row went: the worlds of two candidates often
    meet, and a network's answer for the same state is the same."""
    rows = [np.ascontiguousarray(v).reshape(len(inp[0]), -1).view(np.uint8) for v in (*(v.numpy() for v in inp[:4]), inp[4])]
    first, at = {}, []
    for i, row in enumerate(np.concatenate(rows, 1)):
        at.append(first.setdefault(row.tobytes(), len(first)))
    if len(first) == len(at):
        return inp, at
    keep = [at.index(k) for k in range(len(first))]
    return tuple(v[keep] for v in inp), at


def won(net, ro, x=None):
    """The chances that the win head of `net` gives the readouts of the inputs x, with --bend's correction."""
    p = net.win_logit(ro)
    if "bend" in _W:
        m, s, w = _W["bend"]
        if _W.get("both"):
            ro = torch.cat([ro.float(), _W["net"](x, extra=True)[6].float()], 1)
        p = p.double() + (ro.double() - m) / s @ w
    return torch.sigmoid(p).double().numpy()


def mixed(p, q):
    """--also: the first network's chances p and the other one's q, which has the share --also-share (a half)."""
    return p + getattr(_W.get("a"), "also_share", 0.5) * (q - p)


@torch.no_grad()
def chances(envs):
    """The win head's chance to win from every env's state (n,). With a network of its own for that (_W["judge"], the
    labels of ours/inside_labels.py) in float32, each different state once: the worlds of two candidates often meet."""
    x, judge = batch_inputs(envs, torch.device("cpu"))[0], _W.get("judge")
    if judge is None:
        (x, *_), row = different((x, x[:, :0], x[:, :0], x[:, :0], x[:, :0].numpy()))
        nets = [_W["net"], *([_W["also"]] if "also" in _W else [])]
        with _fast():
            ro = [net(x, extra=True)[6] for net in nets]
        if "joint" in _W:
            both = torch.cat([o.float() for o in ro], 1)
            return sum(h.chance(both, x).numpy() for h in _W["joint"])[row] / len(_W["joint"])
        p = [won(net, o) for net, o in zip(nets, ro)]
        return (p[0] if len(p) == 1 else mixed(*p))[row]
    first = {}
    same = np.array([first.setdefault(row.tobytes(), i) for i, row in enumerate(x.numpy())])
    rows = np.array(sorted(first.values()))
    if hasattr(judge, "chance"):   # (ours/judge.py's)
        with _fast():
            return judge.chance(x[rows]).numpy()[np.searchsorted(rows, same)]
    p = won(judge, judge(x[rows], extra=True)[6], x[rows])
    if "also" in _W:
        with _fast():
            p = mixed(p, won(_W["also"], _W["also"](x[rows], extra=True)[6]))
    if share := _W.get("own"):
        with _fast():
            p = np.clip(p + share * (won(_W["net"], _W["net"](x[rows], extra=True)[6]) - p), 0.0, 1.0)
    return p[np.searchsorted(rows, same)]


def lifting(how):
    """--lift's four or five numbers."""
    x = [float(v) for v in how.split()]
    if len(x) not in (4, 5) or x[1] <= 0:
        raise SystemExit('--lift takes "A B C D" or "A B C D E", B above 0')
    return x


def lifted(p, envs):
    """--lift: the chances that a run is won from these envs when it is searched on, from those of the policy alone."""
    if not (how := getattr(_W.get("a"), "lift", "")):
        return p
    a, b, c, d, more = (*lifting(how), 0.0)[:5]
    of = [e.deck_stats() for e in envs]
    left = 8.0 - np.array([min(x["ante"], 8) for x in of])
    a = a + more * np.array([min(max(x["dollars"], 0), 25) for x in of]) / 10   # (what money is worth to a run that is searched on)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-(a + c * left + (b + d * left) * np.log(p / (1 - p)))))


def saving(how):
    """--saves' numbers."""
    x = [float(v) for v in how.replace(",", " ").split()]
    if len(x) < 2 or not all(0 <= v <= 1 for v in x):
        raise SystemExit('--saves takes "OUT IN0 IN1 ...", each from 0 to 1')
    return x


def saved(env, act):
    """--saves: the share of the worlds that the policy loses in this blind after the action `act` in env which the search,
    going on from there, does not lose."""
    out, *inside = saving(_W["a"].saves)
    return 1 - (at(inside, remaining(env, act)[0]) if in_blind(env) else out)


def remaining(env, act):
    """The hands and the discards that are left after the action `act` in env. (Any verb that plays cards uses a hand.)"""
    has, op = env.deck_stats(), (act[2] if len(act) > 2 else act)[0]
    return int(has["hands_left"]) - int(JO._is_play(op)), int(has["discards_left"]) - int(op == DISCARD)


def at(numbers, n):
    """The number for n things that are left; the last one is for as many and more."""
    return numbers[min(max(n, 0), len(numbers) - 1)]


def leaves(envs, C, K, cands, to_end=False, anew=None):
    """value[c, k] of the worlds in envs[c * K + k] (see the module docstring; to_end: 1 won, 0 lost), and the number
    of candidates refused as illegal. anew(js) begins the worlds js again (--retry; without it --saves' numbers count)."""
    val, keep, into, illegal = played(envs, C, range(K), cands, to_end, anew)
    return counted(val, keep, into), illegal


def by_world(keep):
    """--saves' shares by candidate, or by [c, k] with --retry, as an array that goes with value[c, k]."""
    keep = np.asarray(keep, float)
    return keep[:, None] if keep.ndim == 1 else keep


def counted(raw, keep, into):
    """What the worlds raw[c, k] (0: lost) count: with --saves a share for the lost ones, with --plan-out the plan's chance."""
    val = raw
    if keep is not None and (raw > 0).any():   # (what a world that is not lost after all is worth: about what the others are)
        val = np.where(raw > 0, raw, by_world(keep) * raw[raw > 0].mean())
    if into is not None:
        from . import plan as PL   # (which needs this module)
        val = PL.begun(raw, into, val, _W["a"].plan_out)
    return val


class Again(tuple):
    """A REROLL that --again compares: in its worlds, where the policy would leave this shop, it rerolls while `least`
    dollars stay."""


def rerolls(env, acts, how):
    """--again's candidates: the REROLL among `acts` once for each of the sums that a second one would leave."""
    act = next((x for x in acts if x[0] == A_REROLL), None)
    if act is None or not env.action_masks()[A_END_SHOP]:
        return []
    s = json.loads(env._core.state_json())
    some = [Again(act) for x in how.split() if s["dollars"] - 2 * s["reroll_cost"] - 1 >= float(x)]
    for x, least in zip(some, sorted(map(float, how.split()))):
        x.least = least
    return some


def rerolling(envs, cands, K, acts, still):
    """--again in the worlds j of `still`, which have not left the shop yet: acts[j] is another REROLL instead of leaving."""
    for j in [j for j in still if j in acts and acts[j][0] == A_END_SHOP]:
        s = json.loads(envs[j]._core.state_json()) if envs[j].action_masks()[A_REROLL] else None
        if s and s["dollars"] - s["reroll_cost"] >= cands[j // K].least:
            acts[j] = (A_REROLL, [-1] * len(acts[j][1]))
        else:
            still.discard(j)


def onward(envs, live, step, net, names, cands, still, draw=False):
    """{j: act}: what `net` does in the worlds `live` at their step `step` (1, ...), with the guard of --follow, what a sale was
    made for (--sell) and the rerolls of --again. names[k]: the world's number (its luck where --follow draws). draw: the
    choices are drawn, not the likeliest ones."""
    K, (follow, how) = len(names), following(getattr(_W.get("a"), "follow", ""))
    inp = batch_inputs([envs[j] for j in live], torch.device("cpu"))
    inp, row = (inp, range(len(live))) if draw else different(inp)
    with _fast():
        op, _, _, pk, _, _ = net.act(*inp, amp=False, pick_fn=net.pick_cards, greedy=not draw)
    op, pk = op.tolist(), pk.tolist()
    acts = {j: guard(envs[j], (op[i], pk[i]), follow, f"W{names[j % K]}-{step}", how)[0] for i, j in zip(row, live)}
    if step == 1:
        acts.update({j: cands[j // K][2] for j in live if len(cands[j // K]) > 2})
    if still:
        rerolling(envs, cands, K, acts, still)
    return acts


def retrying(how):
    """--retry's networks, its shares outside the blinds and inside, and what the latter are times by the hands and the discards
    left. (A share over 1 counts as 1, after those.)"""
    who, *rest = [x.split() for x in how.split(";")]
    try:
        rest = [[float(v) for v in x] for x in rest]
    except ValueError:
        rest = []
    if (not who or len(rest) not in (2, 4) or any(len(x) != len(who) + 1 for x in rest[:2])
            or any(not x or not all(0 <= v <= top for v in x) for x, top in zip(rest, (2, 2, 1, 1)))):
        raise SystemExit('--retry takes "WHO WHO ...;OUT0 OUT1 ...;IN0 IN1 ...[;HANDS0 HANDS1 ...;DISCARDS0 ...]": of the first two '
                         "rows one number more than networks, from 0 to 2, the others from 0 to 1")
    return who, *rest, *([[1.0], [1.0]] if len(rest) == 2 else [])


def add_retry(a, fast, ckpt):
    """--retry's networks. "other": of the first network and --small's the one that does not play the worlds itself; "drawn": the
    one that does, with drawn choices."""
    _W.pop("retry", None)
    if getattr(a, "retry", ""):
        who, *_ = retrying(a.retry)
        if not getattr(a, "saves", "") or "other" in who and not getattr(a, "small", ""):
            raise SystemExit('--retry goes with --saves, and "other" with --small')
        have = {getattr(a, "also", "").split("+")[0]: _W.get("also")}   # (the same network is not loaded twice)
        _W["retry"] = [w if w in ("other", "drawn") else have.get(w) or fast(DE.member(w, DE.run_config(ckpt), torch.device("cpu"))) for w in who]


@torch.no_grad()
def once_more(envs, names, cands, lost, anew):
    """--retry: the lost worlds j are begun again (`anew`) and played by the other networks from the same decision on. {j: how
    many of them beat the blind}"""
    beat, K = dict.fromkeys(lost, 0), len(names)
    for i, net in enumerate(_W["retry"] if lost else ()):
        anew(lost)
        draw, walk = net == "drawn", walker(envs[lost[0]])
        if isinstance(net, str):
            net = walk if draw else _W["judge"] if walk is _W["net"] else _W["net"]
        live, acts = list(lost), {j: cands[j // K][:2] for j in lost}
        still = {j for j in lost if isinstance(cands[j // K], Again)}
        with torch.random.fork_rng(devices=[]):   # (what is drawn here changes nobody else's luck)
            torch.manual_seed(random.Random(f"retry {i} {list(names)} {lost}").getrandbits(40))
            for step in range(LEAF_STEPS):
                if step:
                    acts = onward(envs, live, step, net, names, cands, still, draw)
                nxt = []
                for j in live:
                    _, _, term, trunc, info = envs[j].step(acts[j])
                    if info["won"] or info["blinds"]:
                        beat[j] += 1
                    elif not (term or trunc):
                        nxt.append(j)
                live = nxt
                if not live:
                    break
    return beat


def tried(envs, names, cands, keep, lost, anew, left):
    """--saves' shares by candidate `keep` as [c, k]; those of the lost worlds j go by how many networks of --retry beat the blind.
    left: what every candidate leaves in hands and discards, None outside the blinds."""
    _, out, inside, hands, discards = retrying(_W["a"].retry)
    share, keep = inside if left else out, np.repeat(np.array(keep)[:, None], len(names), 1)
    beat = once_more(envs, names, cands, lost, anew) if len(set(share)) > 1 else dict.fromkeys(lost, 0)   # (all the same: nothing to ask)
    for j, n in beat.items():
        c = j // len(names)
        keep[c, j % len(names)] = 1 - min(1, share[n] * (at(hands, left[c][0]) * at(discards, left[c][1]) if left else 1))
    return keep


def left_by(envs, K, cands):
    """What every candidate leaves in hands and discards; None outside the blinds. The worlds stand at the decision."""
    return [remaining(envs[c * K], x) for c, x in enumerate(cands)] if in_blind(envs[0]) else None


def in_blind(env):
    m = env.action_masks()
    return bool(m[PLAY] or m[DISCARD])


def walker(env):
    """The network that plays the worlds of env's state on: --small's, but the first one before the ante of --small-from."""
    return _W["net"] if "early" not in _W or env.deck_stats()["ante"] >= _W["a"].small_from else _W["early"]


@torch.no_grad()
def played(envs, C, names, cands, to_end=False, anew=None):
    """The worlds in envs[c * K + k], K = len(names), played to where `leaves` asks what they are worth: that value[c, k]
    (0: lost), --saves' share of a lost one by candidate, or by [c, k] with --retry, or None, --plan-out's chance[c, k] or
    None, the illegal candidates. names[k]: the world's number among those of the call; anew(js) begins the worlds js again."""
    K = len(names)
    net, left = walker(envs[0]), left_by(envs, K, cands)
    val, illegal, live, at = np.zeros(C * K), 0, list(range(C * K)), []
    acts = {j: cands[j // K][:2] for j in live}
    keep = [saved(envs[c * K], cands[c]) for c in range(C)] if getattr(_W.get("a"), "saves", "") and not to_end else None
    ahead = not to_end and getattr(_W.get("a"), "plan_out", "")
    if ahead:   # (an action outside the blinds: whether the plan knows the blind that a world enters)
        from . import plan as PL   # (which needs this module)
        ahead = "" if left else ahead
        into, seen, waits = np.full(C * K, np.nan), {}, set(live) if ahead else set()
    still = {j for j in live if isinstance(cands[j // K], Again)}
    for step in range(END_STEPS if to_end else LEAF_STEPS):
        if step:
            acts = onward(envs, live, step, net, names, cands, still)
        nxt = []
        for j in live:
            _, _, term, trunc, info = envs[j].step(acts[j])
            if step < len(cands[j // K]) - 1 and info["illegal"]:
                illegal += 1
            if ahead and j in waits and not (term or trunc or info["blinds"]) and ((m := envs[j].action_masks())[PLAY] or m[DISCARD]):
                waits.discard(j)
                into[j] = PL.entered(envs[j], ahead, seen, _W.get("salt", 0))
            if info["won"]:
                val[j] = 1.0
            elif info["blinds"] and not to_end:
                at.append(j)
            elif not (term or trunc):
                nxt.append(j)
        live = nxt
        if not live:
            break
    at += live
    if at:
        ends = [envs[j] for j in at]
        val[at] = lifted(chances(ends), ends)
    if keep and anew and getattr(_W["a"], "retry", ""):
        keep = tried(envs, names, cands, keep, np.flatnonzero(val == 0).tolist(), anew, left)
    return val.reshape(C, K), keep, into.reshape(C, K) if ahead else None, illegal


@contextlib.contextmanager
def mending(env, a, salt, tab=None):
    """For the time of a `with`: in the worlds that go on from the decision in env, --plan mends what the policy does in the blind
    that is on (ours/plan.py: again=, mend=). Gives whether it does. tab: the plan's table, if the decision has one."""
    from . import plan as PL   # (which needs this module)
    how, now = getattr(a, "plan", ""), env.deck_stats()
    big = how and int(now["n_hand"]) > PL.planning(how).hand
    if how and not big and not tab and int(now["ante"]) <= PL.planning(how).mend:
        tab = PL.known(env, how, salt, everywhere=True)
    if not how or big or not tab:
        yield False
        return
    _W.update(mend=PL.mended(tab, PL.planning(how).sure, PL.planning(how).hand), mend_by=(how, salt))
    try:
        yield True
    finally:
        _W.update(mend=None, mend_by=None)


def mender(base, n_lines, re):
    """What `mending` has made, once more in a helper: the table is made of what the player sees of the decision with that script,
    so that it is the same in every process and in every world."""
    if not (by := _W.get("mend_by")):
        return None
    if _W.get("mender", (None,))[0] != by:
        from . import plan as PL   # (which needs this module)
        how, salt = by
        tab = PL.known(started(base, n_lines, re, f"P{salt}", [0], 1)[0], how, salt, everywhere=True)
        _W["mender"] = by, PL.mended(tab, PL.planning(how).sure, PL.planning(how).hand)
    return _W["mender"][1]


def later(envs, C, K, cands, blinds):
    """As `leaves`, but the worlds go on until so many blinds are beaten: value[b, c, k], the chance after the (b + 1)-th
    (a run that is over before that: 1 or, for all candidates' worlds alike, the share of --saves of what the others are worth)."""
    val, keep, illegal = going_on(envs, C, range(K), cands, blinds)
    return shared(val, keep, afterwards()), illegal


def afterwards():
    """--saves: the share that a world counts which is lost in a blind after the one of the decision, whatever was done there."""
    saves = getattr(_W.get("a"), "saves", "")
    return 1 - saving(saves)[0] if saves else 0.0


def shared(val, keep, after=None):
    """What `going_on`'s worlds that are lost count with --saves, after every blind: a share of what the others are worth.
    The candidates' shares `keep` are for the blind of the decision: they go by the hands that a candidate leaves there. A
    world that is lost in a blind after it counts the share `after`, whatever the candidate (None: `keep`'s)."""
    first = val[0] == 0
    for b, v in enumerate(val):
        if (v > 0).any():
            part = by_world(keep) if not b or after is None else np.where(first, by_world(keep), after)
            v[:] = np.where(v > 0, v, part * v[v > 0].mean())
    return val


@torch.no_grad()
def going_on(envs, C, names, cands, blinds, anew=None):
    """`later`'s worlds, called `names`: value[b, c, k] (0: lost), every candidate's share of --saves, and how many were refused.
    With --retry (and `anew`, see `played`) the shares go by [c, k]: a world that is lost in the first blind is played once more."""
    K, N, net, left = len(names), C * len(names), walker(envs[0]), left_by(envs, len(names), cands)
    val, seen, illegal, live = np.zeros((blinds, N)), [0] * N, 0, list(range(N))
    acts = {j: cands[j // K][:2] for j in live}
    keep = [saved(envs[c * K], cands[c]) for c in range(C)] if getattr(_W.get("a"), "saves", "") else [0.0] * C
    still = {j for j in live if isinstance(cands[j // K], Again)}
    for step in range(LEAF_STEPS * blinds):
        if step:
            acts = onward(envs, live, step, net, names, cands, still)
            if better := _W.get("mend"):   # (what --plan mends, in the blind of the decision only)
                acts.update({j: x for j in live if not seen[j] and (step > 1 or len(cands[j // K]) < 3) and (x := better(envs[j], acts[j], 1000 * step + int(names[j % K])))})
        nxt, at = [], []
        for j in live:
            _, _, term, trunc, info = envs[j].step(acts[j])
            if step < len(cands[j // K]) - 1 and info["illegal"]:
                illegal += 1
            if info["won"]:
                val[seen[j]:, j] = 1.0
            elif info["blinds"]:
                at.append(j)
            elif term or trunc:
                val[seen[j]:, j] = 0.0   # (what it was worth after the blinds before stays there)
            else:
                nxt.append(j)
        if at:
            ends = [envs[j] for j in at]
            for j, x in zip(at, lifted(chances(ends), ends)):
                val[seen[j]:, j] = x
                seen[j] += 1
                if seen[j] < blinds:
                    nxt.append(j)
        live = sorted(nxt)
        if not live:
            break
    if live:
        ends = [envs[j] for j in live]
        for j, x in zip(live, lifted(chances(ends), ends)):
            val[seen[j]:, j] = x
    if anew and getattr(_W.get("a"), "retry", ""):
        keep = tried(envs, names, cands, keep, np.flatnonzero(val[0] == 0).tolist(), anew, left)
    return val.reshape(blinds, C, K), keep, illegal


def tiles(K, C, n):
    """How K worlds of C candidates are shared out, [(worlds, candidates)]: at most about AT_ONCE games in a part, two parts for each
    of n helpers if they have PART games or more, and the candidates of a world apart where there are fewer worlds than parts."""
    want = max(-(-K * C // AT_ONCE), min(2 * n, K * C // PART), 1)
    rows = min(K, want)
    cols = min(C, max(-(-want // rows), -(-C // AT_ONCE)))
    return [(range(i, K, rows), range(j, C, cols)) for i in range(rows) for j in range(cols)]


def worlds(base, n_lines, re, tag, K, cands, to_end=False, blinds=0):
    """`leaves` of worlds that restart the game at the decision from its script (blind_search.worlds); with `blinds`, `later`.
    The helpers play the parts (`tiles`), and what the lost ones count is reckoned when all are there."""
    team, C = _W.get("helpers"), len(cands)
    parts = tiles(K, C, len(team or ()))
    jobs = [(base, n_lines, re, tag, list(ks), [cands[c] for c in cs], to_end, list(ks), blinds) for ks, cs in parts]
    got = team.do(jobs) if team and len(jobs) > 1 else [_part(*job) for job in jobs]

    def whole(i):
        out = np.empty((*got[0][i].shape[:-2], C, K))
        for (ks, cs), x in zip(parts, got):
            out[(..., *np.ix_(cs, ks))] = x[i]
        return out

    keep = None if got[0][1] is None else np.zeros((C, K))
    for (ks, cs), x in zip(parts, got):
        if keep is not None:
            keep[np.ix_(cs, ks)] = by_world(x[1])
    if blinds:
        return shared(whole(0), keep, afterwards()), sum(x[2] for x in got)
    return counted(whole(0), keep, None if got[0][2] is None else whole(2)), sum(x[3] for x in got)


def _part(base, n_lines, re, tag, ks, cands, to_end, names, blinds):
    """One part of `worlds`, in whatever process: what `going_on` or `played` say of it."""
    envs = started(base, n_lines, re, tag, ks, len(cands))
    anew = lambda js: [envs[j].reset(seed=0) for j in js]   # noqa: E731
    if isinstance(base, Loaded):
        anew = lambda js: [envs[j].resample_from(source(base), f"{tag}x{ks[j % len(ks)]}") for j in js]   # noqa: E731
    return going_on(envs, len(cands), names, cands, blinds, anew) if blinds else played(envs, len(cands), names, cands, to_end, anew)


def started(base, n_lines, re, tag, ks, C):
    """The worlds ks of the game with that script, C copies one after the other."""
    if isinstance(base, Loaded):
        envs = BS._envs(C * len(ks))
        for j, e in enumerate(envs):
            e.resample_from(source(base), f"{tag}x{ks[j % len(ks)]}")
        return envs
    pool, K = StartPool(), len(ks)
    ids = [pool.add(base + f"dbg_resample {tag}x{k}\n" + re, n_lines + 1 + bool(re)) for k in ks]
    if min(ids) < 0:
        raise RuntimeError(f"start scripts did not load: {pool.error()}")
    envs = BS._envs(C * K)
    for j in range(C * K):
        envs[j].set_start(pool, ids[j % K], reseed=False)
        envs[j].reset(seed=0)
    return envs


class Kept:
    """What the helpers have said in a decision that takes long, in a folder until the next decision: when the job ends, whoever goes
    on with the game (which is kept between decisions only) need not play those worlds again. They are the same whoever plays them.
    folder "": nothing is kept."""
    AFTER = float(os.environ.get("PARTS_AFTER", 120))   # seconds from the first worlds of a decision
    OLD = 2 * 86400   # seconds: a decision to which nothing came for so long is over (its job ended before the next one began)

    def __init__(self, folder):
        self.folder, self.mark, self.file, self.me = folder, None, None, f"{os.getpid()}-{time.time_ns()}"
        with contextlib.suppress(OSError):
            for d in os.scandir(folder) if folder else ():
                if d.stat().st_mtime < time.time() - self.OLD:
                    shutil.rmtree(d.path, ignore_errors=True)

    def find(self, now, jobs):
        """The answers that are there already, None for the others."""
        out = [None] * len(jobs)
        if not self.folder:
            return out
        name = lambda x: hashlib.sha1(repr(x).encode()).hexdigest()[:20]   # noqa: E731
        mark = name(jobs[0][:2])
        if mark != self.mark:
            if self.mark:
                shutil.rmtree(f"{self.folder}/{self.mark}", ignore_errors=True)
            self.mark, self.began = mark, time.time()
        asked = [(j[1:5], [(type(c).__name__, c) for c in j[5]], j[6:]) for j in jobs]
        call = name((vars(now["a"]) if "a" in now else None, now.get("salt"), now.get("mend_by"), asked))
        self.file = f"{self.folder}/{mark}/{call}"
        for p in glob.glob(self.file + ".*"):
            try:
                with open(p, "rb") as f:
                    while True:
                        i, answer = pickle.load(f)
                        out[i] = answer
            except Exception:   # noqa: S110, BLE001 (its end, or the job that wrote it ended there: whatever pickle says of that)
                pass
        return out

    def keep(self, i, answer):
        if self.folder and time.time() - self.began > self.AFTER:
            try:
                os.makedirs(os.path.dirname(self.file), exist_ok=True)
                with open(f"{self.file}.{self.me}", "ab") as f:
                    pickle.dump((i, answer), f)
            except OSError:
                pass


class Helpers:
    """--helpers: processes that play a part of this one's worlds each. They are forked from it, so that they share its
    network's memory, and end with it. A world is the same game whoever plays it."""

    def __init__(self, n):
        self.pipes, parent, self.kept = [], os.getpid(), Kept(os.environ.get("PARTS_KEPT", ""))
        for _ in range(n):
            mine, its = mp.Pipe()
            if not os.fork():
                try:
                    for x in (*self.pipes, mine):
                        x.close()
                    self.help(its, parent)
                finally:
                    os._exit(0)
            its.close()
            self.pipes.append(mine)

    def __len__(self):
        return len(self.pipes)

    @staticmethod
    def help(pipe, parent):
        ctypes.CDLL(None).prctl(1, signal.SIGKILL)   # (PR_SET_PDEATHSIG)
        if os.getppid() == parent:
            Helpers.serve(pipe)

    @staticmethod
    def serve(pipe):
        """Answers what `do` asks until the pipe is closed."""
        os.environ["RAYON_NUM_THREADS"] = "1"
        _W.pop("helpers", None)
        while True:
            try:
                now, job = pipe.recv()
            except EOFError:
                return
            _W.update(now)
            try:
                _W["mend"] = mender(*job[:3])
                out = _part(*job)
            except Exception as e:   # (the player's error, not a silent end of a helper)
                out = RuntimeError(f"a helper: {type(e).__name__}: {e}")
            pipe.send(out)

    def do(self, jobs):
        """The answers to the jobs, in their order: a helper that is done takes the next one."""
        now, at = {k: _W[k] for k in ("a", "salt", "mend_by") if k in _W}, {}
        out = self.kept.find(now, jobs)
        todo = [(i, job) for i, job in enumerate(jobs) if out[i] is None][::-1]
        for pipe in self.pipes[:len(todo)]:
            i, job = todo.pop()
            pipe.send((now, job))
            at[pipe] = i
        while at:
            for pipe in mp.connection.wait(list(at)):
                i, answer = at.pop(pipe), pipe.recv()
                if isinstance(answer, Exception):
                    raise answer
                out[i] = answer
                self.kept.keep(i, answer)
                if todo:
                    i, job = todo.pop()
                    pipe.send((now, job))
                    at[pipe] = i
        return out


def _teammate(pipe, ckpt, head, a):
    leave_with_parent()
    _init(ckpt, head, a)
    pipe.send(os.getpid())
    Helpers.serve(pipe)


class TeamStartError(MemoryError):
    """A worker exited before signalling readiness."""


class Team(Helpers):
    """`Helpers` that are started, not forked, and load the networks themselves: for the in-game bot, on Windows too."""

    def __init__(self, n, ckpt, head, a):
        self.pipes, self.procs, self.kept, ctx = [], [], Kept(""), mp.get_context("spawn")
        if getattr(a, "int8", 0):
            os.environ["AZ_INT8"] = engine()   # (the same one in every process)
        try:
            for _ in range(n):
                mine, its = ctx.Pipe()
                self.pipes.append(mine)
                try:
                    child = ctx.Process(target=_teammate, args=(its, ckpt, head, a), daemon=True)
                    child.start()
                    self.procs.append(child)
                finally:
                    its.close()
            for pipe, child in zip(self.pipes, self.procs):
                ready = mp.connection.wait([pipe, child.sentinel], timeout=180)
                if pipe not in ready or not child.is_alive():
                    raise TeamStartError("deep worker did not start")
                pipe.recv()
        except (EOFError, OSError, MemoryError) as exc:
            self.close()
            raise TeamStartError("deep worker did not start") from exc

    def do(self, jobs):
        try:
            return super().do(jobs)
        except (EOFError, OSError):   # (mostly for want of memory: such a process says nothing itself)
            self.close()
            raise MemoryError("a process of the search ended") from None

    def close(self):
        for p in self.procs:
            p.kill()
        for p in self.procs:
            p.join()
        for pipe in self.pipes:
            pipe.close()
        self.pipes, self.procs = [], []


def loaded_worlds(source, tag, ks, cands):
    """`leaves` of the worlds ks of an env loaded from a state dump: copies of its game with everything the player cannot
    see drawn again (blind_search.worlds_from)."""
    K, vals, ill, some = len(ks), [], 0, max(1, AT_ONCE // len(cands))
    for i in range(0, K, some):
        part = ks[i:i + some]
        envs = BS._envs(len(cands) * len(part))

        def anew(js, envs=envs, part=part):
            for j in js:
                envs[j].resample_from(source, f"{tag}x{part[j % len(part)]}")

        anew(range(len(envs)))
        v, bad = leaves(envs, len(cands), len(part), cands, anew=anew)
        vals.append(v)
        ill += bad
    return np.concatenate(vals, 1), ill


def margin(cands, v0):
    """--sell: by how much every candidate's chance has to be above the choice's, whose chance is v0: a sale by its margin."""
    how = getattr(_W["a"], "sell", "")
    if not how:
        return np.zeros(len(cands))
    least = selling(how)[1] * v0 * (1 - v0)
    return np.array([least if i and ACTIONS[c[0]].startswith("SELL_JOKER") else 0.0 for i, c in enumerate(cands)])


def compare(make, cands, salt, n, gain, inside=False, env=None, stages=None):
    """Screen and confirm (see the module docstring) of cands = [choice, others...]; `gain`: the least mean difference
    that switches. Returns the index to take and the record's numbers. make(tag, K, cands) -> (value[c, k], illegal).
    env: the game, for --deep."""
    a = _W["a"]
    if stages:   # (--last)
        how = getattr(a, "settle_in", "") or getattr(a, "settle", "")
        return settle(make, cands, salt, n, gain, stages, how, True) if how and how != "none" else halve(make, cands, salt, n, gain, stages, True)
    if inside and env is not None and getattr(a, "deep", ""):
        from . import deep as DP   # (which needs this module)
        return DP.halve(make, cands, salt, n, gain, LH.stages(getattr(a, "halving_in", "") or a.halving), DP.stages(a.deep), env)
    if stages := (inside and getattr(a, "halving_in", "")) or getattr(a, "halving", ""):
        how = inside and getattr(a, "settle_in", "") or getattr(a, "settle", "")
        if how and how != "none":
            return settle(make, cands, salt, n, gain, LH.stages(stages), how, inside)
        return halve(make, cands, salt, n, gain, LH.stages(stages), inside)
    v, ill = make(f"P{salt}", a.k1, cands)
    n["illegal_forced"] += ill
    m = v.mean(1)
    c = int(np.argmax(m[1:])) + 1
    rec = {"m1": [round(float(x), 4) for x in m], "c": c}
    if m[c] <= m[0]:
        return 0, rec
    v, ill = make(f"Q{salt}", a.k2, [cands[0], cands[c]])
    n["illegal_forced"] += ill
    n["out_confirmed"] += 1
    d = v[1] - v[0]
    mu, se = float(d.mean()), float(d.std(ddof=1)) / math.sqrt(len(d))
    rec.update(v0=round(float(v[0].mean()), 4), d2=round(mu, 5), se2=round(se, 5))
    return (c if mu > gain and mu > a.z * se else 0), rec


@functools.lru_cache
def faraway(how):
    """--far's numbers: the worlds of the first round, how many go on, the stages of the second (worlds, how many of the
    others go on after them), the weights, what is added for a sale and for a sale with something for it (None: --sell's
    margin), by how many errors one has to be worse not to go on, and by how many one has to be better to be taken in the
    place of the policy's own choice, in that of another one, and the policy's own in that of another (0 if not given);
    None: the best is taken."""
    x = how.split()
    if len(x) not in (4, 5) or len(x) == 5 and x[4].count(",") != 1:
        raise SystemExit('--far takes "KA MOST KB W1,W2,...[!LEAVE,OTHER[,BACK]] [SALE,SWAP]"')
    x[2], _, clear = x[2].partition("~")
    x[3], _, stay = x[3].partition("!")
    if stay and stay.count(",") not in (1, 2):
        raise SystemExit('--far: "0,0,1!1.5,1,0", the errors to leave the policy\'s own choice, another one, and to go back')
    stages = tuple((int(k), int(m or 0)) for k, _, m in (y.partition(":") for y in x[2].split(",")))
    if any(m < 1 for _, m in stages[:-1]):
        raise SystemExit('--far: "256:3,256:2,512", how many go on after every stage but the last')
    return int(x[0]), int(x[1]), stages, np.array([float(w) for w in x[3].split(",")]), tuple(float(w) for w in x[4].split(",")) if len(x) == 5 else None, float(clear or 1e9), tuple(float(w) for w in (stay + ",0").split(",")[:3]) if stay else None


def distant(make, cands, pick, salt, n, gain, how, other=None, first=()):
    """--far (see the module docstring): the index to take and the record's numbers. pick: what `compare` took, other: the
    best of the others there, first: what its first round said of all. make(tag, K, cands, blinds) -> (value[b, c, k], illegal)."""
    ka, most, stages, w, extra, clear, stay = faraway(how)
    order = [j for j in (pick, other) if j is not None] + np.argsort(-np.asarray(first), kind="stable").tolist()
    if ka:
        v, ill = make(f"A{salt}", ka, cands, FAR_FIRST)
        n["illegal_forced"] += ill
        order = [pick, *np.argsort(-v.mean((0, 2)), kind="stable").tolist()]
    fin = [0]
    for j in order:
        if j not in fin and len(fin) < most:
            fin.append(j)
    if len(fin) < 2:
        return pick, {"near": pick, "fin": fin}
    n["far_asked"] += 1
    near = fin.index(pick) if stay else 0   # (kept to the end: what is taken has to beat it)
    left, V = list(range(len(fin))), [[] for _ in fin]   # (V[i]: the worlds of finalist i, [b, k] a stage)
    for s, (k, keep) in enumerate(stages):
        v, ill = make(f"B{salt}" + ("" if not s else f"-{s}"), k, [cands[fin[i]] for i in left], len(w))
        n["illegal_forced"] += ill
        for i, u in zip(left, np.moveaxis(v, 1, 0)):
            V[i].append(u)
        own = np.concatenate(V[0], 1)
        d = [w @ (np.concatenate(u, 1) - own[:, :sum(x.shape[1] for x in u)]) for u in V]   # (over the choice, world by world)
        v0, mean = float(own[0].mean()), np.array([x.mean() for x in d])
        if extra is None:
            least = margin([cands[j] for j in fin], float(own[-1].mean()))
        else:
            least = np.array([0.0 if not i or not ACTIONS[cands[j][0]].startswith("SELL_JOKER") else -extra[len(cands[j]) > 2] * v0 * (1 - v0) for i, j in enumerate(fin)])
        if s + 1 < len(stages):
            order = sorted(left, key=lambda i: least[i] - mean[i])
            top, k = order[0], len(d[0])
            still = [i for i in order[1:] if (gap := d[top] - d[i]).mean() - least[top] + least[i] <= clear * max(gap.std(ddof=1) / math.sqrt(k), 1e-9)]
            if not still:
                break
            left = [0, *[i for i in order if i and (i == top or i in still)][:keep]]
            if near not in left:
                left = [*left[:-1], near] if len(left) > 2 else [*left, near]
    if stay:
        err = lambda x: float(x.std(ddof=1)) / math.sqrt(len(x))   # noqa: E731
        if near and least[near] - mean[near] >= stay[2] * err(d[near]):   # (back to the policy's own choice)
            near = 0
        c = max((i for i in left if i), key=lambda i: mean[i] - least[i])
        gap = d[c] - d[near][:len(d[c])]   # (in the same worlds)
        took = fin[c] if c != near and gap.mean() - least[c] + least[near] > max(gain, stay[near > 0] * err(gap)) else fin[near]
    else:
        c = max(left, key=lambda i: mean[i] - least[i])
        took = fin[c] if mean[c] > (max(gain, least[c]) if extra is None else least[c]) else 0
    n["far_other"] += took != pick
    return took, {"near": pick, "fin": fin, "far": [[round(float(np.concatenate(u, 1)[b].mean()), 5) for u in V] for b in range(len(w))],
                  "far_se": [round(float(x.std(ddof=1)) / math.sqrt(len(x)), 5) for x in d], **({"far_n": [len(x) for x in d]} if len(stages) > 1 else {})}


def halve(make, cands, salt, n, gain, stages, inside=False):
    """`compare` with --halving: every stage but the last plays its worlds for the choice and the others that are left, and
    those with the best means over all worlds so far go on, if they are above the choice. The last decides alone."""
    left, total, seen, rec = list(range(1, len(cands))), np.zeros(len(cands)), 0, {}
    for i, (k, keep) in enumerate(stages):
        last = i + 1 == len(stages)
        v, ill = make(f"{'Q' if last else 'P'}{salt}" + (f"~{i}" if i and not last else ""), k, [cands[j] for j in (0, *left)])
        n["illegal_forced"] += ill
        n["worlds"] += v.size
        if not i:   # (all candidates in the same worlds, none of them picked by what it did there: labels for a network)
            rec["m1"] = [round(float(x), 4) for x in v.mean(1)]
            rec["s1"] = [round(float(x), 5) for x in (v - v[:1]).std(1, ddof=1) / math.sqrt(k)] if k > 1 else []
        if last:
            least = np.zeros(len(left)) if inside else margin(cands, float(v[0].mean()))[left]
            c = int(np.argmax(v[1:].mean(1) - least)) + 1
            d = v[c] - v[0]
            mu, se = float(d.mean()), float(d.std(ddof=1)) / math.sqrt(k)
            n["out_confirmed"] += 1
            rec.update(c=left[c - 1], v0=round(float(v[0].mean()), 4), d2=round(mu, 5), se2=round(se, 5))
            return (left[c - 1] if mu > max(gain, least[c - 1]) and mu > _W["a"].z * se else 0), rec
        total[left] += (v[1:] - v[0]).sum(1)
        seen += k
        left = sorted(left, key=lambda j: -total[j])[:keep]
        rec["c"] = left[0]
        left = [j for j in left if total[j] > 0]
        if not left:
            return 0, rec


@functools.lru_cache
def settling(how):
    """--settle's numbers: slack, kappa (for differences as shares of 1), z, floor (as a share), the worlds of the stages
    after the last, and by how many errors and by how much (as a share) one has to be better to leave the policy's own choice."""
    x = how.split()
    if len(x) not in (4, 5, 6):
        raise SystemExit('--settle takes "SLACK KAPPA Z FLOOR WORLDS,WORLDS [ERRORS,POINTS]"')
    stay = [float(v) for v in x[5].split(",")] if len(x) == 6 else [0.0, 0.0]
    if len(stay) != 2:
        raise SystemExit("--settle: ERRORS,POINTS, what it takes to leave the policy's own choice")
    return float(x[0]), 100 * float(x[1]), float(x[2]), float(x[3]) / 100, [int(k) for k in x[4].split(",")] if len(x) > 4 else [], (stay[0], stay[1] / 100)


def settle(make, cands, salt, n, gain, stages, how, inside=False):
    """`compare` with --halving and --settle: all worlds count, and those that are hard to tell apart get more."""
    slack, kappa, z, floor, more, stay = settling(how)
    left, own, rec = list(range(1, len(cands))), [], {}
    D = {j: np.zeros(0) for j in left}   # what each still there makes over the choice, world by world
    err = lambda d: float(d.std(ddof=1)) / math.sqrt(len(d)) if len(d) > 1 else 0.0   # noqa: E731
    for i, (k, keep) in enumerate([*stages, *((k, 2) for k in more)]):
        v, ill = make(f"P{salt}" + (f"~{i}" if i else ""), k, [cands[j] for j in (0, *left)])
        n["illegal_forced"] += ill
        n["worlds"] += v.size
        own.append(v[0])
        D = {j: np.concatenate([D[j], v[r] - v[0]]) for r, j in enumerate(left, 1)}
        if not i:   # (all candidates in the same worlds, none of them picked by what it did there: labels for a network)
            rec["m1"] = [round(float(x), 4) for x in v.mean(1)]
            rec["s1"] = [round(float(x), 5) for x in (v - v[:1]).std(1, ddof=1) / math.sqrt(k)] if k > 1 else []
        mean, se = {j: float(D[j].mean()) for j in left}, {j: err(D[j]) for j in left}
        least = np.zeros(len(cands)) if inside else margin(cands, float(np.concatenate(own).mean()))
        worth = {j: mean[j] - kappa * se[j] ** 2 - least[j] for j in left}
        order = sorted(left, key=lambda j: -(worth[j] if i + 1 >= len(stages) else mean[j]))
        c = order[0]
        rec["c"] = c
        if i + 1 < len(stages):
            left = [j for j in order[:keep] if mean[j] + slack * se[j] > 0]
            if not left:
                return 0, rec
            continue
        rec.update(v0=round(float(np.concatenate(own).mean()), 4), d2=round(mean[c], 5), se2=round(se[c], 5), k=len(D[c]))
        pick = c if worth[c] > gain and mean[c] - least[c] >= max(stay[0] * se[c], stay[1]) else 0
        close = lambda d: abs(float(d.mean())) < z * err(d) and err(d) > floor   # noqa: E731
        rivals = [j for j in order[1:keep] if close(D[c] - D[j])] if pick else []
        if i + 1 == len(stages) + len(more) or not (rivals or close(D[c])):
            n["out_confirmed"] += 1
            return pick, rec
        n["settled_on"] += 1
        left = [c, *rivals[:1]]


@functools.lru_cache
def least_chances(sure):
    """{kind of decision: the chance from which --sure leaves the search out}."""
    x = [float(v) for v in sure.split(",")]
    if len(x) not in (1, 3):
        raise SystemExit("--sure takes one chance, or three: inside the blinds, in shops, elsewhere")
    return dict(zip(("blind", "shop", "other"), x * 3 if len(x) == 1 else x))


def more_sure(how):
    """--sure-more's number of worlds and chance."""
    x = how.split()
    if len(x) != 2 or int(x[0]) < 1:
        raise SystemExit('--sure-more takes "WORLDS CHANCE"')
    return int(x[0]), float(x[1])


def sure(make, own, salt, n, kind):
    """--sure: whether the run is as good as won after the policy's own choice, so that a search has little to gain. With
    --sure-more that is asked again in more worlds: a loss in thirty shows in few of the first sixteen."""
    _W["chance"] = None
    if not getattr(_W["a"], "sure", ""):
        return False
    v, ill = make(f"S{salt}", SURE_WORLDS, [own])
    yes = bool(v.mean() >= least_chances(_W["a"].sure)[kind])
    if yes and (how := getattr(_W["a"], "sure_more", "")):
        more, least = more_sure(how)
        w, bad = make(f"T{salt}", more, [own])
        v, ill = np.concatenate([v, w], 1), ill + bad
        yes = bool(v.mean() >= least)
        n["sure_no_more"] += not yes
    _W["chance"] = float(v.mean())
    n["illegal_forced"] += ill
    n["sure_asked"] += 1
    n["sure"] += yes
    return yes


def safe(make, own, salt, a, n):
    """The labels' --safe: whether the policy's own choice wins the run in at least that share of SURE_WORLDS worlds: a
    label there would say next to nothing. make: as `compare`'s."""
    if a.safe > 1:
        return False
    v, ill = make(f"S{salt}", SURE_WORLDS, [own])
    n["illegal_forced"] += ill
    n["safe_asked"] += 1
    n["safe"] += (yes := bool(v.mean() >= a.safe))
    return yes


def other(env, inp, outs, have, make, K, n, leave=""):
    """The labels' --others: of the legal actions that are not in `have` (by verb), play or discard nothing and move no
    joker, each with the cards the policy finds likeliest, the one with the best mean in K worlds; None: there is none.
    leave (--others-not): how the names of verbs begin that are never tried, separated by commas."""
    skip = {op for op, _ in have} | MOVES
    ops = [o for o in np.flatnonzero(env.action_masks()).tolist() if o not in skip and not ACTIONS[o].startswith(("PLAY", "DISCARD", *filter(None, leave.split(","))))]
    if not ops:
        return None
    acts = with_picks(_W["vote"], inp, outs, ops)
    v, ill = make(K, acts)
    n["illegal_forced"] += ill
    n["others"] += 1
    return acts[int(v.mean(1).argmax())]


def inner_look(env, mask, rich=0):
    """Whether --inner 2 looks at a decision with PLAY or DISCARD legal: not on the last hand, but with --rich where a
    play beats the blind for certain."""
    if forced(mask) or env.deck_stats()["hands_left"] >= 2:
        return not forced(mask)
    return rich > 0 and any(q == 1.0 for _, q in env._core.clear_chances([], 64) or [])


def search(env, inp, seed, t, prev, n):
    """A decision with the win head's search: the action to take and its record (None if not searched)."""
    a = _W["a"]
    if getattr(a, "shift", "") and not hasattr(env, "holds"):
        env.holds, env.shifted = {}, set()
    if "voters" in _W:
        m = env.action_masks()
        _W["vote"] = _W["voters"][int(m[PLAY] or m[DISCARD])]
    try:
        act, rec = _search(a, env, inp, seed, t, prev, n)
    finally:
        _W["a"] = a   # (--danger's options are for this decision)
    if getattr(a, "shift", "") and act[0] in (no := SH.held(env, env.holds)):   # (the policy would sell it, in a blind say)
        outs, p = look(_W["vote"], inp)
        p = p.clone()
        p[list(no)] = 0.0
        act, rec = with_picks(_W["vote"], inp, outs, [int(p.argmax())])[0], None
        act = (act[0], list(act[1]))
        n["held"] += 1
    return act, rec


def _search(a, env, inp, seed, t, prev, n):
    first, mask = a, env.action_masks()
    blind = bool(mask[PLAY] or mask[DISCARD])
    kind, rich, t0 = KIND[stratum(mask)], getattr(a, "rich", 0), time.time()
    salt = int(np.random.SeedSequence([55, seed, t]).generate_state(1, np.uint64)[0])
    base, n_lines, re = told(env, prev)
    make = lambda tag, K, cs: worlds(base, n_lines, re, tag, K, cs)   # noqa: E731
    game, env, odds = env, unseen(env, f"U{salt}"), None
    if blind:
        choice = with_picks(_W["vote"], inp, *_choice(inp))[0]
        last = last_look(a, env, mask)
        if choice[0] in MOVES or not (last or inner_look(env, mask, rich)) or sure(make, choice, salt, n, kind):
            return (choice[0], list(choice[1])), None
        a, tab = instead(a, lasting(a.last)[2]) if last else in_danger(a, _W["chance"]), None
        plain, asked = make, a   # (for --second: without the plan's odds, which know the candidates below only)
        if getattr(a, "plan", ""):
            from . import plan as PL   # (which needs this module)
            tab = PL.known(env, a.plan, salt)
            if tab and not last and PL.planning(a.plan).stages_in:   # (it looks at every play and discard itself)
                a = instead(first, {"halving_in": PL.planning(a.plan).stages_in, "settle_in": "none"})
        _W["a"] = a
        top = inside_actions(env, _W["vote"], inp, *inside_set(a), salt, make, rich,
                             lambda tag, k: scripted(base, n_lines, re, tag, k), getattr(a, "use", 0), extras(a), getattr(a, "every", 0), getattr(a, "aims", 0))
        top += orders(env, choice, n)
        if last and mask[DISCARD]:
            have, width = {canon(*x[1]) for x in top}, len(choice[1])
            for cards in LH.best_discards(env, f"L{salt}", lasting(a.last)[0]):
                if canon(*(act := (DISCARD, tuple(cards + [-1] * (width - len(cards)))))) not in have:
                    top.append((0.0, act, "odds"))
        if tab:
            found = PL.plan(env, a.plan, salt, top, lambda tag, k: scripted(base, n_lines, re, tag, k), tab)
            if found:
                top, odds, raw = top + found[0], found[1], make
                if not PL.planning(a.plan).only:   # (the worlds that are lost are counted by the plan)
                    how, a = a.plan, instead(a, {"saves": ""})
                    _W["a"] = a
                    make = lambda tag, K, cs: (lambda v, ill: (PL.worth(v, [odds[canon(*c[:2])] for c in cs], how), ill))(*raw(tag, K, cs))   # noqa: E731
    else:
        last, top = False, top_actions(_W["vote"], inp, a.alts, a.pmin, verbs(a))
    act, one = top[0][1], len(top)
    keeps = SH.held(env, env.holds) if not blind and getattr(a, "shift", "") else ()   # (jokers that are not for sale yet)
    if keeps:
        top = [x for x in top if x[1][0] not in keeps] or top
        act, one = top[0][1], len(top)
    sell = "" if blind or act[0] in MOVES else getattr(a, "sell", "")
    if act[0] in MOVES or len(top) < 2 and not sell or not (blind or a.where in ("all", kind) and not sure(make, act, salt, n, kind)):
        return (act[0], list(act[1])), None
    if not blind:
        a = _W["a"] = in_danger(a, _W["chance"])
        if how := getattr(a, "again", ""):
            top += [(0.0, x) for x in rerolls(env, [x[1] for x in top], how)]
            one = len(top)
    if sell:
        alone, two = sales(env, _W["vote"], inp, {x[1][0] for x in top}, selling(sell)[0])
        alone, two = ([x for x in q if x[1][0] not in keeps] for q in (alone, two))
        top += alone
        one = len(top)
        top += two
        if len(top) < 2:
            return (act[0], list(act[1])), None
    if _W["checked"] < a.check:
        _W["checked"] += 1
        n["replay_checked"] += 1
        n["replay_bad"] += int(not BS.check_replay(game, base, n_lines, re))
    cands = [x[1] for x in top]
    _W["salt"] = salt % 2 ** 60   # (--plan-out)
    pick, rec = compare(make, cands, salt, n, a.gain_in if blind else a.gain, blind, env, lasting(a.last)[1] if last else None)
    how = getattr(a, "far", "") if not blind else PL.asking(a.plan, _W["chance"]) if odds else getattr(a, "far_in", "")
    if how:   # (where the plan knows the state, it and not the policy's play says whether the blind is beaten: --far-in leaves those decisions to again=)
        with mending(env, a, salt, tab) if blind else contextlib.nullcontext() as mended:
            pick, more = distant(lambda tag, K, cs, blinds: worlds(base, n_lines, re, tag, K, cs, blinds=blinds), cands, pick, salt, n, a.gain_in if blind else a.gain, how, rec.get("c"), rec.get("m1", ()))
        rec.update(more, **({"mended": 1} if mended else {}))
    if not blind and getattr(a, "shift", "") and "m1" in rec:
        new, say = SH.chosen(env, a.shift, cands[:one], rec["m1"], pick, env.shifted)
        if say:
            n["shifted"] += 1
            SH.note(env, say)
            pick, rec = new, {**rec, **say}
    took, again = cands[pick], {}
    if getattr(a, "second", ""):
        _W["a"] = asked if blind else a
        took, again = second(env, plain if blind else make, took, cands, salt, n, blind)
    n[f"{kind}_searched"] += 1
    n[f"{kind}_switched"] += pick > 0
    ds = env.deck_stats()
    two = [f"{ACTIONS[c[0]]}+{ACTIONS[c[2][0]]}" for c in cands[one:]]   # (the swaps have lists of their own: what reads the others expects single actions)
    if two and "m1" in rec:
        rec.update(m1=rec["m1"][:one], s1=rec["s1"][:one], m1_two=rec["m1"][one:])
    rec = {"t": t, "ante": int(ds["ante"]), "kind": kind, "ops": [ACTIONS[c[0]] for c in cands[:one]],
           "picks": [_cards(c[1]) for c in cands[:one]], "p": [round(x[0], 3) for x in top[:one]], **rec, "take": pick,
           **({"two": two, "p_two": [round(x[0], 3) for x in top[one:]]} if two else {}),
           **({"then": [int(took[2][0]), _cards(took[2][1])]} if len(took) > 2 else {}), **again,
           **({"again": {j: c.least for j, c in enumerate(cands) if isinstance(c, Again)}} if any(isinstance(c, Again) for c in cands) else {}),
           **({"odds": [round(odds[canon(*c[:2])], 4) for c in cands]} if odds else {}),
           **({"src": [x[2] for x in top]} if blind and rich else {}), **({"last": 1} if last else {}), **({"danger": round(_W["chance"], 4)} if a is not first and not last else {}), "secs": round(time.time() - t0, 2)}
    return (took[0], list(took[1])), rec


def search_loaded(env, inp, n, salt, make=None):
    """`search` with --inner 2 in the in-game bot, whose env is loaded from the game's state dump: the action to take
    instead of the policy's choice, or None; and the decision's record (None if not looked at). make: as `compare`'s
    (default: the worlds are played here)."""
    a, m, t0 = _W["a"], env.action_masks(), time.time()
    blind, rich, kind = bool(m[PLAY] or m[DISCARD]), getattr(a, "rich", 0), KIND[stratum(m)]
    if not inner_look(env, m, rich) if blind else forced(m):
        return None, None
    make = make or (lambda tag, K, cs: loaded_worlds(env, tag, range(K), cs))
    if blind:
        choice = with_picks(_W["vote"], inp, *_choice(inp))[0]
        if choice[0] in MOVES or sure(make, choice, salt, n, kind):
            return None, None
        top = inside_actions(env, _W["vote"], inp, *inside_set(a), salt, make, rich, use=getattr(a, "use", 0), extra=extras(a))
        top += orders(env, choice, n)
    else:
        top = top_actions(_W["vote"], inp, a.alts, a.pmin, verbs(a))
    if top[0][1][0] in MOVES or len(top) < 2 or not blind and sure(make, top[0][1], salt, n, kind):
        return None, None
    cands = [x[1] for x in top]
    pick, rec = compare(make, cands, salt, n, a.gain_in if blind else a.gain, blind, env)
    where = "inside" if blind else "outside"
    n[f"{where}_searched"] += 1
    n[f"{where}_switched"] += pick > 0
    rec = {"ante": int(env.deck_stats()["ante"]), "kind": kind, "ops": [ACTIONS[c[0]] for c in cands],
           "picks": [_cards(c[1]) for c in cands], "p": [round(x[0], 3) for x in top], **rec, "take": pick,
           **({"src": [x[2] for x in top]} if blind and rich else {}), "secs": round(time.time() - t0, 2)}
    return ((cands[pick][0], list(cands[pick][1])) if pick else None), rec


def leave_with_parent():
    """Ends this process when the one that started it is gone. A bot that is killed ends no process of its search, and each
    would wait for work for ever, with some 800 MB."""
    if (p := mp.parent_process()) is not None:
        threading.Thread(target=lambda: (mp.connection.wait([p.sentinel]), os._exit(1)), daemon=True).start()


def _start_worker(ckpt, head, a):
    leave_with_parent()
    os.environ["RAYON_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    cfg, cpu = DE.run_config(ckpt), torch.device("cpu")   # (the bot's settings, but only the first network)
    kw = env_kwargs({**cfg, "endless_ante": 8, "disable_softlocks": False})
    if know := getattr(a, "know", 0):   # as in the bot's own environment (bot.Pilot)
        kw["know_jokers"] = know
    net = DE.member(DE.several(ckpt)[0], cfg, cpu)
    add_head(net, head, ckpt)
    if a.int8:
        net = int8(net)
    _W.update(model=net, net=net, kw=kw, envs=[], a=a, checked=0, source=BalatroEnv(**kw))
    add_judge(a, int8 if a.int8 else lambda m: m)


def _worker_worlds(job):
    loaded, tag, ks, cands = job
    _W["source"].load_state(*loaded)
    return loaded_worlds(_W["source"], tag, ks, cands)


def no_memory(e) -> bool:
    """Whether a search ended with the error `e` for want of memory: a process that is killed says nothing itself."""
    return (isinstance(e, (BrokenProcessPool, MemoryError)) or "memory" in str(e).lower()   # (a helper's: "MemoryError: ...")
            or getattr(e, "winerror", None) in (8, 14, 1450, 1455) or getattr(e, "errno", None) == errno.ENOMEM)


class Workers:
    """Processes that play the worlds of the in-game bot's search with the win head. World k is the same game in
    whichever process it is played. When one dies, mostly for want of memory, half as many go on."""

    def __init__(self, ckpt, head, a, procs):
        self.args = ckpt, head, a
        if getattr(a, "int8", 0):
            os.environ["AZ_INT8"] = engine()   # (the same one in every process)
        self.begin(procs)

    def begin(self, procs):
        self.procs = procs
        self.pool = ProcessPoolExecutor(procs, mp.get_context("spawn"), _start_worker, self.args)

    def make(self, *loaded):
        """The `make` of the game loaded with env.load_state(*loaded)."""
        def go(tag, K, cands):
            while True:
                parts = max(1, min(self.procs // K, len(cands)))   # (fewer worlds than processes: the candidates are shared out too)
                shares = [(list(range(i, K, self.procs)), list(range(j, len(cands), parts)))
                          for i in range(min(K, self.procs)) for j in range(parts)]
                try:
                    out = list(self.pool.map(_worker_worlds, [(loaded, tag, ks, [cands[c] for c in cs]) for ks, cs in shares]))
                    break
                except (MemoryError, OSError, RuntimeError) as e:
                    if self.procs == 1 or not no_memory(e):
                        raise
                    print(f"a process of the search ended ({str(e) or type(e).__name__}); {self.procs // 2} go on", flush=True)
                    self.close()
                    self.begin(self.procs // 2)
            val = np.zeros((len(cands), K))
            for (ks, cs), (v, _) in zip(shares, out):
                val[np.ix_(cs, ks)] = v
            return val, sum(bad for _, bad in out)
        return go

    def close(self):
        ps = list((self.pool._processes or {}).values())
        self.pool.shutdown(wait=False, cancel_futures=True)
        for p in ps:   # (they may be in the middle of a world)
            p.kill()
        for p in ps:
            p.join()


def _cards(picks):
    return [int(c) for c in picks if c >= 0]


def _choice(inp):
    outs, p = look(_W["vote"], inp)
    return outs, [int(p.argmax())]


def kept(deck, seed):
    """--keep: the file of a game that is not over yet, beside --out (None: such a game is not kept)."""
    a = _W["a"]
    return f"{a.out}.{deck}.{seed}" if getattr(a, "keep", 0) > 0 and getattr(a, "out", None) else None


@torch.no_grad()
def play(deck, stake, seed):
    """One game of the bot with both searches (blind_play.play's loop). `acts`, its actions (op, cards), play it again
    (`again`), so every searched decision of the record can be seen again. --keep: a game that an earlier start of the
    job did not end goes on after the actions it kept; no decision depends on what came before but through the game."""
    model, cpu, limit = _W["model"], torch.device("cpu"), _W["a"].limit
    env = BalatroEnv(**{**_W["kw"], "record": True})
    env.set_deck(deck, stake)
    env.reset(seed=seed)
    path, old = kept(deck, seed), {}
    if path and os.path.exists(path):
        try:
            old = json.load(open(path))
        except ValueError:   # (a broken file: the game begins anew, and goes as it went)
            print(f"{path} cannot be read: the game begins anew", flush=True)
    until = getattr(_W["a"], "until", 0)
    t0, done, steps, ill, prev = time.time() - old.get("seconds", 0), False, 0, 0, -1
    n, recs, inner, acts, saved, worth = Counter(old.get("n", {})), old.get("looks", []), old.get("inner", []), [], time.time(), 0.0
    env.holds, env.shifted = {}, set()   # (--shift)
    for r in recs:
        if "shift" in r:
            SH.note(env, r)
    while not done:
        if steps < len(old.get("acts", [])):
            op, cards = old["acts"][steps]
            acts.append([op, cards])
            _, _, term, trunc, info = env.step((op, list(cards)))
            done, steps, prev = term or trunc, steps + 1, int(op)
            if prev == A_REORDER and env.free_codes():
                prev = -1
            ill += int(info["illegal"])
            continue
        if path and time.time() - saved > _W["a"].keep:
            with open(mine := f"{path}.{os.uname().nodename.split('.')[0] if hasattr(os, 'uname') else 'here'}-{os.getpid()}.tmp", "w") as f:
                json.dump({"acts": acts, "looks": recs, "inner": inner, "n": n, "seconds": round(time.time() - t0, 1)}, f)
            os.replace(mine, path)   # (a name of its own: a player that counted as gone may still be writing)
            saved = time.time()
        inp, m = _single_inputs(env, cpu), env.action_masks()
        late = limit > 0 and time.time() - t0 > limit
        n["late"] += late and not forced(m) and not (m[PLAY] or m[DISCARD])
        if (m[PLAY] or m[DISCARD]) and _W["a"].inner != 2 or forced(m) or late:
            a, _, _, pk, _, _ = model.act(*inp, amp=False, pick_fn=model.pick_cards, greedy=True)
            act = (int(a[0]), [int(c) for c in pk[0].tolist()])
            if _W["a"].inner == 1:
                new, rec = BP.search(env, act, seed, steps, prev, n)
                if rec is not None:
                    inner.append(rec["secs"])
                act = new if new is not None else act
        elif recs and recs[-1]["t"] == steps - 1 and "then" in recs[-1] and m[recs[-1]["then"][0]]:   # (--sell: what the sale was made for)
            act = (recs[-1]["then"][0], list(recs[-1]["then"][1]))
            n["swaps"] += 1
        else:
            act, rec = search(env, inp, seed, steps, prev, n)
            if rec is not None:
                recs.append(rec)
        by_worlds = recs and recs[-1]["t"] == steps and "last" in recs[-1] and max(recs[-1]["m1"]) > 0   # (--last)
        act, _ = guard(env, act, "short" if by_worlds else "odds", f"{seed}~{steps}")
        acts.append([int(act[0]), _cards(act[1])])
        _, _, term, trunc, info = env.step(act)
        done, steps, prev = term or trunc, steps + 1, int(act[0])
        if prev == A_REORDER and env.free_codes():
            prev = -1   # as in blind_search: a free step after the reorder cleared the reorder mark
        ill += int(info["illegal"])
        if not done and until and info["blinds"] and env.deck_stats()["ante"] > until:
            worth = float(lifted(chances([env]), [env])[0])
            break
    return {**({"worth": round(worth, 5), "dollars": int(env.deck_stats()["dollars"])} if until else {}), "won": bool(info["won"] and ill == 0), "ante": int(info["ante"]), "steps": steps, "illegal": ill,
            "truncated": bool(trunc), "dead_end": bool(info["dead_end"]), "n": dict(n), "looks": recs, "acts": acts,
            "inner_secs": round(sum(inner), 1), "out_secs": round(sum(r["secs"] for r in recs), 1),
            "seconds": round(time.time() - t0, 1)}


def again(env, r):
    """Plays a record of `play` again in `env`: yields the step number before every decision; returns the last info."""
    env.set_deck(r["deck"], r["stake"])
    env.reset(seed=r["seed"])
    for t, (op, cards) in enumerate(r["shop"]["acts"]):
        yield t
        _, _, term, trunc, info = env.step((op, cards))
    return {**info, "done": term or trunc}


def play_job(job):
    deck, stake, seed = job
    r = {"deck": deck, "stake": stake, "seed": seed, "shop": play(deck, stake, seed)}
    if _W["a"].with_base:
        r["search"] = BP.play(deck, stake, seed, "search" if _W["a"].inner else "none")
    return r


@torch.no_grad()
def collect_job(job):
    """A game of the vote with the guard `odds`: one uniformly drawn decision inside its blinds that --inner 2 would
    look at (choices that move jokers count as looked at), as section 49's points."""
    deck, stake, seed = job
    env, vote, cpu = BalatroEnv(**{**_W["kw"], "record": True}), _W["vote"], torch.device("cpu")
    env.set_deck(deck, stake)
    env.reset(seed=seed)
    rng = np.random.default_rng([57, seed])
    done, steps, ill, prev, seen, keep = False, 0, 0, -1, 0, None
    while not done:
        inp, m = _single_inputs(env, cpu), env.action_masks()
        act = with_picks(vote, inp, *_choice(inp))[0]
        if (m[PLAY] or m[DISCARD]) and inner_look(env, m):
            seen += 1
            if rng.random() < 1.0 / seen:
                header, lines = _script_lines(env.script())
                keep = {"script": "\n".join([header, *lines]) + "\n", "n": len(lines), "reordered": prev == A_REORDER,
                        "ante": int(env.deck_stats()["ante"]), "step": steps, "k": seed % 1_000_000, "stratum": 0}
        do, _ = guard(env, (act[0], list(act[1])), "odds", f"{seed}~{steps}")
        _, _, term, trunc, info = env.step(do)
        done, steps, prev = term or trunc, steps + 1, int(do[0])
        if prev == A_REORDER and env.free_codes():
            prev = -1
        ill += int(info["illegal"])
    return {**(keep or {}), "of": seen, "won": bool(info["won"] and ill == 0), "illegal": ill}


def point_job(p):
    """One recorded decision: the search's numbers, and the challenger against the choice in --full worlds to the end of
    the run (whether or not the confirm would take it)."""
    a, n, t0 = _W["a"], Counter(), time.time()
    env, pool = _W["scratch"], StartPool()
    re = "dbg_reordered\n" if p["reordered"] else ""
    pid = pool.add(p["script"] + re, p["n"] + bool(re))
    env.set_start(pool, pid, reseed=False)
    env.reset(seed=0)
    inp, salt = _single_inputs(env, torch.device("cpu")), int(np.random.SeedSequence([56, p["k"], p["step"]]).generate_state(
        1, np.uint64)[0])
    top = (inside_actions(env, _W["vote"], inp, *inside_set(a), salt, extra=extras(a)) if p["stratum"] == 0
           else top_actions(_W["vote"], inp, a.alts, a.pmin))
    r = {k: p[k] for k in ("k", "stratum", "of", "ante", "step")}
    r.update(ops=[ACTIONS[x[1][0]] for x in top], p=[round(x[0], 3) for x in top], searched=False)
    if top[0][1][0] in MOVES or len(top) < 2:
        return r
    cands = [x[1] for x in top]
    make = lambda tag, K, cs, end=False: worlds(p["script"], p["n"], re, tag, K, cs, end)   # noqa: E731
    pick, rec = compare(make, cands, salt, n, a.gain_in if p["stratum"] == 0 else a.gain, p["stratum"] == 0)
    r.update(searched=True, take=pick, secs=round(time.time() - t0, 2), **rec)
    if "d2" in rec and a.full:
        v, ill = make(f"F{salt}", a.full, [cands[0], cands[rec["c"]]], True)
        n["illegal_forced"] += ill
        r.update(full=a.full, w0=int(v[0].sum()), w1=int(v[1].sum()), only1=int((v[1] > v[0]).sum()),
                 only0=int((v[0] > v[1]).sum()))
    return {**r, "illegal_forced": n["illegal_forced"], "seconds": round(time.time() - t0, 1)}


def finished(path):
    """The complete records of an earlier start of the same job (a requeued one); a half-written last line goes."""
    if not os.path.exists(path):
        return []
    lines = [ln for ln in open(path) if ln.endswith("\n")]
    with open(path + ".keep", "w") as f:
        f.writelines(lines)
    os.replace(path + ".keep", path)
    return [json.loads(ln) for ln in lines]


def _ci(x):
    x = np.asarray(x, float)
    return float(x.mean()), 1.96 * float(x.std(ddof=1)) / math.sqrt(len(x))


def read(files, base):
    recs = [json.loads(ln) for f in files for ln in open(f)]
    b = {(r["deck"], r["seed"]): r["search"] for f in base for r in map(json.loads, open(f))}
    b.update({(r["deck"], r["seed"]): r["search"] for r in recs if "search" in r})
    rs = [r for r in recs if (r["deck"], r["seed"]) in b]
    print(f"{len(recs)} games, {len(rs)} with their base game")
    w = np.array([r["shop"]["won"] for r in recs], float)
    mu, h = _ci(w)
    print(f"with the search outside the blinds {100 * mu:.2f}% [{100 * (mu - h):.2f}, {100 * (mu + h):.2f}]")
    if rs:
        x, y = np.array([r["shop"]["won"] for r in rs], float), np.array([b[r["deck"], r["seed"]]["won"] for r in rs], float)
        mu, h = _ci(x - y)
        print(f"PAIRED: {100 * x.mean():.2f}% against {100 * y.mean():.2f}%, difference {100 * mu:+.2f} points "
              f"[{100 * (mu - h):+.2f}, {100 * (mu + h):+.2f}] (+{int((x > y).sum())} / -{int((x < y).sum())})")
    n = Counter()
    for r in recs:
        n.update(r["shop"]["n"])
    print("counts: " + ", ".join(f"{k} {v}" for k, v in sorted(n.items())))
    G = len(recs)
    for kind in KIND.values():
        looks = [x for r in recs for x in r["shop"]["looks"] if x["kind"] == kind]
        if looks:
            print(f"  {kind}: per game searched {len(looks) / G:.1f}, confirmed {sum('d2' in x for x in looks) / G:.1f}, "
                  f"switched {sum(x['take'] > 0 for x in looks) / G:.1f}, seconds {sum(x['secs'] for x in looks) / G:.0f}")
    looks = [x for r in recs for x in r["shop"]["looks"]]
    print(f"illegal steps {sum(r['shop']['illegal'] for r in recs)}, truncated {sum(r['shop']['truncated'] for r in recs)}; "
          f"per game: searched {len(looks) / G:.1f}, confirmed {sum('d2' in x for x in looks) / G:.1f}, switched "
          f"{sum(x['take'] > 0 for x in looks) / G:.1f}; seconds per game: outside {np.mean([r['shop']['out_secs'] for r in recs]):.0f}, "
          f"inside {np.mean([r['shop']['inner_secs'] for r in recs]):.0f}, all {np.mean([r['shop']['seconds'] for r in recs]):.0f}")
    c = Counter(f"{x['ops'][0].rstrip('0123456789_')} -> {(x['ops'] + x.get('two', []))[x['take']].rstrip('0123456789_')}" for x in looks if x["take"])
    for k, v in c.most_common(25):
        print(f"    {k:32s} {v / G:.2f} per game")


def read_points(files):
    rs = [json.loads(ln) for f in files for ln in open(f)]
    se = [r for r in rs if r["searched"]]
    ch = [r for r in se if "w1" in r]
    print(f"{len(rs)} points, searched {len(se)}, with a challenger {len(ch)}, forced actions illegal "
          f"{sum(r.get('illegal_forced', 0) for r in rs)}")
    if len(ch) < 10:
        return
    x = np.array([r["d2"] for r in ch])
    s = np.array([r["se2"] for r in ch])
    y = np.array([(r["w1"] - r["w0"]) / r["full"] for r in ch])
    A = np.stack([np.ones(len(x)), x], 1)
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    e = y - A @ beta
    cov = np.linalg.inv(A.T @ A) @ (A.T * e ** 2) @ A @ np.linalg.inv(A.T @ A)
    print(f"true gain = a + b x leaves' gain: a {100 * beta[0]:+.2f} +- {196 * math.sqrt(cov[0, 0]):.2f} points, "
          f"b {beta[1]:+.3f} +- {1.96 * math.sqrt(cov[1, 1]):.3f}; leaves' standard error per decision "
          f"{100 * float(np.median(s)):.2f} points")
    for q0, q1 in zip((-1, -0.01, 0, 0.005, 0.01, 0.02, 0.03, 0.05), (-0.01, 0, 0.005, 0.01, 0.02, 0.03, 0.05, 1)):
        k = (x > q0) & (x <= q1)
        if k.sum() > 2:
            m, h = _ci(y[k])
            print(f"    leaves {100 * q0:+.1f} to {100 * q1:+.1f}: {int(k.sum()):4d} points, leaves {100 * x[k].mean():+.2f}, "
                  f"true {100 * m:+.2f} [{100 * (m - h):+.2f}, {100 * (m + h):+.2f}]")
    n_games = {st: len({r["k"] for r in rs if r["stratum"] == st}) for st in {r["stratum"] for r in rs}}
    of = np.array([r["of"] for r in ch], float)
    st = np.array([r["stratum"] for r in ch])
    for z in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5):
        for margin in (0.0, 0.01, 0.02):
            take = (x > margin) & (x > z * s)
            out = []
            for k, name in KIND.items():
                if k not in n_games:
                    continue
                t, N = take & (st == k), n_games[k]
                g = np.concatenate([y[t] * of[t], np.zeros(N - int(t.sum()))])
                m, h = _ci(g)
                out.append(f"{name}: {of[t].sum() / N:5.1f} switches per game, {100 * m:+6.1f} +- {100 * h:4.1f} points")
            print(f"  z {z:.1f} margin {margin:.2f}: mean true gain of {int(take.sum()):4d} switches "
                  f"{100 * y[take].mean() if take.any() else 0:+.2f}; summed over a game  " + "; ".join(out))


def arguments():
    """What this program takes."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoint", nargs="?")
    ap.add_argument("--head", default="", help="win_leaf's head of the first network")
    ap.add_argument("--read", nargs="+")
    ap.add_argument("--base", nargs="*", default=[], help="blind_play's records of the same games")
    ap.add_argument("--read-points", nargs="+")
    ap.add_argument("--random-net", type=int, help="local checks: an untrained net of this seed, no checkpoint")
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--games", type=int, default=64, help="games per deck")
    ap.add_argument("--k0", type=int, default=0)
    ap.add_argument("--decks", default="b_blue")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--where", choices=("all", "shop", "other"), default="all")
    ap.add_argument("--alts", type=int, default=3)
    ap.add_argument("--pmin", type=float, default=0.05)
    ap.add_argument("--k1", type=int, default=16)
    ap.add_argument("--k2", type=int, default=48)
    ap.add_argument("--z", type=float, default=1.0)
    ap.add_argument("--gain", type=float, default=0.0)
    ap.add_argument("--gain-in", type=float, default=0.0, help="--gain inside the blinds (--inner 2)")
    ap.add_argument("--alts-in", type=int, default=4)
    ap.add_argument("--rich", type=int, default=0, help="--inner 2: compare all plays that beat the blind for certain (this many at "
                    "most; 160 in docs/03 section 64), on the last hand too (0: no)")
    ap.add_argument("--use", type=int, choices=(0, 1), default=0, help="--inner 2: compare every consumable in hand that can be used too")
    ap.add_argument("--order", type=int, choices=(0, 1), default=0, help="--inner 2: compare putting the jokers in the choice's best order first too")
    ap.add_argument("--add", default="", metavar="verbs,most,plan", help="--inner 2: compare these plays too (docs/03 section 91)")
    ap.add_argument("--pmin-in", type=float, help="--pmin inside the blinds (default: the same)")
    ap.add_argument("--more", default="", metavar="VERB,...", help="outside the blinds: compare every legal action with one of these verbs too")
    ap.add_argument("--halving", default="", metavar="STAGES", help='"16:4 32:2 96:2": 16 worlds for all candidates, 32 more for the best 4 '
                    "besides the choice, then for 2 of them 96 that decide (instead of --k1 and --k2)")
    ap.add_argument("--settle", default="", metavar="HOW", help='"1 0.3 2 0.3 192,384": all worlds of --halving count, and more are played where '
                    "the best two are hard to tell apart (docs/03 section 97; see above)")
    ap.add_argument("--settle-in", default="", metavar="HOW", help='--settle inside the blinds (default: the same; "none": not there)')
    ap.add_argument("--halving-in", default="", metavar="STAGES", help="--halving inside the blinds (default: the same)")
    ap.add_argument("--sell", default="", metavar="HOW", help='"8 0.04": outside the blinds compare selling each joker too, and the 8 '
                    "likeliest swaps of one for something else (docs/03 section 99; see above)")
    ap.add_argument("--again", default="", metavar="DOLLARS", help='"0 10 25": outside the blinds compare rerolling on and on too, while so '
                    "many dollars stay (docs/03 section 125; see above)")
    ap.add_argument("--far", default="", metavar="HOW", help='"32 5 256 0,0,1": outside the blinds, ask again what the search took, in worlds that '
                    "go on until three blinds are beaten (docs/03 section 104; see above)")
    ap.add_argument("--far-in", default="", metavar="HOW", help="as --far, inside the blinds (docs/03 section 151; see above)")
    ap.add_argument("--last", default="", metavar="HOW", help='"3 32:6 64:3 192:2": on the last hand of a blind that no play beats for certain, '
                    "compare too, with so many of the discards after which a play most often beats it, in these stages (docs/03 section 102)")
    ap.add_argument("--retry", default="", metavar="HOW", help='"WHO WHO ...;OUT0 OUT1 ...;IN0 IN1 ...[;HANDS0 ...;DISCARDS0 ...]": a lost world is played '
                    "once more by each of these networks (checkpoints; other: of the first network and --small's the one that did not play it; drawn: "
                    "the one that did, with drawn choices), and "
                    "the share of such a blind that the search really loses too is the number that belongs to how many of them beat it, outside "
                    "the blinds and inside (there times two more, by the hands and the discards left), in the place of --saves' (docs/03 section 150)")
    ap.add_argument("--judge", default="", metavar="J.pt", help="this network of ours/judge.py says the chance to win where a world ends")
    ap.add_argument("--also", default="", metavar="CKPT+HEAD", help="the chance to win where a world ends is the mean of the win head's "
                    "and this other network's with its own (docs/03 section 99); CKPT+HEAD+HEAD...: heads on both networks' readouts say it alone, "
                    "by their mean (section 100)")
    ap.add_argument("--also-share", type=float, default=0.5, help="the share of --also's network in that mean")
    ap.add_argument("--lift", default="", metavar="NUMBERS", help='"A B C D [E]": the win head\'s chances as those of a run that is '
                    "searched on (docs/03 section 99; see above)")
    ap.add_argument("--know", type=int, choices=(0, 1), default=0, help="1: a joker that the Amber Acorn turned over is known "
                    "again as soon as a hand shows what no other one does, as in the bot (docs/03 sections 62 and 123)")
    ap.add_argument("--bend", default="", metavar="FILE.npz", help="a correction of the win head's chances from its readout, fitted on "
                    "games that the search played (docs/03 section 119; with --lift; see above)")
    ap.add_argument("--shift", default="", metavar="FILE.json", help="outside the blinds, up to ante 4: take a kind of choice that the "
                    "search passes over where recorded games say it is worth more (ours/shift.py, docs/03 section 121)")
    ap.add_argument("--saves", default="", metavar="NUMBERS", help='"OUT IN0 IN1 ...": the share of the blinds lost in the worlds that the '
                    "search would lose too (docs/03 section 99; see above)")
    ap.add_argument("--deep", default="", metavar="STAGE", help='"0.03 48 2": inside a blind that is lost in at least 3 percent of '
                    "the worlds, the choice and the best 2 others in 48 more, where a small search plays on (ours/deep.py; with --halving)")
    ap.add_argument("--sure", default="", metavar="X[,Y,Z]", help="no search where the policy's choice alone wins the run with "
                    "chance X or more in a few worlds (X inside the blinds, Y in shops, Z elsewhere; docs/03 section 70)")
    ap.add_argument("--sure-more", default="", metavar='"WORLDS CHANCE"', help="where --sure's few worlds say so, so many more are asked: below this "
                    "chance in all of them the search goes on after all (docs/03 section 150)")
    ap.add_argument("--every", type=int, default=0, help="--inner 2: compare all cards that can be played or discarded, at most this many "
                    "of each (docs/03 section 107; for --danger)")
    ap.add_argument("--second", default="", metavar="HOW", help='"0.985 400 16:24 32:8 128:3 192:2;SELL_CONS,REROLL_BOSS": ask again what the '
                    "search took, against other cards for a consumable, other orders and other verbs (docs/03 section 150)")
    ap.add_argument("--aims", type=int, default=0, help="--inner 2: compare all cards that a consumable in hand can be used on, at "
                    "most this many of each (docs/03 section 109; for --danger)")
    ap.add_argument("--plan", default="", metavar="HOW", help='"600 12 36 0.003 3 3 0 0.997;0:32 64:128 16:512 8:4000": inside the blinds, '
                    "the simulator's plan of the blind says how likely each candidate beats it (ours/plan.py, docs/03 section 113)")
    ap.add_argument("--plan-out", default="", metavar="HOW", help='"300 24 30 0.6 1.1": outside the blinds, the simulator\'s plan says how likely '
                    "the blind that a world enters is beaten (ours/plan.py, docs/03 section 115)")
    ap.add_argument("--helpers", type=int, default=0, metavar="N", help="every one of the --workers has its worlds played by N more processes "
                    "(one game is over sooner, and as many games in all take a little more; where processes can be forked)")
    ap.add_argument("--until", type=int, default=0, metavar="ANTE", help="a trial: games end when this ante is behind them; their record has "
                    "what they are worth then (0 for a lost one)")
    ap.add_argument("--follow", default="", metavar="RULE", help='the rule of ours/last_hand.py for the last hands in the worlds: short, '
                    'or odds, or "odds 2:40 4:12 8:1" with the stages in which it chooses a discard (default: short; docs/03 section 109)')
    ap.add_argument("--danger", default="", metavar="HOW", help='"0.95;halving_in=64:6 128:3 192:2;settle=...": these options where the '
                    "policy's choice alone wins with less than this chance (docs/03 section 107; needs --sure)")
    ap.add_argument("--stages", default="", help='the search of the best discard in stages, "8:60 8:20 16:1" in docs/03 section '
                    "61.4: 8 worlds for all, then 8 more for the best 60, 16 more for the best 20 (last_hand.STAGES)")
    ap.add_argument("--bf16", type=int, default=0)
    ap.add_argument("--int8", type=int, default=0, help="1: the worlds' network in 8-bit integers (int8.py)")
    ap.add_argument("--small", default="", metavar="SMALL.pt", help="this network plays the worlds in the place of the checkpoint's first, "
                    "which still judges where they end (shrink.py)")
    ap.add_argument("--voter", default="", metavar="CKPT", help="this network names the choice and the other candidates in the place of the "
                    "checkpoint's, which still judges where the worlds end (docs/03 section 127)")
    ap.add_argument("--voter-where", choices=("all", "in"), default="all", help="in: --voter's only inside the blinds")
    ap.add_argument("--small-from", type=int, default=1, metavar="ANTE", help="--small's network plays the worlds from this ante on (docs/03 "
                    "sections 114 and 115: it is better from ante 3 on, and no better before)")
    ap.add_argument("--own", default="", metavar='"HEAD.pt SHARE"', help="--small's network has this win head of its own: where a world ends the "
                    "chance is the first network's and SHARE of what this one says more (docs/03 section 143)")
    ap.add_argument("--inner", type=int, choices=(0, 1, 2), default=1, help="the search inside the blinds: none, blind_play's, "
                    "or with the win head")
    ap.add_argument("--limit", type=float, default=0.0, help="seconds after which a game goes on without the search "
                    "outside the blinds (0: none), so that no game takes much longer than the others")
    ap.add_argument("--keep", type=float, default=0.0, metavar="SECONDS", help="keep the games that are not over yet, this often: "
                    "the same command goes on with them (0: they begin again)")
    ap.add_argument("--hunt", default="", metavar="DIR", help="play the games that DIR asks for, one after the other (ours/hunt.py: a long "
                    "run of won games; docs/03 section 101) with --workers processes; no --games, no --out")
    ap.add_argument("--collect", action="store_true", help="record decisions inside the blinds for --points")
    ap.add_argument("--with-base", type=int, default=0, help="1: play each game without the search outside too")
    ap.add_argument("--points", default="")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--full", type=int, default=256)
    # blind_play's settings of the search inside the blinds
    ap.add_argument("--screen", type=int, default=32)
    ap.add_argument("--margin", type=int, default=2)
    ap.add_argument("--draws", type=int, default=64)
    ap.add_argument("--others", type=int, default=7)
    ap.add_argument("--check", type=int, default=20)
    ap.add_argument("--out")
    return ap


def settings(argv=None):
    """The options `argv` (default: the command line's), checked."""
    ap = arguments()
    a = ap.parse_args(argv)
    if a.danger:
        if not a.sure or any(set(o) - set(vars(a)) for _, o in danger(a.danger)):
            ap.error("--danger needs --sure, and takes options of this program")
        for x, _ in danger(a.danger):
            in_danger(a, x - 1e-9)
    following(a.follow)
    if a.sure_more:
        more_sure(a.sure_more)
    if a.last:
        if set(new := lasting(a.last)[2]) - set(vars(a)):
            ap.error("--last takes options of this program")
        instead(a, new)
    return a


def main(argv=None):
    a = settings(argv)
    if a.read:
        return read(a.read, a.base)
    if a.read_points:
        return read_points(a.read_points)
    if a.hunt:
        from . import hunt
        a.out = f"{a.hunt}/keep/g"   # (where `kept` puts the games that are not over)
        deck = a.decks
        note = str(a.checkpoint or f"random{a.random_net}")
        return hunt.players(a.hunt, a.workers, lambda: _init(a.checkpoint, a.head, a), lambda seed: {**play_job((deck, a.stake, seed)), "checkpoint": note}, DE.DECKS.index(deck))
    if a.points:
        jobs, fn = json.load(open(a.points))["points"][a.part::a.parts], point_job
        key, name = (lambda j: (j["k"], j["stratum"])), (lambda r: (r["k"], r["stratum"]))
    else:
        decks = DE.DECKS if a.decks == "all" else a.decks.split(",")
        jobs, fn = DE.games_list(decks, a.stake, a.games, DE.DEV_BASE + a.k0), play_job
        key, name = (lambda j: (j[0], j[2])), (lambda r: (r["deck"], r["seed"]))
    t0 = time.time()
    if a.collect:
        with mp.get_context("fork" if hasattr(os, "fork") else "spawn").Pool(
                a.workers, initializer=_init, initargs=(a.checkpoint, a.head, a)) as pool:
            gs = pool.map(collect_job, jobs, chunksize=1)
        pts = [g for g in gs if "script" in g]
        meta = {"checkpoint": str(a.checkpoint), "games": len(gs), "k0": a.k0, "won": sum(g["won"] for g in gs),
                "illegal": sum(g["illegal"] for g in gs), "per_game": float(np.mean([g["of"] for g in gs])),
                "seconds": round(time.time() - t0)}
        with open(a.out + ".tmp", "w") as f:
            json.dump({"meta": meta, "points": pts}, f)
        os.replace(a.out + ".tmp", a.out)
        return print(json.dumps({**meta, "points": len(pts)}))
    done = finished(a.out)
    jobs = [j for j in jobs if key(j) not in {name(r) for r in done}]
    if done:
        print(f"{len(done)} records of an earlier start kept, {len(jobs)} jobs to do", flush=True)
    ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
    with ctx.Pool(a.workers, initializer=_init, initargs=(a.checkpoint, a.head, a)) as pool, open(a.out, "a") as f:
        for r in pool.imap_unordered(fn, jobs, chunksize=1):
            r.update(checkpoint=str(a.checkpoint or f"random{a.random_net}"))
            f.write(json.dumps(r) + "\n")
            f.flush()
            if a.keep > 0 and not a.points and os.path.exists(old := f"{a.out}.{r['deck']}.{r['seed']}"):
                os.remove(old)   # (the game is over, and its record written)
    print(f"{len(jobs)} jobs, {time.time() - t0:.0f} s -> {a.out}")
    (read_points if a.points else lambda fs: read(fs, []))([a.out])


if __name__ == "__main__":
    main()
