"""OURS (Balatro model docs/03 section 113): the simulator's plan of a blind (sim/src/plan.rs) in the search of ours/shop_play.py.

In the worlds of the search the raw policy plays the rest of the blind, and it loses many that need not be lost. The plan says how
likely each play and discard is to lead to a beaten blind when plays and discards go on nearly as well as the cards allow: a table of
values, fitted on hands dealt from the cards that are left, then every move tried in the real state with the cards it draws. With
--plan a candidate counts that chance times what the run is worth once the blind is beaten, and only the latter comes from the worlds.

--plan "DEALS DRAWS BINS BONUS PLAYS DISCARDS AIMS SURE;STAGES[;KEY=VALUE...]": the size of the table, the value of a hand left over in
it; the plan's PLAYS best plays and DISCARDS best discards are candidates too. Where its best move beats the blind with a chance of SURE or
more, everything that is neither a play nor a discard has that chance too; below, the chance of the plan's best move after it, with a
table of its own. AIMS: where that chance is below AIM_BELOW, all cards that each consumable in hand can be used on (so many at most)
are tried with the plan, and the two best uses are candidates. STAGES as for --halving: how many moves go on with how many draws.
  lift=A B    puts right what the table says while discards are left (sim::plan::PlanSize)
  jokers=N    no plan with more than N jokers
  ante=N      no plan after ante N
  trust=X     the plan knows nothing of consumables kept for later and of jokers sold or moved. Where it says that the candidates lose
              more often than the raw policy lost their worlds, its losses are scaled down to those (X: worlds' worth of doubt)
  mix=X       of what a candidate loses, a share X is what its worlds lost
  only=1      the plan's moves are candidates, and the worlds judge them as they judge the others
  worlds=STAGES   where the plan knows the state, a decision (but not a last hand) has these stages as --halving-in, no --settle and
              nothing of --danger: the plan looks at every play and discard itself
  again=HOW   where the plan knows the state, what the search took is asked again as --far does it (HOW as there, for one blind:
              "0 4 256:3,256:2,512~3 1"), in worlds that are played nearly as the blind will be: by the policy, but where the plan
              knows a play or discard that beats the blind more often, by the plan (docs/03 section 151). "HOW|0.985:HOW|0.955:HOW": other
              ones where the run's chance (the worlds of --sure) is less than that (docs/03 section 161)
  below=X     again= only where that chance is less than X (default: everywhere; docs/03 section 158)
  hand=N      again=, mend=: not where the hand has more than N cards, in the decision or later in a world: the time of the question goes
              with the number of plays and discards, 436 for 8 cards and 6944 for 14 (Turtle Bean): one decision took hours (docs/03 section 171)
  mend=N      up to ante N the worlds of --far-in are played like that too, in the blind of the decision; after it by the policy alone

--plan-out "DEALS DRAWS BINS A B[;KEY=VALUE...]" (docs/03 section 115), outside the blinds: a world of a candidate goes on until a blind
is beaten, and the raw policy that plays it loses blinds that need not be lost. Where a world enters a blind the plan knows, the chance to
beat it is the table's before a hand is seen, put right by logit x -> A + B x (measured on blinds that the search played), and the world
only says what the run is worth once it is beaten.
  jokers=N    not with more than N jokers
  ante=N      not after ante N
  mix=X       of what the blind takes, a share X is what the worlds lost there
"""
import functools
import math
import random
from types import SimpleNamespace

import numpy as np

from ..env import SEL_VERBS
from . import last_hand as LH
from .blind_search import _is_play
from .branch_gain import canon
from .last_hand import DISCARD, PLAY

AIM_BELOW = 0.97
AIM_STAGES = ((0, 16), (32, 64))
AIMED = 2        # uses of consumables that become candidates
OWN = 16         # so many beaten worlds of a candidate weigh as much as what all candidates say together
UNKNOWN = 0.9    # what a run is worth after a blind that no world beats
MEND = ((0, 16), (24, 64), (6, 256))   # (again=: the stages of the plan in the worlds)
AS_GOOD = (0.005, 0.002)   # (again=: so much less likely to beat the blind a play or discard of the policy's may be; where it is as good as beaten)


@functools.lru_cache
def planning(how):
    """--plan's settings."""
    numbers, *more = how.split(";")
    x, keys = numbers.split(), dict(kv.split("=", 1) for kv in more[1:])
    if len(x) != 8 or not more or set(keys) - {"lift", "jokers", "ante", "trust", "mix", "only", "worlds", "again", "below", "mend", "hand"}:
        raise SystemExit('--plan takes "DEALS DRAWS BINS BONUS PLAYS DISCARDS AIMS SURE;STAGES[;KEY=VALUE...]"')
    a, b = (float(v) for v in keys.get("lift", "0 0").split())
    return SimpleNamespace(size=(int(x[0]), int(x[1]), int(x[2]), float(x[3])), plays=int(x[4]), discards=int(x[5]), aims=int(x[6]),
                           sure=float(x[7]), stages=[*LH.stages(more[0])], lift=(a, b), jokers=int(keys.get("jokers", 99)), ante=int(keys.get("ante", 99)),
                           trust=float(keys.get("trust", 0)), mix=float(keys.get("mix", 0)), only=keys.get("only", "0") == "1", stages_in=keys.get("worlds", ""),
                           again=keys.get("again", ""), below=float(keys.get("below", 2)), mend=int(keys.get("mend", 0)), hand=int(keys.get("hand", 99)))


def asking(how, chance):
    """What again= says where the run's chance is `chance` ("": nothing is asked)."""
    p = planning(how)
    first, *less = p.again.split("|")
    if chance >= p.below:
        return ""
    return min((float(x), y) for x, _, y in [("9", "", first), *(z.partition(":") for z in less)] if chance < float(x))[1]


def table(env, p, seed):
    return env._core.plan_table(*p.size, seed, p.lift)


def known(env, how, salt, everywhere=False):
    """The plan's table of the blind env is in; None where the plan does not know the state (or is not wanted: jokers=, ante=;
    but everywhere)."""
    p = planning(how)
    if not everywhere and (len(env._core.joker_ids()) > p.jokers or int(env.deck_stats()["ante"]) > p.ante):
        return None
    return table(env, p, salt % 2 ** 60)


@functools.lru_cache
def outside(how):
    """--plan-out's settings."""
    numbers, *more = how.split(";")
    x, keys = numbers.split(), dict(kv.split("=", 1) for kv in more)
    if len(x) != 5 or set(keys) - {"jokers", "ante", "mix"}:
        raise SystemExit('--plan-out takes "DEALS DRAWS BINS A B[;KEY=VALUE...]"')
    return SimpleNamespace(size=(int(x[0]), int(x[1]), int(x[2])), a=float(x[3]), b=float(x[4]), jokers=int(keys.get("jokers", 99)),
                           ante=int(keys.get("ante", 99)), mix=float(keys.get("mix", 0)))


def entered(env, how, seen, seed):
    """--plan-out: the chance to beat the blind that env has just entered, before a hand is seen; NaN where the plan does not know it.
    `seen`: what was asked before, for worlds that enter the same blind alike. One seed for a decision: its candidates meet the same hands."""
    p, core = outside(how), env._core
    ds = env.deck_stats()
    if int(ds["ante"]) > p.ante or len(core.joker_ids()) > p.jokers:
        return math.nan
    key = core.plan_key()
    if key not in seen:
        x = core.plan_start(*p.size, seed)
        if x is None:
            seen[key] = math.nan
        else:
            x = min(max(x, 1e-6), 1 - 1e-6)
            seen[key] = 1 / (1 + math.exp(-(p.a + p.b * math.log(x / (1 - x)))))
    return seen[key]


def cards_of(act):
    return [int(c) for c in act[1] if c >= 0]


def best_chance(env, p, seed, tab=None, stages=None):
    """The chance to beat the blind after the plan's best move in env (None: something that scores is face down, or no blind is on)."""
    m = env.action_masks()
    if not (m[PLAY] or m[DISCARD]):
        return None
    tab = tab or table(env, p, seed)
    moves = tab and env._core.plan_moves(tab, stages or p.stages, seed)
    return moves[0][3] if moves else None


def mended(tab, sure, hand=99):
    """again=: (env, act, seed) -> the plan's best move in place of the play or discard `act`, in a world inside the blind of `tab`;
    None where act does something else, is as good (AS_GOOD; from a chance of `sure` on the second of them), or nothing is known, or
    the hand has more than `hand` cards."""
    def better(env, act, seed):
        play, m = bool(_is_play(act[0])), env.action_masks()
        if not (play or act[0] == DISCARD) or not (m[PLAY] or m[DISCARD]) or hand < 99 and int(env.deck_stats()["n_hand"]) > hand:
            return None
        own = cards_of(act)
        moves = env._core.plan_moves(tab, MEND, seed, [(play, own)])
        if not moves:
            return None
        most = max(x[3] for x in moves[:MEND[-1][0]])
        if any(x[0] == play and set(x[1]) == set(own) and x[3] >= most - AS_GOOD[most >= sure] for x in moves):
            return None
        play, cards = moves[0][:2]
        return PLAY if play else DISCARD, list(cards) + [-1] * (len(act[1]) - len(cards))
    return better


def plan(env, how, salt, top, copies, tab=None):
    """For the candidates `top` ([(share, (op, picks), what)]) of a decision inside a blind: ([more candidates], {canon(op, picks):
    the chance that the blind is beaten}), or None where the plan does not know the state. copies(tag, n): n envs with the game in its
    world `tag`. tab: `known`'s."""
    p, seed, width = planning(how), salt % 2 ** 60, len(top[0][1][1])
    if (tab := tab or known(env, how, salt)) is None:
        return None
    acts = [x[1] for x in top]
    own = [(bool(_is_play(a[0])), cards_of(a)) for a in acts if _is_play(a[0]) or a[0] == DISCARD]
    moves = env._core.plan_moves(tab, p.stages, seed, own)
    if not moves:
        return None
    chance = {(play, frozenset(cards)): c for play, cards, _, c, _ in moves}
    best = moves[0][3]
    full = lambda op, cards: (op, tuple(list(cards) + [-1] * (width - len(cards))))   # noqa: E731
    new, have = [], {(bool(_is_play(a[0])), frozenset(cards_of(a))) for a in acts if _is_play(a[0]) or a[0] == DISCARD}
    for kind, most in ((True, p.plays), (False, p.discards)):
        new += [full(PLAY if kind else DISCARD, cards) for play, cards, *_ in moves if play == kind][:most]
    new = [a for a in new if (a[0] == PLAY, frozenset(cards_of(a))) not in have]
    what = ["table"] * len(new)
    if p.aims and best < AIM_BELOW:
        from .shop_play import subsets   # (which needs this module)
        rng = random.Random(salt)
        uses = [full(op, cards) for op, cards in subsets(env, p.aims, rng, [v for v in SEL_VERBS if v.startswith("USE_CONS")])]
        there, tried = {canon(*a) for a in acts}, []
        uses = [a for a in uses if canon(*a) not in there]
        for e, a in zip(copies(f"X{salt}", len(uses)) if uses else [], uses):
            _, _, term, trunc, info = e.step(a)
            if not (info["illegal"] or term or trunc):
                tried.append((best_chance(e, p, seed, tab, AIM_STAGES) or 0.0, len(tried), a))
        found = [a for c, _, a in sorted(tried, key=lambda x: (-x[0], x[1])) if c > 0][:AIMED]
        new, what = new + found, what + ["aimed"] * len(found)

    def after(act):
        if best >= p.sure:
            return best
        got = []
        for e in copies(f"Y{salt}", 2):
            _, _, term, trunc, info = e.step(act)
            c = None if info["illegal"] or trunc else float(bool(info["won"])) if term else best_chance(e, p, seed)
            if c is None:
                return best   # (nothing known: no reason for it and none against it)
            got.append(c)
        return sum(got) / len(got)

    odds = {}
    for a in [*acts, *new]:
        if canon(*a) not in odds:
            played = bool(_is_play(a[0]))
            odds[canon(*a)] = chance.get((played, frozenset(cards_of(a))), 0.0) if played or a[0] == DISCARD else after(a)
    return [(0.0, a, w) for a, w in zip(new, what)], odds


def filled(val, won):
    """val[c, k] with the worlds that were lost at the level of their world in the others, and of their candidate the more of its worlds
    were beaten."""
    n, total, K = won.sum(1), val[won].mean(), val.shape[1]
    own, level = np.zeros(len(val)), np.zeros(K)
    for _ in range(4):
        own = np.where(won, val - total - level, 0).sum(1) / np.maximum(n, 1)
        level = np.where(won, val - total - own[:, None], 0).sum(0) / np.maximum(won.sum(0), 1)
    return np.clip(np.where(won, val, total + level + (n / (n + OWN) * own)[:, None]), 0, 1)


def begun(val, chance, old, how):
    """--plan-out: the worlds val[c, k] (0 where the policy lost the blind) with chance[c, k] to beat it (NaN: as `old` has it)."""
    won, known = val > 0, ~np.isnan(chance)
    if not known.any():
        return old
    x = outside(how).mix
    c = np.where(known, chance, 0)
    if x:   # (a candidate's share of worlds lost among those that entered a blind the plan knows)
        lost = np.where(known & ~won, 1, 0).sum(1) / np.maximum(known.sum(1), 1)
        c = 1 - (1 - x) * (1 - c) - x * lost[:, None]
    return np.where(known, c * (filled(val, won) if won.any() else UNKNOWN), old)


def worth(val, chance, how):
    """What the worlds val[c, k] count (0 where the policy lost the blind) when candidate c beats it with chance[c]: that chance times
    what the run is worth once the blind is beaten. A world that was lost takes the level of its world in the others, and of its
    candidate the more of its worlds were beaten."""
    p, won, lost, K = planning(how), val > 0, 1 - np.asarray(chance, float), val.shape[1]
    seen = 1 - won.mean(1)
    if p.trust:
        lost = lost * min(1.0, (K * seen.mean() + p.trust) / (K * lost.mean() + p.trust))
    chance = (1 - (1 - p.mix) * lost - p.mix * seen)[:, None]
    if not won.any():
        return np.repeat(chance * UNKNOWN, K, 1)
    return chance * filled(val, won)
