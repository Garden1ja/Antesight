"""OURS (Balatro model, docs/03 section 66): where the chosen play clears the blind for certain, another play that also
does and leaves everything as it was but for more money or more consumables takes its place: a Gold card kept in hand
instead of thrown in as a card that does not score.

`richer` compares the two at the next decision, in the same redrawn worlds: in every one of them the jokers, the whole
deck, the levels of the hands and the limits must be the same, the consumables include the chosen play's and the money
is no less. The paired games are played by last_hand.py with a mode such as `odds+richer`.
"""
import json
import math
import random
from collections import Counter

from ..env import ACTIONS

PLAY = ACTIONS.index("PLAY")
DRAWS = 64                      # of the chance effects, in each of which a play clears the blind for certain
EVERY, FINAL, WORLDS = 400, 16, 8  # the plays tried, those compared state by state, and the worlds of that
CONSUMABLE = 3                  # dollars that one counts for
# Env settings of the copies: nothing reads their inputs, and these parts of them take 50 ms a copy when the hand is big.
UNSEEN = {"score_feats": False, "build_preview": False}
COUNTING = {"j_supernova", "j_obelisk"}  # the jokers that look at how often a hand was played
# What may differ with nothing lost: the money and what the hand scored; what the game draws anew after a blind.
LOOSE = {"dollars", "chips", "round_dollars", "last_hand_played", "last_tarot_planet", "sort_id", "mail", "castle",
         "ancient", "voucher"}


def left(state: dict) -> tuple[str, float, Counter]:
    """(everything that must be the same, the money, the consumables) of a state dump."""
    pillar = state["blind_choices"].get("Boss") == "bl_pillar"
    counting = any(j["key"] in COUNTING for j in state["jokers"])

    def card(c):
        a = dict(c["ability"])
        if not pillar:
            a.pop("played_this_ante", None)
        a.pop("forced_selection", None)
        return c["sort_id"], c["card"], c["key"], c["edition"], c["seal"], c["perma_bonus"], a

    cards = sorted((card(c) for area in ("deck", "hand", "discard") for c in state[area]), key=lambda c: c[0])
    jokers = [{k: v for k, v in j.items() if k != "highlighted"} for j in state["jokers"]]
    hands = {h: (v["level"], v["played"] if counting else None) for h, v in state["hands"].items()}
    rest = {k: v for k, v in state.items() if k not in LOOSE and not isinstance(v, (dict, list))}
    same = json.dumps([jokers, cards, hands, rest, state["used_vouchers"], state["blind_tags"]], sort_keys=True)
    return same, state["dollars"], Counter((c["key"], json.dumps(c["edition"])) for c in state["consumables"])


def gain(old, new) -> float | None:
    """How much more `new` leaves than `old` (both from `left`), in dollars; None if anything is worse or different."""
    if new[0] != old[0] or new[1] < old[1] or old[2] - new[2]:
        return None
    return new[1] - old[1] + CONSUMABLE * (new[2] - old[2]).total()


def richer(env, act, key: str, copies):
    """The action to take instead of `act` = (action, picks) and the reason; (act, None) if it stays. copies(tag, n):
    n envs with env's game in its world `tag`."""
    name = ACTIONS[act[0]]
    if name != "PLAY" and not name.startswith("PLAY_"):
        return act, None
    picks = [c for c in act[1] if c >= 0]
    own = env._core.clear_chances([picks], DRAWS)
    if not own or own[0][1] < 1.0:   # (None: something that scores lies face down)
        return act, None
    others = [list(p) for p, q in env._core.clear_chances([], DRAWS) if q == 1.0 and set(p) != set(picks)]
    if len(others) > EVERY:
        others = random.Random(key).sample(others, EVERY)
    if not others:
        return act, None

    def after(tag, plays):
        """The envs after the chosen play and each of `plays`, all in the world `tag`, None for one that does not beat the
        blind there (64 draws can miss a rare one); None instead of all if the run is won there or the chosen one fails."""
        envs = copies(f"{key}{tag}", len(plays) + 1)
        for i, a in enumerate([act, *((PLAY, p) for p in plays)]):
            info = envs[i].step(a)[4]
            if info["illegal"]:
                raise RuntimeError(f"an illegal play: {a}")
            if info["won"] or (i == 0 and not info["blinds"]):
                return None
            if not info["blinds"]:
                envs[i] = None
        return envs

    envs = after("r", others)
    if envs is None:
        return act, None
    stats = [e.deck_stats() if e else None for e in envs]
    cash = [d["dollars"] + CONSUMABLE * d["n_consumables"] if d else -math.inf for d in stats]
    order = sorted((i for i in range(1, len(envs)) if cash[i] > cash[0]), key=lambda i: -cash[i])
    if not order:
        return act, None
    old = left(json.loads(envs[0]._core.state_json()))
    good = []
    for i in order:   # (most differ in the deck or a joker: go down the list until enough are left)
        if gain(old, left(json.loads(envs[i]._core.state_json()))) is not None:
            good.append(others[i - 1])
            if len(good) == FINAL:
                break
    total = [0.0] * len(good)
    for w in range(WORLDS if good else 0):
        envs = after(f"r{w}", good)
        if envs is None:
            return act, None
        old, *new = [left(json.loads(e._core.state_json())) if e else None for e in envs]
        got = [gain(old, x) if x else None for x in new]
        keep = [i for i, g in enumerate(got) if g is not None]
        good, total = [good[i] for i in keep], [total[i] + got[i] for i in keep]
        if not good:
            break
    if not good or max(total) <= 0:
        return act, None
    best = max(range(len(good)), key=lambda i: total[i])
    return (PLAY, good[best] + [-1] * (len(act[1]) - len(good[best]))), {
        "why": "richer", "more": round(total[best] / WORLDS, 3), "policy": name, "was": picks, "now": good[best]}
