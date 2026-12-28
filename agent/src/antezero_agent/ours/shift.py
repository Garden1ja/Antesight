"""--shift (docs/03 section 121): choices outside the blinds that the search passes over and that are worth more than it
says, by kind. Recorded games that took such a choice and were then played on by the search say how much more: a number
of logits for every kind, in antes 1-2 and 3-4, and how much of the search's own difference comes true. Where the sum is
above zero for a choice that was passed over, it is taken; a joker taken so is not sold until three more blinds are
beaten, as in those games. FILE.json: {"scale": l, "shift": {"eco.0": s, "eco.1": s, ...}}; every kind once a shop."""
import functools
import json
import math

from ..env import ACTIONS

HOLD = 3
ECO = {"j_" + x for x in ("reserved_parking business golden todo_list faceless trading rocket cloud_9 egg mail delayed_grat satellite "
                          "to_the_moon gift credit_card hallucination cartomancer vagabond riff_raff 8_ball superposition sixth_sense "
                          "seance burnt certificate ticket rough_gem chaos diet_cola astronomer matador").split()}   # they bring money
GROW = {"j_" + x for x in ("ride_the_bus square runner green_joker supernova flash red_card trousers constellation fortune_teller castle "
                           "wee hologram campfire lucky_cat glass hiker madness vampire obelisk steel_joker hit_the_road ceremonial "
                           "bootstraps bull throwback").split()}   # they grow
SPENDS = ("OPEN", "REROLL", "BUY", "REDEEM")


@functools.lru_cache
def numbers(path):
    with open(path) as f:
        x = json.load(f)
    return float(x["scale"]), {k: float(v) for k, v in x["shift"].items()}


def kind(took, op, key, room):
    """The kind of a candidate that was passed over for `took` (verbs' names; key: the joker that it buys or picks), or None."""
    if op.startswith(("BUY_", "PICK_")) and not op.startswith("BUY_USE") and str(key).startswith("j_"):
        return ("eco" if key in ECO else "grow" if key in GROW else "joker") if room else None
    if op.startswith("REDEEM"):
        return "voucher"
    if op == "END_SHOP" and took.startswith(SPENDS):
        return "leave"
    if took == "END_SHOP" and (op == "REROLL" or op.startswith("OPEN")):
        return "reroll" if op == "REROLL" else "open"
    if {took, op} == {"SELECT_BLIND", "SKIP_BLIND"}:
        return "skip" if op == "SKIP_BLIND" else "noskip"
    return None


def note(env, rec):
    """Remembers what a record of `chosen` means for the rest of the game."""
    _, k, _, now, hold = rec["shift"]
    env.shifted.add((now, k))
    if hold:
        env.holds[hold] = now + HOLD


def beaten(env, s):
    """The blinds beaten so far: the round of a blind that is being played does not count yet."""
    m = env.action_masks()
    return s["round"] - int(any(m[i] for i, a in enumerate(ACTIONS) if a in ("PLAY", "DISCARD")))


def held(env, holds):
    """The sales that --shift's jokers forbid now. holds: {joker: until so many blinds are beaten}"""
    if not holds:
        return set()
    s = json.loads(env._core.state_json())
    n = beaten(env, s)
    return {ACTIONS.index(f"SELL_JOKER_{i}") for i, j in enumerate(s["jokers"]) if holds.get(j["key"], -1) > n and f"SELL_JOKER_{i}" in ACTIONS}


def chosen(env, how, cands, m1, pick, done):
    """(index to take, what the record says or None). cands: the single actions compared, m1: their chances in the first
    round, pick: the one that the search takes; done: {(round, kind)} that this has already changed."""
    scale, shift = numbers(how)
    s = json.loads(env._core.state_json())
    if not 1 <= s["ante"] <= 4 or pick >= len(cands) or not 0 < m1[pick] < 1:
        return pick, None
    lg = lambda p: math.log(min(max(p, 1e-4), 1 - 1e-4) / (1 - min(max(p, 1e-4), 1 - 1e-4)))   # noqa: E731
    half, took, names = int(s["ante"] > 2), ACTIONS[cands[pick][0]], [ACTIONS[c[0]] for c in cands]
    shop, pack = s.get("shop_jokers") or [], s.get("pack_cards") or []
    best, new, say = 0.0, pick, None

    def ask(j, k, hold):
        nonlocal best, new, say
        x = scale * max(-3.0, min(3.0, lg(m1[j]) - lg(m1[pick]))) + shift.get(f"{k}.{half}", 0.0)
        if x > best and (s["round"], k) not in done:
            best, new, say = x, j, {"shift": [pick, k, round(x, 4), s["round"], hold]}
    if took.startswith("SELL_JOKER_"):
        if (i := int(took.rsplit("_", 1)[1])) < len(s["jokers"]) and (rest := [j for j, o in enumerate(names) if not o.startswith("SELL") and o != "SELECT_BLIND"]):
            ask(max(rest, key=lambda j: m1[j]), "keep", s["jokers"][i]["key"])
    for j, o in enumerate(names):
        if j == pick:
            continue
        v, _, x = o.rpartition("_")
        of = {"BUY": shop, "PICK": pack}.get(v)
        item = of[int(x)] if of and int(x) < len(of) else {}
        key, ed = item.get("key"), item.get("edition") or ""
        k = kind(took, o, key, len(s["jokers"]) < s["joker_limit"] or "negative" in str(ed))
        if k:
            ask(j, k, key if k in ("eco", "grow", "joker") else None)
    return new, say
