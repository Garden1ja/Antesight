"""OURS (Balatro model, docs/03 section 61): the bot moves cards in the game only where their order changes what its next
action does. The policy arranges the jokers and the cards it plays as it was trained to, often without need; every move
costs the player an animation. So its arrangement is kept here and the policy goes on from it, as if made, while the
game's cards stay where they are. Before every other action the simulator plays it both ways: if the game comes out the
same but for the order of the cards, the action is sent as the cards lie; otherwise the fewest moves found that make it
come out as the policy meant are sent first. The policy so meets the same states and the run goes the same way; it is
not told anything about what the simulator saw."""

from __future__ import annotations

import json
from itertools import combinations

AREAS = ("jokers", "hand")
WITH_CARDS = {"play": 0, "discard": 0, "use": 1, "buy_use": 1, "pick": 1}   # op -> which operand is the mask of hand cards


def numbers(state: dict, area: str) -> list[int]:
    return [c["sort_id"] for c in state.get(area) or []]


def moved(order: list, frm: int, to: int) -> list:
    order = list(order)
    order.insert(to, order.pop(frm))
    return order


def but_order(game: dict, areas: tuple = AREAS) -> tuple:
    """A canonical state without the order of the jokers and of the hand (the cards of `areas`)."""
    rest, cards = {}, {}
    for path, v in game.items():
        area, _, tail = path.partition(".")
        i, _, name = tail.partition(".")
        if area in areas and name:
            cards.setdefault((area, i), {})[name] = v
        else:
            rest[path] = v
    return rest, sorted((area, sorted((k, str(v)) for k, v in c.items())) for (area, _), c in cards.items())


def outcome(game) -> tuple:
    """What came out of an action, but for the order of the cards; of a blind that is beaten, not by how much. Nothing
    looks at the order of the discard pile, which goes back to the deck, and that is shuffled anew, from the cards'
    numbers, once the round is cashed out."""
    state = game.canonical()
    over = state["state"] == "ROUND_EVAL"
    rest, cards = but_order(state, (*AREAS, "discard", *(["deck"] if over else [])))
    if over:
        rest.pop("chips", None)
    return rest, cards


def places(game) -> tuple[list[int], list[int]]:
    """The numbers of the jokers and of the hand's cards as they lie."""
    c = game.canonical()
    return tuple([int(float(c[f"{area}.{i}.id"])) for i in range(int(float(c[f"{area}.len"])))] for area in AREAS)


def fewest(now: list, then: list) -> list[tuple[int, int]]:
    """The fewest moves (from, to) that bring the cards `then` of `now` into that order, the other cards as they come:
    the longest run of them already in order stays."""
    at = {c: i for i, c in enumerate(now)}
    best = []   # best[i]: the longest run in order that ends with then[i]
    for i, c in enumerate(then):
        best.append(max((best[j] for j in range(i) if at[then[j]] < at[c]), key=len, default=[]) + [c])
    keep, order, out = set(max(best, key=len, default=[])), list(now), []
    for i, c in enumerate(then):
        if c in keep:
            continue
        frm = order.index(c)
        if i:
            to = order.index(then[i - 1])
            to += frm > to
        else:   # before the first one that stays
            to = order.index(next(x for x in then if x in keep))
            to -= frm < to
        if frm != to:
            out.append((frm, to))
            order = moved(order, frm, to)
        keep.add(c)
    return out


def jokers_count(game, seen, plan: list[str], world: str) -> bool:
    """Whether the jokers' order changes what `plan` does: `seen` is `game` (simulators) but for that order. What the
    player cannot see is drawn anew in both, named `world`."""
    out, names = [], places(seen)[0]
    for g in (game.clone(), seen.clone()):
        g.resample_hidden(world)
        for c in plan:
            if c.startswith("sell_joker"):
                c = f"sell_joker {places(g)[0].index(names[int(c.split()[1])])}"
            if not c.startswith("move_joker"):
                g.step(c)
        out.append(outcome(g))
    return out[0] != out[1]


class Arrangement:
    """How the policy has the jokers and the hand of one run, which the game's need not follow."""

    def __init__(self):
        self.orders = None   # (jokers, hand) by number, or None: as in the game

    def forget(self) -> None:
        self.orders = None

    def dump(self, raw: str, state: dict) -> str:
        """The state dump `raw` (`state` is it parsed) with the cards as the policy has them."""
        out = {}
        for area, want in zip(AREAS, self.orders or ()):
            now = numbers(state, area)
            if want != now and sorted(want) == sorted(now):
                by = dict(zip(now, state[area]))
                out[area] = [by[n] for n in want]
        return json.dumps({**state, **out}) if out else raw

    def codes(self, game, seen, plan: list[str]) -> list[str]:
        """The game actions that do in `game` what `plan`, the policy's codes, do in `seen`, the same game (simulators)
        arranged as the policy has it: up to the first that is not a move, moves only as needed; none if `plan` only moves
        cards, which is kept."""
        from antezero_bridge.actions import mask_indices, parse_action

        jokers, hand = places(seen)
        there, last = seen.clone(), None
        for c in plan:
            a = parse_action(c)
            there.step(c)
            if a.op == "move_joker":
                jokers = moved(jokers, *a.args)
            elif a.op == "move_hand":
                hand = moved(hand, *a.args)
            else:
                last = a
                break
        if last is None:
            self.orders = (jokers, hand)
            return []
        self.orders, want = places(there), outcome(there)
        jokers0, hand0 = places(game)
        k = WITH_CARDS.get(last.op)
        cards = [] if k is None else [hand[i] for i in mask_indices(last.args[k])]

        def sent(jm: list, hm: list) -> list[str]:
            js, hs = jokers0, hand0
            for m in jm:
                js = moved(js, *m)
            for m in hm:
                hs = moved(hs, *m)
            args = list(last.args)
            if k is not None:
                args[k] = sum(1 << hs.index(c) for c in cards)
            if last.op == "sell_joker":
                args[0] = js.index(jokers[args[0]])
            return ([f"move_joker {a} {b}" for a, b in jm] + [f"move_hand {a} {b}" for a, b in hm]
                    + [" ".join(map(str, [last.op, *args]))])

        def singles(order: list, then: list) -> list:
            if order == then:
                return []
            found = {}
            for a in range(len(order)):
                for b in range(len(order)):
                    if a != b:
                        found.setdefault(tuple(moved(order, a, b)), [(a, b)])
            return list(found.values())

        jm, one = fewest(jokers0, jokers), singles(jokers0, jokers)
        # the cards played, or only some of them, in the policy's order (few of them count)
        hms = {tuple(m): m for n in range(2, len(cards) + 1) for some in combinations(cards, n) if (m := fewest(hand0, list(some)))}
        hms = sorted(hms.values(), key=len)
        ways = [([], [])] + [(m, []) for m in one] + [([], m) for m in singles(hand0, hand)]
        ways += [([], m) for m in hms] + [(jm, m) for m in [[], *hms]] + [(m, hms[-1]) for m in one if hms]
        for way in sorted(ways, key=lambda w: len(w[0]) + len(w[1])):
            codes, g = sent(*way), game.clone()
            try:
                for c in codes:
                    g.step(c)
            except ValueError:   # not allowed so
                continue
            if outcome(g) == want:
                return codes
        return sent(jm, fewest(hand0, hand))
