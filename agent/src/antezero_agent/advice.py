"""OURS (Balatro model): the agent's side of the mod's advice mode. The player plays; at every state of the run the game
shows what the policy would do and the next likeliest actions with their probabilities. Nothing here acts in the game:
the only calls are az_bot, az_state without settling (both read) and az_advice (shows).

The mod gives every state a key (advice.lua). A state is read once the game rests in it, and advice goes back with the
state's key: the mod shows it only while the game is still in that state and takes it away the moment it leaves. A
search that is still going when the player acts is given up.

Inside a blind the policy's word comes first, at once, and the search and the last-hand guard (bot.py) correct it when
they are done. A player who wants advice only outside the blinds gets none there; the states are read all the same.

What the bot knows because it plays, advice has to work out from the states: the last hand's score, which the policy
sees and a dump does not hold (the player's hand is played again in the simulator from the state before it), and that
the jokers were reordered since the last other action, after which the policy may not reorder them again. An order of
the jokers is asked for only when it changes what the next action does (arrange.py); until then the policy goes on as if
the jokers stood in it.
"""

from __future__ import annotations

import json
import time

import antezero_sim as az
import torch

from .arrange import Arrangement, but_order, jokers_count, numbers
from .env import ACTIONS, BalatroEnv
from .ours import blind_search
from .ours.last_hand import DISCARD, PLAY

POLL = 0.1     # seconds between two looks at the game
CHECK = 0.25   # and between two looks while a search goes on
OTHERS = 3     # alternatives shown
CANNOT = "cannot read this state: no advice here"   # (the mod translates it)

REORDER = ACTIONS.index("REORDER_JOKERS")
AREAS = {"use": "consumables", "sell_consumable": "consumables", "sell_joker": "jokers", "buy": "shop_jokers",
         "buy_and_use": "shop_jokers", "redeem": "shop_vouchers", "open": "shop_booster", "pick": "pack_cards"}


class Moved(Exception):
    """The game left the state the advice was for."""


class Unreadable(Exception):
    """A state the simulator cannot take."""


class Over(Exception):
    """The run needs no more advice; the text says why."""


def moved(order: list, moves: list) -> list:
    order = list(order)
    for a in moves:
        order.insert(a.args[1], order.pop(a.args[0]))
    return order


def in_words(state: dict, codes: list[str]) -> dict | None:
    """The game actions `codes` of one decision as one action for the player: {type, card, cards}, cards by number
    (hand cards in the order they are played in). A decision that only moves jokers is `order_jokers`, its cards all
    jokers in the order to reach. None if nothing is left to do."""
    from antezero_bridge.actions import parse_action

    acts = [parse_action(c) for c in codes]
    hand = moved(numbers(state, "hand"), [a for a in acts if a.op == "move_hand"])
    jokers = moved(numbers(state, "jokers"), [a for a in acts if a.op == "move_joker"])
    for a in acts:
        if a.op in ("move_hand", "move_joker"):
            continue
        t = a.harness()
        out = {"type": t["type"], "cards": [hand[i - 1] for i in t.get("cards") or []]}
        if area := AREAS.get(t["type"]):
            out["card"] = (jokers if area == "jokers" else numbers(state, area))[t["index"] - 1]
        return out
    return {"type": "order_jokers", "cards": jokers} if jokers != numbers(state, "jokers") else None


def alike(a: dict) -> tuple:
    """What makes two actions one to the player: hand cards count as a set."""
    return a["type"], a.get("card"), tuple(a["cards"] if a["type"] == "order_jokers" else sorted(a["cards"]))


class Adviser:
    """What the policy would do in the states a player goes through."""

    def __init__(self, pilot, run: dict):
        self.pilot, self.run = pilot, run
        self.sim = az.Game("ADVICE", run["back"], int(run["stake"]))   # its state is each dump's
        self.scratch = BalatroEnv(**pilot.kw)
        self.raw = self.state = self.rest = None   # the last state read: its dump, parsed, and but_order of it
        self.reordered = False   # the jokers were reordered since the last other action, as the policy asked
        self.order = None        # the joker order it asks for if the player's is another: it goes on as if that were made
        self.told = False        # the player was told that order, as it changes what the next action does
        self.sure = 1.0          # the policy's probability of it
        self.final = None        # the advice for the last state, once complete

    def advise(self, raw: str, outside: bool = False):
        """Yields the advice for the state dump `raw` (az_advice's parameters), the last one complete; none while a hand
        is to be played if it is wanted only `outside` the blinds."""
        state = self.read(raw)
        if outside and state["state"] == "SELECTING_HAND":
            return
        if self.final:   # the same state but for the order of the hand or the jokers, and the advice stands
            yield self.final
            return
        self.look()
        plan = self.pilot.load(self.view, self.steamodded, self.reordered)
        if any(not c.startswith("move_") for c in plan):
            self.final = self.ordered_first({"best": in_words(self.seen, plan), "by": "only"}, plan)
            yield self.final
            return
        options = self.options()
        if not options:
            raise Unreadable("the policy has no legal action")
        advice, act = {"best": options[0][0], "others": [a for a, _ in options[1:OTHERS + 1]]}, options[0][1]
        if (any(self.pilot.env.action_masks()[[PLAY, DISCARD]])
                and (self.pilot.search != "none" or self.pilot.guard != "none" or self.pilot.richer)):
            yield {**self.ordered_first(advice, self.codes(act)), "more": True}
            advice, act = self.look_closer(options)
        self.final = self.ordered_first(advice, self.codes(act))
        self.told = self.final["best"]["type"] == "order_jokers"
        yield self.final

    def look(self) -> None:
        """Sets the state as the policy has it, the jokers in the order it asked for: its dump and that parsed."""
        cards = Arrangement()
        cards.orders = (self.order, numbers(self.state, "hand")) if self.order else None
        self.view = self.pilot.recognized(cards.dump(self.raw, self.state))
        self.seen = json.loads(self.view)

    def codes(self, act: tuple) -> list[str]:
        """The policy's `act` as game actions in the state as it has it."""
        self.scratch.load_state(self.view, steamodded=self.steamodded, jokers_reordered=self.reordered)
        free = self.scratch.free_codes()
        if self.scratch.step(act)[-1]["illegal"]:
            raise RuntimeError(f"an illegal action: {act}")
        return free + self.scratch.decided_codes()

    def ordered_first(self, advice: dict, codes: list[str]) -> dict:
        """`advice`, whose best action is `codes`; or to put the jokers in the policy's order first, if that changes what
        the action does, in games with what the player cannot see drawn anew."""
        if not self.order:
            return advice
        games = []
        for raw in (self.pilot.recognized(self.raw), self.view):
            game = az.Game("ORDER", self.run["back"], int(self.run["stake"]))
            game.load_state(raw)
            game.steamodded = self.steamodded
            games.append(game)
        if not any(jokers_count(*games, codes, world) for world in ("O0", "O1", "O2")):
            return advice
        out = {"best": {"type": "order_jokers", "cards": self.order, "p": self.sure},
               "others": [advice["best"], *advice.get("others", [])][:OTHERS]}
        return {**out, "by": "only"} if advice.get("by") == "only" else out

    def read(self, raw: str) -> dict:
        """Takes in the state the player is in now."""
        from antezero_bridge import canon

        state, game = json.loads(raw), canon.from_lua(raw)
        try:
            self.sim.load_state(raw)
        except ValueError as e:   # another mod's cards or rules
            raise Unreadable(str(e)) from e
        self.sim.steamodded = self.steamodded = bool(state["az"]["steamodded"])
        if wrong := canon.diff(self.sim.canonical(), game):
            raise Unreadable("the simulator misread the game: " + "; ".join(map(str, wrong[:5])))
        if self.sim.run_won:
            raise Over("the run is won: no advice for Endless Mode")
        if self.sim.is_terminal():
            raise Over("the run is over")
        rest, jokers = but_order(game), numbers(state, "jokers")
        if rest == self.rest:
            if jokers == self.order:
                self.order, self.told, self.final = None, False, None
            elif not self.told and jokers != numbers(self.state, "jokers"):   # the player's own idea
                self.reordered, self.order, self.final = False, None, None
        else:
            if self.state is not None:
                self.follow(state)
            if self.told:   # the player went on without it
                self.order = None
            if self.order:   # it did not count yet: kept in mind
                self.order = [n for n in self.order if n in jokers] + [n for n in jokers if n not in self.order]
            if self.order == jokers:
                self.order = None
            self.reordered, self.told, self.final = False, False, None
        self.raw, self.state, self.rest = raw, state, rest
        return state

    def follow(self, state: dict) -> None:
        """If the player played a hand to get from the last state to `state`: plays it in the policy's environment,
        which then keeps its score for the next load (sim/src/balatro/bal_env.rs, load_game)."""
        played, hand = state["az"].get("played") or [], numbers(self.state, "hand")
        if state["hands_played"] != self.state["hands_played"] + 1 or not played or not set(played) <= set(hand):
            return
        env, before = self.pilot.env, self.pilot.recognized(self.raw)
        env.load_state(before, steamodded=self.steamodded)
        hand = moved(hand, self.moves(env.free_codes()))
        info = env.step((PLAY, [hand.index(c) for c in played]))[-1]
        if state["state"] in ("SELECTING_HAND", "ROUND_EVAL"):
            score = state["chips"] - self.state["chips"]
            as_told = abs(info["hand_score"] - score) <= 1e-9 * max(1.0, abs(score))
        else:   # the blind is over, and its chips are gone
            as_told = info["blinds"] > 0
        if as_told:
            self.pilot.recognize()   # the jokers this hand gave away under the Amber Acorn
        else:   # something else happened: no score rather than a wrong one
            env.load_state(before, steamodded=self.steamodded)

    @staticmethod
    def moves(codes: list[str]) -> list:
        from antezero_bridge.actions import parse_action

        return [a for a in map(parse_action, codes) if a.op == "move_hand"]

    def options(self) -> list[tuple[dict, tuple]]:
        """[(action for the player with its probability `p`, the policy's (action, picks))], the policy's choice first,
        then the likeliest; ways of the policy to do the same thing are one."""
        while self.pilot.env.action_masks().any():
            out = {}
            for p, act in self.pilot.options():
                if act[0] == REORDER:
                    if out:   # (only the likeliest action may be one)
                        continue
                    if a := self.worded(act):   # else the jokers already stand in the order it wants
                        self.order, self.sure = a["cards"], p
                        if self.order == numbers(self.state, "jokers"):
                            self.order = None
                        self.look()
                    break
                a = self.worded(act)
                if a is None:
                    continue
                if alike(a) in out:
                    out[alike(a)][0]["p"] += p
                else:
                    out[alike(a)] = ({**a, "p": p}, act)
            else:
                best, *others = out.values()
                return [best, *sorted(others, key=lambda x: -x[0]["p"])]
            if self.reordered:
                break
            self.reordered = True
            self.pilot.load(self.view, self.steamodded, True)
        return []

    def worded(self, act: tuple) -> dict | None:
        """The policy's `act` as an action for the player (`in_words`), with `ordered` if its cards must lie in that
        order; None if it does nothing."""
        env, state = self.scratch, self.seen
        env.load_state(self.view, steamodded=self.steamodded, jokers_reordered=self.reordered)
        free = env.free_codes()
        if env.step(act)[-1]["illegal"]:
            raise RuntimeError(f"an illegal action: {act}")
        a = in_words(state, free + env.decided_codes())
        if a is None or a["type"] == "order_jokers":
            return a
        cards, at = a["cards"], {n: i for i, n in enumerate(numbers(state, "hand"))}
        if self.in_order(a, moved(numbers(state, "hand"), self.moves(free))):
            a["ordered"] = True
        else:
            a["cards"] = sorted(cards, key=at.get)
        return a

    def in_order(self, a: dict, hand: list[int]) -> bool:
        """Whether the order of the cards of `a` counts. A hand is played in other orders too, in games with what the
        player cannot see drawn anew; with a card face down it is not told."""
        cards = a["cards"]
        if len(cards) < 2 or any(c["facing"] == "back" for c in self.state["hand"] if c["sort_id"] in cards):
            return False
        if a["type"] == "discard":
            return False
        if a["type"] != "play":   # a card used on two others: of Death's, the left one becomes the right one
            return next(c["key"] for area in ("consumables", "pack_cards", "shop_jokers") for c in self.state.get(area) or []
                        if c["sort_id"] == a["card"]) == "c_death"
        picks = [hand.index(c) for c in cards]
        for world in ("O0", "O1", "O2"):
            scores = set()
            for order in (picks, sorted(picks), picks[::-1], sorted(picks, reverse=True)):
                self.scratch.resample_from(self.pilot.env, world)
                scores.add(self.scratch.step((PLAY, order))[-1]["hand_score"])
            if len(scores) > 1:
                return True
        return False

    def look_closer(self, options: list[tuple[dict, tuple]]) -> tuple[dict, tuple]:
        """The advice and the policy's action it is once the search inside the blind and the last-hand guard had their say (Moved if the game left
        the state meanwhile)."""
        pilot = self.pilot
        pilot.decided += 1
        pilot.looked = None
        act, _ = pilot.research(*options[0][1])
        act, why = pilot.overrule(*act)
        best = self.worded(act) or options[0][0]
        same = [a for a, _ in options if alike(a) == alike(best)]
        best = same[0] if same else best
        out = {"best": best, "others": [a for a, _ in options if a is not best][:OTHERS]}
        if why and why["why"] == "richer":
            out.update(by="money", money=why["more"])
        elif why:
            out["by"] = "guard"
            if "score" not in why:
                out["odds"] = why["p"]
        elif rec := pilot.looked:
            out["by"] = "search"
            wins = rec["best"] if rec.get("switch") else rec.get("screen0")
            out["odds"] = 1.0 if wins is None else wins / blind_search._W["a"].screen
        return out, act


@torch.no_grad()
def advise_run(client, run: dict, pilot, log, rested=lambda: None) -> str | None:
    """Advises in the turn `run` of the mod until the player ends it (None) or there is nothing more to say (the text
    the game shows). rested: called again and again (bot.at_work's, for what auto-play left behind)."""
    adviser = Adviser(pilot, run)
    key, asked, done, silent, d = None, 0.0, None, False, 0   # silent: `done` is a state without advice

    def ours(s: dict) -> bool:
        return bool(s.get("advice")) and s["run"]["id"] == run["id"]

    def tick() -> None:   # at every step of a search
        nonlocal asked
        if time.monotonic() - asked > CHECK:
            s = client.az_bot(run=run["id"])
            asked = time.monotonic()
            if not ours(s) or s.get("key") != key:
                raise Moved

    def show(**advice) -> None:
        nonlocal asked
        shown = client.az_advice(run=run["id"], key=key, **advice)["shown"]
        asked = time.monotonic()
        if not shown:
            raise Moved

    blind_search._W["tick"] = tick
    try:
        while True:
            rested()
            s = client.az_bot(run=run["id"], status="thinking...")
            if not ours(s):
                return None
            key = s.get("key")   # (it differs, too, between advice on everything and only outside the blinds, and with the
            pilot.set_search(s.get("search"))   # search on and off; it is never one of bot.WIDE here, as the pilot has no workers)
            if key is None or not s["settled"] or key == done and (s["shown"] or silent):
                time.sleep(POLL)
                continue
            dump = client.az_state(settle=False)
            if dump.data["az"].get("key") != key:
                continue
            d += 1
            t, sim, silent = time.monotonic(), adviser.sim, True
            try:
                for advice in adviser.advise(dump.raw, bool(s.get("outside"))):
                    silent = False
                    show(**advice)
                    log.write(d=d, ante=sim.ante, round=sim.round, state=sim.phase, dollars=sim.dollars, chips=sim.chips,
                              need=sim.blind_chips, secs=round(time.monotonic() - t, 2), advice=advice)
            except Moved:
                log.write(d=d, moved=True)
                continue
            except Unreadable as e:
                print(f"[{run['seed']}] {e}", flush=True)
                silent = False
                log.write(d=d, unreadable=str(e), state=dump.raw)
                try:
                    show(say=CANNOT)
                except Moved:
                    continue
            except Over as e:
                return str(e)
            if silent:
                log.write(d=d, ante=sim.ante, round=sim.round, state=sim.phase, silent=True)
            done = key
    finally:
        del blind_search._W["tick"]
