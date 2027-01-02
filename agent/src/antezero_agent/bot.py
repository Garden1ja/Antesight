"""OURS (Balatro model, docs/03 section 28): the agent behind the mod's in-game bot and advice, for this repository's
policies. Ported from the last upstream version (removed in 8cb9dd5), which played the older agent's networks.

    python -m antezero_agent.bot --install CKPT [--advice CKPT] [--device cpu] [--guard odds] [--search none]

checks the checkpoint (several joined by "+" decide together: the mean of their probabilities, docs/03 section 50),
copies the Antesight mod into the game's Mods folder and tells it how to start this agent. Then
start Balatro as usual and, in a run, choose advice or "Auto-play" in the options menu (Esc). The mod starts the agent
(`python -m antezero_agent.bot CKPT --port PORT`), which advises in the run or plays it from there, and any other this is
chosen in, until the game closes. The bot stops when the run is won or lost: the policies here are trained to the ante-8
win, not for Endless Mode.

Advice (antezero_agent.advice), on everything or only outside the blinds, shows what the policy would do and leaves the
game to the player; `--advice` gives it a checkpoint of its own (one network answers sooner than a vote). The rest of this is about playing.

The simulator is rebuilt from the game's state (the mod's state dump) before every decision, so what the game holds
(the profile's locked cards, moves the player made) is what the policy sees. One decision of the policy can be several
game actions: cards moved into scoring order and then played, jokers moved one by one. Each is sent by itself; moves that
change nothing of what comes next are left out (antezero_agent.arrange). Before each, the simulator's copy is checked against the dump as the bridge reads it and against what the simulator expected
the last action to do; a copy that fails either stops the bot.

The environment the policy was trained in takes the steps that need no decision (cashing out, a boss blind without a
reroll) by itself: the bot sends those too. What a dump does not hold and the policy sees, the last hand's score, the
bot remembers; a run taken over after its first hand starts without it, until the bot's first hand.

The last-hand guard (docs/03 sections 35 and 36, ours.last_hand) may take the policy's place on the last hand of a
blind. `short`: when the play it chose is certain not to clear the blind and another play is certain to, that one is
played. `odds` (the default): `short`, and where no play is certain to clear, the play or the discard that clears the
blind clearly more often than the policy's choice, counted in worlds drawn anew from what the player can see. The win
rate of such runs is the model's with the guard, not the model's. `--guard none` turns it off.

Auto-play supports none, light, medium (Search) and deep (experimental).
Changes apply at the next decision. Blue Deck on Gold Stake uses fa3 except in deep mode.

`--know 1` (docs/03 section 62): under the Amber Acorn, which turns the jokers over and shuffles them, a joker is known
again once a hand has shown what it does and no other face-down one did the same, as a careful player would see it. In
840 simulated games before that blind it was beaten 99.1% of the time instead of 97.5%.

`--replay GAMES` and `--fresh N` (docs/12, antezero_agent.playlist) start runs themselves, one after another, to be
watched or filmed: recorded runs played again from their seeds, or N new ones.

Every run is logged to --log (default: agent/runs/real): one JSON line per game action, and how the run ended.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import math
import os
import sys
import threading
import time
import traceback
from collections import Counter
from pathlib import Path

# numpy's OpenBLAS sets some 30 MB aside for each of its threads, in every process: 5 GB for the dozen of the search, which has no use for them.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import antezero_sim as az
import torch

from .advice import advise_run
from .algorithms.collector import policy_inputs
from .arrange import Arrangement
from .env import ACTIONS, BalatroEnv, env_kwargs
from .ours import dev_eval as DE
from .ours.dev_eval import load_net, run_config
from .ours import blind_play, blind_search, last_hand, shop_play, strongest
from .ours.branch_gain import forced
from .ours.ensemble_eval import Ensemble
from .ours.last_hand import guard
from .ours.richer import UNSEEN, richer
from .ours.solo import Solo
from .ours import timed
from .playlist import fresh, recorded, rounded, show

LOG_DIR = Path(__file__).resolve().parents[2] / "runs" / "real"
GUARDS = ("odds", "short", "none")
SEARCHES = ("none", *timed.LIMITS, "deep")
STRONGEST = ("deep",)   # those of ours.strongest
WIDE = tuple(timed.LIMITS)    # those of ours/shop_play.py, which need the win head
AGAIN = 600.0   # seconds until a search that had no memory is tried again
REST = 120.0   # seconds after its last turn at playing until the processes of the searches end and give their memory back
KEY = "0.97,0.9,0.95"    # shop_play's --sure for the search `key` (docs/03 section 70)


def load_policy(path, dev):
    """The network of a checkpoint and its run's config (config.json next to it or in its run directory); of several
    joined by "+", the policy they vote for and the first one's config."""
    cfg = run_config(path)
    return load_net(path, cfg, dev), cfg


def load_solo(path, cfg, dev, cb_r1=None):
    """The network of the checkpoint `path`, to play in place of the one with config `cfg`: it must see the same game."""
    model, own = load_policy(path, dev)
    if env_kwargs(own) != env_kwargs(cfg):
        raise SystemExit(f"--solo {path} was trained in another environment than the checkpoint")
    return Solo(model, path, *cb_r1, own, dev) if cb_r1 else model


def free_memory() -> tuple[float, float] | None:
    """The GB a program can still use of the memory, and set aside (on Windows that has an end too: with the page file)."""
    if os.name == "nt":
        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), *((n, ctypes.c_ulonglong) for n in (
                "all", "free", "all_set_aside", "free_set_aside", "all_virtual", "free_virtual", "extended"))]
        s = Status(length=ctypes.sizeof(Status))
        ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return (s.free / 2 ** 30, s.free_set_aside / 2 ** 30) if ok else None
    try:
        return next(int(x.split()[1]) for x in open("/proc/meminfo") if x.startswith("MemAvailable")) / 2 ** 20, math.inf
    except (OSError, StopIteration):
        return None


def room(procs: int, each: float = 0.55, aside: float = 0.55, keep: float = 1.5) -> int:
    """How many of `procs` processes of the search there is memory for (each uses `each` GB and sets `aside` GB aside), with `keep`
    GB left to the game and the rest."""
    free = free_memory()
    return procs if free is None else max(1, min(procs, int((free[0] - keep) / each), int(min(free[1] - keep, 1e6) / aside)))


class Everywhere:
    """shop_play.Workers for the searches WIDE: its processes start when they are first used, and go when they are turned off."""

    def __init__(self, *args):
        self.args, self.workers = args, None
        self.lack = 0.0   # (as that of ours.strongest.Strongest)

    @property
    def running(self) -> tuple[int, int]:
        """The processes it has, and should have."""
        return (self.workers.procs, self.args[-1]) if self.workers else (0, 0)

    def timed_team(self):
        if self.workers is None:
            *args, procs = self.args
            memory = free_memory()
            if memory and min(memory) < 4.2:
                return None
            count = room(min(4, procs), each=0.75, aside=0.80, keep=3.5)
            self.workers = shop_play.Workers(*args, count)
        return self.workers

    def make(self, *loaded):
        if self.workers is None:
            *args, procs = self.args
            n = room(procs)
            print(f"starting the {n} processes of the search{'' if n == procs else f' ({procs} have no room in the memory)'}...", flush=True)
            self.workers = shop_play.Workers(*args, n)
        return self.workers.make(*loaded)

    def close(self) -> None:
        if self.workers is not None:
            self.workers.close()
            self.workers = None


def under_the_acorn(state: dict) -> bool:
    """Whether the Amber Acorn, not disabled, is the blind of the state dump `state`."""
    blind = state.get("blind") or {}
    return blind.get("name") == "Amber Acorn" and not blind.get("disabled")


class Pilot:
    """The policy in its training environment, which is set to the real game's state before every decision."""

    idle = "the only move"   # what the strip says of an action nobody had to decide

    def __init__(self, model, cfg, dev, guard="none", search="none", workers=None, know=0, rich=0, richer=0, solo=None, sure="",
                 use=0, more="", best=None):
        self.model, self.cfg, self.dev, self.guard, self.search = model, cfg, torch.device(dev), guard, search
        self.solo = solo     # the network that plays in place of `model` while there is no search (docs/03 section 67)
        self.rich = rich     # shop_play's --rich, for the searches WIDE
        self.use, self.more = use, more   # its --use and --more
        self.sure = sure     # shop_play's --sure, for the search "all"
        self.richer = richer   # 1: money is not left on the table where a play surely clears (ours/richer.py)
        self.copies = []       # its envs
        self.guarded = None  # why the guard took the policy's place in the last decision (last_hand.guard), or None
        self.searched = None  # the search's record if it took the policy's place in the last decision, or None
        self.decided = 0     # decisions so far: the name of the worlds the guard `odds` draws
        self.amp = self.dev.type == "cuda" and cfg.get("bf16", True)
        self.looked = None   # the search's record of the last decision, whether or not it took the policy's place
        self.kw = env_kwargs({**cfg, "endless_ante": 8, "disable_softlocks": False})
        if know:   # what a careful player still knows under the Amber Acorn (docs/03 section 62)
            self.kw["know_jokers"] = know
        self.known = set()   # the ids of the jokers that lie face down and are known
        self.env = BalatroEnv(**self.kw)
        self.workers = workers   # Everywhere (or shop_play.Workers), which plays the worlds of the searches WIDE
        if search in WIDE and (workers is None or self.dev.type != "cpu"):
            raise SystemExit(f"--search {search} needs --head and --device cpu")
        self.search_n = Counter()   # what the search did in this run
        self.salt = int.from_bytes(os.urandom(6), "little")  # the worlds' names: a stream of their own
        self.width = None
        self.strong = best if isinstance(best, dict) else {"deep": best} if best else {}   # ours.strongest.Strongest, for the searches STRONGEST
        self.last = None       # (for it) the last hand of the run: what the env was loaded from, and the action
        self.then = None       # (for it) what a joker was sold for: the next decision
        self.counted = False   # (for it) the decision, on the last hand of a blind, was made in worlds that some candidate beats
        self.ready = False   # whether the searches' worlds and settings are this pilot's
        self.start_failed = False
        self.deep_fallback = None
        self.wanted = search   # the search the player chose; `search` is a smaller one while there is no memory for it
        self.set_search(search)

    @property
    def best(self):
        """The ours.strongest.Strongest of the search that is chosen, if it is one of those."""
        return self.strong.get(self.search)

    def notice(self) -> dict:
        """For az_bot: what the strip adds if there is no memory for the search that is chosen, or, while it thinks, if there is room
        for less than three quarters of its processes."""
        if self.wanted == "deep" and self.start_failed and self.search == "medium":
            return {"notice": "Deep search could not start. Using Search."}
        if self.wanted == "deep" and self.short():
            return {"notice": "Low memory before deep search. Using Search." if self.search == "medium" else "Deep search ran out of memory. Using No search."}
        if self.short():
            return {"notice": "no memory for the chosen search: a smaller one goes on"}
        s = self.best or (self.workers if self.search in WIDE else None)
        n, all_ = getattr(s, "running", (0, 0))
        return {"notice": f"little memory: {n} of {all_} search processes, so it is slow"} if 4 * n < 3 * all_ else {}

    def has(self, search) -> bool:
        """Whether it can search so: it has what that takes, and there was memory for it when it was last tried."""
        s = self.strong.get(search) if search in STRONGEST else self.workers
        return s is not None and time.monotonic() >= getattr(s, "lack", 0.0)

    def short(self) -> bool:
        """Whether a smaller search than the chosen one goes on for want of memory."""
        s = self.strong.get(self.wanted) if self.wanted in STRONGEST else self.workers if self.wanted in WIDE else None
        return s is not None and self.search != self.wanted

    def set_search(self, search) -> bool:
        """Searches so from the next decision on, as the player chose in the game; inside the blinds only if it cannot
        everywhere. Returns whether this changes anything. (An older mod says True or False, which is no choice.)
        A search there was no memory for is tried again when the player chooses anew, and after AGAIN seconds."""
        if search not in SEARCHES and search != "blind":
            return False
        if search != self.wanted:
            self.wanted = search
            self.start_failed = False
            self.deep_fallback = None
            for s in (*self.strong.values(), self.workers):
                if s is not None:
                    s.lack = 0.0
        return self.settle()

    def settle(self) -> bool:
        """Takes the search the player chose, or the nearest one it can. Returns whether this changes anything."""
        search = self.wanted
        if search == "deep":
            strong = self.strong.get("deep")
            if not self.deep_fallback:
                if not self.has("deep"):
                    self.deep_fallback = "medium"
                elif getattr(strong, "mine", None) is None and hasattr(strong, "memory"):
                    free = free_memory()
                    if free and any(space < need + 1.5 for space, need in zip(free, strong.memory)):
                        self.deep_fallback = "medium"
            search = self.deep_fallback or "deep"
        if search in WIDE and not self.has(search):
            search = "none" if search in timed.LIMITS else "blind"
        was, self.search = self.search, search
        if search != was:
            self.then = None
            self.last = None
            self.counted = False
            self.known.clear()
        if search not in ("none", *STRONGEST) and not self.ready:  # the worlds and the settings of docs/03 section 43
            self.ready = True
            if blind_search._W.get("kw") != self.kw:   # another checkpoint's
                blind_search._W["envs"] = []
            blind_search._W.update(model=self.model, kw=self.kw, envs=blind_search._W.get("envs", []), checked=0, dev=self.dev,
                                   a=argparse.Namespace(screen=32, margin=2, draws=64, others=7, check=0,
                                                        # and those of the search with the win head (section 55)
                                                        alts=3, pmin=0.05, k1=32, k2=96, z=0.0, gain=0.0, bf16=0,
                                                        alts_in=4, gain_in=0.00008, rich=self.rich, use=self.use,
                                                        more=self.more),
                                   vote=self.model if isinstance(self.model, Ensemble) else Ensemble([self.model]))
        if self.ready:
            blind_search._W["a"].sure = self.sure
        return self.search != was

    def load(self, state: str, steamodded: bool, reordered: bool) -> list[str]:
        """Goes on from the state dump `state`. Returns the codes of the steps that need no decision; only if there
        are none is the policy at a decision."""
        state = self.recognized(state)
        self.env.load_state(state, steamodded=steamodded, jokers_reordered=reordered)
        self.loaded = (state, steamodded, reordered)
        self.recognize()
        return self.env.free_codes()

    def recognized(self, state: str) -> str:
        """The state dump `state` with the jokers the Amber Acorn turned over face up if they are known."""
        if not self.known or self.calibrated:
            return state
        s = json.loads(state)
        if not under_the_acorn(s):
            self.known.clear()
            return state
        for j in s["jokers"]:
            if j["sort_id"] in self.known:
                j["facing"] = "front"
        return json.dumps(s)

    def recognize(self) -> None:
        """Notes which jokers the simulator turned up since: they are known until the blind is over."""
        if self.calibrated:
            self.known.clear()
            return
        if self.kw.get("know_jokers") and self.env.deck_stats()["ante"] >= 8:
            s = json.loads(self.env._core.state_json())
            if under_the_acorn(s):
                self.known |= {j["sort_id"] for j in s["jokers"] if j["facing"] == "front"}

    def inputs(self):
        e = self.env
        info = {"action_mask": e._mask[None].astype(bool), "sel_spec": e._specs[None].copy(), "hand_ctx": e._hctx[None].copy()}
        return policy_inputs(torch.from_numpy(e.obs_buffer[None].copy()), {"selection": e._selbuf[None].copy()}, info, self.dev)

    @property
    def calibrated(self):
        return self.search in ("none", *timed.LIMITS) and isinstance(self.solo, Solo)

    def choose(self) -> tuple[int, list[int], float]:
        """The policy's most likely action, its card picks and their probability."""
        if self.calibrated:
            return self.solo.choose(*self.inputs())
        model = self.solo if self.solo is not None and self.search == "none" else self.model
        x, mask, spec_t, hctx_t, hctx_np = self.inputs()
        a, lp, _, pk, _, _ = model.act(x, mask, spec_t, hctx_t, hctx_np, amp=self.amp, pick_fn=model.pick_cards, greedy=True)
        return int(a[0]), [int(c) for c in pk[0].tolist() if c >= 0], math.exp(float(lp[0]))

    def options(self) -> list[tuple[float, tuple[int, list[int]]]]:
        """[(probability, (action, picks))]: the policy's most likely action, then its next likeliest ones that do not
        move jokers."""
        vote = self.model if isinstance(self.model, Ensemble) else Ensemble([self.model])
        return [(p, (a, [c for c in picks if c >= 0]))
                for p, (a, picks) in shop_play.top_actions(vote, self.inputs(), 8, 0.01)]

    def research(self, a: int, picks: list[int]):
        """((action, picks), the search's record) if the search takes the policy's place, else ((a, picks), None)."""
        if self.search == "none":
            return (a, picks), None
        if self.search in STRONGEST:
            return self.strongest(a, picks)
        if self.search in WIDE:
            try:
                new, rec = shop_play.search_loaded(self.env, self.inputs(), self.search_n, self.salt + self.decided,
                                                   self.workers.make(*self.loaded))
            except (MemoryError, OSError, RuntimeError) as e:
                if not shop_play.no_memory(e):
                    raise
                print(f"no memory for the search ({str(e) or type(e).__name__}); it goes on inside the blinds only", flush=True)
                self.workers.close()
                self.workers.lack = time.monotonic() + AGAIN
                self.settle()
                return self.research(a, picks)
            self.looked = rec
            return ((a, picks), None) if new is None else ((new[0], [c for c in new[1] if c >= 0]), rec)
        if self.width is None:  # the policy's pick slots, as the search compares actions
            self.width = len(blind_search.draws(self.env, 1)[0][1])
        padded = list(picks) + [-1] * (self.width - len(picks))
        new, rec = blind_play.search_loaded(self.env, (a, padded), self.search_n, self.salt + self.decided)
        self.looked = rec
        if new is None:
            return (a, picks), None
        return (new[0], [c for c in new[1] if c >= 0]), rec

    def strongest(self, a: int, picks: list[int]):
        """`research` by ours.strongest: every decision is made as in a game of the simulator (shop_play.play)."""
        then, self.then, self.counted, mask = self.then, None, False, self.env.action_masks()
        if forced(mask):
            return (a, picks), None
        if then and mask[then[0]]:
            return then, None
        act, rec = self.best.ask(self.kw, (*self.loaded, self.last), self.salt, self.decided, self.search_n)
        self.looked, act = rec, (int(act[0]), [int(c) for c in act[1] if c >= 0])
        if rec is not None:
            self.then = (int(rec["then"][0]), [int(c) for c in rec["then"][1]]) if "then" in rec else None
            self.counted = "last" in rec and max(rec["m1"]) > 0
        return act, rec if rec is not None and act != (a, list(picks)) else None

    def overrule(self, a: int, picks: list[int]):
        """((action, picks), why the guard chose them) or the policy's choice and None."""
        act, why = (a, picks), None
        if self.calibrated:  # cb-r1 was evaluated without the last-hand and money searches
            return act, why
        best = self.search in STRONGEST
        if self.guard != "none":
            act, why = guard(self.env, act, "short" if best and self.counted else self.guard, f"{self.salt}~{self.decided}" if best else str(self.decided))
        if self.richer and not best:
            new, more = richer(self.env, act, f"{self.salt}m{self.decided}", self.worlds)
            if more:
                return new, more
        return act, why

    def worlds(self, tag: str, n: int) -> list:
        """n envs with the game in its world `tag`: what the player cannot see drawn anew."""
        while len(self.copies) < n:
            self.copies.append(BalatroEnv(**{**self.kw, **UNSEEN}))
        for e in self.copies[:n]:
            e.resample_from(self.env, tag)
        return self.copies[:n]

    def take(self, a: int, picks: list[int]) -> dict:
        if blind_search._is_play(a) and getattr(self, "loaded", None):
            self.last = (*self.loaded, (a, list(picks)))
        info = self.env.step((a, picks))[-1]
        self.recognize()
        return info

    def decide(self) -> tuple[str, list[str], float] | None:
        """The policy's decision, or the guard's in its place: its name, the codes of its game actions in order (none
        for a joker order that moves nothing) and the probability of the policy's choice; None if no action is legal."""
        if not self.env.action_masks().any():
            return None
        self.decided += 1
        started = time.monotonic()
        a, picks, p = self.choose()
        if self.search in timed.LIMITS:
            self.guarded = self.searched = self.looked = None
            try:
                (a, picks), self.searched = timed.select(self, a, picks, started)
            except (MemoryError, RuntimeError, OSError) as err:
                if not shop_play.no_memory(err):
                    raise
                self.workers.lack = time.monotonic() + AGAIN
                self.workers.close()
                self.settle()
        else:
            (a, picks), self.searched = self.research(a, picks)
            (a, picks), self.guarded = self.overrule(a, picks)
        info = self.take(a, picks)
        if info["illegal"]:
            who = "the guard" if self.guarded else "the search" if self.searched else "the policy"
            raise RuntimeError(f"{who} chose an illegal action: {ACTIONS[a]} {picks}")
        if self.guarded:
            self.guarded["cleared"] = bool(info["blinds"] or info["won"])
        return ACTIONS[a], self.env.decided_codes(), p


def search_text(rec: dict) -> str:
    """What the search did, for the console."""
    if "ops" in rec:  # the search with the win head
        now = rec.get("second", {}).get("now") or [*rec["ops"], *rec.get("two", ())][rec["take"]:][:1]
        gain = f", the chance to win {rec['d2']:+.1%}" if rec.get("d2") is not None else ""
        return f"{rec['ops'][0].lower()} -> {now[0].lower()}{gain} ({rec['secs']:.0f} s)"
    return (f"{rec['verb'].lower()} beats the blind in {rec['screen0']} of 32 worlds -> {rec['best_verb'].lower()} in "
            f"{rec['best']} ({rec['secs']:.0f} s)")


def guard_text(why: dict) -> str:
    """What the guard did, for the console."""
    if why["why"] == "richer":
        return f"{len(why['was'])} cards -> {len(why['now'])} cards that clear as surely and leave ${why['more']:.1f} more"
    was = "a discard" if why["policy_score"] is None else f"a play of {why['policy_score']:.0f}"
    if "score" in why:
        return f"{was} -> a play of {why['score']:.0f}, {why['need']:.0f} needed"
    return f"{was} that clears {why['own']:.0%} of the time -> a {why['to'].lower()} that does {why['p']:.0%}"


# What the game draws may differ from the simulator's draw with nothing wrong: a card the run unlocks joins the game's
# pools at once (the dump carries the profile's locks as they stand), and Steamodded keeps a few things its own way
# (RNG streams of its own, used_jokers by key and with a redeemed voucher's mark). So the expected state is compared
# but for new cards, the next voucher and skip tags, used_jokers and the RNG streams, and not at all after the game
# made other cards than the simulator (a joker's own effects, such as hand size, can show anywhere).
LOOSE = ("rng.", "used_jokers", "voucher", "blind_tags.")


def surprises(before: dict, expected: dict, game: dict) -> list[tuple[str, str, str]]:
    """Where `game` differs from `expected`, the simulator's prediction of the action taken in `before` (canonical
    states)."""
    from antezero_bridge import canon

    def card(path: str) -> str:
        return ".".join(path.split(".")[:2])

    last = max((float(v) for k, v in before.items() if k.endswith(".id")), default=0.0)
    new = {card(k) for c in (expected, game) for k, v in c.items() if k.endswith(".id") and float(v) > last}
    if any(expected.get(f"{c}.key") != game.get(f"{c}.key") for c in new):
        return []
    return [d for d in canon.diff(expected, game) if not d[0].startswith(LOOSE) and card(d[0]) not in new]


class RunLog:
    """One run's JSON lines. Without a directory it keeps nothing."""

    def __init__(self, folder, run: dict, source: str, guard: str = "none", solo: str = ""):
        self.f = None
        if folder is not None:
            Path(folder).mkdir(parents=True, exist_ok=True)
            name = f"{time.strftime('%Y%m%d-%H%M%S')}_{run['back']}_{run['stake']}_{run['seed']}.jsonl"
            self.f = open(Path(folder) / name, "a", encoding="utf-8")
        self.write(run=run, checkpoint=source, **({"solo": solo} if solo else {}), guard=guard, time=time.strftime("%Y-%m-%d %H:%M:%S"))

    def write(self, **rec) -> None:
        if self.f:
            self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.f.flush()

    def close(self) -> None:
        if self.f:
            self.f.close()
            self.f = None


def _stop(run: dict, log: RunLog, env, why: str, diffs: list) -> str:
    print(f"[{run['seed']}] {why} (simulator, game):", *(f"  {p}: {a} | {b}" for p, a, b in diffs[:20]), sep="\n", flush=True)
    log.write(stop=why, diffs=diffs[:200], state=env.state_json())
    return f"stopped: {why}"


def held() -> bool:
    """Whether whoever films the game wants it to wait: the file that AZ_HOLD names is there for as long."""
    return bool(p := os.environ.get("AZ_HOLD")) and os.path.exists(p)


WORD = 60.0   # seconds


@contextlib.contextmanager
def heard(client):
    """The mod hands a run back when it has heard nothing from the agent for five minutes, and one decision of the search
    `deep` can take longer: during the `with` it hears a word every WORD seconds. (A call without the run's number leaves the mod's
    note alone that a menu was open meanwhile, which the next action is to find.)"""
    over = threading.Event()

    def speak():
        while not over.wait(WORD):
            try:
                client.az_bot()
            except Exception:  # noqa: BLE001 - the game closed or is busy, as the next call will find
                pass

    voice = threading.Thread(target=speak, daemon=True)
    voice.start()
    try:
        yield
    finally:   # (from here on this thread alone talks to the game again)
        over.set()
        voice.join()


@torch.no_grad()
def play_run(client, env, run: dict, pilot: Pilot, log: RunLog) -> str | None:
    """Plays the bot's turn `run` at a run of the mod; returns how it ended for the bot (the text the game shows), or
    None if the player took the run back or left it."""
    from antezero_bridge import canon
    from antezero_bridge.client import RPCError
    from antezero_bridge.game_env import ActionRejected

    sim = az.Game("BOT", run["back"], int(run["stake"]))  # its state is each dump's
    plan: list[str] = []      # the game actions still to send of the policy's decision, or that need none
    name, prob = "", 0.0      # that decision
    why = None                # the guard's reason, if it is the guard's
    found = None              # the search's record, if it is the search's
    reordered = False         # the policy reordered the jokers since the last other action (it may once)
    expected = None           # (the game before the bot's last action, what the simulator expected after it)
    seen = None               # the game as the bot last read it
    stale = True              # the game is to be read anew: at the start, and after a menu was open
    won_next = False          # the action being sent wins the run, if the simulator is right
    decisions = 0
    link = None
    if isinstance(pilot, Pilot) and run["back"] == "b_blue" and int(run["stake"]) == 8:
        from .fa3_link import Link
        link = Link()
    cards = Arrangement()     # how the policy has the jokers and the hand, which are moved in the game only as needed
    think = 0.0               # seconds the decision took
    try:
        while True:
            while True:  # a menu the player opened pauses the bot
                s = client.az_bot(run=run["id"], status="thinking...", **getattr(pilot, "notice", dict)())
                if not s["active"] or s["run"]["id"] != run["id"]:
                    return None
                stale = stale or s["interrupted"]
                if not s["paused"] and not held():
                    break
                time.sleep(0.2)
            if pilot.set_search(s.get("search")):   # chosen in the menu: from the next decision on
                print(f"[{run['seed']}] search: {pilot.search}", flush=True)
                log.write(search=pilot.search)
                if isinstance(pilot, Pilot) and (s.get("search") or pilot.short()):
                    # Refresh the banner before a slow decision. Do not consume a menu interruption.
                    client.az_bot(status="thinking...", **pilot.notice())
                if pilot.search not in WIDE and pilot.workers is not None:
                    pilot.workers.close()
                for kind, strong in pilot.strong.items():
                    if kind != pilot.search:
                        strong.close()
            if stale:
                # The cached dump already includes the last successfully sent action.
                if seen is not None:
                    seen = env.canonical()
                env.refresh()
                expected = None
            game = env.canonical()
            if stale and game != seen:  # the player changed something: decide anew
                if seen is not None and isinstance(pilot, Pilot):
                    pilot.then = None  # the same shop slot may now contain a different item
                    pilot.last = None
                if link: link.invalidate()
                plan, reordered = [], False
                cards.forget()
            seen, stale = game, False
            try:
                sim.load_state(env.state_json())
            except ValueError as e:  # another mod's cards or rules, a challenge
                print(f"[{run['seed']}] {e}", flush=True)
                log.write(stop=str(e), state=env.state_json())
                return "stopped: the simulator cannot play this run"
            # Steamodded has rules of its own; a recorded run goes by vanilla's (core.lua, AZB.faithful), but for how a ×Mult rounds.
            original = getattr(pilot, "original", False)
            sim.steamodded = steamodded = bool(env.state()["az"]["steamodded"]) and not original
            if wrong := canon.diff(sim.canonical(), game):
                return _stop(run, log, env, "the simulator misread the game", wrong)
            if expected and (wrong := [d for d in surprises(*expected, game) if not (original and rounded(*d))]):
                return _stop(run, log, env, "the game did not do what the simulator expected", wrong)
            if sim.run_won:
                return f"won the run (ante {sim.ante})"
            if sim.is_terminal():
                return f"lost the run at ante {sim.ante}"
            if not plan:
                t0 = time.perf_counter()
                raw, state = env.state_json(), env.state()
                view, arranged = cards.dump(raw, state), sim
                if view is not raw:
                    arranged = az.Game("BOT", run["back"], int(run["stake"]))
                    arranged.load_state(view)
                    arranged.steamodded = steamodded
                actor = link.route(pilot, arranged) if link else pilot
                state_for_actor = arranged.state_json() if actor is link else view
                plan, name, prob, why, found = actor.load(state_for_actor, steamodded, reordered), "", 1.0, None, None
                if plan:
                    if any(not c.startswith("move_") for c in plan):
                        reordered = False
                else:
                    decisions += 1
                    if decisions > pilot.cfg["max_steps"]:  # a game this long ends in training too
                        return "stopped: too many decisions"
                    try:
                        with heard(client):
                            d = actor.decide()
                    except (MemoryError, RuntimeError, OSError) as err:
                        if actor is not pilot or pilot.search != "deep" or not shop_play.no_memory(err):
                            raise
                        # No commands have been sent. Retry through the normal router on the same board.
                        pilot.best.close()
                        pilot.start_failed = isinstance(err, shop_play.TeamStartError)
                        pilot.deep_fallback = "medium" if pilot.start_failed else "none"
                        pilot.settle()
                        if link:
                            link.invalidate()
                        decisions -= 1
                        message = pilot.notice()["notice"]
                        print(message, flush=True)
                        log.write(search=pilot.search, notice=message)
                        continue
                    if d is None:
                        return "stopped: the policy has no legal action"
                    name, plan, prob = d
                    if actor is pilot: why, found = pilot.guarded, pilot.searched
                    if found:
                        print(f"[{run['seed']}] search at ante {sim.ante}: {search_text(found)}", flush=True)
                        log.write(d=decisions, search=found)
                    if why:
                        print(f"[{run['seed']}] guard at ante {sim.ante}: {guard_text(why)}", flush=True)
                        log.write(d=decisions, guard=why)
                    reordered = name == "REORDER_JOKERS"
                if link: link.remember(pilot, arranged, plan)
                # Arrangement translates up to and including the first non-move.
                tail = plan[1:] if link and actor is link and plan and plan[0].startswith("sell_joker ") else []
                plan = cards.codes(sim, arranged, plan) + tail
                if not plan and link: link.done(True)
                think = time.perf_counter() - t0
                if not plan:  # it only moved cards
                    expected = None
                    log.write(d=decisions, ante=sim.ante, state=sim.phase, act=name or "FREE", order=cards.orders[0],
                              p=round(prob, 4))
                    continue
            code = plan[0]
            nxt = sim.clone()
            nxt.step(code)
            expected, won_next = (game, nxt.canonical()), nxt.run_won
            try:
                known = getattr(pilot, "ahead", None)   # (a recorded run)
                after = known(nxt, plan[1:], cards.orders) if known and not won_next else None
                note = "last-hand guard" if why else "search" if found else f"{prob:.0%} sure" if name else pilot.idle
                if won_next and run.get("show") is not None:   # the win screen stays open: nobody is there to close it
                    env.step(code, run=run["id"], note=note, settle=False)
                    log.write(d=decisions, ante=sim.ante, round=sim.round, state=sim.phase, act=name or "FREE", code=code)
                    until = time.monotonic() + 300   # (the last hand is scored slowly at the lowest speed)
                    while time.monotonic() < until:
                        s = client.az_bot(run=run["id"])
                        if s["won"]:
                            return f"won the run (ante {sim.ante})"
                        if not s["active"] or s["run"]["id"] != run["id"]:
                            return None
                        time.sleep(0.1)
                    return "stopped: the game did not show the win"
                env.step(code, run=run["id"], note=note, **({"next": after} if after else {}))
            except ActionRejected as e:
                s = client.az_bot(run=run["id"])
                if not s["active"] or s["run"]["id"] != run["id"]:
                    return None
                if s["interrupted"]:  # decided before a menu was opened: look again
                    stale = True
                    continue
                print(f"[{run['seed']}] {e}", flush=True)
                log.write(stop=str(e), state=env.state_json())
                return "stopped: the game refused the bot's action"
            plan.pop(0)
            if not plan and link: link.done(True)
            log.write(d=decisions, ante=sim.ante, round=sim.round, state=sim.phase, act=name or "FREE", code=code,
                      p=round(prob, 4), dollars=sim.dollars, chips=sim.chips, need=sim.blind_chips,
                      t=round(time.time(), 2), think=round(think, 3))
    except RPCError as e:  # the run ended under the action
        print(f"[{run['seed']}] {e}", flush=True)
        if won_next:  # the player left from the win screen, which the last action waits on
            log.write(result="won", how="left from the win screen")
        s = client.az_bot(run=run["id"])
        return "stopped: the game did not finish the bot's action" if s["active"] and s["run"]["id"] == run["id"] else None


def leave_with(pid: int) -> None:
    """Ends this program when the process `pid`, the game, is gone (on Windows). A call waits for as long as a menu may be open in
    the game, a day, and meanwhile the processes of the search would keep their memory."""
    if os.name != "nt":
        return
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.restype, k.WaitForSingleObject.argtypes = ctypes.c_void_p, (ctypes.c_void_p, ctypes.c_uint32)
    h = k.OpenProcess(0x00100000, False, pid)   # (SYNCHRONIZE)
    if h:
        threading.Thread(target=lambda: (k.WaitForSingleObject(h, 0xFFFFFFFF), os._exit(0)), daemon=True).start()
    elif ctypes.get_last_error() == 87:   # (ERROR_INVALID_PARAMETER: there is no such process)
        os._exit(0)


@contextlib.contextmanager
def only_one(port: int):
    """During the `with`: whether no other such program waits for the runs of the game at this port (on Windows)."""
    if os.name != "nt":
        yield True
        return
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateMutexW.restype, k.CloseHandle.argtypes = ctypes.c_void_p, [ctypes.c_void_p]
    h = k.CreateMutexW(None, False, f"Local\\Antesight-{port}")
    try:
        yield bool(h) and ctypes.get_last_error() != 183   # (ERROR_ALREADY_EXISTS)
    finally:
        if h:
            k.CloseHandle(h)


class NoGame(SystemExit):
    """The game never answered."""


def serve(a) -> None:
    if a.with_pid:
        leave_with(a.with_pid)
    if a.replay or a.fresh:
        return at_work(a)
    with only_one(a.port) as alone:   # (a program that failed and still shows why does not keep the next one away)
        if alone:
            return at_work(a)
    print("another one is at work for this game", flush=True)


def at_work(a) -> None:
    import httpx
    from antezero_bridge.client import BridgeClient
    from antezero_bridge.game_env import GameEnv

    client = BridgeClient(port=a.port)
    client.patience = 24 * 3600.0
    env = GameEnv(client)
    torch.set_num_threads(a.threads)
    last_hand.STAGES = last_hand.stages(a.stages)
    dev = torch.device(a.device)
    if a.search in WIDE and (not a.head or dev.type != "cpu"):
        raise SystemExit(f"--search {a.search} needs --head and --device cpu")
    if a.search in STRONGEST and (not getattr(a, a.search) or dev.type != "cpu"):
        raise SystemExit(f"--search {a.search} needs --{a.search} and --device cpu")
    opener = (lambda: os.startfile(a.game)) if a.game else None
    if a.replay:
        show(recorded(a.replay), client, env, None, play_run, lambda run: RunLog(a.log, run, str(a.replay)), a.log,
             a.first, a.last, a.linger, a.speed, opener, reopen=not a.once)
        return
    policies = {}
    workers = Everywhere(a.checkpoint, a.head, argparse.Namespace(bf16=0, int8=a.int8, know=a.know), a.procs) if a.head and dev.type == "cpu" else None
    best = {k: strongest.Strongest(getattr(a, k), a.procs, room) for k in STRONGEST if getattr(a, k) and dev.type == "cpu"}

    def pilot(advice: bool) -> Pilot:
        """A new pilot for a turn at advising or playing; its networks are loaded the first time."""
        path = a.advice or a.checkpoint if advice else a.checkpoint
        if path not in policies:
            client.az_bot(status="loading the model...")
            policies[path] = load_policy(path, dev)
            print(f"ready on {dev}: {path}", flush=True)
        if advice:   # (the search outside the blinds takes far too long to wait for)
            return Pilot(*policies[path], dev, a.guard, "none" if a.search == "none" else "blind", know=a.know, richer=a.richer)
        if a.solo and "solo" not in policies:  # advice may have loaded the same main checkpoint first
            client.az_bot(status="loading the model...")
            policies["solo"] = load_solo(a.solo, policies[path][1], dev, a.cb_r1)
        return Pilot(*policies[path], dev, a.guard, a.search, workers, a.know, a.rich, a.richer, policies.get("solo"), a.sure,
                     a.use, a.more, best)

    if a.fresh:
        show(fresh(a.fresh, a.back, a.stake), client, env, lambda: pilot(False), play_run,
             lambda run: RunLog(a.log, run, str(a.checkpoint), a.guard, a.solo), a.log, a.first, a.last, a.linger, a.speed, opener, a.search,
             not a.once)
        return
    done, stop, misses, answered = None, None, 0, False
    rest = None   # when the processes of the searches end, if the bot is not asked to play again before

    def rested() -> None:
        nonlocal rest
        if rest and time.monotonic() > rest:
            rest = None
            for s in (*best.values(), workers):
                if s is not None:
                    s.close()

    while misses < 5:  # else the game closed
        rested()
        try:
            if stop:  # sent until the game has it: it hands the run back
                client.az_bot(run=done, stop=stop)
                stop = None
            s = client.az_bot()
            misses, answered = 0, True
            run = s.get("run")
            advice = not s["active"]
            if run and run["id"] != done and run.get("show") is None:   # (a run that --replay or --fresh started is that program's)
                done = run["id"]
                print(f"{'advising in' if advice else 'playing'} {run}", flush=True)
                log = RunLog(a.log, run, str(a.advice or a.checkpoint if advice else a.checkpoint), a.guard,
                             "" if advice else a.solo)
                log.write(mode="advice") if advice else log.write(search=a.search)
                try:
                    end = advise_run(client, run, pilot(True), log, rested) if advice else play_run(client, env, run, pilot(False), log)
                except httpx.HTTPError as e:  # handed back once the game answers again
                    end = f"stopped: lost contact with the game ({type(e).__name__})"
                except (Exception, SystemExit) as e:  # noqa: BLE001 - shown in the game and logged
                    traceback.print_exc()
                    log.write(error=traceback.format_exc())
                    end = f"stopped: {type(e).__name__}"
                print(f"[{run['seed']}] {end}", flush=True)
                log.write(end=end or "the player took the run back or left it")
                log.close()
                stop = end
                if not advice:
                    rest = time.monotonic() + REST
                continue
        except httpx.HTTPError as e:
            misses += 1
            why = f"127.0.0.1:{a.port}: {type(e).__name__}: {e}"
        time.sleep(0.3)
    if not answered:
        raise NoGame(why)


def command_line(args: list[str]) -> str:
    """`args` as the mod runs them, through cmd.exe: every one quoted, so that `&`, `(` or `^` in a path stay in it."""
    return " ".join(f'"{a}"' for a in args)


def install(a) -> None:
    from antezero_bridge.launch import BB_DISABLED, SAVE_DIR, install_companion_mod

    ckpt = "+".join(str(Path(p).resolve()) for p in DE.several(a.checkpoint))
    _, cfg = load_policy(ckpt, torch.device("cpu"))  # it must load in this simulator
    start = ["-m", "antezero_agent.bot"]
    if paths := [str(Path(p).resolve()) for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]:
        # The game starts the agent without this variable, and would get the checkout the environment was made for.
        start = ["-c", "import sys; sys.path[:0] = sys.argv.pop(1).split(';'); from antezero_agent.bot import main; main()",
                 ";".join(paths)]
    cmd = [sys.executable, *start, ckpt, "--device", a.device, "--log", str(Path(a.log).resolve()),
           "--guard", a.guard, "--search", a.search, "--know", str(a.know), "--int8", str(a.int8), "--rich", str(a.rich),
           "--richer", str(a.richer), "--use", str(a.use)]
    if a.more:
        cmd += ["--more", a.more]
    if a.stages:
        cmd += ["--stages", a.stages]
    if a.sure:
        cmd += ["--sure", a.sure]
    if a.solo:
        load_solo(a.solo, cfg, torch.device("cpu"), a.cb_r1)
        cmd += ["--solo", str(Path(a.solo).resolve())]
        if a.cb_r1:
            cmd += ["--cb-r1", *(str(Path(p).resolve()) for p in a.cb_r1)]
    if a.advice:
        advice = "+".join(str(Path(p).resolve()) for p in DE.several(a.advice))
        load_policy(advice, torch.device("cpu"))
        cmd += ["--advice", advice]
    if a.search in WIDE and not (a.head and a.device == "cpu"):
        raise SystemExit(f"--search {a.search} needs --head and --device cpu")
    for k in STRONGEST:
        if getattr(a, k):
            strongest.Strongest(getattr(a, k), 1)   # (its options must be right)
            cmd += [f"--{k}", str(Path(getattr(a, k)).resolve())]
    if a.head:
        shop_play.add_head(DE.member(DE.several(ckpt)[0], DE.run_config(ckpt), torch.device("cpu")), a.head, ckpt)
        cmd += ["--head", str(Path(a.head).resolve()), "--procs", str(a.procs)]
    if a.only_try:
        return
    (SAVE_DIR / "antezero.json").write_text(json.dumps(
        {"command": command_line(cmd), "search": a.search, "everywhere": bool(a.head) and a.device == "cpu",
         **{k: bool(getattr(a, k)) and a.device == "cpu" for k in STRONGEST}}), encoding="utf-8")
    print("installed", install_companion_mod())
    if BB_DISABLED.parent.exists():  # it mutes the game and overrides its settings whenever it loads
        BB_DISABLED.touch()
        print("BalatroBot stays disabled outside the developer tools")


def keep_running() -> None:
    """On Windows a click into a console window stops the program at its next line of text until a key is pressed (its
    QuickEdit mode); not in the bot's window."""
    if os.name != "nt":
        return
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32")
    k.GetStdHandle.argtypes, k.GetStdHandle.restype = [wintypes.DWORD], wintypes.HANDLE
    k.GetConsoleMode.argtypes, k.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.LPDWORD], [wintypes.HANDLE, wintypes.DWORD]
    window, mode = k.GetStdHandle(2 ** 32 - 10), wintypes.DWORD()   # STD_INPUT_HANDLE
    if k.GetConsoleMode(window, ctypes.byref(mode)):   # (else there is no console)
        k.SetConsoleMode(window, mode.value & ~0x40 | 0x80)   # ENABLE_QUICK_EDIT_MODE off; ENABLE_EXTENDED_FLAGS, without which that does nothing


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", nargs="?", default="", help="a run directory or a checkpoint file with config.json next to it; several "
                    "joined by '+' decide together")
    ap.add_argument("--install", action="store_true", help="install the mod and remember this checkpoint")
    ap.add_argument("--try", dest="only_try", action="store_true", help="load the networks, and end")
    ap.add_argument("--advice", default="", metavar="CKPT", help="the checkpoint advice mode asks (default: the one that "
                    "plays)")
    ap.add_argument("--solo", default="", metavar="CKPT", help="the checkpoint that plays while there is no search "
                    "(default: the one that plays with it)")
    ap.add_argument("--cb-r1", nargs=2, metavar=("ADVISOR", "FIT"), help="outside-blind advisor and calibration for a two-policy --solo checkpoint")
    ap.add_argument("--device", default="cpu", help="cpu, cuda, ...")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads of the network")
    ap.add_argument("--guard", choices=GUARDS, default="odds", help="the last-hand guard, or none")
    ap.add_argument("--search", choices=SEARCHES, default="none", help="No search, light (5s), medium (20s), deep (experimental, not recommended for everyday play)")
    ap.add_argument("--head", default="", help="the win head of the first checkpoint (ours/win_leaf.py), which "
                    "the searches `all` and `key` need, also to be chosen in the game")
    ap.add_argument("--deep", default="", metavar="FILE", help="Experimental deep-search options")
    ap.add_argument("--sure", default="", metavar="X[,Y,Z]", help="Outside blinds, skip search where the policy's choice alone wins the "
                    "run with chance X or more, as in ours/shop_play.py (docs/03 section 70)")
    ap.add_argument("--int8", type=int, default=0, help="--search all: 1: its worlds' network in 8-bit integers (ours/int8.py)")
    ap.add_argument("--rich", type=int, default=0, help="--search all: inside a blind it compares all plays that beat it for "
                    "certain, this many at most (docs/03 section 64)")
    ap.add_argument("--use", type=int, choices=(0, 1), default=0, help="--search all: as in ours/shop_play.py (docs/03 section 79)")
    ap.add_argument("--more", default="", metavar="VERB,...", help="--search all: as in ours/shop_play.py (docs/03 section 80)")
    ap.add_argument("--richer", type=int, choices=(0, 1), default=0, help="1: where the chosen play beats the blind for "
                    "certain, one that does too and leaves more money, with all else the same, takes its place (docs/03 "
                    "section 66)")
    ap.add_argument("--stages", default="", help="the search of the best discard in stages, as in ours/shop_play.py")
    ap.add_argument("--procs", type=int, default=min(61, max(1, (os.cpu_count() or 2) - 2)), help="--search all: processes that "
                    "play its worlds (Windows can wait for 61 at most)")
    ap.add_argument("--know", type=int, choices=(0, 1), default=0, help="1: a joker the Amber Acorn turned over is known "
                    "once a hand showed what it does and no other one did the same (docs/03 section 62)")
    ap.add_argument("--port", type=int, default=12346)
    ap.add_argument("--with", dest="with_pid", type=int, default=0, metavar="PID", help="end when this process does (the mod: the game's)")
    ap.add_argument("--log", default=str(LOG_DIR), help="folder of the runs' logs")
    ap.add_argument("--replay", default="", metavar="GAMES", help="play the recorded runs of this file again, one after "
                    "another, and end (antezero_agent.playlist); needs no checkpoint")
    ap.add_argument("--fresh", type=int, default=0, metavar="N", help="start and play N new runs, one after another, and end")
    ap.add_argument("--back", default="b_blue", help="--fresh: the deck")
    ap.add_argument("--stake", type=int, default=8, help="--fresh: the stake, 1 to 8")
    ap.add_argument("--first", type=int, default=1, help="--replay: the number of the run to start with")
    ap.add_argument("--last", type=int, default=0, help="--replay: the number of the last run (0: all)")
    ap.add_argument("--linger", type=float, default=6.0, help="--replay, --fresh: seconds on the end screen of every run")
    ap.add_argument("--speed", type=float, default=0.0, help="--replay, --fresh: the bot's speed, times the game's own "
                    "(0: as the player set it in Mods > Antesight > Config)")
    ap.add_argument("--game", default="", help="--replay, --fresh: what starts the game (a program, a steam:// address), "
                    "to open it when it is closed")
    ap.add_argument("--once", action="store_true", help="--replay, --fresh: end when the game is closed after that")
    a = ap.parse_args(argv)
    if a.cb_r1 and not a.solo:
        ap.error("--cb-r1 needs --solo")
    if not (a.checkpoint or a.replay):
        ap.error("a checkpoint is needed")
    if a.install or a.only_try:
        return install(a)
    keep_running()
    serve(a)


if __name__ == "__main__":
    main()
