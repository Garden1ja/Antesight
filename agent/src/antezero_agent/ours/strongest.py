"""OURS (Balatro model, docs/03 section 173): the strongest search for the in-game bot. The games of the simulator
(shop_play.play), whose win rates are told, ask far more than the bot's searches `key` and `all`: plans for the blind that
is on, several blinds ahead, jokers sold for others, second questions. Here the bot asks shop_play.search the same, with the
same options, from the state the game is in: a decision is the one the simulator's game would take there.

The options are a text file of shop_play's (`#` begins a comment); the names of networks in it are relative to that file:

    s1/ckpts/ckpt_final.pt --head win_head.pt --inner 2 ...

The search keeps its networks and settings in blind_search._W, where the bot's other searches keep theirs: `own` puts them there
for the time of a question. Its worlds are played by processes of their own (shop_play.Team), which start with the first question.
"""

from __future__ import annotations

import contextlib
import os
import re
import shlex
import time
from pathlib import Path

import torch

from . import last_hand as LH
from . import shop_play as SP
from .branch_labels import _single_inputs

_W = SP._W


def words(file):
    """The options in `file` as a command line."""
    return [w for line in Path(file).read_text(encoding="utf-8").splitlines() for w in shlex.split(line, comments=True)]


class Strongest:
    """room(procs, each, aside): for how many processes there is memory, if each uses and sets aside so many GB."""

    def __init__(self, file, procs, room=lambda n, each, aside: n):
        self.a, self.procs, self.room, self.mine, self.stages = SP.settings(words(file)), procs, room, None, ()
        self.folder = Path(file).resolve().parent
        self.full, self.running = procs, (0, 0)   # (the processes it should have; those it has, and should have)
        self.count = time.monotonic() + 60   # when it next looks whether there is memory for more processes
        self.lack = 0.0   # until then (time.monotonic) it is not asked: there was no memory for it
        nets = len({name for w in words(file) for name in re.findall(r"[^\s+;]+ckpt[^\s+;]*\.pt", w)})
        self.memory = 0.25 + 0.24 * nets, 0.6 + 0.33 * nets   # (GB of a process, measured with two networks and with four)
        self.a.check = self.a.helpers = 0   # (there is no script to check, and the helpers are started here)

    @contextlib.contextmanager
    def own(self):
        """For the time of a `with` the state that the searches share is this one's."""
        theirs, stages = dict(_W), LH.STAGES
        _W.clear()
        _W.update(self.mine or {})
        LH.STAGES = self.stages
        try:
            yield
        finally:
            self.mine, self.stages = (dict(_W), LH.STAGES) if self.mine is not None or "helpers" in _W else (None, ())
            _W.clear()
            _W.update(theirs)
            LH.STAGES = stages

    def start(self):
        threads, rayon, n = torch.get_num_threads(), os.environ.get("RAYON_NUM_THREADS"), self.room(self.procs, *self.memory)
        print(f"starting the {n} processes of the search{'' if n == self.procs else f' ({self.procs} have no room in the memory)'}...", flush=True)
        self.running, args = (n, self.full), (self.a.checkpoint, self.a.head, self.a)
        with contextlib.chdir(self.folder):   # (some options hold several names, so none can be made a whole path: those may have spaces)
            SP._init(*args)
            team = SP.Team(n, *args)   # (its processes start in this folder too)
        torch.set_num_threads(threads)
        if rayon is None:   # (this process makes the tables of the plan, on all cores)
            os.environ.pop("RAYON_NUM_THREADS", None)
        else:
            os.environ["RAYON_NUM_THREADS"] = rayon
        _W["helpers"] = team

    def grow(self):
        """If it had to start with fewer processes than it should have, and there is memory now for twice as many or for all of
        them, ends these: the question starts them anew. It looks once a minute (starting them takes some fifteen seconds)."""
        n, full = self.running
        if not (self.mine and self.mine.get("helpers") is not None) or n >= full or time.monotonic() < self.count:
            return
        self.count = time.monotonic() + 60
        more = self.room(full, *self.memory) if self.memory else 0
        if more > 1 and n + more >= min(2 * n, full):   # (room for `more` beside those that run; it says 1 where there is none)
            print(f"there is memory again: {min(n + more, full)} processes in place of {n}", flush=True)
            self.close()

    @torch.no_grad()
    def ask(self, kw, loaded, seed, t, n):
        """((action, picks), the record or None) for the decision of the game `loaded` (shop_play.Loaded). kw: the bot's settings
        of the simulator, which must be the search's; (seed, t) names the worlds, as the seed and the step do in the simulator."""
        self.grow()
        while True:
            try:
                with self.own():
                    if _W.get("helpers") is None:
                        self.start()
                    if _W["kw"] != kw:
                        raise SystemExit(f"the options of the strongest search are for another game: {_W['kw']}, not {kw}")
                    env = SP.source(SP.Loaded(loaded))
                    env.loaded = SP.Loaded(loaded)
                    return SP.search(env, _single_inputs(env, torch.device("cpu")), seed, t, -1, n)
            except (MemoryError, OSError, RuntimeError) as e:
                had = self.procs   # (not `n`: the search counts in that one, and goes on with it)
                self.close()
                if had == 1 or not SP.no_memory(e):
                    raise
                self.procs, self.count = had // 2, time.monotonic() + 600   # (not at once as many again)
                print(f"the search ended ({str(e) or type(e).__name__}); {self.procs} processes go on", flush=True)

    def close(self):
        """Ends the processes; the next question starts them anew, as many as it should have."""
        self.procs = self.full
        if self.mine and self.mine.get("helpers") is not None:
            self.mine["helpers"].close()
        self.mine = None
