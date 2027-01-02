"""Transactional, one game per instance. Call accept only after the action succeeded."""
from dataclasses import dataclass
from copy import copy
import time,json
from .adapter import Board
from .engine import Population,World,restore,Context
from .controller import GameSearch
from .deals import Stream

@dataclass(frozen=True)
class Proposal:
    index:int
    name:str
    commands:tuple
    checkpoints:tuple
    checks:int
    calls:int
    positions:int
    elapsed:float
    timed_out:bool

class Game:
    def __init__(self,policy,level,stream):
        self.controller=GameSearch(policy,level,stream)
        self.context=Context()
        self.analyzer=None
        self.pending=None

    def simulate(self,raw,analyze=None,seed_for=None,*,arrange=None,limit=None,trace=None):
        if analyze is None:
            if self.analyzer is None:
                from .analyze import Analyzer
                self.analyzer=Analyzer(self.controller.policy.estimates)
            analyze=self.analyzer
        if seed_for is None:seed_for=Stream.root(len(self.controller.history))
        def evaluator():
            world=World(restore(raw),self.context,analyze,seed_for,arrange)
            if world.end:raise ValueError('game is finished')
            return world.evaluation,Population([world]).branch
        return self.suggest(raw,evaluator,limit=limit,trace=trace)

    def suggest(self,raw,evaluator,*,limit=None,trace=None):
        if self.pending is not None:raise RuntimeError('accept or cancel the outstanding proposal')
        start=time.monotonic()
        state=json.loads(raw)
        # The evaluator owns the exact action list and the sampler for this root only.
        analysis,branch=evaluator()
        c=self.context
        board=Board(state,analysis,branch,c.previous,c.known==state['ante'],c.scores)
        trial=copy(self.controller)
        trial.history=trial.history.copy()
        commands,row,op=trial.decide(board,start=start,limit=limit,trace=trace)
        proposal=Proposal(int(row['a']),row['name'],commands,tuple(op.choices),
                          op.checks,op.calls,op.positions,time.monotonic()-start,bool(row.get('timeout')))
        self.pending=(proposal,trial,c.following(state,board.view,proposal.index,proposal.name))
        return proposal

    def accept(self,proposal):
        if self.pending is None or self.pending[0] is not proposal:raise ValueError('stale proposal')
        _,self.controller,self.context=self.pending
        self.pending=None

    def cancel(self):
        self.pending=None

