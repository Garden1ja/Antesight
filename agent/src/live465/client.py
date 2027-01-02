"""Host interface for an AnteZero state string and an acknowledged command plan."""
from dataclasses import dataclass
import json
from .session import Game
from .engine import restore,commands
from .order import arrange_hand,arrange_jokers,stone_lead

@dataclass(frozen=True)
class Plan:
    codes:tuple
    choice:object=None

class Client:
    def __init__(self,policy,mode,stream=0):
        self.game=Game(policy,mode,stream)
        self.pending=None

    def next(self,raw):
        if self.pending is not None:
            raise RuntimeError('acknowledge the pending plan before requesting another')
        g=restore(raw)
        if g.is_terminal():return None
        s=json.loads(raw)
        steps=()
        if g.phase=='round_eval':steps=('cash_out',)
        elif g.phase=='blind_select':
            legal=set(g.legal_codes())
            if 'select' in legal and not {'skip','reroll_boss'}&legal:steps=('select',)
        if not steps:
            steps=tuple(arrange_jokers(s))
            if g.phase=='round':
                steps+=tuple(arrange_hand(s,self.game.context.had_chad))
        if steps:
            plan=Plan(steps)
        else:
            proposal=self.game.simulate(raw)
            try:
                name=proposal.name
                steps=commands(name,g)
                if name.startswith('play '):
                    steps=stone_lead(s,int(name.split()[1])) or steps
                plan=Plan(steps,proposal)
            except Exception:
                self.game.cancel()
                raise
        self.pending=plan
        return plan

    def acknowledge(self,plan,success):
        if self.pending is None or self.pending is not plan:
            raise ValueError('stale plan')
        if plan.choice is not None:
            if success:self.game.accept(plan.choice)
            else:self.game.cancel()
        self.pending=None

