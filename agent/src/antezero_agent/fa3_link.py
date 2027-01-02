"""Small adapter for the original in-game loop. No replacement game server."""
from pathlib import Path
from functools import lru_cache
import json

def offer(game,action):
    if action not in game.legal_codes():return None
    op,slot,*targets=action.split()
    if op not in ('buy','buy_use','pick') or targets not in ([],['0']):return None
    s=json.loads(game.state_json())
    card=s['pack_cards' if op=='pick' else 'shop_jokers'][int(slot)]
    if card.get('sort_id') is None:return None
    return (s['ante'],s['state'],s['dollars'],s['joker_limit'],s['consumable_limit'],
            tuple(sorted(c['sort_id'] for c in s['jokers'])),card['sort_id'],card['key'],
            card.get('cost'),card.get('edition'),card.get('ability'))

@lru_cache(1)
def network():
    from fa3 import Policy
    return Policy(Path(__file__).resolve().parents[4]/'models'/'fa3'/'average.pt')

class Link:
    def __init__(self):
        self.player=None
        self.root=None

        self.intent=self.resume=None

    def invalidate(self):
        # A manual action while paused invalidates the entire previous plan.
        self.done(False)
        self.player=None
        self.intent=self.resume=None

    def remember(self,pilot,game,plan):
        self.intent=None
        if len(plan)!=1 or not plan[0].startswith('sell_joker '):return
        if pilot.search=='medium' and self.player and self.player.game.pending:
            row=self.player.game.pending[1].history[-1]
            add=row.get('addon')
            if not add or add['action']!=row['a'] or not add.get('follow'):return
            action=add['follow']
        elif pilot.search == 'deep' and pilot.then:
            from .env import ACTIONS
            index,cards=pilot.then
            if cards:return
            op,_,slot=ACTIONS[index].lower().rpartition('_')
            if op not in ('buy','buy_use','pick') or not slot.isdigit():return
            action=op+' '+slot+('' if op=='buy' else ' 0')
        else:return
        after=game.clone()
        after.step(plan[0])
        expected=offer(after,action)
        if expected is not None:self.intent=(pilot.search,action,expected)

    def route(self,pilot,game):
        prior,self.intent,self.resume=self.intent,None,None
        if pilot.search not in ('none','light','medium'):
            self.player=None
            return pilot
        if self.player is None:
            from live465.client import Client
            self.net=network()
            self.estimates=self.net.estimates
            self.player=Client(self,pilot.search)
        ctrl=self.player.game.controller
        valid=prior and prior[2]==offer(game,prior[1])
        if valid and prior[0] == 'deep':
            self.resume=prior[1]
        if ctrl.level!=pilot.search and ctrl.history and not valid:
            ctrl.history[-1]=dict(ctrl.history[-1],addon=None)
        ctrl.level=pilot.search
        return self

    def search(self,view,seats):
        out=self.net.search(view,seats)
        if self.root is None:self.root=out[0][0]
        return out

    def load(self,raw,steamodded,reordered):
        self.root=None
        if self.resume:
            action,self.resume=self.resume,None
            return [action]
        plan=self.player.next(raw)
        if plan is None:return []
        if plan.choice is None:return list(plan.codes)
        return []

    def decide(self):
        plan=self.player.pending
        if plan is None:return None
        p=plan.choice
        confidence=float(self.root.softmax(-1)[p.index]) if self.root is not None else 1.
        return p.commands[0].name,list(plan.codes),confidence

    def done(self,ok):
        if self.player is not None and self.player.pending is not None:
            self.player.acknowledge(self.player.pending,ok)
        if not ok:self.player=self.intent=self.resume=None

