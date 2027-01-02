"""Local AnteZero simulations for fa3. Each branch has its own independent random stream."""
import json
import time
from dataclasses import dataclass,field
import numpy as np
import antezero_sim
from .adapter import history_code,prepare
from .order import arrange_hand,arrange_jokers,stone_lead,chad
from .deals import deal as redeal,Stream

@dataclass
class Context:
    previous:tuple=(0,317)
    known:int|None=None
    scores:dict=field(default_factory=dict)
    had_chad:bool=False
    discard_strength:object=None
    bought_tarot:tuple|None=None

    def following(self,state,view,index,name):
        ante=state['ante']
        seen=ante if self.known==ante or state.get('shop_vouchers') else None
        scores=self.scores.copy()
        if name.startswith('play '):
            for c in state['jokers']:
                if c['facing']=='front' and c['key']=='j_swashbuckler' and not c['debuff']:
                    scores[c['sort_id']]=c['ability']['mult']
        visible=all(c['facing']=='front' for c in state['jokers'])
        # Consecutive discards share the hand-strength estimate. The draw
        # probabilities and actual legal moves still use the new hand.
        prior=None
        if name.startswith('discard ') and visible:
            from .power import Strength,active
            live=active(state)
            if not any(j['key'] in ('j_burnt','j_yorick','j_ramen','j_castle','j_trading') for j in live):
                prior=self.discard_strength
                if prior is None:
                    # Never carry actual hidden ranks into the estimate.
                    masked=any(c['facing']!='front' for c in state['hand'])
                    sample=redeal(json.dumps(state),'look',mask_only=True) if masked else state
                    pool=sample['hand']+sample['deck']+[c for c in sample['discard'] if c['ability'].get('wheel_flipped')]
                    prior=Strength(sample,pool,live,in_round=True)
        bought=None
        if state['state']=='SHOP' and name.startswith('buy '):
            card=state['shop_jokers'][int(name.split()[1])]
            if card['ability'].get('set')=='Tarot' and card.get('sort_id') is not None:
                bought=(state['round'],card['sort_id'],card['key'],card['cost'])
        return Context(history_code(view,index),seen,scores,chad(state) if visible else self.had_chad,prior,bought)

def restore(raw):
    g=antezero_sim.Game('LOCAL','b_blue',8)
    g.load_state(raw)
    return g

def commands(name,game):
    if name.startswith('swap '):
        _,slot,buy=name.split(' ',2)
        return ('sell_joker '+slot,buy)
    if name.startswith('copy '):
        pack,slot,first,last=map(int,name.split()[1:])
        prefix=()
        right=len(json.loads(game.state_json())['hand'])-1
        if last!=right:
            prefix=(f'move_hand {last} {right}',)
            first,last=first-int(first>last),right
        mask=(1<<first)|(1<<last)
        return prefix+(f'{("use","pick")[pack]} {slot} {mask}',)
    return (name,)

def advance(game,name,arrange=None,remembered_chad=False):
    """Apply one decision to a simulation clone. Return whether it reached a blind boundary."""
    before=game.blinds_cleared
    plan=commands(name,game)
    if arrange:plan=arrange(game,name,plan)
    elif name.startswith('play '):
        plan=stone_lead(json.loads(game.state_json()),int(name.split()[1])) or plan
    if not plan:raise ValueError('empty plan')
    for code in plan:game.step(code)
    if not game.is_terminal() and game.phase=='round_eval':game.step('cash_out')
    if not game.is_terminal() and game.phase=='blind_select':
        legal=game.legal_codes()
        if 'select' in legal and not {'skip','reroll_boss'}.intersection(legal):game.step('select')
    if not game.is_terminal():
        state=json.loads(game.state_json())
        for code in arrange_jokers(state):game.step(code)
        if game.phase=='round':
            for code in arrange_hand(state,remembered_chad):game.step(code)
    # A skipped blind increments the game counter but never resolves a fight.
    return name!='skip' and game.blinds_cleared>before

class World:
    def __init__(self,game,context,analyze,seed_for,arrange=None):
        self.game,self.context=game,context
        self.analyze,self.seed_for,self.arrange=analyze,seed_for,arrange
        self.refresh()

    def refresh(self):
        self.end=bool(self.game.is_terminal())
        if self.end:
            self.view=None
            self.names={}
            return
        self.state=json.loads(self.game.state_json())
        c=self.context
        self.evaluation=self.analyze(self.state,c)
        self.view,pairs=prepare(self.state,self.evaluation,c.previous,c.known==self.state['ante'],c.scores)
        self.names=dict(pairs)

    def child(self,index,deal,cache=None):
        if index not in self.names:raise ValueError('invalid root choice')
        w=object.__new__(World)
        w.__dict__.update(self.__dict__)
        seed=self.seed_for(int(deal))
        if not isinstance(seed,str) or not seed:raise ValueError('missing deal seed')
        if isinstance(self.seed_for,Stream):
            if cache is None:w.game=redeal(self.game.state_json(),seed)
            else:
                key=(id(self),seed)
                if key not in cache:cache[key]=redeal(self.game.state_json(),seed)
                w.game=cache[key].clone()
            w.seed_for=self.seed_for.fork(int(deal))
        else:
            w.game=self.game.clone()
            w.game.resample_hidden(seed)
        return w,w.play(index,initial=True)

    def play(self,index,initial=False):
        name=self.names[index]
        self.context=self.context.following(self.state,self.view,index,name)
        fought=advance(self.game,name,self.arrange,self.context.had_chad)
        if not initial and isinstance(self.seed_for,Stream):self.seed_for=self.seed_for.next()
        self.refresh()
        return fought

class Population:
    """One independent simulator per deal. Reuse encodings only until a world changes."""
    def __init__(self,worlds,once=False):
        self.worlds=worlds
        self.once=once
        self.budget=None
        self.closed=np.zeros(len(worlds),bool)

    def set_budget(self,op):
        self.budget=op if op.limit is None else None

    def _check_time(self):
        if self.budget is not None and self.budget.choices and time.monotonic()>=self.budget.deadline:
            from .rollout import Exhausted
            raise Exhausted()

    def event(self,fought):
        done=np.array([w.end for w in self.worlds],bool)
        if self.once:self.closed|=np.asarray(fought,bool)
        self.closed|=done
        return dict(over=done,won=np.array([w.game.run_won for w in self.worlds],bool),fought=np.asarray(fought,bool))

    def branch(self,seats,actions,deals,once=True):
        if not len(seats) or not len(seats)==len(actions)==len(deals):raise ValueError('invalid branch')
        if np.any(seats<0) or np.any(seats>=len(self.worlds)):raise ValueError('unknown seat')
        pairs=[]
        # A small paired batch shares the initial deal but never its mutable game.
        cache={} if len(deals)<=64 else None
        for s,a,d in zip(seats,actions,deals,strict=True):
            self._check_time()
            pairs.append(self.worlds[int(s)].child(int(a),int(d),cache))
        q=Population([w for w,_ in pairs],once)
        q.budget=self.budget
        return q,q.event([hit for _,hit in pairs])

    def step(self,actions):
        if len(actions)!=len(self.worlds):raise ValueError('action count')
        hit=np.zeros(len(actions),bool)
        for i,w in enumerate(self.worlds):
            self._check_time()
            if not self.closed[i] and actions[i]>=0:hit[i]=w.play(int(actions[i]))
        return self.event(hit)

    def observe(self):
        ref=next((w.view for w in self.worlds if not w.end),None)
        if ref is None:raise ValueError('terminal batch')
        out={}
        for key,prototype in ref.items():
            if key in ('items','ids','areas'):
                out[key]=np.concatenate([w.view[key] for w in self.worlds if not w.end])
            else:
                out[key]=np.concatenate([np.zeros_like(prototype) if w.end else w.view[key] for w in self.worlds])
        return out

    def deeds(self):
        return [(list(w.names.items()),'') for w in self.worlds]

    def past(self):
        # History is advanced immediately, even when a caller does not request logs.
        return None

