"""Join the visible game state, current candidate analysis and action history."""
from dataclasses import dataclass
from .moves import bind
import numpy as np
from .state import build,identity,coords,CENTER,SLOTS,PHASES,BLINDS,EDITION,clip,position
import math,json

@dataclass(frozen=True)
class Evaluation:
    future: np.ndarray           # current build, six blind forecasts and three targets
    history: np.ndarray          # two running evaluator statistics
    held: float                  # held-card estimate
    unseen: float|None           # from the public-information sampler on face-down hands
    candidates: tuple            # additional (zone, identity, descriptor) records, in solver order
    modifiers: dict              # sparse additions to fixed object descriptions
    commands: tuple              # unnumbered actions in proposal order
    turn: int|None=None

def inventory(s):
    shown=PHASES[s['state']]
    for area,key in enumerate(SLOTS):
        if area in (2,3,4) and shown!=1:continue
        if area==5 and shown!=2:continue
        for j,card in enumerate(s.get(key) or ()):
            if area==0 and card.get('facing')=='back':
                yield area,317,{'hidden':True},j
            else:
                yield area,identity(card),card,j

def specials(s):
    boss=s['blind_choices']['Boss']
    if boss:
        yield 8,CENTER[boss]
    if s['state']!='SELECTING_HAND':
        for slot in BLINDS[:2]:
            if s['blind_states'][slot] in ('Upcoming','Select'):
                yield 7,CENTER[s['blind_tags'][slot]]

def object_features(s,area,card,slot,last_scores=None):
    x=np.zeros(170,np.float32)
    if card.get('hidden'):
        x[9]=1
        return x
    a=card['ability']
    if card.get('edition'):x[EDITION.index(card['edition'])]=1
    x[4:9]=[a.get(k,False) for k in ('eternal','perishable','rental')]+[(a.get('perish_tally') or 0)/5,card.get('debuff',False)]
    x[10:13]=[card['cost']/10,card['sell_cost']/10,card['cost']<=s['dollars']]
    def val(k):
        v=a.get(k,0)
        extra=a.get('extra')
        if isinstance(extra,dict):
            if k=='chips':return extra.get('chips',v)
            if k=='extra':return extra.get('h_size',0)
        if k=='mult' and card['key']=='j_swashbuckler':
            return (last_scores or {}).get(card.get('sort_id'),1) if area==0 else 1
        if k=='x_mult' and card['key']=='j_throwback' and area!=0:return 1
        return v if isinstance(v,(int,float)) else 0
    def gain(k,scale):return np.float32(math.log1p(max(0,val(k))))/np.float32(scale)
    if 'rank' in card:
        for k in coords(card):x[23+k]=1.
    else:
        x[13:21]=(gain('mult',4),math.log2(max(1,val('x_mult')))/3,gain('chips',6),
                  clip(val('extra')/10,-2,2),clip(val('dollars')/10,0,2),val('loyalty_remaining')/6,
                  math.log2(max(1,val('caino_xmult')))/3,gain('extra_value',3))
    if area==0:x[21]=slot/len(s['jokers'])
    return x

def marker(s,area,idx):
    x=np.zeros(170,np.float32)
    if area==8:
        x[13]={'bl_wall':1,'bl_final_vessel':1.5,'bl_needle':.25}.get(s['blind_choices']['Boss'],.5)
    return x

def history_code(view,selected):
    if selected in (0,1):
        stage=int(view['global'][0,:4].argmax())
        return 1+2*stage+selected,317
    slot,action=divmod(selected-2,2)
    return int(view['areas'][slot])*2+9+action,int(view['ids'][slot])

def prepare(s,analysis,previous=(0,317),voucher_seen=False,last_scores=None):
    if isinstance(s,(bytes,str)):s=json.loads(s)
    p,x=build(s,voucher_seen=voucher_seen,turn=analysis.turn)
    x[61:92]=analysis.future
    x[206:208]=analysis.history
    if x[235]:x[319]=analysis.held
    if any(c['facing']!='front' for c in s['hand']):
        if analysis.unseen is None:raise ValueError('missing masked draw estimate')
        x[384]=analysis.unseen
    tokens=[(area,idx,object_features(s,area,card,slot,last_scores)) for area,idx,card,slot in inventory(s)]
    tokens.extend(analysis.candidates)
    tokens.extend((area,idx,marker(s,area,idx)) for area,idx in specials(s))
    if not 0<len(tokens)<=144:raise ValueError('invalid feature count')
    metadata=np.asarray([(a,b) for a,b,_ in tokens],dtype=np.int64)
    objects=np.stack([item for _,_,item in tokens]).astype(np.float32)
    for slot,(cols,values) in analysis.modifiers.items():
        if not 0<=slot<len(tokens):raise ValueError('invalid object')
        objects[slot,cols]=values
    if objects.shape!=(len(tokens),170) or not np.isfinite(x).all() or not np.isfinite(objects).all():
        raise ValueError('incomplete evaluation')
    offered=np.zeros((1,290),bool)
    legal=bind(metadata[:,0],analysis.commands)
    for key,command in legal:
        if not 0<=key<2+2*len(tokens) or offered[0,key] or not command:
            raise ValueError('invalid action')
        offered[0,key]=True
    if not offered.any():raise ValueError('no decision')
    return {'global':x[None],'items':objects,'ids':metadata[:,1].copy(),'areas':metadata[:,0].copy(),
            'offered':offered,'place':np.array([p],'i8'),'came':np.array([previous],'i8'),
            'counts':np.array([len(tokens)],'i4')},legal

def compose(*args,**kwargs):
    return prepare(*args,**kwargs)[0]

class Board:
    """The controller can only see the assembled observation, public actions and a branch sampler."""
    def __init__(self,state,analysis,sample,previous=(0,317),voucher_seen=False,last_scores=None):
        self.view,self.legal=prepare(state,analysis,previous,voucher_seen,last_scores)
        self.sample=sample
        self.all_down=bool(state['state']=='SELECTING_HAND' and state['hand'] and
                           all(c['facing']!='front' for c in state['hand']))
    def observe(self):return self.view
    def deeds(self):return [(self.legal,'')]
    def budget(self,op):
        owner=getattr(self.sample,'__self__',None)
        if hasattr(owner,'set_budget'):owner.set_budget(op)
    def branch(self,seats,actions,deals,once=True):
        if not len(seats) or len(actions)!=len(seats) or len(actions)!=len(deals) or np.any(seats!=0):
            raise ValueError('branch shape')
        if np.any(actions<0) or not self.view['offered'][0,actions].all():raise ValueError('invalid branch')
        return self.sample(seats,actions,deals,once)

