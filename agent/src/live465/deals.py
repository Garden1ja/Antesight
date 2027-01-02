"""Public-information dealing and deterministic independent simulation streams."""
from dataclasses import dataclass
import json
import antezero_sim
from .state import SUITS,EDITION,SEALS,ENHANCE

U=(1<<64)-1
def mix(a):
    """SplitMix64, matching AnteZero unsigned arithmetic."""
    a=(a+0x9e3779b97f4a7c15)&U
    for shift,scale in ((30,0xbf58476d1ce4e5b9),(27,0x94d049bb133111eb)):
        a=((a>>shift)^a)*scale&U
    return a^(a>>31)

@dataclass(frozen=True)
class Stream:
    key:int
    step:int=0

    @classmethod
    def root(cls,step,seat=0):
        return cls(mix(int(seat)^int.from_bytes(b'ownagent','big')),int(step))

    def fork(self,deal):
        if not 0<=int(deal)<=U:raise ValueError('invalid deal')
        base=mix(self.key ^ mix(U-self.step))
        return Stream(mix(mix(int(deal))^base))

    def __call__(self,deal):
        return 'branch'+format(self.fork(deal).key,'x')

    def next(self):return Stream(self.key,self.step+1)

class Random:
    def __init__(self,text):
        v=0
        for b in text.encode('ascii'):v=mix(b^v)
        self.x=v|1
    def one(self,n):
        x=self.x
        for d in (13,-7,17):x^=(x<<d)&U if d>0 else x>>(-d)
        self.x=x
        return x%n

def order(c):
    stone=c['key']=='m_stone'
    return (' ' if stone else c['suit'][0], ' ' if stone else '  23456789TJQKA'[c['rank']],
            ('c_base',*ENHANCE).index(c['key']), (None,*SEALS).index(c['seal']),
            (None,*EDITION).index(c['edition']),c['ability']['played_this_ante'],
            min(max(0,int(c['perma_bonus'])),32767),0 if stone else -c['suit_nominal_original'])

def set_face(c,r,s):
    c.update(rank=r,suit=s,card=s[0]+'_'+'  23456789TJQKA'[r],
             suit_nominal_original=(4-SUITS.index(s))/1000)

def stones(s):
    for key in ('deck','hand','discard','shop_jokers','pack_cards'):
        for c in s.get(key) or ():
            if c['key']=='m_stone':yield c

def deal(raw,seed,*,mask_only=False):
    s=json.loads(raw)
    if not mask_only:
        all_cards=s['hand']+s['deck']+s['discard']
        serials=sorted(c['sort_id'] for c in all_cards)
        for c,n in zip(sorted(all_cards,key=order),serials):c['sort_id']=n
    for c in stones(s):set_face(c,8,'Spades')
    g=antezero_sim.Game('LOCAL','b_blue',8)
    g.load_state(json.dumps(s))
    g.resample_hidden(seed)
    s=json.loads(g.state_json())
    rng=Random(seed)
    face=lambda c:c['key']!='m_stone' and 11<=c['rank']<=13
    if (s['blind']['name']=='The Mark' and not s['blind']['disabled']
            and not any(j['key']=='j_pareidolia' and not j['debuff'] for j in s['jokers'])):
        for area in ['hand','discard']:
            for c in s[area]:
                if (c['facing']=='front' if area=='hand' else not c['ability']['wheel_flipped']) or face(c):continue
                pool=[a for a in s['deck'] if face(a)]
                if not pool:break
                swap=pool[rng.one(len(pool))]
                for key in c:
                    if key!='facing':swap[key],c[key]=c[key],swap[key]
                for key in ['wheel_flipped']:
                    c['ability'][key],swap['ability'][key]=swap['ability'][key],c['ability'][key]
    if mask_only:
        for c in stones(s):set_face(c,8,'Spades')
        return s
    shown={j['key'] for k in ('jokers','shop_jokers','pack_cards') for j in s.get(k) or ()}
    pool=[c for k in ('deck','hand','discard') for c in s[k] if c['key']!='m_stone']
    pool=pool or [dict(rank=14,suit='Spades')]
    names='0 1 2 3 4 5 6 7 8 9 10 Jack Queen King Ace'.split()
    for key in ('idol','mail','castle'):
        c=pool[rng.one(len(pool))]
        if 'j_'+key in shown:continue
        if key=='castle':s[key]=c['suit'];continue
        rank=c['rank']
        s[key+'_card'].update(id=rank,rank=names[rank])
        if key=='idol':
            s['idol_card']['suit']=c['suit']
            s[key]=dict(rank=rank,suit=c['suit'])
        else:s[key]=rank
    if 'j_ancient' not in shown:s['ancient']=SUITS[rng.one(4)]
    for c in stones(s):set_face(c,2+rng.one(13),SUITS[rng.one(4)])
    g.load_state(json.dumps(s))
    return g

