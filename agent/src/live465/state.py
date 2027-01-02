"""Build the deterministic part of a fa3 decision from an AnteZero state dump."""
import json, math
from collections import Counter
from dataclasses import dataclass
import numpy as np
import antezero_sim

PACKS=('ARCANA','CELESTIAL','SPECTRAL','STANDARD','BUFFOON')
PACK_NAMES=('TAROT','PLANET',*PACKS[2:])
PHASES={'BLIND_SELECT':0,'SHOP':1,'SELECTING_HAND':3,**{p+'_PACK':2 for p in PACK_NAMES}}
BLINDS=('Small','Big','Boss')
SUITS=('Spades','Hearts','Clubs','Diamonds')
ENHANCE=('m_bonus','m_mult','m_wild','m_glass','m_steel','m_stone','m_gold','m_lucky')
SEALS=('Gold','Red','Blue','Purple')
EDITION=('foil','holo','polychrome','negative')
TAGS='uncommon rare negative foil holo polychrome investment voucher boss standard charm meteor buffoon handy garbage ethereal coupon double juggle d_six top_up skip orbital economy'.split()
FIGHTS='arm big club eye final_acorn final_bell final_heart final_leaf final_vessel fish flint goad head hook house manacle mark mouth needle ox pillar plant psychic serpent small tooth wall water wheel window'.split()
CENTER={key:i for i,(key,*_) in enumerate(antezero_sim.centers()[:234])}
CENTER.update({'tag_'+k:249+i for i,k in enumerate(TAGS)})
CENTER.update({'bl_'+k:273+i for i,k in enumerate(FIGHTS)})
HANDS=antezero_sim.balatro_hands()
SLOTS=('jokers','consumables','shop_jokers','shop_vouchers','shop_booster','pack_cards')

def identity(card):
    key=card['key']
    if key.startswith('p_'):
        _,kind,size,*_=key.split('_')
        return 234+3*PACKS.index(kind.upper())+('normal','jumbo','mega').index(size)
    if key=='c_base' or key in ENHANCE:return 303
    return CENTER[key]

def position(s):
    front=next((i for i,blind in enumerate(BLINDS) if s['blind_states'][blind] not in ('Skipped','Defeated')),0)
    return min(23,max(0,(int(s['ante'])-1)*3+front))

def clip(x,a,b):
    return min(b,max(a,x))

def counts(x,begin,keys,population):
    for k in population:x[begin+keys.index(k)]+=1

def rank(c):
    return None if c['key']=='m_stone' else c['rank']-2

def coords(card):
    r=rank(card)
    if r is not None:
        yield r
        yield 13+SUITS.index(card['suit'])
    if card['key'] in ENHANCE:yield 17+ENHANCE.index(card['key'])
    if card['seal']:yield 25+SEALS.index(card['seal'])

def classify(s):
    costs=[[],[],[],[]]
    for field in ('shop_jokers','shop_vouchers','shop_booster'):
        for card in s[field] or ():
            col=(int(not card['key'].startswith('j_')) if field=='shop_jokers' else (2 if field=='shop_vouchers' else 3))
            costs[col].append(card['cost'])
    price=[min(group,default=0)/10 for group in costs]
    affordable=sum(k<=s['dollars']-s['bankrupt_at'] for k in costs[0])
    return [len(costs[0])/2,price[0],max(costs[0],default=0)/10,affordable/2,
            len(costs[1])/2,price[1],price[2],len(costs[3])/2,price[3]]

def face_features(x,visible,unseen,round_active):
    for group,start,cross,scale in ((visible,256,490,.25),(unseen,285,542,.125)):
        for c in group:
            r=rank(c)
            if r is not None:x[cross+SUITS.index(c['suit'])*13+r]+=.5
            if round_active or start==256:
                for col in coords(c):x[start+col]+=scale

def deck_features(x,cards):
    x[205]=len(cards)/52
    for c in cards:
        for col in coords(c):
            if 13<=col<17:
                # Suit counts include debuffed cards.
                if c['key']=='m_wild':
                    x[185:189]+=np.float32(1/26)
                    continue
            x[172+col]+=np.float32(.125 if col<13 else 1/26 if col<17 else .1 if col<25 else .2)
        if c['edition']:x[201+EDITION.index(c['edition'])]+=np.float32(.2)
        r=rank(c)
        if r is not None:
            if c['key']!='c_base':x[209+r]+=.25
            if c['seal'] or c['edition']:x[222+r]+=.25

def targets(x,s):
    available=[c for area in ('jokers','shop_jokers','pack_cards') for c in (s[area] or []) if c['facing']=='front']
    keys={c['key'] for c in available}
    if 'j_idol' in keys:
        x[320+s['idol']['rank']-2]=1
        x[333+SUITS.index(s['idol']['suit'])]=1
    if 'j_mail' in keys:x[337+s['mail']-2]=1
    if 'j_castle' in keys:x[350+SUITS.index(s['castle'])]=1
    if 'j_ancient' in keys:x[354+SUITS.index(s['ancient'])]=1
    for c in available:
        if c['key']=='j_todo_list' and c['ability'].get('to_do_poker_hand') in HANDS:x[358+HANDS.index(c['ability']['to_do_poker_hand'])]=1
    x[382]=min(2,max((c['ability'].get('invis_rounds',0) for c in s['jokers'] if c['key']=='j_invisible' and c['facing']=='front'),default=0))/2

def build(s,*,voucher_seen=False,turn=None):
    if s['back']!='b_blue' or s['stake']!=8:raise ValueError('Expected blue deck and gold stake')
    stage=PHASES[s['state']]
    x=np.zeros(594,dtype=np.float32)
    p=position(s)
    x[[stage,5,20+clip(s['ante'],0,9),30+p%3]]=1
    cash=s['dollars']
    nj=len(s['jokers'])
    free=s['consumable_limit']-len(s['consumables'])
    x[33:38]=(clip(cash/50,-1,3),math.log1p(max(0,cash))/4,clip(cash//5,0,10)/5,clip(cash,0,10)/10,s['interest_cap']/50)
    x[38:46]=(s['rr_hands']/4,s['rr_discards']/4,s['hand_limit']/8,s['joker_limit']/5,nj/5,
               clip(s['joker_limit']-nj,-1,5)/2,s['consumable_limit']/2,clip(free,-1,4)/2)
    x[46:53]=(s['reroll_cost']/10,s['free_rerolls'],s['discount_percent']/50,s['probabilities']-1,
              s['skips']/5,s['round']/24,(s['pack_choices'] or 0)/2)
    if stage==2:
        x[53+PACK_NAMES.index(s['state'].split('_')[0])]=1
        x[451:460]=classify(s)
    x[58:61]=[min(3,s['consumeable_usage_total'][k]/10) for k in ('tarot','planet')]+[len(s['planets_used'])/9]
    x[61:92]=np.nan
    hands=[s['hands'][h] for h in HANDS]
    played=[h['played'] for h in hands]
    total=sum(played)
    x[92:116:2]=[(a['level']-1)/8 for a in hands]
    x[93:116:2]=[a/max(1,total) for a in played]
    for key in s['used_vouchers']:x[116+CENTER[key]-202]=1
    for tag in s['tag_info']:x[148+CENTER[tag['key']]-249]+=1
    draw=s['deck']
    hand=s['hand']
    discard=s['discard']
    all_cards=draw+hand+discard
    deck_features(x,all_cards)
    x[206:208]=np.nan
    x[208]=math.log2(s['starting_params']['ante_scaling'])/3
    visible=[c for c in hand if c['facing']=='front']
    hidden=[c for c in hand if c['facing']!='front']
    remaining=draw+[c for c in discard if c['ability'].get('wheel_flipped')]
    face_features(x,visible,remaining+hidden,stage==3)
    if stage==3:
        need=max(1,s['blind']['chips']-s['chips'])
        moves=s['hands_played_round']+s['discards_used'] if turn is None else turn
        x[235:244]=(1,s['hands_left']/4,s['discards_left']/4,math.log2(need)/20,need/max(1,s['blind']['chips']),
                    len(remaining)/52,int(moves==0),len(hand)/8,moves/8)
        ranks=Counter()
        for card in visible:
            r=rank(card)
            if r is None:continue
            ranks[r]+=1
            if r is not None:
                if card['key']=='m_wild':x[244:248]+=.125
                else:x[244+SUITS.index(card['suit'])]+=.125
        x[248:251]=[sum(n>=k for n in ranks.values())/2 for k in (2,3,4)]
        x[314:320]=[len(hidden)/4,sum(c['debuff'] for c in visible)/4,s['hands_played_round']==0,
                    s['discards_used']==0,clip(free/2,0,1),np.nan]
        x[370:382]=[min(h['played_this_round'],2)/2 for h in hands]
    targets(x,s)
    for index,group in ((383,all_cards),(384,remaining)):
        if index==384 and hidden:
            x[index]=np.nan
            continue
        x[index]=sum(c['ability']['played_this_ante'] for c in group)/max(1,len(group))
    last=s['last_tarot_planet']
    if last:x[385+CENTER[last]-150]=1
    if s['voucher'] and (voucher_seen or s['shop_vouchers']):x[419+CENTER[s['voucher']]-202]=1
    price=s['temp_reroll_cost'] if s['temp_reroll_cost'] is not None else s['rr_reroll_cost']
    future=0 if s['free_rerolls']>1 else price+s['reroll_cost_increase']+(s['free_rerolls']==0)
    x[460:465]=(clip((cash-s['bankrupt_at'])/50,-1,3),-s['bankrupt_at']/20,
                0 if s['modifiers'].get('no_interest') else s['interest_amount']/2,future/10,math.log1p(total)/5)
    x[465:477]=[min(2,(max(played)-a)/10) for a in played]
    for planet in s['planets_used']:x[477+CENTER[planet]-172]=1
    x[489]=s['gros_michel_extinct']
    return p,x

