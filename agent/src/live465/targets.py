"""Choose usable item targets by expected pair strength, rarity and enhancement value."""
from itertools import combinations
from collections import Counter
import numpy as np
import json
from .plays import paint,face,many,families,shortlist,chips
from .order import arrange_hand
from .power import boss
from .state import SUITS

COLOR={'c_star':'Diamonds','c_moon':'Clubs','c_sun':'Hearts','c_world':'Spades'}
DOUBLE={'c_magician','c_empress','c_heirophant','c_hanged_man','c_strength'}

def immediate(game,keys):
    # Score only the visible point-producing cards. Work on the analytical
    # clone, with unknown cards already re-dealt and Lucky effects neutral.
    test=game.clone()
    state=json.loads(test.state_json())
    state['probabilities']=0.
    test.load_state(json.dumps(state))
    moves=list(arrange_hand(state))
    if moves:
        for cmd in moves:test.step(cmd)
        state=json.loads(test.state_json())
    cards=state['hand']
    visible=sum(1<<i for i,c in enumerate(cards) if c['facing']=='front')
    if not visible:return 0.,0
    legal=[int(s[5:]) for s in test.legal_codes() if s.startswith('play ')]
    if boss(state)=='bl_psychic':legal=[m for m in legal if m.bit_count()==5]
    choices={}
    # A visible subset scores the same as the same subset plus hidden
    # kickers. Keep full masks only if smaller plays may be illegal.
    restricted=boss(state)=='bl_psychic' or any(c['ability'].get('forced_selection') for c in cards)
    if not restricted:legal=[m for m in legal if not m&~visible]
    for m,(family,core) in zip(legal,families(cards,keys,legal)):
        if core and (core not in choices or core==m):choices[core]=(family,m)
    order=shortlist(state,list(choices),[(family,core) for core,(family,m) in choices.items()])
    best=0.,0
    for core in order:
        family,m=choices[core]
        if m&~visible:continue
        score=float(chips(test,m))
        if score>best[0]:best=score,family
    return best

def suggestions(s,power,allowed,pack,slot,card,probe=None):
    h=s['hand']
    verb=('pick' if pack else 'use')+' '+str(slot)+' '
    masks={int(c.split()[2]) for c in allowed if c.startswith(verb)}-{0}
    if not masks:return []
    pool=h+s['deck']+s['discard']
    ranks=Counter(c['rank'] for c in pool if c['key']!='m_stone')
    # Wild cards support all suits equally. They give no relative advantage
    # to the suit printed on the card when comparing two targets.
    suits=Counter(c['suit'] for c in pool if c['key'] not in ('m_stone','m_wild'))
    key=card['key']
    rank_score=lambda r:float(np.log2(max(1,power.kinds[1,r-2])))+.12*ranks[r]
    def value(i):
        c=h[i]
        base=0 if c['key']=='m_stone' else rank_score(c['rank'])+1.5*suits[c['suit']]/len(pool)
        return base+.8*(c['key']!='c_base')+(c['edition'] is not None)+.5*(c['seal'] is not None)
    good=sorted([j for j,c in enumerate(h) if c['facing']=='front'],key=lambda j:-value(j))
    poor=good[::-1]
    preferred=[j for j in good if h[j]['key']=='c_base'] or good
    opts=[]
    if key=='c_death':
        for a,b in ((0,0),(0,1),(1,0),(0,2)):
            if a<len(poor) and b<len(good) and poor[a]!=good[b]:opts.append((poor[a],good[b]))
    elif key in COLOR:
        other=[j for j in good if h[j]['suit']!=COLOR[key] and h[j]['key']!='m_wild']
        if len(other)<=3:opts.append(tuple(other or poor[:1]))
        else:
            opts.extend([tuple(other[:3]),tuple(other[1:4]),(other[0],other[1],other[3]),tuple(other[-3:])])
    else:
        if key in ('c_hanged_man','c_tower'):preferred=poor
        if key=='c_devil':preferred=preferred[:2]+preferred[::-1][:2]
        if key=='c_strength':
            def growth(i):
                c=h[i];r=c['rank']
                return rank_score(r+1)-rank_score(r) if r<14 and c['key']!='m_stone' else -1
            preferred=sorted(good,key=lambda i:-growth(i))
        if key in ('c_talisman','c_deja_vu','c_trance','c_medium'):preferred=[i for i in good if not h[i]['seal']] or good
        if key=='c_aura':preferred=[i for i in good if not h[i]['edition']]
        if key in DOUBLE:
            opts.extend(combinations(preferred[:3],2))
            if preferred:opts.append((preferred[0],))
        else:opts.extend((i,) for i in preferred[:3 if key=='c_tower' else 4])
    if probe and key in ('c_justice','c_tower','c_chariot','c_lovers','c_strength'):
        # Deck value alone can miss a rank change that makes a strong
        # pair now. Compare legal visible sets on a separate game clone.
        visible=sum(1<<i for i in good)
        double=key=='c_strength'
        need=max(1,s['blind']['chips']-s['chips'])
        best=[]
        for mask in sorted(masks):
            if mask&~visible or mask.bit_count()>(2 if double else 1):continue
            ids=tuple(i for i in range(len(h)) if mask>>i&1)
            extra=sum(growth(i) if double else value(i) for i in ids)
            if key=='c_tower':extra=-extra
            points=probe(verb+str(mask))[0]
            best.append((min(need,points),extra,-mask,ids))
        opts.extend(row[-1] for row in sorted(best,reverse=True)[:3])
    result={}
    for indices in opts:
        mask=sum(1<<j for j in indices)
        if mask not in masks:continue
        x=np.zeros(170,'f');x[124]=pack
        if key=='c_death':
            a,b=indices
            act=f'copy {int(pack)} {slot} {a} {b}'
            face(x,[h[b]],23,1.);face(x,[h[a]],23,-.5)
            paint(x,[h[b]])
            x[21]=1
            x[130]=h[a]['key']!='c_base' or bool(h[a]['edition'] or h[a]['seal'])
        else:
            act=verb+str(mask)
            picked=many(h,mask)
            face(x,picked,23,1/len(indices));paint(x,picked)
            x[21]=len(indices)/3
        result[act]=x
    return list(result.items())

