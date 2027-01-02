"""Evaluate legal card selections from the visible hand, in independent batches."""
from collections import Counter
from functools import lru_cache
from itertools import combinations
import math,json
import numpy as np
from .state import HANDS,SUITS,coords,position
from .estimate import Draw,card_counts,logodds,sigmoid,F
from .power import boss,card_score,acorn
from .ranking import ranked

def classify(cards,bits,keys):
    # Return hand family and which cards score.
    stone=0
    ranks={}
    suited=[0]*4
    seen=0
    for j,c in enumerate(cards):
        if not (bits>>j&1) or c['facing']!='front':continue
        seen|=1<<j
        if c['key']=='m_stone':
            stone|=1<<j
            continue
        ranks[c['rank']]=ranks.get(c['rank'],0)|(1<<j)
        suit=SUITS.index(c['suit'])
        for h in range(4):
            if h==suit or ('j_smeared' in keys and (suit-h)%2==0) or (not c['debuff'] and c['key']=='m_wild'):
                suited[h]|=1<<j
    if not ranks:return 11,stone
    families=sorted(ranks,key=lambda r:(ranks[r].bit_count(),r),reverse=True)
    top=ranks[families[0]];n=top.bit_count()
    second=ranks[families[1]] if len(families)>1 else 0
    width=4 if 'j_four_fingers' in keys else 5
    flush=next((v for v in suited if v.bit_count()>=width),0)
    seq=0
    if len(ranks)>=width:
        for combo in combinations(sorted(set(ranks)|({1} if 14 in ranks else set()),reverse=True),width):
            if all(a-b<=(2 if 'j_shortcut' in keys else 1) for a,b in zip(combo,combo[1:])):
                for r in combo:seq|=ranks[r if r>1 else 14]
                break
    house=n==3 and second.bit_count()==2
    if n==5:h,mask=(0 if flush else 2),seen
    elif flush and house:h,mask=1,seen
    elif seq and flush:h,mask=3,seq|flush
    elif n==4:h,mask=4,top
    elif house:h,mask=5,seen
    elif flush:h,mask=6,flush
    elif seq:h,mask=7,seq
    elif n==3:h,mask=8,top
    elif n==2 and second.bit_count()==2:h,mask=9,top|second
    elif n==2:h,mask=10,top
    else:h,mask=11,top
    return h,seen if 'j_splash' in keys else mask|stone

@lru_cache(128)
def _families(shape,flags,bits):
    # Changes in chips, editions or a seal do not alter poker families.
    cards=[dict(facing='front',rank=r,suit=s,key=k,debuff=False) if r else dict(facing='back')
           for r,s,k in shape]
    return tuple(classify(cards,m,flags) for m in bits)

def families(cards,keys,bits):
    shape=tuple((c['rank'],c['suit'],'m_stone' if c['key']=='m_stone' else
                 'm_wild' if c['key']=='m_wild' and not c['debuff'] else 'c_base')
                if c['facing']=='front' else (0,None,None) for c in cards)
    flags=frozenset(keys.intersection(('j_smeared','j_four_fingers','j_shortcut','j_splash')))
    return _families(shape,flags,tuple(bits))

def chips(g,mask):
    c=g.clone()
    c.step('play '+str(mask))
    return F(max(0,c.chips-g.chips))

def lucky_outcomes(base,best,need,triggers,rate):
    """Nonzero Lucky mult outcomes and the points still needed for each."""
    p=min(1.,rate/5)
    levels=np.arange(1,triggers+1)
    probs=np.array([math.comb(triggers,m)*p**m*(1-p)**(triggers-m) for m in levels])
    return probs,need-base-(best-base)*levels/triggers

def lucky_finish(base,best,need,triggers,rate):
    """Tail probability when the same Lucky card scores repeatedly."""
    if not base<need<=best:return 0.
    probs,delta=lucky_outcomes(base,best,need,triggers,rate)
    return float(probs[delta<=0].sum())

def many(cards,idx):
    return [c for j,c in enumerate(cards) if idx>>j&1]

def paint(x,selected):
    visible=[c for c in selected if c['facing']=='front']
    n=max(1,len(visible))
    for j,ed in enumerate(('foil','holo','polychrome')):x[125+j]=sum(c['edition']==ed for c in visible)/n
    x[128]=math.log1p(max(0,sum(c['perma_bonus'] for c in visible)))/5
    x[129]=sum(c['debuff'] for c in visible)/n

def face(x,cards,at,scale):
    for c in cards:
        if c['facing']=='front':
            for j in coords(c):x[at+j]+=F(scale)

def outcome(x,at,cash,before):
    x[at:at+3]=np.clip([cash/20,(cash-before)/10,(cash//5)/5],[-1,-3,0],[3,3,2])

def held(cards,space,keys,*,pool=False):
    good=[c for c in cards if (pool or c['facing']=='front') and not c['debuff']]
    times=1+('j_mime' in keys)
    gold=sum(3*(times+(c['seal']=='Red')) for c in good if c['key']=='m_gold')
    blue=sum(c['seal']=='Blue' for c in good)
    return gold+blue*2*int(space>0),min(space,times*blue)

def shortlist(s,bits,kind):
    """Estimate the strength of visible scoring groups before simulator calls."""
    buckets={}
    for m,(h,core) in zip(bits,kind):
        if not core:continue
        buckets.setdefault(h,{})[core]=None
    cards=s['hand']
    first=[];others=[]
    for h,group in buckets.items():
        level=s['hands'][HANDS[h]]
        def rough(m):
            chips=level['chips'];mult=level['mult'];factor=1
            for c in many(cards,m):
                if c['facing']!='front' or c['debuff']:continue
                count=1+(c['seal']=='Red')
                # Coarse rank uses the card's own chips. Foil is an edition
                # bonus in the full score, not part of this initial ordering.
                chips+=count*(card_score(c)-50*(c['edition']=='foil'))
                mult+=count*(4*(c['key'] in ('m_mult','m_lucky'))+10*(c['edition']=='holo'))
                if c['key']=='m_glass':factor*=2*count
                if c['edition']=='polychrome':factor*=1.5*count
            return chips*mult*factor
        ratings=sorted(((rough(m),-m) for m in group),reverse=True)
        first.append(ratings[0])
        if h<10:ratings=ratings[:3]
        others.extend(ratings[1:])
    return [-m for _,m in (sorted(first,reverse=True)+sorted(others,reverse=True))[:24]]

def hand_moves(s,g,build,model,legal,last=None,prior=None,*,forecast_only=False):
    hand=s['hand'];keys=build.keys
    bits=sorted(int(n[5:]) for n in legal if n.startswith('play '))
    throws=sorted(int(n[8:]) for n in legal if n.startswith('discard '))
    if not bits and not throws:return []
    bossname=boss(s)
    if bossname=='bl_psychic':
        full=[m for m in bits if m.bit_count()==5]
        if full or throws:bits=full
    # A simulated order of face-down jokers is only one possible order.
    unknown_order=any(c['facing']!='front' for c in s['jokers'])
    acorn_round=unknown_order and acorn(s)
    forced=sum(1<<i for i,c in enumerate(hand) if c['ability'].get('forced_selection'))
    hidden=sum(1<<i for i,c in enumerate(hand) if c['facing']!='front')
    if hidden:
        seen=sorted({mask&~hidden for mask in bits})
        known=dict(zip(seen,families(hand,keys,seen)))
        kinds=(known[m&~hidden] for m in bits)
    else:kinds=families(hand,keys,bits)
    kind=[(h,core|forced) for h,core in kinds]
    total=len(hand)
    scores={}
    # Compare canonical scoring subsets. Growth from playing extra cards has
    # its own feature and must not be counted as an independent made hand.
    from .order import leading_score
    square='j_square' in keys
    priority=shortlist(s,bits,kind)
    if any(c['key']=='m_lucky' for c in hand) or keys.intersection(('j_bloodstone','j_space')):
        # Evaluate a guaranteed score independently of lucky activations.
        neutral=json.loads(g.state_json())
        neutral['probabilities']=0.0
        g=g.clone()
        g.load_state(json.dumps(neutral))
    # Estimate only visible scoring cards. Hidden slots may contain Steel
    # or Queens in a sampled deal, but the player cannot rely on those.
    mask_unknown=hidden and priority and not (forced&hidden)
    if mask_unknown:
        view=json.loads(g.state_json())
        for c in view['hand']:
            if c['facing']!='front':c['debuff']=True
        g=g.clone()
        g.load_state(json.dumps(view))
    def points(m):
        return chips(g,m&~hidden if mask_unknown and m&~hidden else m)
    faces=set(bits)
    representative={}
    for m,(_,core) in zip(bits,kind):
        representative.setdefault(core,core if core in faces else m)
    for core in priority:scores[core]=points(representative[core])
    if not scores and throws:
        bits=[];kind=[]
    if not scores and bits:
        for m in bits:scores[m]=0.
        kind=[(11,m) for m in bits]
        priority=bits
        representative={m:m for m in bits}
    need=F(max(1,s['blind']['chips']-s['chips']))
    limits=s['hands_left'],s['discards_left']
    fee=F(.004*min(1,max(0,23-position(s))/8))
    space=max(0,s['consumable_limit']-len(s['consumables']))
    candidates=[(m,h,c) for m,(h,c) in zip(bits,kind) if c in scores and (scores[c]>0 or not throws or not any(scores.values()))]
    if not candidates and not throws:raise ValueError('no legal card subset')
    plays=len(candidates)
    candidates.extend((m,12,0) for m in throws)
    masks,labels,cores=map(np.array,zip(*candidates))
    play=labels!=12
    values=np.array([scores.get(c,0.) for c in cores],'f')
    # A non-scoring card can take a steel card out of the hand, change the
    # lowest rank still held, or turn a play into a four-card play.
    affects=sum(1<<j for j,c in enumerate(hand) if c['facing']=='front' and
                (c['key']=='m_steel' or ('j_baron' in keys and c['rank']==13)
                 or ('j_shoot_the_moon' in keys and c['rank']==12)))
    fist='j_raised_fist' in keys
    low=sorted((c['rank'],-j) for j,c in enumerate(hand) if c['facing']=='front' and c['key']!='m_stone')
    grouped={}
    variants={}
    # With unknown kickers use one estimate per visible scoring group.
    if not hidden and (square or affects or fist or 'j_half' in keys):
        for j,(m,h,c) in enumerate(candidates[:plays]):
            if not acorn_round and scores[c]>=need and not (square and m.bit_count()==4):continue
            least=None
            if fist:
                low_card=next((hand[-v] for _,v in low if not (m>>-v)&1),None)
                if low_card is not None:
                    least=(low_card['rank'],low_card['debuff'],low_card['seal']=='Red')
            # The Tooth charges for every card played, including kickers.
            size=m.bit_count() if bossname=='bl_tooth' else (square and m.bit_count()==4)
            impact=m&affects
            if acorn_round and affects:
                # Removing either of two equivalent Steel cards has the same
                # scoring effect. Keep their distinct actions but evaluate once.
                impact=tuple(sorted((held_card['key']=='m_steel',held_card['seal']=='Red',
                    held_card['rank'] if held_card['rank'] in (12,13) and ('j_baron' in keys or 'j_shoot_the_moon' in keys) else 0,held_card['debuff'])
                    for held_card in many(hand,impact)))
            sig=(c,impact,least,size,'j_half' in keys and m.bit_count()<=3)
            if sig not in grouped:
                # The exact same selection was already scored on this clone.
                reuse=acorn_round and m==representative[c] and scores[c]>0
                grouped[sig]=scores[c] if reuse else points(m)
            # If distinct kickers give the same score for this core, retain
            # their original enumeration order across the tied group.
            key=sig if acorn_round or bossname=='bl_tooth' else grouped[sig]
            variants.setdefault(c,{}).setdefault(key,[]).append(j)
            values[j]=grouped[sig]
    selected=(masks[:,None]>>np.arange(total))&1
    leftover=1-selected
    counts=leftover@card_counts(hand,keys)
    # A face-down card occupies a slot without adding any rank or suit.
    # The blind head uses column zero for such unranked cards.
    counts[:,0]+=leftover@np.array([c['facing']!='front' for c in hand],int)
    made=np.zeros(len(candidates),'f')
    for core,score in scores.items():
        np.maximum(made,score,out=made,where=(masks&core)==0)
    remain=limits[0]-play
    remaining_discards=limits[1]-(~play)
    gap=np.maximum(0,s['hand_limit']-leftover.sum(axis=1))
    if bossname=='bl_serpent':gap[:]=3
    gap=np.minimum(gap,len(s['deck']))
    if bossname=='bl_fish':gap[play]=0
    unseen=s['deck']+[c for c in s['discard'] if c['ability'].get('wheel_flipped')]+[c for c in hand if c['facing']!='front']
    current=build.power
    if prior is not None:
        current=prior
    elif (any(c['debuff'] or c['key']=='m_steel' for c in hand+s['deck']) or s['discard']
            or keys.intersection(('j_raised_fist','j_baron','j_shoot_the_moon')) or bossname in ('bl_psychic','bl_flint')):
        from .power import Strength,active
        # A card discarded face down is still part of the unknown pool.
        pool=unseen+[c for c in hand if c['facing']=='front']
        current=Strength(s,pool,active(s),in_round=True)
    draw=Draw(unseen,keys,current)
    frames=draw.encode(remain,remaining_discards,np.maximum(1,need-values),s['hand_limit'],bossname,counts,gap,made)
    # Under Amber Acorn the score is conditional on a proposed Joker order.
    # Keep the continuation estimate for alternate plays of each scoring hand.
    hits=(values>=need) & (not acorn_round)
    predicted=model.run(frames)
    clear=np.minimum(sigmoid(predicted[:,0]),F(.995 if bossname=='bl_hook' else .9999))
    clear[remain==0]=0
    clear[hits]=1
    left=predicted[:,1].copy()
    left[remain==0]=0;left[hits]=remain[hits]
    paid=np.zeros(len(candidates),'f')
    if bossname=='bl_tooth':paid[play]-=selected[play].sum(1)
    swash=sum(j['ability']['mult']-(last or {}).get(j['sort_id'],1)
              for j in s['jokers'] if j['key']=='j_swashbuckler' and not j['debuff'])
    copies=int('j_blueprint' in keys)+int('j_brainstorm' in keys)
    if 'j_mail' in keys:paid[~play]+=5*(1+copies)*selected[~play]@np.array([c['rank']==s['mail'] and c['facing']=='front' and c['key']!='m_stone' and not c['debuff'] for c in hand],int)
    if 'j_trading' in keys and not s['discards_used']:paid[(~play)&(selected.sum(1)==1)]+=3
    if space>0:paid[~play]+=2*selected[~play]@np.array([c['seal']=='Purple' and not c['debuff'] and c['facing']=='front' for c in hand],int)
    scored=(cores[:,None]>>np.arange(total))&1
    chance=np.array([s['probabilities']*((20/15 if c['key']=='m_lucky' else 0)+int('j_business' in keys and 11<=c['rank']<=13)) if not c['debuff'] and c['facing']=='front' else 0 for c in hand],'f')
    again=np.array([1+int(c['seal']=='Red')+int('j_selzer' in keys)+int('j_dusk' in keys and limits[0]==1) for c in hand],'f')
    chance+=np.array([3 if c['seal']=='Gold' and not c['debuff'] and c['facing']=='front' else 0 for c in hand],'f')
    paid+=scored.astype('f')@(chance*again)
    if 'j_hanging_chad' in keys:paid[play]+=2*chance[scored[play].argmax(1)]
    gold=leftover@np.array([3*(1+('j_mime' in keys)+(c['seal']=='Red')) if c['facing']=='front' and not c['debuff'] and c['key']=='m_gold' else 0 for c in hand],int)
    blue=np.minimum(space,leftover@np.array([int(c['seal']=='Blue' and c['facing']=='front' and not c['debuff']) for c in hand],int))
    keep=gold+(leftover@np.array([c['seal']=='Blue' and not c['debuff'] and c['facing']=='front' for c in hand],int))*2*(space>0)
    benefit=keep+paid
    # The unseen pool is face down. Only its aggregate composition is known.
    value_drawn=held(unseen,space,keys,pool=True)[0]/max(1,len(unseen))
    worth=clear*(1+fee*(benefit+gap*value_drawn).astype('f'))+fee*left
    worth[hits]=F(1)+fee*left[hits]+fee*benefit[hits].astype('f')
    where={m:j for j,m in enumerate(masks[:plays])}
    wins=[where[representative[c]] for c in priority if scores[c]>=need]
    # Playing an extra card may change the lowest held rank or activate Square.
    # Retain a proven finish even when the smaller scoring subset falls short.
    late=not wins and hits.any() and all(c['facing']=='front' for c in hand)
    if late:
        wins=[max(np.flatnonzero(hits),key=lambda i:(benefit[i],values[i]))]
    if unknown_order:wins=[]
    # A profitable discard can precede a certain finish only when it leaves
    # the full play intact. Never count on the replacement cards to score.
    reserved=None
    if wins and throws and fee>0 and bossname!='bl_final_bell' and not keys.intersection(('j_blackboard','j_raised_fist')):
        top=max(reversed(wins),key=lambda i:(benefit[i],values[i]))
        avoid=masks[top]|sum(1<<j for j,c in enumerate(hand) if c['facing']!='front')
        gain=benefit+gap*value_drawn-held(hand,space,keys)[0]
        usable=np.flatnonzero((~play)&((masks&avoid)==0)&(gain>=.25))
        if len(usable):
            for j in ranked(usable.tolist(),gain)[:4]:
                take=g.clone()
                take.step('discard '+str(masks[j]))
                if take.is_terminal() or take.phase!='round':continue
                tmp=json.loads(take.state_json())
                order={c['sort_id']:h for h,c in enumerate(hand)}
                keepers=sorted((c for c in tmp['hand'] if c['sort_id'] in order),key=lambda c:order[c['sort_id']])
                retry=sum(1<<h for h,c in enumerate(keepers) if masks[top]>>order[c['sort_id']]&1)
                tmp['discard'].extend(c for c in tmp['hand'] if c['sort_id'] not in order)
                tmp['hand']=keepers
                take.load_state(json.dumps(tmp))
                if not retry or 'play '+str(retry) not in take.legal_codes() or chips(take,retry)<need:continue
                reserved=j
                clear[j]=1;left[j]=limits[0]-1;made[j]=values[top]
                frames[j,15:31]=1
                break
    # Feed discards first, followed by scoring families. A tied group may
    # straddle the five-per-core or total candidate limit.
    groups={c:[] for c in priority}
    for i in range(plays):
        groups[cores[i]].append(i)
    # Keep equivalent kickers together, in order of their first appearance.
    # Four-card bonuses and changes to held cards split a scoring family.
    for c,subsets in variants.items():
        if len(subsets)>1 and (acorn_round or scores[c]<need):
            groups[c]=[i for part in subsets.values() for i in part]
    grouped_plays=[i for group in groups.values() for i in group]
    pool=list(range(plays,len(candidates)))
    # With a certain finish on the last hand only a discard may
    # improve the outcome. Losing plays also disturb the order of ties.
    if not wins or limits[0]>1:
        pool.extend(i for i in grouped_plays if not wins or scores[cores[i]]<need)
    order=ranked(pool,worth,values)
    if 'j_hanging_chad' in keys and not unknown_order and all(c['facing']=='front' for c in hand):
        # The preliminary ordering uses the ordinary play. Reconsider the
        # lead only for shortlisted plays, preserving the other estimates.
        revisited={}
        promising=[]
        # The same scoring cards with a different kicker may leave a Queen
        # or Steel card in hand. Spend the lead-order check on the highest
        # rated version once, keeping each alternative's own original score.
        tested_cores=set()
        for j in order:
            if not play[j]:continue
            sig=(cores[j],values[j])
            if affects and cores[j] in tested_cores:continue
            if worth[j]>0:tested_cores.add(cores[j])
            promising.append(j)
            revisited[sig]=None
            if len(promising)>=(32 if affects or fist else 8):break
        improved=False
        for j in promising:
            if hits[j] or int(cores[j]).bit_count()<2:continue
            sig=cores[j],values[j]
            if revisited[sig] is None:
                revisited[sig]=leading_score(s,int(masks[j]),int(cores[j]),g,values[j])
            value,plan=revisited[sig]
            if value<=values[j]:continue
            # Only the first scoring card gets the two extra triggers.
            # Move its guaranteed seal money along with the card.
            if plan and plan[0].startswith('move_hand '):
                old=int(scored[j].argmax())
                new=int(plan[0].split()[1])
                def gold_trigger(i):
                    return int(hand[i]['seal']=='Gold' and not hand[i]['debuff'])
                change=6*(gold_trigger(new)-gold_trigger(old))
                paid[j]+=change
                benefit[j]+=change
            values[j]=value
            if value>=need:
                hits[j]=True
                clear[j]=1
                left[j]=remain[j]
                worth[j]=F(1)+fee*left[j]+fee*F(benefit[j])
            else:
                frames[j]=draw.encode(remain[j],remaining_discards[j],np.array([need-value]),s['hand_limit'],
                                      bossname,counts[j:j+1],gap[j:j+1],made[j:j+1])[0]
                new=model.run(frames[j:j+1])[0]
                clear[j]=min(sigmoid(new[0]),F(.995 if bossname=='bl_hook' else .9999)) if remain[j] else 0
                left[j]=new[1] if remain[j] else 0
                worth[j]=clear[j]*(1+fee*F(benefit[j]+gap[j]*value_drawn))+fee*left[j]
            improved=True
        # A single Lucky card's additional mult is additive on every retrigger.
        # Use the distribution over successes, never the actual future draws.
        lucky=sum(1<<j for j,c in enumerate(hand) if c['key']=='m_lucky' and not c['debuff'])
        if lucky and not keys.intersection(('j_bloodstone','j_space','j_lucky_cat','j_misprint')):
            ceiling=None
            rates={}
            for j in promising:
                mark=lucky&int(cores[j])
                if hits[j] or mark.bit_count()!=1:continue
                lead=int(cores[j])&-int(cores[j])
                sig=cores[j],values[j]
                if sig not in rates:
                    if ceiling is None:
                        ceiling=g.clone()
                        ceiling.load_state(json.dumps(dict(neutral,probabilities=5.)))
                    value=chips(ceiling,int(masks[j]))
                    times=int(again[mark.bit_length()-1])+2*(mark==lead)
                    rates[sig]=value,times
                value,times=rates[sig]
                base=values[j]
                # Reserve a second continuation estimate for plays that
                # can actually finish this blind with the lucky bonus.
                if value<=base or value<need:continue
                probs,delta=lucky_outcomes(base,value,need,times,s['probabilities'])
                win=delta<=0
                # For a binary finish use six evenly spaced probability
                # samples. A single hit is enough, so only the total mass
                # matters. Keep the analytic weights for partial successes.
                if win.all():
                    mass=float(probs.sum())
                    if mass>0:
                        successes=sum((k+.5)/6 < mass for k in range(6))
                        probs*=successes/(6*mass)
                odds=win.astype(float)
                hands=remain[j]*odds
                if remain[j] and not win.all():
                    repeat=np.full(np.count_nonzero(~win),j)
                    rows=draw.encode(remain[j],remaining_discards[j],delta[~win],s['hand_limit'],
                                     bossname,counts[repeat],gap[repeat],made[repeat])
                    pred=model.run(rows)
                    odds[~win]=np.minimum(sigmoid(pred[:,0]),F(.995 if bossname=='bl_hook' else .9999))
                    hands[~win]=pred[:,1]
                clear[j]+=probs@(odds-clear[j])
                left[j]+=probs@(hands-left[j])
                worth[j]=clear[j]*(1+fee*F(benefit[j]+gap[j]*value_drawn))+fee*left[j]
                # A cleared blind has no replacement draw.
                worth[j]-=fee*gap[j]*value_drawn*probs[win].sum()
                clear[j]=min(clear[j],F(.995 if bossname=='bl_hook' else .9999))
                improved=True
        if improved:
            order=ranked(order,worth,values)
            if not wins and hits.any():
                wins=[next(j for j in order if hits[j])]
                late=True
    if acorn_round:
        # Give only the highest-ranked representative of each shortlisted
        # scoring hand the immediate finish value. Never force the move.
        tested=set()
        for j in order:
            if not play[j] or cores[j] in tested:continue
            tested.add(cores[j])
            if values[j]>=need:
                hits[j]=True
                clear[j]=1
                left[j]=remain[j]
                worth[j]=F(1)+fee*left[j]+fee*F(benefit[j])
            if len(tested)>=8:break
        order=ranked(order,worth,values)
    if reserved is not None:worth[reserved]=worth[top]+fee*gain[reserved]
    picks=[]
    if len(wins):
        top=max(reversed(wins),key=lambda i:(benefit[i],values[i]))
        picks=[top]+[i for i in wins if i!=top]
        if reserved is not None:picks=[reserved]+wins
    prefix=len(picks)
    cap=16 if len(picks) else 32
    for is_play in [True,False]:
        usage=Counter();n=0
        if late and is_play and wins:usage[cores[wins[0]]]=1
        for i in order:
            if play[i]!=is_play or i==reserved:continue
            if is_play and wins and (i in wins or scores[cores[i]]>=need):continue
            if is_play and not remain[i] and not hits[i] and (throws or wins):continue
            if is_play and usage[cores[i]]>=5:continue
            usage[cores[i]]+=1;picks.append(i);n+=1
            if n==cap:break
    if not picks:picks=[order[0]]
    picks[prefix:]=sorted(picks[prefix:],key=lambda i:(-worth[i],-values[i]))
    # Target evaluations only read the leading clear probability.
    # Later diversity additions append moves without changing the leader.
    if forecast_only:return clear[picks[0]]
    # A four-card play grows Square even if a smaller play already clears.
    # Use the full move's simulated score, not that of its scoring subset.
    if square and plays and all(c['facing']=='front' for c in hand):
        # Ordinary plays and guaranteed finishes compete separately. A cheap
        # growth opportunity can be worth keeping even with a winning play.
        regular=[i for i in order if play[i] and int(masks[i]).bit_count()==4 and (hits[i] or remain[i])]
        sure=[i for i in grouped_plays if int(masks[i]).bit_count()==4 and scores[cores[i]]>=need and hits[i]]
        if regular:
            choice=max(reversed(regular),key=lambda i:worth[i])
            if not any(i in regular and worth[i]>=worth[choice] for i in picks):picks.append(choice)
        if sure:
            choice=ranked(sure,worth)[0]
            if not any(i in sure and worth[i]>=worth[choice] for i in picks):picks.append(choice)
    if plays and not wins and max(values[picks])<max(values):
        # Resolve tied maxima in ranked order, not in bit-mask order.
        highest=max((j for j in reversed(order) if play[j]),key=lambda j:(values[j],worth[j]))
        picks.append(highest)
    # Keep a close alternative if it earns more, even when its
    # scoring family already filled the ordinary shortlist.
    if not hidden and not unknown_order and limits[0]>1:
        best=picks[0]
        for is_play in (True,False):
            near=[j for j in order if play[j]==is_play and worth[j]>=worth[best]-F(.05)
                  and benefit[j]>=benefit[best]+1]
            if not near:continue
            j=max(reversed(near),key=lambda j:worth[j]+F(.005)*F(benefit[j]-benefit[best]))
            if not any(play[h]==is_play and (h==j or (worth[h]>=worth[j] and clear[h]>=clear[j]
                       and benefit[h]>=benefit[j])) for h in picks):picks.append(j)
    # Expose the same lead-card score that execution uses, including on
    # guaranteed finishes that needed no continuation search.
    if 'j_hanging_chad' in keys and not hidden and not unknown_order:
        for i in picks:
            if play[i] and hits[i] and int(cores[i]).bit_count()>1:
                values[i]=leading_score(s,int(masks[i]),int(cores[i]),g,values[i])[0]
    # A Supernova improves future plays of the leading hand family.
    # Discards can lead the whole list but have no scoring family.
    main=next((labels[j] for j in picks if play[j]),None)
    novas=sum(j['key']=='j_supernova' and not j['debuff'] for j in s['jokers']) if 'j_supernova' in keys else 0
    best=picks[0]
    result=[]
    share=lambda v:np.clip(np.log2(max(F(1),v)/need)/4,-2,1)
    for i in picks:
        m=int(masks[i]);used=many(hand,m);kept=many(hand,~m)
        x=np.zeros(170,'f')
        x[:12]=(play[i],len(used)/5,share(values[i]) if play[i] else -2,values[i]>=need,
                clear[i],logodds(clear[i]),np.clip(10*(worth[i]-worth[best]),-2,0),
                np.clip(paid[i]/10,-1,2),remain[i]/4,remaining_discards[i]/4,
                share(made[i]) if acorn_round or not hits[i] else share(0),(m&~int(cores[i])).bit_count()/5)
        x[22]=x[6]
        face(x,used,23,1/len(used));face(x,kept,52,.25);paint(x,used)
        x[81:87]=[min(3,(benefit[i]-paid[i])/10),blue[i]/2,sum(c['facing']!='front' for c in used)/5,
                   sum(c['debuff'] and c['facing']=='front' for c in used)/5,
                   sum(c['debuff'] and c['facing']=='front' for c in kept)/5,gap[i]/8]
        if play[i]:
            growth=novas if labels[i]==main else 0
            x[12]=np.clip((swash+growth)/10,-2,2)
            x[13]=.08 if square and len(used)==4 else 0
            if hits[i]:
                x[91]=min(3,(benefit[i]-paid[i]+remain[i])/10)
            x[92]=HANDS[labels[i]]==s['most_played']
            x[93]=sum(c['key']=='m_glass' and not c['debuff'] and c['facing']=='front' for c in many(hand,int(cores[i])))/5
            x[96]=int(not s['hands_played_round'] and len(used)==1 and ('j_dna' in keys or ('j_sixth_sense' in keys and used[0]['rank']==6)))
        else:
            x[87]=min(space,sum(c['seal']=='Purple' for c in used if c['facing']=='front' and not c['debuff']))/2
            x[88]=int(not s['discards_used'] and len(used)==1 and 'j_trading' in keys)
        x[99]=np.clip(left[i]/4,0,2)
        if not hits[i]:x[100:108]=frames[i,[15,16,17,18,23,24,25,26]]
        x[132:134]=1
        x[142]=clear[i]-clear[best]
        outcome(x,148,s['dollars']+float(paid[i]),s['dollars'])
        action=('play ' if play[i] else 'discard ')+str(m)
        result.append((9 if play[i] else 10,304+int(labels[i]),x,action))
    return result

