"""Compute the eight hand strengths, six blind forecasts and next limits."""
import numpy as np
from math import log2,comb,lcm
from .estimate import F,Draw,logodds,sigmoid
from .state import SUITS,position
from .deals import order
BASE=(300,1000,3200,9000,25000,60000,110000,200000)
MULT={'bl_wall':4,'bl_final_vessel':6,'bl_needle':1}
def acorn(s):
    return (boss(s)=='bl_final_acorn' and bool(s['jokers']) and
            all(j['facing']=='back' for j in s['jokers']))

def active(s):
    if acorn(s):
        # The owned set is known from before the shuffle. Ignore slot order.
        return sorted((j for j in s['jokers'] if not j['debuff']),key=lambda j:j['sort_id'])
    return [j for j in s['jokers'] if not j['debuff'] and j['facing']=='front']
def boss(s):
    return s['blind_choices']['Boss'] if (s['state']=='SELECTING_HAND' and s['blind_on_deck']=='Boss' and not s['blind']['disabled']) else ''

def blinds(s,keys):
    first=position(s)%3
    n=s['ante']
    for k in range(6):
        d,j=divmod(first+k,3)
        ante=n+d
        limit=100 if ante<1 else BASE[ante-1] if ante<=8 else 0
        b=s['blind_choices']['Boss'] if not d and j==2 else ''
        if 'j_chicot' in keys:b=''
        target=limit*s['starting_params']['ante_scaling']*(1,1.5,MULT.get(b,2))[j]
        if not k and s['blind']['disabled'] and s['state']=='SELECTING_HAND':b=''
        h=s['rr_hands']+(s['round_bonus']['next_hands'] if not k else 0)
        r=s['rr_discards']+(s['round_bonus']['discards'] if not k else 0)
        size=s['hand_limit']+int(boss(s)=='bl_manacle')
        if k:size-=s['temp_handsize'] or 0
        elif s['state']!='SELECTING_HAND':size+=3*sum(t['key']=='tag_juggle' for t in s['tag_info'])
        h=1 if b=='bl_needle' else max(h,1)
        if 'j_burglar' in keys:h+=3
        if b=='bl_water' or 'j_burglar' in keys:r=0
        yield int(h),int(max(0,r)),int(max(0,size-(b=='bl_manacle'))),b,F(target)

def nominal(rank):return 11 if rank==14 else min(rank,10)

def card_score(c):
    return (50 if c['key']=='m_stone' else nominal(c['rank']))+c['perma_bonus']+30*(c['key']=='m_bonus')+50*(c['edition']=='foil')

def blocked(c,rule,keys):
    if rule=='bl_plant':return 'j_pareidolia' in keys or c['key']!='m_stone' and 11<=c['rank']<=13
    if rule=='bl_pillar':return c['ability'].get('played_this_ante',False)
    blocked_suit={'bl_goad':'Spades','bl_head':'Hearts','bl_club':'Clubs','bl_window':'Diamonds'}.get(rule)
    if not blocked_suit or c['key']=='m_stone':return False
    return c['key']=='m_wild' or c['suit']==blocked_suit or ('j_smeared' in keys and (SUITS.index(c['suit'])-SUITS.index(blocked_suit))%2==0)

class Strength:
    def __init__(self,s,cards,live,in_round=False,opponent='',size=None):
        keys=[j['key'] for j in live]
        known=in_round
        flint=(boss(s) if known else opponent)=='bl_flint'
        if opponent:
            cards=[dict(c,debuff=blocked(c,opponent,keys)) for c in cards]
            in_round=True
        size=s['hand_limit'] if size is None else size
        arr=[c for c in cards if c['key']!='m_stone']
        by_rank=[[] for _ in range(15)]
        suits=[[] for _ in range(4)]
        by_effect={}
        suit_matters=any(k in keys for k in ('j_greedy_joker','j_lusty_joker','j_wrathful_joker','j_gluttenous_joker','j_bloodstone','j_ancient','j_onyx_agate','j_arrowhead','j_rough_gem'))
        for c,details in sorted(((c,order(c)) for c in arr),key=lambda row:(row[0]['rank'],row[1])):
            by_effect[id(c)]=(c['key']=='m_glass' or c['edition']=='polychrome',c['perma_bonus'],
                              *details[2:5],SUITS.index(c['suit']) if suit_matters else 0,in_round and c['debuff'])
            by_rank[c['rank']].append(c)
            for j,suit in enumerate(SUITS):
                if c['key']=='m_wild' or c['suit']==suit or ('j_smeared' in keys and SUITS.index(c['suit'])%2==j%2):
                    suits[j].append(c)
        prices=sum(j['sell_cost'] for j in s['jokers'])
        # Average held-card effects over unknown hands of each relevant size.
        # P(minimum >= r) is the fraction of hands entirely above that rank.
        fist=np.zeros(6)
        steel=np.ones(6)
        repeats=lambda c:1+int(c['seal']=='Red')+keys.count('j_mime')
        def held_factor(c):
            if in_round and c['debuff']:return 1.
            effects=(c['key']=='m_steel')+(c['rank']==13 and c['key']!='m_stone')*keys.count('j_baron')
            return 1.5**(effects*repeats(c))
        # Coefficients of the product of (1 + gain * z) give the total bonus
        # of all subsets, including stacking effects from multiple steel cards.
        coeff=[1.]
        for card in cards:
            bonus=held_factor(card)-1
            if not bonus:continue
            coeff.append(0.)
            for j in range(len(coeff)-1,0,-1):coeff[j]+=bonus*coeff[j-1]
        # A Queen adds mult before any later Steel/Baron effects. For each
        # group of t multipliers, the Queen leads with probability 1/(t+1).
        # Divide out the Queen's own factor before sampling the other cards.
        moon=13*keys.count('j_shoot_the_moon')
        queen_terms={}
        if moon and not known:
            for c in by_rank[12]:
                if in_round and c['debuff']:continue
                gain=held_factor(c)-1
                queen_terms[gain]=queen_terms.get(gain,0)+moon*repeats(c)
        weighted=[0.]*len(coeff)
        for gain,amount in queen_terms.items():
            prev=0.
            for t,value in enumerate(coeff[:len(coeff)-int(gain!=0)]):
                prev=value-gain*prev
                weighted[t]+=amount*prev/(t+1)
        for n in range(1,6):
            if known:
                # In-round forecasts use a fresh public-information deal.
                # Actual guaranteed scores are evaluated separately.
                free=s['hand'][:-n]
                for card in free:steel[n]*=held_factor(card)
                low=min((c for c in reversed(free) if c['key']!='m_stone'),key=lambda c:c['rank'],default=None)
                if low and not low['debuff']:fist[n]=2*keys.count('j_raised_fist')*nominal(low['rank'])*repeats(low)
                if moon:
                    after=1.
                    for card in reversed(free):
                        if card['rank']==12 and card['key']!='m_stone' and not card['debuff']:
                            fist[n]+=moon*repeats(card)*after
                        after*=held_factor(card)
                continue
            left=max(0,min(len(cards),size)-n)
            steel[n]=sum(x*comb(left,t)/comb(len(cards),t) for t,x in enumerate(coeff[:left+1]))
            if queen_terms and left:
                fist[n]+=left/len(cards)*sum(v*comb(left-1,t)/comb(len(cards)-1,t)
                                           for t,v in enumerate(weighted[:left]))
            if 'j_raised_fist' in keys and left:
                pool=len(cards)
                for rank,v in enumerate(by_rank):
                    if not v:continue
                    count=comb(pool,left)-comb(pool-len(v),left)
                    pool-=len(v)
                    scale=sum(repeats(c) for c in v if not(in_round and c['debuff']))/len(v)
                    fist[n]+=2*nominal(rank)*count*scale/comb(len(cards),left)
        baseball='j_baseball' in keys
        uncommon={'j_fibonacci','j_hologram','j_constellation','j_merry_andy','j_certificate','j_idol'}
        # Baseball still counts a disabled uncommon card's rarity.
        inactive=sum(j['debuff'] and j['facing']=='front' and j['key'] in uncommon for j in s['jokers']) if baseball else 0
        # Apply independent additive and multiplicative terms in scoring order.
        lead=2*int('j_hanging_chad' in keys)
        repeated=int('j_selzer' in keys)
        simple=not set(keys).intersection(('j_fibonacci','j_scholar','j_smiley','j_even_steven',
            'j_odd_todd','j_wrathful_joker','j_lusty_joker','j_gluttenous_joker','j_greedy_joker'))
        # Factor only card-local effects. A retrigger still applies its
        # additions and multipliers in the original sequence.
        if simple:
            local={}
            for c in arr:
                count=0 if in_round and c['debuff'] else 1+(c['seal']=='Red')+repeated
                local[id(c)]=(count,card_score(c),4*(c['key']=='m_mult')+10*(c['edition']=='holo'),
                              20*min(1,s['probabilities']/5) if c['key']=='m_lucky' else 0,
                              c['key']=='m_glass',c['edition']=='polychrome')
        def score(label,played):
            # A five-card sample from one suit may actually score a
            # stronger hand. Use that hand's level and play count.
            if label=='Flush' and len(played)==5:
                ranks={c['rank'] for c in played}
                if len(ranks)==5:
                    if max(ranks)-min(ranks)==4 or ranks=={14,2,3,4,5}:
                        label='Straight Flush'
                elif len(ranks)==1:label='Flush Five'
                elif len(ranks)==2:
                    if sum(c['rank']==played[0]['rank'] for c in played) in (2,3):
                        label='Flush House'
            hand=s['hands'][label]
            # Keep the additive cards ahead of glass and polychrome. Preserve
            # the sampled lead among equal cards for first-card retriggers.
            played=sorted(played,key=lambda c:by_effect[id(c)])
            chips=hand['chips']; mult=hand['mult']
            if flint:
                chips=(chips+1)//2
                mult=max(1,(mult+1)//2)
            for i,c in enumerate(played):
                if simple:
                    count,add,plus,lucky,glass,poly=local[id(c)]
                    if count:
                        for _ in range(count+(0 if i else lead)):
                            chips+=add
                            mult+=plus
                            if lucky:mult+=lucky
                            if glass:mult*=2
                            if poly:mult*=1.5
                    continue
                if in_round and c['debuff']:continue
                r=c['rank'];face=r in (11,12,13)
                reps=1+(c['seal']=='Red')+2*(i==0 and 'j_hanging_chad' in keys)+('j_selzer' in keys)
                for _ in range(reps):
                    chips+=card_score(c)
                    mult+=4*(c['key']=='m_mult')+10*(c['edition']=='holo')
                    if c['key']=='m_lucky':mult+=20*min(1,s['probabilities']/5)
                    if c['key']=='m_glass':mult*=2
                    if c['edition']=='polychrome':mult*=1.5
                    if 'j_fibonacci' in keys and r in (14,2,3,5,8):mult+=8
                    if 'j_scholar' in keys and r==14:chips+=20;mult+=4
                    if 'j_smiley' in keys and face:mult+=5
                    if 'j_even_steven' in keys and r<=10 and r%2==0:mult+=4
                    if 'j_odd_todd' in keys and (r==14 or r in (3,5,7,9)):chips+=31
                    for tint,suit in zip(('wrathful','lusty','gluttenous','greedy'),SUITS):
                        if 'j_'+tint+'_joker' in keys and (c['suit']==suit or c['key']=='m_wild'):mult+=3
            n=5 if opponent=='bl_psychic' or (known and boss(s)=='bl_psychic') else len(played)
            mult=mult*steel[n]+fist[n]
            if n==4:chips+=4*keys.count('j_square')
            paired=('j_jolly' in keys or 'j_duo' in keys) and len({c['rank'] for c in played})<len(played)
            for pos,j in enumerate(live):
                if j['key']=='j_blueprint' and pos+1<len(live):j=live[pos+1]
                key=j['key'];a=j['ability'];extra=a.get('extra')
                if key=='j_jolly':mult+=8*int(paired)
                elif key=='j_duo':mult*=2 if paired else 1
                elif key=='j_swashbuckler':mult+=max(0,prices-j['sell_cost'])
                elif key=='j_abstract':mult+=len(s['jokers'])*3
                elif key=='j_todo_list':pass
                elif key=='j_fortune_teller':mult+=s['consumeable_usage_total']['tarot']
                elif key=='j_half':mult+=20*(len(played)<=3)
                elif key=='j_drivers_license':mult*=3 if sum(c['key']!='c_base' for c in cards)>=16 else 1
                elif key=='j_devious' and label=='Straight':chips+=100
                elif key=='j_banner':chips+=30*s['rr_discards']
                elif key=='j_supernova':mult+=hand['played']+1
                else:
                    mult+=a.get('mult',0)
                    chips+=extra.get('chips',0) if isinstance(extra,dict) else a.get('chips',0)
                    mult*=max(1,a.get('x_mult',1))
                if j['edition']=='foil':chips+=50
                if j['edition']=='holo':mult+=10
                if j['edition']=='polychrome':mult*=1.5
                if baseball and key in uncommon:
                    mult*=1.5
            if inactive:mult*=1.5**inactive
            return max(0,int(chips*mult))
        def mean(label,items,n):
            if len(items)<n:return 0.
            # Even one exact flush has several possible leads. First-card
            # retriggers make them unequal when otherwise tied.
            if len(items)==n and label!='Flush':return score(label,items)
            if label!='Flush' and len({by_effect[id(c)] for c in items})==1:
                return score(label,items[:n])
            # Rotate through copies of a rank. For a flush, spread the sample
            # across ranks to avoid consistently making a straight flush.
            offsets=[i*len(items)//n if label=='Flush' else i for i in range(n)]
            return sum(score(label,[items[(j+i)%len(items)] for i in offsets]) for j in range(len(items)))/len(items)
        self.kinds=np.array([[mean(label,v,count) for v in by_rank[2:]] for count,label in enumerate(('High Card','Pair','Three of a Kind','Four of a Kind'),1)],'f')
        self.flush=np.array([mean('Flush',sorted(v,key=lambda c:-c['rank']),5) for v in suits],'f')
        self.straight=F(0)
        runs=[[by_rank[r if r!=1 else 14] for r in range(lo,lo+5)] for lo in range(1,11)]
        run=max(reversed(runs),key=lambda row:np.prod(list(map(len,row))))
        def sample(label,groups):
            # Distribute enhancements across positions without using draw order.
            turns=min(60,lcm(*(len(v) for v,n in groups)))
            values=[]
            for t in range(turns):
                row=[v[(t+j+(q if label=='Straight' else 0))%len(v)] for q,(v,n) in enumerate(groups) for j in range(n)]
                family=label
                if len(row)==5 and len({c['suit'] for c in row if c['key']!='m_wild'})<=1:
                    if label=='Straight' and (values or t+1<turns):continue
                    if label=='Full House':family='Flush House'
                values.append(score(family,row))
            return F(sum(values)/len(values))
        if all(run):
            self.straight=sample('Straight',[(v,1) for v in run])
        high=sorted([v for v in by_rank if len(v)>=2],key=lambda v:(len(v),v[0]['rank']),reverse=True)
        self.twopair=self.house=F(0)
        if len(high)>1:
            self.twopair=sample('Two Pair',[(high[0],2),(high[1],2)])
            if len(high[0])>=3:self.house=sample('Full House',[(high[0],3),(high[1],2)])
        self.situational=np.array([log2(3)*keys.count('j_acrobat'),0],'f')

    def levels(self,amount):
        mean=(self.kinds*amount.astype('f')).sum(1)/F(max(1,amount.sum()))
        raw=[self.kinds[0].max(),mean[1],self.twopair,mean[2],self.straight,max(self.flush),self.house,mean[3]]
        return np.log2(np.maximum(np.asarray(raw,'f'),F(1)))

class Build:
    def __init__(self,s,model):
        self.keys={j['key'] for j in active(s)}
        deck=s['deck']+s['hand']+s['discard']
        self.power=Strength(s,deck,active(s))
        draw=Draw(deck,self.keys,self.power)
        self.levels=draw.levels
        self.schedule=list(blinds(s,self.keys))
        h,d,size,b,need=map(np.asarray,zip(*self.schedule))
        self.need=need
        # The next ante starts with a fresh Campfire. Do not credit a sale
        # with six rounds of bonus, particularly when the next blind is a boss.
        self.inputs=np.empty((len(h),88),'f')
        live=active(s)
        changes=any(j['key']=='j_campfire' and j['ability'].get('x_mult',1)>1 for j in live)
        groups={}
        for k,blind in enumerate(b):
            against=blind if blind in ('bl_goad','bl_club','bl_head','bl_window','bl_plant','bl_pillar','bl_psychic','bl_flint') else ''
            reset=changes and k+position(s)%3>=3
            expired=tuple(i for i,j in enumerate(live) if k and j['ability'].get('perishable')
                          and j['ability'].get('perish_tally',99)<=k)
            groups.setdefault((against,reset,expired),[]).append(k)
        projected={}
        for (against,reset,expired),ids in groups.items():
            js=live
            proj=draw
            if reset or against or expired:
                js=[dict(j,ability=dict(j['ability'],x_mult=1)) if reset and j['key']=='j_campfire' else j for i,j in enumerate(live) if i not in expired]
                adj=Strength(s,deck,js,opponent=against,size=size[ids[0]])
                proj=Draw(deck,{j['key'] for j in js},adj)
            for k in ids:projected[k]=js
            self.inputs[ids]=proj.encode(h[ids],d[ids],need[ids],size[ids],b[ids])
        self.odds=np.where(need<=0,F(1),sigmoid(model.run(self.inputs)[:,0]))
        # Crimson Heart disables one joker. Average the possible outcomes
        # after evaluating each build: the blind model is nonlinear.
        for k in np.flatnonzero(b=='bl_final_heart'):
            slots=projected[k]
            if not slots or (k==0 and s['state']=='SELECTING_HAND'):continue
            cases=[]
            for off in slots:
                others=[j for j in slots if j is not off]
                enabled={j['sort_id'] for j in others}
                state=dict(s,jokers=[j if j['sort_id'] in enabled else dict(j,debuff=True) for j in s['jokers']])
                alt=Draw(deck,{j['key'] for j in others},Strength(state,deck,others))
                cases.append(alt.encode(h[k],d[k],need[k:k+1],size[k],b[k])[0])
            self.odds[k]=sigmoid(model.run(np.array(cases))[:,0]).mean()

    def encode(self):
        relative=(self.levels.astype(float)-log2(max(1,float(self.need[2]))))/6
        return np.concatenate((relative,self.levels/20,self.odds,logodds(self.odds),np.log2(np.maximum(self.need[:3],1))/20)).astype('f')

