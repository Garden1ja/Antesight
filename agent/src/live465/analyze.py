"""Assemble fa3 analysis from AnteZero state. No recorded frames or reference decisions."""
from collections import OrderedDict
import json,math
import numpy as np
from .power import Build,active,blinds,acorn
from .estimate import Estimate,F
from .engine import restore,commands
from .adapter import inventory,specials,Evaluation
from .deals import deal,set_face
from .state import identity,PHASES,BLINDS
from .plays import hand_moves,held,outcome,classify
from .targets import suggestions,immediate
from .order import arrange_jokers,arrange_hand

def blind_reward(s,slot):
    cash=s['dollars']
    for _ in range(1+sum(tag['key']=='tag_double' for tag in s['tag_info'])):
        cash+=dict(tag_skip=5*(s['skips']+1),tag_economy=max(0,min(cash,40)),
            tag_handy=s['hands_played'],tag_garbage=s.get('unused_discards',0)).get(s['blind_tags'][slot],0)
    return (cash-s['dollars'])/10

def signature(s):
    # The build forecast uses the composition of the deck, never its order.
    pillar=s['blind_choices'].get('Boss')=='bl_pillar'
    cards=sorted((c['key'],c['rank'],c['suit'],c['seal'] or '',c['edition'] or '',c['perma_bonus'],pillar and bool(c['ability'].get('played_this_ante')))
        for area in ('deck','hand','discard') for c in s[area])
    jokers=tuple((c['key'],c['edition'],json.dumps(c['ability'],sort_keys=True),c['sell_cost']) for c in active(s))
    disabled=tuple((c['key'],c['sell_cost']) for c in s['jokers'] if c['facing']=='front' and c['debuff'])
    return (tuple(cards),jokers,disabled,tuple(blinds(s,{j[0] for j in jokers})),
        tuple((k,v['chips'],v['mult'],v['played']) for k,v in sorted(s['hands'].items())),
        s['consumeable_usage_total']['tarot'],len(s['jokers']),s['rr_discards'],s['probabilities'],s['hand_limit'])

class Analyzer:
    def __init__(self,weights):
        self.model=Estimate(weights)
        self.cache=OrderedDict()
        self.recent=OrderedDict()

    def power(self,s):
        key=signature(s)
        if key not in self.cache:
            self.cache[key]=Build(s,self.model)
            if len(self.cache)>96:self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def __call__(self,raw,context):
        hidden=any(c['facing']!='front' for c in raw['hand']+raw['jokers'])
        s=deal(json.dumps(raw),'look',mask_only=True) if hidden else raw
        if not hidden and any(c['key']=='m_stone' for c in s['hand']):
            # A visible stone still conceals its original rank and suit.
            s=dict(raw,hand=[c.copy() if c['key']=='m_stone' else c for c in raw['hand']])
            for c in s['hand']:
                if c['key']=='m_stone':set_face(c,8,'Spades')
        if hidden and acorn(s):
            # Use acquisition order only for a deterministic score estimate.
            # No positions are revealed to the policy or changed in the game.
            s['jokers'].sort(key=lambda j:j['sort_id'])
        # Identical visible states can recur after different hidden discards.
        # Cache only immutable analysis, never a game, sampled deck or action.
        raw_state=json.dumps(s)
        ident=None
        if s['state']=='SELECTING_HAND' and s['blind_choices']['Boss']=='bl_house':
            prior=context.discard_strength
            strength=None if prior is None else tuple((k,np.asarray(v).tobytes()) for k,v in vars(prior).items())
            ident=raw_state,tuple(sorted(context.scores.items())),strength
            if ident in self.recent:return self.recent[ident]
        result=self._compute(s,context,hidden,raw_state)
        if ident is not None:
            self.recent[ident]=result
            if len(self.recent)>64:self.recent.popitem(last=False)
        return result

    def _compute(self,s,context,hidden,raw_state):
        g=restore(raw_state)
        legal=set(g.legal_codes())
        # Scoring a move may roll a chance effect. Never use the live run's RNG.
        if not hidden:g.resample_hidden('look')
        current=self.power(s)
        keys=current.keys
        cash=s['dollars']
        phase=PHASES[s['state']]
        room=max(0,s['consumable_limit']-len(s['consumables']))
        hand=s['hand']
        move_list=hand_moves(s,g,current,self.model,legal,context.scores,context.discard_strength) if phase==3 else []
        odds=current.odds.copy()
        if move_list:odds[0]=move_list[0][2][4]
        offered=[cmd for cmd in ('select','end_shop','skip_pack','reroll','skip','reroll_boss') if cmd in legal]
        extra=[];effects={};sales=[];items=list(inventory(s))
        def evaluate(name,x,secondary=False,cost=0,simulate=True):
            at=151 if secondary else 132
            x[at]=1
            balance=cash-cost
            quality=None
            if simulate:
                other=g.clone()
                for code in commands(name,other):other.step(code)
                if not other.is_terminal():
                    after=json.loads(other.state_json())
                    # Evaluate a purchased joker where it would sit at play time.
                    if name.startswith(('buy ','swap ','pick ')):
                        moves=tuple(arrange_jokers(after))
                        for move in moves:other.step(move)
                        if moves:after=json.loads(other.state_json())
                    if phase!=3 or (after['state']=='SELECTING_HAND' and len(after['deck'])==len(s['deck'])):
                        new=self.power(after)
                        x[at+1]=1
                        x[at+2:at+10]=np.clip((new.levels-current.levels)/2,-2,2)
                        x[at+10:at+16]=new.odds-current.odds
                        balance=after['dollars']
                        quality=float(np.log(np.maximum(new.odds,F(1e-4))).sum())
                        if phase==3 and hand and (name.startswith(('use ','copy ')) or 'j_campfire' in keys):
                            # Match the order used after a real enhancement.
                            moves=list(arrange_hand(after))
                            for move in moves:other.step(move)
                            if moves:after=json.loads(other.state_json())
                            response=hand_moves(after,other,new,self.model,other.legal_codes(),context.scores,forecast_only=True)
                            if np.isscalar(response):x[at+10]=response-odds[0]
            outcome(x,at+16,balance,cash)
            return quality
        burning='j_campfire' in keys
        burn=burning and phase==3 and odds[0]<.9
        rich=bool(keys&{'j_bull','j_bootstraps'})
        cramped=False
        if phase==3:
            # A Purple Seal cannot create a Tarot after the final discard.
            seals=[c['seal'] for c in hand if c['facing']=='front' and not c['debuff']]
            blue=seals.count('Blue')*(1+int('j_mime' in keys))
            purple=seals.count('Purple') if s['discards_left']>0 else 0
            producers={'j_8_ball','j_vagabond','j_superposition','j_seance','j_sixth_sense'}
            cramped=max(blue,purple,int(bool(keys&producers)))>room
        if phase==2:
            cramped=any((a['key'] in ('c_emperor','c_high_priestess') and room<2) or (a['key']=='c_fool' and not room) for a in s['pack_cards'])
        for index,(area,token,c,slot) in enumerate(items):
            if c.get('hidden'):continue
            x=np.zeros(170,'f')
            key=c['key']
            planet=172<=token<184
            known=planet or key in ('c_black_hole','c_hermit','c_temperance')
            counted=rich or (planet and 'v_observatory' in s['used_vouchers'])
            a=c['ability']
            def add(cmd,secondary=False,cost=0,sim=False):
                if cmd not in legal:return None
                offered.append(cmd)
                return evaluate(cmd,x,secondary,cost,sim)
            if area==0:
                expires=a.get('rental') or (a.get('perishable') and a.get('perish_tally',9)<=1)
                due=(burn and key!='j_campfire') or (bool(move_list) and odds[0]>=1 and expires)
                if phase==1 or (phase==2 and (s['state']=='BUFFOON_PACK' or any(z['key'] in ('c_soul','c_wraith','c_judgement') for z in s['pack_cards']))) or (phase==3 and (due or key=='j_luchador')):
                    score=add('sell_joker '+str(slot),True,-c['sell_cost'],key!='j_invisible')
                    if score is not None:
                        test=g.clone();test.step('sell_joker '+str(slot))
                        sales.append((score,index,slot,set(test.legal_codes())))
            if area==1:
                if phase:
                    add(f'use {slot} 0',False,cash if key=='c_wraith' else 0,known)
                    # Suppress only the immediate, non-profitable return of
                    # this exact Tarot. Campfire turns the sale into a bonus.
                    bought=context.bought_tarot
                    refund=(phase==1 and not burning and bought is not None and
                            bought[:3]==(s['round'],c.get('sort_id'),key) and c['sell_cost']<=bought[3])
                    if not refund and (phase==1 or burn or (cramped and c['edition']!='negative')):
                        add(f'sell_consumable {slot}',True,-c['sell_cost'],burning or counted)
            if area in (2,5):
                pick=area==5
                act=f'pick {slot} 0' if pick else f'buy {slot}'
                joker=key.startswith('j_')
                cost=0 if pick else c['cost']
                if act in legal:
                    add(act,False,cost,joker or (pick and known) or 'rank' in c or counted)
                elif joker or (pick and key in ('c_judgement','c_soul','c_wraith')):
                    ok=[row for row in sales if act in row[3]]
                    if ok:
                        _,_,sell,_=max(ok,key=lambda r:r[0])
                        name=f'swap {sell} {act}'
                        offered.append(name)
                        revenue=s['jokers'][sell]['sell_cost']
                        # A random joker needs a free slot. Check the sale on
                        # a clone, but never score an unrevealed joker.
                        loss=cash if key=='c_wraith' else cost-revenue
                        evaluate(name,x,True,loss,simulate=joker)
                if not pick:add(f'buy_use {slot} 0',True,cost,known)
            if area==3:add('redeem '+str(slot),False,c['cost'],True)
            if area==4:add('open '+str(slot),False,c['cost'],False)
            effects[index]=(slice(132,170),x[132:])
        if sales and len(s['jokers'])>=s['joker_limit']:
            free=[r for r in sales if s['jokers'][r[2]]['edition']!='negative']
            if free:
                j=max(free,key=lambda r:r[0])[1]
                effects[j]=([22,*range(132,170)],np.r_[F(1),effects[j][1]])
        # A paid discard may precede the best play. Target overlap refers to
        # the cards that actually score in that play, not the discard.
        lead=next((v for v in move_list if v[0]==9),None)
        if lead:
            scoring=classify(hand,int(lead[3].split()[1]),keys)[1]
        urgent=phase==3 and odds[0]<.9
        checks={}
        def current_play(cmd):
            if cmd not in checks:
                if not cmd:checks[cmd]=immediate(g,keys)
                else:
                    trial=g.clone()
                    for part in commands(cmd,trial):trial.step(part)
                    checks[cmd]=immediate(trial,keys) if trial.phase=='round' and not trial.is_terminal() else (0.,0)
            return checks[cmd]
        def targets(pack):
            for j,c in enumerate(s['pack_cards'] if pack else s['consumables']):
                probe=current_play if urgent and not pack and c['key']!='c_aura' else None
                for cmd,x in suggestions(s,current.power,legal,pack,j,c,probe):
                    if probe:
                        need=max(1,s['blind']['chips']-s['chips'])
                        share=lambda points:np.clip(math.log2(max(1,points)/need)/4,-2,1)
                        score,label=probe(cmd)
                        x[108+label]=1
                        x[122]=share(score)
                        x[123]=x[122]-share(probe('')[0])
                    if lead:
                        parts=cmd.split()
                        affected=1<<int(parts[3]) if parts[0]=='copy' else int(parts[2])
                        x[97]=(affected&scoring).bit_count()/affected.bit_count()
                        x[98]=lead[2][3]
                    evaluate(cmd,x,False,0,c['key']!='c_aura')
                    extra.append((6,identity(c),x,cmd))
        if phase==2:targets(True)
        extra.extend(move_list)
        if phase in (2,3):targets(False)
        extra=extra[:144-len(items)-len(list(specials(s)))]
        offered.extend(z[-1] for z in extra)
        tag_slots=[k for k in BLINDS[:2] if s['blind_states'][k] in ('Upcoming','Select')]
        for i,(area,token) in enumerate(specials(s)):
            index=len(items)+len(extra)+i
            if area==7:
                slot=tag_slots.pop(0)
                reward=blind_reward(s,slot) if phase==0 and s['blind_on_deck']==slot else 0
                effects[index]=([11,21],[reward,int(slot=='Big')])
            elif 'reroll_boss' in offered:
                x=np.zeros(170,'f');evaluate('reroll_boss',x,False,10,False)
                effects[index]=(slice(132,151),x[132:151])
        unseen=s['deck']+[c for c in s['discard'] if c['ability'].get('wheel_flipped')]
        ratio=sum(c['ability']['played_this_ante'] for c in unseen)/max(len(unseen),1)
        vals=current.encode()
        if move_list:
            vals[16]=odds[0];vals[22]=move_list[0][2][5]
        return Evaluation(vals,current.power.situational/4,min(3,held(hand,room,keys)[0]/10),ratio,
                          tuple(v[:3] for v in extra),effects,tuple(offered))

