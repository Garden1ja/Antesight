"""Stable card ordering. All priorities use visible cards only."""
# Apply flat effects before multiplicative jokers.
MULTIPLIERS=set(('baseball hologram constellation campfire idol card_sharp cavendish acrobat flower_pot '
    'blackboard stencil loyalty_card steel_joker drivers_license throwback lucky_cat canio yorick '
    'ramen vampire hit_the_road obelisk duo trio family order tribe madness ancient').split())

def shift(area,order):
    old=list(range(len(order)))
    for target,slot in enumerate(order):
        here=old.index(slot)
        if here!=target:
            yield f'move_{area} {here} {target}'
            old.insert(target,old.pop(here))

def chad(s):
    return any(j['facing']=='front' and not j['debuff'] and j['key']=='j_hanging_chad' for j in s['jokers'])

def arrange_hand(s,remembered_chad=False):
    cards=s['hand']
    def multiplier(i):
        c=cards[i]
        if c['facing']!='front' or c['debuff']:return False
        return c['key']=='m_glass' or c.get('edition')=='polychrome'
    hidden=any(j['facing']!='front' for j in s['jokers'])
    order=sorted(range(len(cards)),key=multiplier,reverse=chad(s) or (hidden and remembered_chad))
    return shift('hand',order)

def arrange_jokers(s):
    cards=s['jokers']
    if any(c['facing']!='front' for c in cards):return ()
    order=sorted(range(len(cards)),key=lambda i:cards[i]['key'][2:] in MULTIPLIERS)
    return shift('joker',order)

def leading_score(s,mask,core,game,baseline):
    """Compare first-card retriggers on the same neutral simulation."""
    hand=s['hand']
    selected=[i for i in range(len(hand)) if mask & (1<<i)]
    best,plan=baseline,()
    scoring=[i for i in selected if core>>i&1]
    for lead in scoring[1:]:
        if hand[lead]['debuff']:continue
        ordered=[lead]+[i for i in selected if i!=lead]+[i for i in range(len(hand)) if i not in selected]
        steps=tuple(shift('hand',ordered))+(f'play {(1<<len(selected))-1}',)
        trial=game.clone()
        for code in steps:trial.step(code)
        value=trial.chips-game.chips
        if value>best:best,plan=value,steps
    return best,plan

def stone_lead(s,mask):
    # Called by both the client and rollout engine. Do not use a hidden
    # joker order, a hidden hand or the live run's random streams.
    if not chad(s) or mask.bit_count()<2:return ()
    if any(c['facing']!='front' for c in s['jokers']+s['hand']):return ()
    from .plays import classify,chips
    from .engine import restore
    import json
    keys={j['key'] for j in s['jokers'] if not j['debuff']}
    _,core=classify(s['hand'],mask,keys)
    if core.bit_count()<2:return ()
    g=restore(json.dumps(dict(s,probabilities=0.0)))
    g.resample_hidden('look')
    return leading_score(s,mask,core,g,chips(g,mask))[1]

