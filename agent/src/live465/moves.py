"""Assign fa3 output slots to game commands, without using policy probabilities."""
from collections import defaultdict,deque
from fa3.actions import decode

PHASE={'select':0,'end_shop':0,'skip_pack':0,'reroll':1,'reroll_boss':1}
TARGET={'sell_joker':(0,1),'sell_consumable':(1,1),'use':(1,0),'buy':(2,0),
        'buy_use':(2,1),'redeem':(3,0),'open':(4,0),'pick':(5,0)}

def bind(zones,commands):
    """The order among candidates of each kind is the analyzer's proposal order."""
    slots=defaultdict(deque)
    for pos,zone in enumerate(zones):slots[int(zone)].append(2+2*pos)
    choices={}
    for name in commands:
        decode(name)
        verb,*args=name.split()
        if verb=='reroll_boss':key=slots[8][0]
        elif verb in PHASE:key=PHASE[verb]
        elif verb=='skip':key=slots[7][0]
        elif verb=='play':key=slots[9].popleft()
        elif verb=='discard':key=slots[10].popleft()
        elif verb=='copy' or (verb in ('use','pick') and len(args)>1 and int(args[1])):
            key=slots[6].popleft()
        elif verb=='swap':
            _,verb,idx,*rest=args
            key=slots[TARGET[verb][0]][int(idx)]+1
        else:
            zone,side=TARGET[verb]
            key=slots[zone][int(args[0])]+side
        if key in choices:raise ValueError(('duplicate action slot',key,name))
        choices[key]=name
    if any(slots[z] for z in (6,9,10)):raise ValueError('command missing for candidate')
    return tuple(sorted(choices.items()))

