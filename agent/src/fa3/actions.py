"""Convert a legal action from the packed action table to one or more AnteZero operations."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Command:
    name: str
    cards: tuple[int,...]=()
    directed: bool=False

BASIC={'select':'SELECT_BLIND','skip':'SKIP_BLIND','end_shop':'END_SHOP',
       'skip_pack':'SKIP_PACK','reroll':'REROLL','reroll_boss':'REROLL_BOSS'}
SLOTS={'sell_consumable':'SELL_CONS','sell_joker':'SELL_JOKER','open':'OPEN',
       'buy':'BUY','redeem':'REDEEM','pick':'PICK','buy_use':'BUY_USE','use':'USE_CONS'}

def decode(description):
    words=description.split()
    if not words:
        raise ValueError('empty action')
    verb=words[0]
    if verb=='swap' and len(words)>2 and words[1].isdecimal() and words[2] in SLOTS:
        return (Command('SELL_JOKER_'+words[1]),)+decode(' '.join(words[2:]))
    numbers=tuple(map(int,words[1:]))
    if any(n<0 for n in numbers):
        raise ValueError(description)
    if verb=='copy' and len(numbers)==4:
        pack,slot,source,destination=numbers
        if pack in (0,1) and source!=destination:
            name=('USE_CONS_','PICK_')[pack]+str(slot)
            return (Command(name,(destination,source),True),)
    if verb in BASIC and not numbers:
        return (Command(BASIC[verb]),)
    if verb in ('play','discard') and len(numbers)==1:
        name=verb.upper()
        mask=numbers[0]
    elif verb in SLOTS and len(numbers) in (1,2):
        name=SLOTS[verb]+'_'+str(numbers[0])
        if len(numbers)>1 and verb not in ('use','pick','buy_use'):
            raise ValueError(description)
        mask=numbers[1] if len(numbers)>1 else 0
    else:
        raise ValueError(description)
    if mask.bit_length()>64:
        raise ValueError('invalid card mask')
    return (Command(name,tuple(i for i in range(mask.bit_length()) if (1<<i)&mask)),)

def resolve(index, legal, mask):
    actions=dict(legal)
    if len(actions)!=len(legal) or set(actions)!=set(mask.nonzero(as_tuple=True)[0].tolist()):
        raise ValueError("Action descriptions and legal moves disagree")
    if index not in actions:
        raise ValueError("Unavailable move")
    return decode(actions[index])

