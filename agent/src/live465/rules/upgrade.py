"""Additions for a single live seat. No saved tape in the decision process."""
import time
import math
import numpy as np
from . import horizons as h
from . import batch_levels31 as bat
from . import levels31 as policy
from . import choices
from . import late
from . import lastplay_policy as pure
LEVELS = {'light': 'light', 'medium': 'medium', 'deep': 'mixed'}

def initial():
    return dict(shop=False, done=False, mixed_tried=False, expanded=[])

def offset(i, k):
    if not 0 <= i < 512 or not 0 <= k < 4096:
        raise ValueError((i, k))
    return 2 ** 62 + 2 ** 56 + i * 2 ** 26 + k * 1024

def additions(d, net, t, v, level, i, k, base, r, y, w, state):
    """Use baseline decisions and the policy's original observation; never look at subsequent states."""
    assert level in LEVELS and len(v['counts']) == 1 and v['offered'][0, base]
    place = int(v['place'][0])
    start = offset(i, k)
    result = {}
    pick = base
    final = float(w[0, -1])
    survive = float(w[0, place])
    inside, hands, discards = v['global'][0, 235:238]
    notes = dict(base=base, place=place, final=final, survive=survive, tests=result)
    assert 0 <= final <= survive <= 1
    cache = {}

    def names():
        if 'names' not in cache:
            cache['names'] = dict(t.deeds()[0][0])
        return cache['names']

    def probs():
        if 'p' not in cache:
            cache['p'] = y.float().softmax(-1)[0].cpu().numpy()
        return cache['p']

    def add(tag, note, at):
        assert tag not in result and v['offered'][0, note['pick']]
        note.update(cpu=time.process_time() - at)
        result[tag] = note
        return note['pick']
    if level == 'deep' and r and (r['light'] == base) and r['trace']:
        m, _, delta = r['trace'][0]
        if delta and max(delta) == 0:
            at = time.process_time()
            p = probs()
            order = sorted(names(), key=lambda a: (-float(p[a]), a))
            z = choices.rescue(d.paired, net, t, 0, base, m, delta, order, start)
            pick = add('tie', z, at)
    if pick == base and level != 'light' and (not state['shop']) and (place % 3 == 2) and (final < 0.8 or survive < 0.92):
        at = time.process_time()
        if names()[base] == 'end_shop' and any((x.split()[0] in choices.VERBS for x in names().values())):
            moves = choices.pool(names(), probs(), base)
            state['shop'] = True
            z = choices.compare(moves, start + 320, lambda a, b, n: d.paired(net, t, 0, a, b, n))
            z['names'] = {str(a): names()[a] for a in moves}
            pick = add('shop', z, at)
    if pick == base and (not state['done']) and (inside == 1) and ((hands, discards) in ((0.5, 0.0), (0.25, 0.25), (0.25, 0.0))):
        at = time.process_time()
        z = late.choose(t, v, 0, base, start + 480)
        tag = 'simple'
        if z is None and (hands, discards) == (0.25, 0.0):
            z = pure.decide(t, v, 0, base, start + 480)
            tag = 'last'
        if z is None and (not state['mixed_tried']) and ((hands, discards) != (0.25, 0.0)):
            data = late.propose(t, 0, v, base, start + 480)
            if data is not None:
                z = dict(pick=base, info=data)
                tag = 'mixed'
                if data['pick'] != base:
                    state['mixed_tried'] = True
                    dif = []
                    for j in [672, 736]:
                        a, b = d.paired(net, t, 0, [base, data['pick']], start + j, 64).astype(float)
                        dif.extend((b - a).tolist())
                    z['check'] = policy.accept(dif)
                    if z['check']['accepted']:
                        z['pick'] = data['pick']
        if z is not None:
            pick = add(tag, z, at)
            if pick != base:
                state['done'] = True
    if level == 'deep' and pick == base and (inside == 1) and (place < 6) and (place not in state['expanded']) and (hands + discards > 0.5) and (final < 0.88 or survive < 0.9):
        at = time.process_time()
        seen = set()
        if r:
            if r['trace']:
                seen.update(r['trace'][0][0])
            if r['challenge']:
                seen.update(r['challenge']['moves'])
        moves = pool(names(), probs(), base, seen)
        if moves:
            state['expanded'].append(place)

            def roll(aa, b, n, depth):
                return h.copies(d, net, t, [bat.Job(0, aa, b, n, depth)])[0]
            z = expand(moves, start, place, roll)
            z.update(names={str(a): names()[a] for a in moves}, seen=sorted(seen))
            pick = add('wide', z, at)
    assert v['offered'][0, pick] and sum((n['pick'] != base for n in result.values())) == int(pick != base)
    notes.update(pick=pick, executed=names()[pick] if pick != base else None)
    return (pick, notes)
