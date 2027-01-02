"""Selective first-Boss expansion, development medium. Uses historical or currently visible features only."""
import time
from . import resolve47
CALM262 = ('boss256',)
CUT = 0.98
ALLOW_FALL = True
EXTRA241 = ('same', 'later', 'ordinary')

def address(i, k, kind):
    assert 0 <= i < 4096 and 0 <= k < 4096
    if kind == 'urgent288':
        return (1 << 62) + (1 << 59) + (1 << 43) + (1 << 39) + (i << 26) + (k << 13)
    if kind in CALM262:
        return (1 << 62) + (1 << 59) + (1 << 42) + (1 << 41) + (i << 26) + (k << 13)
    assert kind in ('fall', 'first') or kind in EXTRA241
    shift = {'fall': 51, 'first': 50, 'same': 44, 'later': 44, 'ordinary': 43}[kind]
    return (1 << 62) + (1 << 59) + (1 << shift) + (i << 26) + (k << 13)

def classify(seen, p, win, now, top, prior, has_play):
    assert 0 <= win <= now <= 1 and 0 <= top <= 1 and (0 <= p < 24)
    if not has_play:
        return dict(first=False, reserved=[], active=False, kind=None)
    win = round(win, 7)
    diff = max([win] + prior) - win
    unsure = top < 0.998
    reserved = []
    if not unsure and win < 0.955 and (diff >= 0.06):
        kind = 'drop' if diff >= 0.1 else '62'
        if (kind, p) not in seen and ('drop', p) not in seen:
            seen.add((kind, p))
            reserved.append(kind)
    if '66' not in seen and win < 0.75 and (unsure or diff < 0.06):
        seen.add('66')
        reserved.append('66')
    if not unsure and p % 3 == 2 and (diff < 0.06) and (win < (0.8 if p < 12 else 0.9)) and (('81', p) not in seen):
        seen.add(('81', p))
        reserved.append('81')
    first = has_play and p % 3 == 2 and (('first', p) not in seen)
    if first:
        seen.add(('first', p))
    fall = p % 3 == 2 and win < 0.955 and unsure and (diff >= 0.06) and ('fall136' not in seen)
    if fall:
        seen.add('fall136')
    kind = 'fall' if fall and ALLOW_FALL else 'first' if first and now < CUT and (not reserved) and (not fall) else None
    if EXTRA241 and win < 0.955 and unsure and (diff >= 0.06):
        if p % 3 != 2:
            if now < 0.98 and 'ordinary' in EXTRA241 and ('ordinary241' not in seen):
                assert kind is None
                seen.add('ordinary241')
                kind = 'ordinary'
        elif fall:
            seen.add(('initial241', p))
        else:
            repeat = 'same' if ('initial241', p) in seen else 'later'
            key = ('extra241', repeat)
            if repeat in EXTRA241 and key not in seen:
                seen.add(key)
                if kind is None and now < 0.9:
                    kind = repeat
    if kind is None and unsure and (now < 0.98) and (diff < 0.06):
        slot = 'boss256' if p % 3 == 2 else 'regular256'
        if slot in CALM262 and slot not in seen:
            seen.add(slot)
            if not reserved:
                kind = slot
    if kind is None and (not reserved) and (p % 3 == 2) and unsure and (now < 0.9) and ('urgent288' not in seen):
        kind = 'urgent288'
        seen.add(kind)
    return dict(first=first, reserved=reserved, active=kind is not None, kind=kind)

def screen(seen, v, t, top, z, rows, k):
    if v['global'][0, 235] != 1 or int(v['counts'][0]) < 2:
        return (None, None)
    p = int(v['place'][0])
    assert z['place'] == p
    names = dict(t.deeds()[0][0])
    if not names:
        raise ValueError('boss screen has no legal move')
    if len(names) == 1:
        return (None, names)
    play = any((x.startswith(('play ', 'discard ')) for x in names.values()))
    prior = [round(float(r['extra']['final']), 7) for r in rows[max(0, k - 3):k]]
    state = classify(seen, p, float(z['final']), float(z['survive']), top, prior, play)
    return (dict(top=top, **state), names)

def budget408(kind):
    return (True, False) if kind in ('fall', 'first') else (False, False)

def compare(d, net, t, i, k, base, names, prob, kind):
    import numpy as np
    tick = time.process_time()
    moves = [base] + sorted((a for a in names if a != base), key=lambda a: (-float(prob[a]), a))
    assert set(moves) == set(names)
    start = address(i, k, kind)

    def draw(ids, off, n):
        assert off + n <= 4096
        vals = np.empty((len(ids), n), 'f8')
        for j in range(0, len(ids), 32):
            group = ids[j:j + 32]
            cap = max(1, 256 // len(group))
            for step in range(0, n, cap):
                take = min(cap, n - step)
                vals[j:j + len(group), step:step + take] = d.paired(net, t, 0, group, start + off + step, take)
        return vals.tolist()
    draw.checkpoint448 = d.commit
    result = resolve47.race(moves, True, 0.75, False, True, set(), short289=(0, 0) if kind == 'urgent288' else (188, 2), adaptive405=budget408(kind), draw=draw)
    return dict(start=start, kind=kind, labels=[names[a] for a in moves], race=result, cpu=time.process_time() - tick)

def validate(report, base, names, i, k, kind):
    assert report['kind'] == kind and report['start'] == address(i, k, kind) and (report['cpu'] >= 0)
    race = report['race']
    moves = race['trace'][0]['ids']
    assert moves[0] == base and set(moves) == set(names) and (report['labels'] == [names[a] for a in moves])
    assert race == resolve47.race(moves, True, 0.75, False, True, set(), short289=(0, 0) if kind == 'urgent288' else (188, 2), adaptive405=budget408(kind), saved=race['trace'])
    return race['pick']

def decide(d, net, t, v, first, i, k, base, z, rows, seen, blocked):
    if v['global'][0, 235] != 1 or int(v['counts'][0]) < 2:
        return (None, base)
    prob = first[0].float().softmax(-1)[0].cpu().numpy()
    gate, names = screen(seen, v, t, float(prob.max()), z, rows, k)
    if gate is None:
        if names is None or base not in names:
            raise ValueError('illegal forced boss move')
        return (None, base)
    q = dict(gate=gate, report=None)
    if gate['active'] and (not blocked):
        q['report'] = compare(d, net, t, i, k, base, names, prob, gate['kind'])
        base = validate(q['report'], base, names, i, k, gate['kind'])
    return (q, base)
