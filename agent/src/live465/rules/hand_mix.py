import math
from . import hand_simple as h

def paths(t, s, moves, start, n):
    import numpy as np
    chunks = []
    for ix in range(0, len(moves), 128 // n):
        part = moves[ix:ix + 128 // n]
        a = np.repeat(np.array(part, 'i8'), n)
        q, z = t.branch(np.full(len(a), s, 'i8'), a, np.tile(np.arange(start, start + n, dtype='i8'), len(part)), True)
        alive = np.ones(len(a), bool)
        win = np.zeros(len(a), 'i1')
        for step in range(3):
            done = alive & (z['over'] | z['fought'])
            win[done] = np.where(z['over'][done], z['won'][done], z['fought'][done])
            alive[done] = False
            if step == 2 or not alive.any():
                break
            moves2 = q.deeds()
            y = np.full(len(a), -1, 'i8')
            for j in np.flatnonzero(alive):
                y[j] = next((k for k, line in moves2[j][0] if line.startswith('play ')), -1)
            alive &= y >= 0
            if not alive.any():
                break
            z = q.step(y)
            q.past()
        chunks.append(win.reshape(len(part), n))
    return np.concatenate(chunks)

def select(t, s, view, base, start):
    inside, hands, discards = view['global'][s, 235:238]
    if inside != 1 or (hands, discards) not in ((0.5, 0.0), (0.25, 0.25)):
        return
    names = dict(t.deeds()[s][0])
    ops = {k: line.split()[0] for k, line in names.items()}
    assert base in names
    valid = {'play', 'discard', 'use', 'copy'}
    if ops[base] not in valid or 'play' not in ops.values() or (not {'use', 'copy'} & set(ops.values())):
        return
    moves = [base] + [k for k, verb in ops.items() if k != base and verb in valid]
    scores = paths(t, s, moves, start, 8).sum(1).tolist()
    finalists = sorted((j for j in range(1, len(moves)) if scores[j] >= scores[0]), key=lambda j: -scores[j])[:3]
    r = dict(start=start, base=base, before=names[base], moves=moves, screen=scores, hands=int(4 * hands), pick=base)
    if not finalists:
        return r
    short = [base] + [moves[j] for j in finalists]
    q = paths(t, s, short, start + 8, 32)
    checks = [h.delta((q[0], z)) for z in q[1:]]
    r.update(short=short, checks=checks)
    j = max(range(len(checks)), key=lambda j: checks[j]['plus'] - checks[j]['minus'])
    p, b = (checks[j]['plus'], checks[j]['minus'])
    if p - b > math.sqrt(p + b):
        pick = short[j + 1]
        r.update(pick=pick, after=names[pick])
    return r
