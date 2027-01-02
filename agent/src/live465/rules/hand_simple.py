import math

def eligible(view, s, names, base):
    inside, hands, discards = view['global'][s, 235:238]
    if inside != 1 or (hands, discards) not in ((0.5, 0.0), (0.25, 0.25)):
        return False
    verbs = {x.split()[0] for x in names.values()}
    return base in names and len(names) > 1 and ('play' in verbs) and (verbs <= {'play', 'discard'})

def paths(t, s, actions, start, n):
    import numpy as np
    out = []
    for j in range(0, len(actions), max(1, 128 // n)):
        part = actions[j:j + max(1, 128 // n)]
        a = np.repeat(np.array(part, 'i8'), n)
        q, z = t.branch(np.full(len(a), s, 'i8'), a, np.tile(np.arange(start, start + n, dtype='i8'), len(part)), True)
        over = z['over']
        finished = z['fought'] | over
        won = np.where(over, z['won'], z['fought']).astype('i1')
        ix = np.flatnonzero(~finished)
        if len(ix):
            names = q.deeds()
            y = np.full(len(a), -1, 'i8')
            for i in ix:
                y[i] = next((k for k, line in names[i][0] if line.startswith('play ')), -1)
            z = q.step(y)
            v = ix[y[ix] >= 0]
            won[v] = np.where(z['over'][v], z['won'][v], z['fought'][v])
        out.append(won.reshape(len(part), n))
    return np.concatenate(out)

def delta(y):
    a, b = y
    return dict(plus=int((b > a).sum()), minus=int((a > b).sum()), n=len(a), scores=[int(a.sum()), int(b.sum())])

def select(t, s, base, names, start):
    moves = [base] + [a for a in names if a != base]
    v = paths(t, s, moves, start, 8)
    j = int(v.sum(1).argmax())
    note = dict(m=len(moves), before=names[base], screen=[int(v[0].sum()), int(v[j].sum())])
    if j == 0:
        return (base, note)
    alt = moves[j]
    check = delta(paths(t, s, [base, alt], start + 8, 32))
    note.update(after=names[alt], check=check)
    plus, minus = (check['plus'], check['minus'])
    return (alt if plus - minus > math.sqrt(plus + minus) else base, note)
