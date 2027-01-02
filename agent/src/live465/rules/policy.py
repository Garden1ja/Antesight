"""One extra turn of public tactical play, followed by verification by our own network."""
import math
import statistics as st

def offset(i, k):
    assert 0 <= i < 4096 and 0 <= k < 65536
    return 2 ** 62 + 2 ** 61 + i * 2 ** 26 + k * 1024

def allowed(h, d, names):
    return (h, d) in ((3, 0), (2, 1)) and len(names) > 1 and ('play' in {x.split()[0] for x in names.values()} <= {'play', 'discard'})

def paths(table, seat, moves, start, n):
    import numpy as np
    width = 128 // n
    parts = []
    for at in range(0, len(moves), width):
        group = moves[at:at + width]
        a = np.repeat(np.asarray(group, 'i8'), n)
        q, z = table.branch(np.full_like(a, seat), a, np.tile(np.arange(start, start + n, dtype='i8'), len(group)), True)
        active = np.ones(len(a), bool)
        score = np.zeros(len(a), 'i1')
        for step in range(3):
            finished = active & (z['over'] | z['fought'])
            score[finished] = np.where(z['over'][finished], z['won'][finished], z['fought'][finished])
            active[finished] = False
            if step == 2 or not active.any():
                break
            choices = q.deeds()
            x = np.full_like(a, -1)
            for i in np.flatnonzero(active):
                x[i] = next((b for b, line in choices[i][0] if line.startswith('play ')), -1)
            active &= x >= 0
            if not active.any():
                break
            z = q.step(x)
            q.past()
        parts.append(score.reshape(len(group), n))
    return np.concatenate(parts)

def decide(t, v, s, base, start, estimate):
    z = tuple(v['global'][s, 235:238])
    if z not in ((1.0, 0.75, 0.0), (1.0, 0.5, 0.25)):
        return
    h, d = (int(4 * z[1]), int(4 * z[2]))
    names = dict(t.deeds()[s][0])
    assert base in names
    if not allowed(h, d, names):
        return
    moves = [base] + [a for a in names if a != base]
    r = dict(base=base, pick=base, h=h, d=d, start=start, old=names[base], place=int(v['place'][s]), offered=len(moves))
    r['base8'] = int(paths(t, s, [base], start, 8).sum())
    if r['base8'] == 8:
        return r
    score = paths(t, s, moves, start, 8).sum(1).tolist()
    assert score[0] == r['base8']
    j = score.index(max(score))
    r.update(moves=moves, score=score)
    if not j:
        return r
    alt = moves[j]
    a, b = paths(t, s, [base, alt], start + 8, 32)
    u, l = (int((b > a).sum()), int((a > b).sum()))
    r.update(alt=alt, new=names[alt], plus=u, minus=l)
    if u - l <= math.sqrt(u + l):
        return r
    a, b = estimate(t, s, [base, alt], start + 64, 64)
    diff = [float(y) - float(x) for x, y in zip(a, b, strict=True)]
    assert len(diff) == 64 and all((-1 <= d <= 1 for d in diff))
    se = st.stdev(diff) / 8
    mean = st.mean(diff)
    r.update(diff=diff, se=se, mean=mean)
    if mean > max(1e-05, se):
        r['pick'] = alt
    return r
