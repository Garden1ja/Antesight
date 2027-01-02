"""Conservative immediate blind check. This module never sees tape or game outcomes."""
import math
import numpy as np

def offset(i, k):
    assert 0 <= i < 4096 and 0 <= k < 65536
    return 2 ** 62 + 2 ** 53 + i * 2 ** 26 + k * 1024

def classify(z):
    return np.where(z['over'], z['won'].astype('i1'), np.where(z['fought'], 1, -1)).astype('i1')

def simulate(t, s, moves, start, n):
    assert 1 <= n <= 128
    out = []
    width = 128 // n
    for j in range(0, len(moves), width):
        ids = moves[j:j + width]
        a = np.repeat(np.array(ids, 'i8'), n)
        q, z = t.branch(np.full(len(a), s, 'i8'), a, np.tile(np.arange(start, start + n, dtype='i8'), len(ids)), True)
        out.append(classify(z).reshape(len(ids), n))
        del q
    return np.concatenate(out)

def bound(x):
    return (x[1:] == 1).astype('i1') - (x[:1] != 0).astype('i1')

def decide(t, v, s, base, start):
    if tuple(v['global'][s, 235:238]) != (1.0, 0.25, 0.0):
        return
    options = dict(t.deeds()[s][0])
    if len(options) < 2 or not all((z.startswith('play ') for z in options.values())):
        return
    assert base in options
    r = dict(base=base, pick=base, start=start, offered=len(options), old=options[base], place=int(v['place'][s]))
    r['lost8'] = int((simulate(t, s, [base], start, 8) == 0).sum())
    if not r['lost8']:
        return r
    ids = [base] + sorted(set(options) - {base})
    x = simulate(t, s, ids, start + 8, 32)
    lead = bound(x).sum(1)
    best = int(lead.argmax())
    r.update(best32=int(lead[best]), uncertain32=int((x == -1).sum()))
    if r['best32'] <= 0:
        return r
    alt = ids[1 + best]
    a = simulate(t, s, [base, alt], start + 64, 128)
    d = bound(a)[0]
    mu = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(128))
    r.update(alt=alt, new=options[alt], plus=int((d == 1).sum()), minus=int((d == -1).sum()), unresolved=int((a == -1).sum()), mean=mu, se=se)
    if mu > max(1e-05, 1.5 * se):
        r['pick'] = alt
    return r
