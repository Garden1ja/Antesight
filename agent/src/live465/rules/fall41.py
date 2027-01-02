"""Review a sharp drop once per blind after other modules have voted. No future inputs."""
import math
import statistics
import time
from . import strict41 as rule

def address(i, k):
    assert 0 <= i < 4096 and 0 <= k < 4096
    return (1 << 62) + (1 << 61) + (1 << 60) + (1 << 58) + (i << 26) + (k << 10)

def check(r, base, place, i, k, used):
    if r is None:
        return base
    assert r['place'] == place and place not in used and (r['base'] == base == r['raw'])
    assert r['start'] == address(i, k) and 0.998 <= r['top'] <= 1 and (r['w'] < 0.955)
    assert rule.gate(r['w'], r['previous'], True, False, len(r['names']))
    tr = r['trace']
    assert len(tr) == 3
    ms = tr[0][0]
    scores = dict.fromkeys(ms, 0.0)
    assert 2 <= len(ms) == len(scores) == len(r['names']) <= 16 and ms[0] == base
    for (left, n, diff), (size, keep) in zip(tr, [(16, 4), (48, 2), (128, 0)], strict=True):
        assert left == ms and n == size and (len(diff) == len(ms) - 1) and all((abs(x) <= size for x in diff))
        if keep:
            for a, y in zip(ms[1:], diff, strict=True):
                scores[a] += y
            ms = [base] + sorted(ms[1:], key=lambda a: -scores[a])[:keep]
    best = ms[1 + diff.index(max(diff))]
    assert len(r['last']) == 128 and all((abs(x) <= 1 for x in r['last'])) and (math.fsum(r['last']) == max(diff))
    mu = max(diff) / 128
    se = statistics.stdev(r['last']) / math.sqrt(128)
    assert r['mean'] == mu and math.isclose(r['se'], se, abs_tol=1e-15)
    assert r['pick'] == (best if mu > max(1e-05, se) else base)
    used.add(place)
    return r['pick']

def decide(d, net, t, first, i, k, place, base, rows, used):
    if not rows or place in used:
        return
    y, w = first
    now = round(float(w[0, -1]), 7)
    prev = [round(float(row['extra']['final']), 7) for row in rows[-3:]]
    if not rule.gate(now, prev, True, False, 2):
        return
    prob = y.float().softmax(-1)[0].cpu().numpy()
    raw = int(prob.argmax())
    if raw != base or float(prob[raw]) < 0.998:
        return
    names = dict(t.deeds()[0][0])
    inside = any((x.startswith(('play ', 'discard ')) for x in names.values()))
    if not rule.gate(now, prev, inside, False, len(names)):
        return
    assert base in names
    stamp = time.process_time()
    start = address(i, k)
    moves = rule.pool(names, prob, base)

    def roll(ms, off, n):
        return d.paired(net, t, 0, ms, start + off, n).astype(float).tolist()
    r = rule.race(moves, roll)
    r.update(raw=raw, base=base, start=start, place=place, top=float(prob[raw]), w=now, previous=prev, names=[names[a] for a in moves], cpu=time.process_time() - stamp)
    check(r, base, place, i, k, used)
    return r
