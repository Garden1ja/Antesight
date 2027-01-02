"""One optional medium review in the new .06-.10 interval. Large drops keep their original review."""
import time
import math
import statistics
from . import strict41 as rule

def address(i, k):
    assert 0 <= i < 4096 and 0 <= k < 4096
    return (1 << 62) + (1 << 59) + (1 << 54) + (i << 26) + (k << 10)

def gate(p, w, prior, top, seen):
    if p in seen or not prior or w >= 0.955 or (top < 0.998):
        return
    drop = max(prior[-3:]) - w
    if drop < 0.06:
        return
    seen.add(p)
    return 'regular' if drop >= 0.1 else 'earlier'

def previous(rows, k):
    return [round(float(x['extra']['final']), 7) for x in rows[max(0, k - 3):k]]

def validate(q, base, i, k, names):
    assert q['base'] == base and q['start'] == address(i, k) and (q['cpu'] >= 0)
    hist = q['trace']
    cut = rule.validate323(q, 'first')
    left = hist[0][0]
    totals = dict.fromkeys(left, 0.0)
    assert 2 <= len(left) == len(totals) <= 16 and left[0] == base
    assert q['names'] == [names[a] for a in left]
    for (ms, n, diff), (size, keep) in zip(hist, [(16, 4), (48, 2), (128, 0)][:len(hist)], strict=True):
        assert ms == left and n == size and (len(ms) == 1 + len(diff))
        assert all((abs(x) <= n for x in diff))
        if keep:
            for a, x in zip(ms[1:], diff, strict=True):
                totals[a] += x
            left = [base] + sorted(ms[1:], key=lambda a: -totals[a])[:keep]
    if cut:
        return base
    a = left[1 + diff.index(max(diff))]
    v = q['last']
    assert len(v) == 128 and all((abs(x) <= 1 for x in v))
    assert math.fsum(v) == max(diff) and q['mean'] == max(diff) / 128
    se = statistics.stdev(v) / math.sqrt(128)
    assert math.isclose(q['se'], se, abs_tol=1e-15)
    assert q['loose'] == (a if q['mean'] > 1e-05 else base)
    want = a if q['mean'] > max(1e-05, se) else base
    assert want == q['pick']
    return want

def decide(d, net, t, v, first, i, k, base, z, rows, seen, blocked):
    p = int(v['place'][0])
    w = round(float(z['final']), 7)
    if p in seen or not k or w >= 0.955 or (v['global'][0, 235] != 1) or (int(v['counts'][0]) < 2):
        return (None, base)
    prior = previous(rows, k)
    if max(prior) - w < 0.06:
        return (None, base)
    prob = first[0].float().softmax(-1)[0].cpu().numpy()
    raw = int(prob.argmax())
    top = float(prob[raw])
    if top < 0.998:
        return (None, base)
    names = dict(t.deeds()[0][0])
    if len(names) < 2 or not any((s.startswith(('play ', 'discard ')) for s in names.values())):
        return (None, base)
    kind = gate(p, w, prior, top, seen)
    assert kind
    event = dict(kind=kind, raw=raw, top=top, report=None)
    if kind == 'regular' or blocked or raw != base:
        return (event, base)
    tic = time.process_time()
    start = address(i, k)
    pool = rule.pool(names, prob, base)

    def roll(ms, off, n):
        return d.paired(net, t, 0, ms, start + off, n).astype(float).tolist()
    q = rule.race323(pool, roll, 'first')
    q.update(base=base, start=start, cpu=time.process_time() - tic, names=[names[j] for j in pool])
    event['report'] = q
    return (event, validate(q, base, i, k, names))
