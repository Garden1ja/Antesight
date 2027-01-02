"""Optional extra Boss decision. Only contemporaneous, visible features; one probe per Boss."""
import math
import statistics
import time
from . import strict41 as rule
from . import rule78

def address(i, k):
    assert 0 <= i < 4096 and 0 <= k < 4096
    return (1 << 62) + (1 << 59) + (1 << 56) + (i << 26) + (k << 10)

def gate(place, w, prior, top, used):
    return place % 3 == 2 and place not in used and (0.998 <= top <= 1) and (0 <= w < (0.8 if place < 12 else 0.9)) and (max([w] + prior[-3:]) - w < 0.06)

def check(r, base, i, k, p, prior, w, used, width):
    assert r['start'] == address(i, k) and r['width'] == width and (width in (16, 24))
    assert r['place'] == p and r['prior'] == prior and (r['w'] == w)
    assert r['base'] == r['raw'] == base and gate(p, w, prior, r['top'], used)
    tr = r['trace']
    cut = rule.validate323(r, 'first') if width == 16 else False
    if width != 16:
        assert len(tr) == 3 and 'stop323' not in r
    left = tr[0][0]
    scores = dict.fromkeys(left, 0.0)
    assert len(left) == len(r['labels']) == len(scores) and 2 <= len(left) <= width and (left[0] == base)
    for (ms, n, d), (size, keep) in zip(tr, [(16, 4), (48, 2), (128, 0)][:len(tr)], strict=True):
        assert ms == left and n == size and (len(d) == len(ms) - 1) and all((abs(v) <= n for v in d))
        if keep:
            for a, z in zip(ms[1:], d):
                scores[a] += z
            left = [base] + sorted(ms[1:], key=lambda a: -scores[a])[:keep]
    if cut:
        assert width == 16 and r['cpu'] >= 0
        used.add(p)
        return base
    mu = max(d) / 128
    assert len(r['last']) == 128 and all((abs(v) <= 1 for v in r['last'])) and (math.fsum(r['last']) == max(d))
    se = statistics.stdev(r['last']) / math.sqrt(128)
    assert math.isclose(se, r['se'], abs_tol=1e-15) and r['mean'] == mu
    pick = ms[1 + d.index(max(d))] if mu > max(1e-05, se) else base
    assert r['pick'] == pick and r['cpu'] >= 0
    used.add(p)
    return pick

def prev(rows, k):
    return [round(float(x['extra']['final']), 7) for x in rows[max(0, k - 3):k]]

def decide(d, net, t, first, i, k, p, base, rows, used, width):
    assert width in (16, 24)
    if p % 3 != 2 or p in used:
        return
    y, w = first
    now = round(float(w[0, -1]), 7)
    prior = prev(rows, k)
    if not gate(p, now, prior, 1, used):
        return
    prob = y.float().softmax(-1)[0].cpu().numpy()
    raw = int(prob.argmax())
    top = float(prob[raw])
    if raw != base or not gate(p, now, prior, top, used):
        return
    names = dict(t.deeds()[0][0])
    if len(names) < 2 or not any((x.startswith(('play ', 'discard ')) for x in names.values())):
        return
    stamp = time.process_time()
    start = address(i, k)
    pool = rule.pool(names, prob, base)
    if width == 24:
        pool = rule78.expand(names, prob, pool)

    def roll(ms, offset, n):
        return d.paired(net, t, 0, ms, start + offset, n).astype(float).tolist()
    r = rule.race323(pool, roll, 'first') if width == 16 else rule78.score(pool, roll)
    r.update(raw=raw, base=base, start=start, place=p, top=top, w=now, prior=prior, width=width, labels=[names[x] for x in pool], cpu=time.process_time() - stamp)
    check(r, base, i, k, p, prior, now, used, width)
    return r
