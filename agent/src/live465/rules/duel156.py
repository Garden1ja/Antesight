"""A final opening review, only when the ordinary middle search disagrees with the policy."""
import time
import math
from . import opening153

def address(i, k):
    assert (463 <= i < 475 or 479 <= i < 512) and 0 <= k < 4096
    return (1 << 62) + (1 << 59) + (1 << 48 if 483 <= i < 499 else 1 << 46) + (i << 26) + (k << 10)

def gate(place, detail, base, labels, used, blocked):
    return False and place < 6 and (not used) and (not blocked) and (detail is not None) and ('raw' in detail) and (base != detail['raw']) and labels[base].startswith(('play ', 'discard '))

def check(r, i, k, base, names, raw):
    assert r['base'] == base and r['start'] == address(i, k) and (r['raw'] == raw) and (r['cpu'] >= 0)
    assert r['names'] == {str(a): n for a, n in names.items()}
    if r['top'] != raw:
        assert r['trace'] == [] and r['blind_budget'] == 0 and (r['pick'] == base)
        return base
    t = r['trace']
    moves = t[0]['ids']
    assert len(moves) == len(names) == len(set(moves)) and set(moves) == set(names) and (moves[0] == base)

    def scores(row, ids, n, depth):
        assert row['ids'] == ids and row['n'] == n and (row['depth'] == depth)
        assert all((math.isfinite(v) and abs(v) <= 1 for v in row['means']))
        return dict(zip(ids, [0.0] + row['means'], strict=True))
    a = scores(t[0], moves, 16, 1)
    keep = [base] + [j for j in sorted(moves[1:], key=lambda j: -a[j])[:4] if a[j] >= -0.003]
    assert len(t) == 1 + int(len(keep) > 1)
    pick = base
    units = 16 * len(moves)
    if len(t) == 2:
        b = scores(t[1], keep, 64, 2)
        units += 128 * len(keep)
        finals = [base] + sorted(keep[1:], key=lambda j: -b[j])[:2]
        best = max(finals, key=lambda j: a[j] + b[j])
        if (a[best] + b[best]) / 2 > 1e-05:
            pick = best
    assert pick == r['pick'] and units == r['blind_budget']
    return pick

def compare(i, k, base, raw, names, prob, roll):
    tic = time.process_time()
    start = address(i, k)
    top = int(prob.argmax())
    result = dict(pick=base, trace=[], blind_budget=0)
    if top == raw:
        ids = [base] + sorted((x for x in names if x != base), key=lambda x: (-float(prob[x]), x))
        result = opening153.choose(ids, start, roll)
    result.update(base=base, raw=raw, top=top, start=start, names={str(j): v for j, v in names.items()}, cpu=time.process_time() - tic)
    check(result, i, k, base, names, raw)
    return result

def blocked(row):
    return any((row.get(key) for key in ('drop', 'third', 'addon', 'aim', 'early99', 'steady', 'forced'))) or bool((row.get('boss92') or {}).get('report'))

def decide(search, d, net, t, v, first, i, k, row, seen):
    p = row['place']
    base = row['a']
    detail = row.get('detail')
    if p >= 6 or seen or (not detail):
        return
    names = dict(t.deeds()[0][0])
    if not gate(p, detail, base, names, seen, blocked(row)):
        return
    seen.add(p)

    def roll(ids, start, n, depth):
        return search.h.copies(d, net, t, [search.bat.Job(0, ids, start, n, depth)])[0]
    return compare(i, k, base, detail['raw'], names, first[0].float().softmax(-1)[0].cpu().numpy(), roll)
