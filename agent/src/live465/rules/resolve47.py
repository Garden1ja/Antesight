"""Paired, cumulative N8-style settlement at a wide decision. Terminal rewards do not enter the caller."""
import math
import statistics
import time

def design(hand, w, heavy):
    danger = w < (0.985 if hand else 0.955)
    if hand:
        stages = [(16, 24), (32, 8), (128, 3), (192, 2)] if danger else [(32, 6), (64, 3), (192, 2)]
    else:
        stages = [(64, 4), (128, 2), (192, 2)] if danger else [(32, 4), (64, 2), (192, 2)]
    extra = [384, 768, 1536] if danger else [384, 768]
    div = 1 if heavy else 4
    return ([(n // div, k) for n, k in stages], [n // div for n in extra], 18 if danger else 100)

def start(i, k):
    assert 0 <= i < 512 and 0 <= k < 4096
    return (1 << 62) + (1 << 61) + (1 << 60) + (1 << 53) + (i << 26) + (k << 12)

def se(values):
    m = math.fsum(values) / len(values)
    return math.sqrt(math.fsum(((x - m) ** 2 for x in values)) / (len(values) * (len(values) - 1)))
'Optional conservative continuation rule for the wide Boss race.'

def stop289(trace, start, blocks):
    if not start:
        return False
    assert start in (92, 188) and blocks in (2, 3)
    if trace[-1]['off'] + trace[-1]['n'] < start:
        return False
    assert len(trace) > blocks

    def totals(row):
        return {a: x * (row['off'] + row['n']) for a, x in zip(row['ids'][1:], row['means'], strict=True)}
    prev = totals(trace[-blocks - 1])
    for row in trace[-blocks:]:
        cur = totals(row)
        assert cur and cur.keys() <= prev.keys()
        if any((s > prev[a] + 1e-12 for a, s in cur.items())):
            return False
        prev = cur
    return max(prev.values()) <= 0

def race(moves, hand, w, heavy, ties, sales, draw=None, saved=None, short289=(0, 0), adaptive405=(False, False)):
    assert len(moves) >= 2 and len(moves) == len(set(moves)) and ((draw is None) != (saved is None))
    steps, more, kappa = design(hand, w, heavy)
    if any(adaptive405):
        assert hand and (not heavy) and (w == 0.75) and ties and (not sales) and (short289 == (188, 2))
        if adaptive405[1]:
            more = more + [768]

    def split405():
        old = trace[-2]
        last = trace[-1]
        assert old['off'] + old['n'] == last['off']
        early = old['means'][old['ids'].index(best) - 1]
        late = (mean[best] * offset - early * last['off']) / last['n']
        return (early > 1e-12) != (late > 1e-12)
    base = moves[0]
    left = moves[1:]
    trace = []
    own = []
    scores = {a: [] for a in left}
    branches = 0
    offset = 0

    def done(pick, why, best):
        if saved is not None:
            assert len(trace) == len(saved)
        return dict(algorithm='settle47', base=base, pick=pick, final=trace[-1]['ids'], trace=trace, reason=why, branches=branches, blind_budget=branches, top=best, extra=max(0, len(trace) - len(steps)), samples=offset)

    def close(gap, err):
        return abs(gap) < 2 * err and err > 0.0005
    for j, (n, keep) in enumerate(steps + [(z, 2) for z in more]):
        ids = [base, *left]
        assert offset + n <= 4096
        if draw is not None:
            vals = draw(ids, offset, n)
            assert len(vals) == len(ids) and all((len(row) == n and all((0 <= s <= 1 for s in row)) for row in vals))
            own.extend(vals[0])
            v0 = math.fsum(own) / len(own)
            for a, row in zip(left, vals[1:], strict=True):
                scores[a].extend((u - v for u, v in zip(row, vals[0], strict=True)))
            mean = {a: math.fsum(scores[a]) / len(own) for a in left}
            error = {a: se(scores[a]) for a in left}
        else:
            row = saved[j]
            v0 = row['v0']
            assert (ids, n, offset) == (row['ids'], row['n'], row['off']) and 0 <= v0 <= 1
            mean = dict(zip(left, row['means'], strict=True))
            error = dict(zip(left, row['errors'], strict=True))
            assert all((abs(mean[a]) <= 1 and 0 <= error[a] <= 1 for a in left))
        fee = 0.04 * v0 * (1 - v0)
        worth = {a: mean[a] - kappa * error[a] ** 2 - (fee if a in sales else 0.0) for a in left}
        final = j + 1 >= len(steps)
        order = sorted(left, key=(worth if final else mean).get, reverse=True)
        best = order[0]
        entry = dict(ids=ids, n=n, depth=1, off=offset, means=list(mean.values()), errors=list(error.values()), v0=v0)
        trace.append(entry)
        offset += n
        branches += n * len(ids)
        if not final:
            left = [a for a in order[:keep] if mean[a] + error[a] > 0 or (ties and j == 0 and (mean[a] == 0))]
            if not left:
                return done(base, 'screen', best)
            continue
        pick = best if worth[best] > (1e-05 if hand else 0.0) else base
        if draw is not None and hand and getattr(draw, 'checkpoint448', None):
            draw.checkpoint448('boss_round', pick)
        rivals = []
        pair = []
        if pick != base:
            for u, a in enumerate(order[1:keep]):
                if draw is not None:
                    gap = [x - y for x, y in zip(scores[best], scores[a], strict=True)]
                    diff = math.fsum(gap) / len(gap)
                    err = se(gap)
                else:
                    diff, err = row['pair'][u]
                    assert math.isclose(diff, mean[best] - mean[a], abs_tol=1e-12) and 0 <= err <= 2
                pair.append([diff, err])
                if close(diff, err):
                    rivals.append(a)
        entry['pair'] = pair
        if j + 1 == len(steps) + len(more) or not (rivals or close(mean[best], error[best])):
            return done(pick, 'extra' if j + 1 > len(steps) else 'decided', best)
        if offset != 764 and pick == base and stop289(trace, *short289):
            return done(base, 'hold289', best)
        if (offset == 380 and adaptive405[0] or (offset == 764 and adaptive405[1])) and (not split405()):
            return done(pick, 'agree405', best)
        left = [best, *rivals[:1]]
    raise AssertionError('no decision')
