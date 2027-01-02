"""Gate receives historical estimates and the current public decision only."""
import math
import statistics as st

def gate(w, previous, inside, unsure, offers):
    return bool(offers > 1 and inside and (not unsure) and (w < 0.955) and previous and (max(previous[-3:]) - w >= 0.1))

def pool(names, p, base):
    order = sorted(names, key=lambda a: (-float(p[a]), a))

    def verb(a):
        return names[a].split()[0]

    def mask(a):
        return int(names[a].split()[1])

    def card(a):
        return verb(a) in ('play', 'discard')
    out = [base]
    seen = {verb(base)}
    for a in order:
        if len(out) >= 8:
            break
        if verb(a) not in seen:
            seen.add(verb(a))
            out.append(a)
    for a in order:
        if len(out) >= 10:
            break
        if a not in out:
            out.append(a)
    while len(out) < 16:
        z = [a for a in order if a not in out and card(a)]
        if not z:
            break

        def dist(a):
            return min([(mask(a) ^ mask(b)).bit_count() for b in out if card(b)] or [0])
        out.append(max(z, key=dist))
    return out

def race(moves, roll):
    assert 2 <= len(moves) <= 16 and len(set(moves)) == len(moves)
    left = moves
    scores = dict.fromkeys(moves, 0.0)
    trace = []
    for off, n, keep in [(0, 16, 4), (16, 48, 2), (64, 128, 0)]:
        vals = roll(left, off, n)
        assert len(vals) == len(left) and all((len(v) == n and all((0 <= u <= 1 for u in v)) for v in vals))
        dif = [[x - y for x, y in zip(v, vals[0], strict=True)] for v in vals[1:]]
        sums = [math.fsum(d) for d in dif]
        trace.append([left, n, sums])
        if keep:
            for a, delta in zip(left[1:], sums, strict=True):
                scores[a] += delta
            left = [moves[0]] + sorted(left[1:], key=lambda a: -scores[a])[:keep]
        else:
            j = sums.index(max(sums))
            v = dif[j]
            se = st.stdev(v) / math.sqrt(n)
            mean = sums[j] / n
            return dict(trace=trace, mean=mean, se=se, last=v, loose=left[j + 1] if mean > 1e-05 else left[0], pick=left[j + 1] if mean > max(1e-05, se) else left[0])

def stop323(trace, mode):
    assert mode in ('first', 'two')
    return len(trace) == (1 if mode == 'first' else 2) and all((max(v) <= 0 for _, _, v in trace))

def validate323(record, mode):
    trace = record['trace']
    stop_at = 1 if mode == 'first' else 2
    assert len(trace) in (3, stop_at)
    end = stop323(trace[:stop_at], mode)
    assert end == (len(trace) < 3) == ('stop323' in record)
    if end:
        assert record.get('stop323') == mode and record['pick'] == trace[0][0][0]
        assert not set(record).intersection({'mean', 'se', 'last', 'loose'})
    return end

def race323(moves, roll, mode):
    assert 2 <= len(moves) <= 16 and len(set(moves)) == len(moves)
    left = moves
    scores = dict.fromkeys(moves, 0.0)
    trace = []
    for off, n, keep in [(0, 16, 4), (16, 48, 2), (64, 128, 0)]:
        vals = roll(left, off, n)
        assert len(vals) == len(left) and all((len(v) == n and all((0 <= u <= 1 for u in v)) for v in vals))
        dif = [[x - y for x, y in zip(v, vals[0], strict=True)] for v in vals[1:]]
        sums = [math.fsum(d) for d in dif]
        trace.append([left, n, sums])
        if keep and stop323(trace, mode):
            return dict(trace=trace, stop323=mode, pick=moves[0])
        if keep:
            for a, delta in zip(left[1:], sums, strict=True):
                scores[a] += delta
            left = [moves[0]] + sorted(left[1:], key=lambda a: -scores[a])[:keep]
        else:
            j = sums.index(max(sums))
            v = dif[j]
            se = st.stdev(v) / math.sqrt(n)
            mean = sums[j] / n
            return dict(trace=trace, mean=mean, se=se, last=v, loose=left[j + 1] if mean > 1e-05 else left[0], pick=left[j + 1] if mean > max(1e-05, se) else left[0])
