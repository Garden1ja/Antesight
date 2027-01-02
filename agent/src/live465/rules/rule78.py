"""Select actions from visible legal choices. No simulator state is passed to this module."""
import statistics as st
import math

def expand(names, p, initial):
    out = list(initial)
    cards = [a for a, n in names.items() if n.split()[0] in ('play', 'discard')]
    masks = {a: int(names[a].split()[1]) for a in cards}
    while len(out) < 24:
        more = [a for a in cards if a not in out]
        if not more:
            break

        def key(a):
            dist = min(((masks[a] ^ masks[b]).bit_count() for b in out if b in masks), default=0)
            return (-dist, -float(p[a]), a)
        out.append(min(more, key=key))
    return out

def score(moves, roll):
    assert 2 <= len(moves) == len(set(moves)) <= 24
    trace = []
    running = dict.fromkeys(moves, 0.0)
    left = moves
    for start, n, keep in ((0, 16, 4), (16, 48, 2), (64, 128, 0)):
        tab = roll(left, start, n)
        assert len(tab) == len(left) and all((len(row) == n and all((0 <= p <= 1 for p in row)) for row in tab))
        dif = [[b - a for a, b in zip(tab[0], x)] for x in tab[1:]]
        sums = list(map(math.fsum, dif))
        trace.append([left, n, sums])
        if keep:
            for a, d in zip(left[1:], sums):
                running[a] += d
            left = [moves[0]] + sorted(left[1:], key=lambda a: -running[a])[:keep]
        else:
            j = sums.index(max(sums))
            v = dif[j]
            se = st.stdev(v) / math.sqrt(n)
            mu = sums[j] / n
            return dict(trace=trace, mean=mu, se=se, last=v, pick=left[j + 1] if mu > max(se, 1e-05) else left[0])
