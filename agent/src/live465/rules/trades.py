"""Enumerate legal sale then purchase actions using only scripts for currently visible offers."""

def start(i, k):
    assert 0 <= i < 4096 and 0 <= k < 65536
    return 2 ** 55 + 2 ** 53 + i * 2 ** 26 + k * 1024

def targets(names):
    if 'end_shop' not in names.values():
        return {}
    out = {}
    for a, s in names.items():
        if not s.startswith('swap '):
            continue
        _, joker, then = s.split(' ', 2)
        if then.split()[0] != 'buy' or then in names.values():
            continue
        out.setdefault(then, []).append((int(joker), a))
    return out

def sales(names):
    return [(a, int(line.split()[1])) for a, line in names.items() if line.startswith('sell_joker ')]

def alternatives(t, s, names, i, k):
    import numpy as np
    ts = targets(names)
    if not ts:
        return []
    candidates = [(a, j) for a, j in sales(names) if any((all((j != z for z, _ in taken)) for taken in ts.values()))]
    if not candidates:
        return []
    a = np.repeat(np.asarray([x for x, _ in candidates], dtype='i8'), 2)
    b = start(i, k)
    q, z = t.branch(np.full_like(a, s), a, np.tile(np.arange(b, b + 2, dtype='i8'), len(candidates)), False)
    ds = q.deeds()
    out = []
    for u, (sale, j) in enumerate(candidates):
        ix = [2 * u, 2 * u + 1]
        if any((z['over'][l] or z['fought'][l] for l in ix)):
            continue
        options = [{v for _, v in ds[l][0]} for l in ix]
        for then, taken in ts.items():
            if any((j == slot for slot, _ in taken)):
                continue
            if all((then in x and 'end_shop' in x for x in options)):
                out.append(dict(a=sale, sell=j, buy=then, old=taken[0][1]))
    return out
