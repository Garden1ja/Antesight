"""Newly affordable buy, buy-and-use and pack picks. Only inspect resampled public decisions."""

def where(names):
    if 'end_shop' in names.values():
        return 'shop'
    if 'skip_pack' in names.values():
        return 'pack'

def family(label):
    word = label.split()[0]
    if word in ('buy', 'buy_use'):
        return 'shop'
    if word == 'pick':
        return 'pack'

def second(names, label):
    if not label or not family(label) or where(names) != family(label):
        return None
    return next((a for a, s in names.items() if s == label), None)

def number(i, k):
    assert 0 <= i < 4096 and 0 <= k < 4096
    return (1 << 62) + (1 << 61) + (1 << 60) + (1 << 55) + (i << 26) + (k << 10)

def candidates(names, post, ids):
    area = where(names)
    assert area and len(ids) == 2
    if any((where(post[i]) != area for i in ids)):
        return []
    present = set(names.values())
    after = set(post[ids[0]].values()) & set(post[ids[1]].values())
    return sorted((s for s in after - present if family(s) == area))

def offers(t, names, i, k, log, ask=None):
    import numpy as np
    area = where(names)
    sales = [(a, int(s.split()[1])) for a, s in names.items() if s.startswith('sell_joker ')]
    if not area or not sales:
        return []
    acts = np.repeat(np.array([a for a, j in sales], dtype='i8'), 2)
    start = number(i, k)
    q, z = t.branch(np.zeros_like(acts), acts, np.tile(np.arange(start, start + 2, dtype='i8'), len(sales)), False)
    log['legal_probes'] += len(acts)
    post = [dict(d[0]) for d in q.deeds()]
    proposals = []
    for j, (a, sell) in enumerate(sales):
        ids = (2 * j, 2 * j + 1)
        if any((z['over'][b] or z['fought'][b] for b in ids)):
            continue
        for buy in candidates(names, post, ids):
            if f'swap {sell} {buy}' in names.values():
                continue
            proposals.append((a, sell, buy, ids))
    if not proposals:
        return []
    ix = sorted({b for *_, ids in proposals for b in ids})
    prob = None
    if ask is not None:
        v = q.observe()
        y, _ = ask(v, np.asarray(ix, 'i8'))
        prob = y.float().softmax(-1).cpu().numpy()
        assert len(prob) == len(ix) and np.isfinite(prob).all()
        log['sale_scored'] = log.get('sale_scored', 0) + len(ix)
    out = []
    for a, sell, buy, ids in proposals:
        picks = [second(post[b], buy) for b in ids]
        assert None not in picks
        if prob is None:
            weight = 0.0
        else:
            assert all((v['offered'][b, r] for b, r in zip(ids, picks, strict=True)))
            weight = sum((float(prob[ix.index(b), r]) for b, r in zip(ids, picks, strict=True))) / 2
        out.append(dict(a=a, sell=sell, buy=buy, prob=weight))
    log['sale_found'] = log.get('sale_found', 0) + len(out)
    return sorted(out, key=lambda x: (-x['prob'], x['a'], x['buy']))

def old_pairs(names):
    ts = {}
    if where(names) == 'shop':
        for s in names.values():
            if not s.startswith('swap '):
                continue
            _, j, then = s.split(' ', 2)
            if then.startswith('buy ') and then not in names.values():
                ts.setdefault(then, set()).add(int(j))
    return {(a, then) for a, s in names.items() if s.startswith('sell_joker ') for then, slots in ts.items() if int(s.split()[1]) not in slots}

def rules(names, props):
    seen = old_pairs(names)
    return [r for r in props if (r['a'], r['buy']) not in seen]
