"""Rebuild per consumable, discount modelled losses, and repair bad continuations."""
import time
import math

def rebuild(t, names, lines, table, heavy):
    import numpy as np
    before = time.process_time()
    first = table['seed'] + 128
    report = table['after_use'] = dict(start=first, branches=0, fits=0, estimates=[], skipped=0)
    if table['best'] >= 0.997:
        report['skip'] = 'safe'
        return
    ids = list(dict.fromkeys((a for a, b in lines if not b and names[a].startswith(('use ', 'copy ')))))
    ids = ids[:8 if heavy else 4]
    if not ids:
        return
    moves = np.repeat(np.array(ids, 'i8'), 2)
    q, z = t.branch(np.zeros_like(moves), moves, np.tile(np.array([first, first + 1], 'i8'), len(ids)), False)
    report['branches'] = len(moves)
    actions = q.deeds()
    for j, a in enumerate(ids):
        pair = []
        for w in range(2):
            seat = 2 * j + w
            if z['over'][seat]:
                pair.append(float(z['won'][seat]))
                continue
            if z['fought'][seat]:
                pair.append(1.0)
                continue
            anchor = next((i for i, s in actions[seat][0] if s.startswith(('play ', 'discard '))), None)
            if anchor is None:
                break
            report['fits'] += 1
            rows = q.blind_plan(seat, anchor, first + 32 + w * 4, heavy)
            if not rows:
                break
            p = float(rows[0][3])
            assert math.isfinite(p) and 0 <= p <= 1
            pair.append(p)
        if len(pair) == 2:
            value = sum(pair) * 0.5
            report['estimates'].append([a, pair])
            table['evaluated'].append([a, value, value, 2])
        else:
            report['skipped'] += 1
    report['cpu'] = time.process_time() - before

def soften(chance, wins, known, plan):
    import numpy as np
    size = wins.shape[1]
    observed = 1.0 - wins.mean(axis=1, keepdims=True)
    lost = 1.0 - chance
    ratio = min(1.0, (size * float(observed[known].mean()) + 16.0) / (size * float(lost[known].mean()) + 16.0))
    plan.setdefault('adjustments', []).append([size, ratio])
    return np.clip(1.0 - 0.75 * ratio * lost - 0.25 * observed, 0.0, 1.0)

def mend(q, v, go, a, count, step, deals, size, offset, log, heavy):
    """For the same prefix of paired worlds per action, improve the next hand on a fresh table."""
    chosen = {}
    if step >= (2 if heavy else 1) or offset >= (8 if heavy else 3):
        return chosen
    start = time.process_time()
    stats = log.setdefault('mend', dict(tried=0, known=0, changed=0, extra=0, cpu=0.0))
    names = q.deeds()
    for ix in go:
        s = int(ix)
        if offset + s % size >= (8 if heavy else 3) or count[s] != 0 or v['global'][s, 235] != 1:
            continue
        labels = dict(names[s][0])
        old = labels[int(a[s])]
        if not old.startswith(('play ', 'discard ')):
            continue
        stats['tried'] += 1
        seed = (1 << 60) + (int(deals[s]) << 2) + step * 2
        rows = q.blind_plan(s, int(a[s]), seed, False)
        if not rows:
            continue
        stats['known'] += 1

        def name(play, mask, *_):
            return ('play ' if play else 'discard ') + str(mask)
        own = next((float(r[3]) for r in rows if name(*r) == old))
        best = max((float(r[3]) for r in rows[:6]))
        if best - own <= (0.002 if best >= 0.997 else 0.005):
            continue
        winner = rows[0]
        target = name(*winner)
        if winner[3] <= own + 0.002:
            continue
        new = next((k for k, x in labels.items() if x == target), None)
        if new is None:
            if not any((x.split()[0] == target.split()[0] for x in labels.values())):
                continue
            slots = q.plan_slots(s, [(winner[0], winner[1])])
            assert len(slots) == 1 and slots[0][1] == target and (slots[0][0] >= v['offered'].shape[1])
            new = slots[0][0]
            chosen[s] = new
            stats['extra'] += 1
        a[s] = new
        stats['changed'] += 1
    stats['cpu'] += time.process_time() - start
    return chosen
