"""Use the original blind table for proposals and short screening, then independently roll out the finalists."""

def describe(play, mask):
    return ('play ' if play else 'discard ') + str(mask)

def extend(t, base, names, lines, start, heavy, flags=()):
    anchor = base
    if not names[base].startswith(('play ', 'discard ')):
        if 'after' not in flags or not names[base].startswith(('use ', 'copy ')):
            return (lines, None)
        anchor = next((a for a, label in names.items() if label.startswith(('play ', 'discard '))), None)
        if anchor is None:
            return (lines, None)
    rows = t.blind_plan(0, anchor, start, heavy)
    if not rows:
        return (lines, None)
    old = {s: a for a, s in names.items()}
    pair = []
    proposed = []
    chance = {}
    for want in (True, False):
        if not any((s.startswith('play ' if want else 'discard ') for s in old)):
            continue
        best = [r for r in rows if r[0] == want][:3]
        for play, mask, value, p, w in best:
            name = describe(play, mask)
            if name not in old:
                pair.append((play, mask))
            proposed.append(name)
    more = dict(t.plan_slots(0, pair)) if pair else {}
    assert list(more.values()) == [describe(b, u) for b, u in pair]
    assert not set(more).intersection(names)
    names.update(more)
    old.update({s: a for a, s in more.items()})
    records = []
    for play, mask, value, p, w in rows:
        name = describe(play, mask)
        if name in old:
            a = old[name]
            chance[a] = max(0.0, min(1.0, p))
            records.append([a, value, p, w])
    if anchor not in chance:
        raise ValueError('original play absent from plan')
    lines = list(dict.fromkeys([lines[0]] + [(old[s], None) for s in proposed] + lines[1:]))
    return (lines, dict(seed=start, large=heavy, best=float(rows[0][3]), mix='mix' in flags, moves=pair, slots=list(more), labels=list(more.values()), rows=len(rows), evaluated=records, stages=0))

def restore(t, plan):
    extra = dict(t.plan_slots(0, [tuple(x) for x in plan['moves']]))
    assert list(extra) == plan['slots'] and list(extra.values()) == plan['labels']
    return extra

def screen(values, lines, plan):
    import numpy as np
    chances = {a: max(0.0, min(1.0, p)) for a, v, p, w in plan['evaluated']}
    known = np.array([a in chances for a, b in lines])
    if not known.any():
        return values
    plan['stages'] += 1
    chance = np.array([chances.get(a, 0.0) for a, b in lines])[:, None]
    wins = values > 0
    if plan.get('mix'):
        from .tactics36 import soften
        chance = soften(chance, wins, known, plan)
    if not wins.any():
        return np.where(known[:, None], chance * 0.9, values)
    n = wins.sum(1)
    avg = values[wins].mean()
    per_deal = np.zeros(values.shape[1])
    for _ in range(4):
        per_action = np.where(wins, values - avg - per_deal, 0).sum(1) / np.maximum(1, n)
        per_deal = np.where(wins, values - avg - per_action[:, None], 0).sum(0) / np.maximum(1, wins.sum(0))
    complete = np.clip(np.where(wins, values, avg + per_deal + (n / (n + 16) * per_action)[:, None]), 0.0, 1.0)
    return np.where(known[:, None], chance * complete, values)
