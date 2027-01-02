from . import hand_simple as h
from . import hand_item as u
from . import hand_mix as mixed

def choose(t, v, s, base, start):
    inside, hands, discards = v['global'][s, 235:238]
    if inside != 1 or (hands, discards) not in ((0.5, 0.0), (0.25, 0.25), (0.25, 0.0)):
        return
    names = dict(t.deeds()[s][0])
    assert base in names
    if hands == 0.25 and discards == 0:
        info = u.proposal(t, s, base, names, start)
        if info is None:
            return
        pick = info['pick']
        kind = 'use'
    elif h.eligible(v, s, names, base):
        kind = 'two'
        if h.paths(t, s, [base], start, 8).all():
            pick = base
            info = dict(skipped=True)
        else:
            pick, info = h.select(t, s, base, names, start)
    else:
        return
    return dict(kind=kind, pick=pick, base=base, before=names[base], after=names[pick], info=info, start=start)

def propose(t, s, v, a, start):
    inside, hands, discards = v['global'][s, 235:238]
    if inside != 1 or (hands, discards) not in ((0.5, 0.0), (0.25, 0.25)):
        return
    ops = {k: line.split()[0] for k, line in t.deeds()[s][0]}
    if ops[a] not in ('play', 'use', 'copy', 'discard') or 'play' not in ops.values() or (not {'use', 'copy'} & set(ops.values())):
        return
    if mixed.paths(t, s, [a], start, 8).all():
        return dict(pick=a, skipped=True)
    return mixed.select(t, s, v, a, start)
