import math
from . import hand_simple as h

def proposal(table, s, base, names, start):
    moves = [base] + [k for k, line in names.items() if k != base and line.split()[0] in ('use', 'copy', 'play')]
    if len(moves) < 2 or names[base].split()[0] not in ('play', 'use', 'copy'):
        return None
    if not any((x.split()[0] in ('use', 'copy') for x in names.values())):
        return None
    before = h.paths(table, s, [base], start, 8)[0]
    r = dict(old=names[base], m=len(moves), screen=int(before.sum()), base=base, pick=base)
    if r['screen'] == 8:
        return r
    v = h.paths(table, s, moves[1:], start, 8)
    j = int(v.sum(1).argmax())
    r['best'] = int(v[j].sum())
    if r['best'] <= r['screen']:
        return r
    alt = moves[j + 1]
    a, b = h.paths(table, s, [base, alt], start + 8, 32)
    check = h.delta([a, b])
    r.update(alt=names[alt], check=check)
    if check['plus'] - check['minus'] > math.sqrt(check['plus'] + check['minus']):
        r.update(pick=alt)
    return r
