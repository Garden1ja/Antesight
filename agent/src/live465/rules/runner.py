import math

def leader374(hist, left, strict=False):
    assert len(hist) == 2 and 2 <= len(left) <= 3
    u = left[1]
    for ids, n, d in hist:
        assert ids[0] == left[0] and set(left) <= set(ids)
        vals = dict(zip(ids, [0.0] + d, strict=True))
        if any((vals[u] <= vals[v] for v in (ids if strict else left) if u != v)):
            return False
    return True

def cut303(history, seat, first, place, rule):
    assert seat == 0 and len(first) == 2 and (rule in ('agree8', 'agree24', 'either'))
    a, n, x = history[0]
    if float(first[1][0, place]) < 0.999 or int(first[0].argmax(-1)[0]) != a[0]:
        return False
    if len(history) == 1:
        return rule != 'agree24' and max(x) < 0.001 * n
    assert len(history) == 2
    b, k, y = history[1]
    return rule != 'agree8' and max((x[a.index(j) - 1] + v for j, v in zip(b[1:], y, strict=True))) < 0.001 * (n + k)
'Only compare ordinary reranking with a signed, per-deal margin when the light and raw proposal agree.'
W426 = [0.1287015105942604, -0.08472383429123578, -0.3406835349950547, -0.15218030965691817, 0.32889429090473676, -0.18750018936150942, 0.2649959427093489, 0.0, 0.24449822180001798, 0.6097384734705265, -0.025497178007186455, -0.15354438172301468, -0.019018110659071663, 0.029448425663981228, -0.15332690219830963, -0.03346968498974725, -0.11086267385132308]
BIAS426 = -0.6809336648407679

def features(g, inside):
    a = g['mid']
    b = g['light']
    raw = g['raw']
    assert a != b and [q for ids, q, d in g['trace']] == [8, 16, 48]
    diffs = [d[ids.index(a) - 1] for ids, n, d in g['trace']]
    fx = [math.asinh(100 * x / n) for x, n in zip(diffs, [8, 16, 48])]
    return fx + [math.asinh(100 * math.fsum(diffs) / 72), int(raw == b), int(raw == a), int(inside), g['top'], g['w'], g['survive'], len(g['trace'][0][0])] + [z * v for z in [int(inside), int(raw == b)] for v in fx]

def decide426(detail, base, final, survive, names):
    if not detail or detail.get('challenge') is not None or final >= 0.955 or (survive >= 0.999):
        return base
    if base != detail['mid'] or base == detail['light'] or detail['raw'] != detail['light']:
        return base
    if [q for _, q, _ in detail['trace']] != [8, 16, 48]:
        return base
    inside = any((v.startswith(('play ', 'discard ')) for v in names.values()))
    f = features(dict(detail, w=final, survive=survive, top=0.0), inside)
    value = BIAS426 + math.fsum((w * v for w, v in zip(W426, f, strict=True)))
    return detail['light'] if value > 0 else base

def fallback336(detail, base, final, survive, names):
    if not detail or detail.get('challenge') is not None or final >= 0.955 or (survive >= 0.999) or (detail['mid'] != base) or (base == detail['light']) or (detail['raw'] != detail['light']):
        return base
    if any((v.startswith(('play ', 'discard ')) for v in names.values())):
        return decide426(detail, base, final, survive, names)
    trace = detail['trace']
    assert [r[1] for r in trace] in ([8, 16, 48], [8, 16, 24])
    return detail['light'] if math.fsum((ds[ms.index(base) - 1] for ms, n, ds in trace)) < 0 else decide426(detail, base, final, survive, names)
