"""Local choice functions only. No archived games or terminal evaluation."""
import math
import statistics as st
import time
import numpy as np

def rescue(paired, net, t, s, base, m, d, order, start):
    ties = {j for j, v in zip(m[1:], d) if v == 0}
    info = dict(ties=len(ties), leader=bool(max(d) > 0), extra=0.0, pick=base)
    if not ties or info['leader']:
        return info
    u = time.process_time()
    a = [base] + [j for j in order if j in ties][:3]
    v = paired(net, t, s, a, start, 64).astype(float)
    j = int(v.mean(1).argmax())
    diff = v[j] - v[0]
    se = diff.std(ddof=1) / 8
    info.update(ids=a, sums=v.sum(1).tolist())
    if 0 < diff.mean() <= 1.5 * se and (diff >= 0).all():
        b = np.concatenate([paired(net, t, s, [base, a[j]], start + 64 + l, 64) for l in range(0, 256, 64)], axis=1).astype(float)
        diff = b[1] - b[0]
        se = diff.std(ddof=1) / 16
        info['fresh'] = b.sum(1).tolist()
    info.update(se=float(se), delta=float(diff.mean()), extra=time.process_time() - u)
    if diff.mean() > max(1e-05, 1.5 * se):
        info['pick'] = a[j]
    return info
VERBS = {'buy', 'buy_use', 'open', 'swap', 'redeem', 'reroll'}

def pool(names, prob, base):
    order = sorted([i for i, x in names.items() if x.split()[0] in VERBS], key=lambda i: (-float(prob[i]), i))
    keep = [base]
    seen = set()
    for i in order:
        verb = names[i].split()[0]
        if verb not in seen:
            keep.append(i)
            seen.add(verb)
    return list(dict.fromkeys(keep + order))[:10]

def compare(moves, start, evals):
    trace = []
    left = moves.copy()
    for off, n, keep in ((0, 12, 3), (16, 32, 1), (64, 96, 0)):
        a = evals(left, start + off, n).astype(float)
        assert a.shape == (len(left), n) and np.isfinite(a).all() and (a.min() >= 0) and (a.max() <= 1)
        diff = a[1:] - a[0]
        mu = diff.mean(1).tolist()
        trace.append([left, n, mu])
        if keep:
            left = [moves[0]] + [left[i + 1] for i in sorted(range(len(mu)), key=lambda i: -mu[i])[:keep]]
        else:
            assert len(left) == 2
            se = st.stdev(diff[0].tolist()) / math.sqrt(n)
            return dict(trace=trace, se=se, pick=left[int(mu[0] > max(1e-05, se))])
