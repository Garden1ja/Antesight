from . import roles38
'Paired shallow and extended blind values from the same trajectories, with a separate terminal judge.'
import math
import time
import numpy as np
from . import batch_levels31 as bat
from . import levels31 as policy

def copies(engine, net, t, jobs, judge=False, cap=384, second=False):
    out = {}
    for depth, group in bat.groups(jobs, cap):
        if second:
            assert depth in (2, 3) and (not judge)
        near = 2 if second else 1
        seats, acts, deals = bat.pack(group)
        q, z = t.branch(seats, acts, deals, False)
        vals = np.full((2, len(acts)), np.nan)
        count = np.zeros(len(acts), 'i4')
        for _ in range(4096):
            for scores in vals:
                hit = z['over'] & np.isnan(scores)
                scores[hit] = z['won'][hit]
            live = np.flatnonzero(np.isnan(vals[1]))
            if not len(live):
                break
            v = q.observe()
            assert (v['counts'][live] > 0).all()
            if judge:
                y, w = engine.H.ask(net, v, live)
            else:
                count[live] += z['fought'][live]
                score = (count[live] >= near) & np.isnan(vals[0, live]) | (count[live] >= depth)
                y, w = roles38.request(engine, net, v, live, score, count[live] < depth)
                win = w[:, -1].float().cpu().numpy() if w is not None else np.zeros(len(live))
                for scores, stop in zip(vals, (near, depth)):
                    hit = (count[live] >= stop) & np.isnan(scores[live])
                    scores[live[hit]] = win[hit]
            keep = np.isnan(vals[1, live])
            if not keep.any():
                break
            go = live[keep]
            x = np.full(len(acts), -1, 'i8')
            x[go] = y.argmax(-1).cpu().numpy()[keep]
            assert v['offered'][go, x[go]].all()
            z = q.step(x)
            q.past()
        assert np.isfinite(vals).all() and vals.min() >= 0 and (vals.max() <= 1)
        if judge:
            assert np.isin(vals, [0.0, 1.0]).all() and np.array_equal(*vals)
        pos = 0
        for j in group:
            assert j.seat not in out
            out[j.seat] = vals[:, pos:pos + j.size()].reshape(2, len(j.actions), j.n)
            pos += j.size()
        assert pos == len(acts)
    return out
