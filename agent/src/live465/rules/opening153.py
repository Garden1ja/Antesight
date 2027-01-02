"""Small opening candidate for development. Higher scores are better. Keep the incumbent on a tie."""
import math

def choose(moves, start, roll):
    ids = list(moves)
    assert len(ids) >= 2 and len(ids) == len(set(ids))
    base = ids[0]
    trace = []
    units = 0

    def run(actions, off, n, depth):
        nonlocal units
        deltas = []
        for i in range(0, len(actions), 384 // n):
            group = actions[i:i + 384 // n]
            scores = roll(group, start + off, n, depth)
            assert scores.shape == (2, len(group), n) and scores.min() >= 0 and (scores.max() <= 1)
            if depth == 1:
                assert (scores[0] == scores[1]).all()
            vals = (scores[0] + scores[1]) * 0.5
            if i == 0:
                ref = vals[:1]
            deltas.extend((vals - ref).mean(axis=1).tolist())
        units += len(actions) * depth * n
        return from_scores(actions, n, depth, deltas[1:])

    def from_scores(actions, n, depth, diffs):
        assert all((math.isfinite(v) and abs(v) <= 1 for v in diffs))
        trace.append(dict(ids=actions, n=n, depth=depth, means=diffs))
        return dict(zip(actions, [0.0] + diffs, strict=True))
    first = run(ids, 0, 16, 1)
    keep = [base] + [a for a in sorted(ids[1:], key=first.get, reverse=True)[:4] if first[a] >= -0.003]
    pick = base
    if len(keep) > 1:
        second = run(keep, 16, 64, 2)
        final = sorted(keep[1:], key=second.get, reverse=True)[:2]
        best = max(final, key=lambda a: first[a] + second[a])
        if (first[best] + second[best]) * 0.5 > 1e-05:
            pick = best
    return dict(pick=pick, trace=trace, blind_budget=units)
