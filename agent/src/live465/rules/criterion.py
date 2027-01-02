"""Calibrate only the final set of a complete three-round contest. No cost in simulations."""
import math
WEIGHTS = (-0.05612688088613285, -0.45367669593028237, 0.1770615980867134, -0.0160452084049718, 0.1382834084419942, -0.006616582725597947, -0.018806709440110318)

def adjusted(rank, diffs):
    x, y, z = [100 * u for u in diffs]
    assert rank >= 1 and max(abs(x), abs(y), abs(z)) <= 101
    mean = math.fsum((x, y, z)) / 3
    clip = lambda x: max(-4.0, min(4.0, x))
    sd = math.sqrt(math.fsum(((u - mean) ** 2 for u in (x, y, z))) / 3)
    votes = sum((int(u > 0) - int(u < 0) for u in (x, y, z))) / 3
    vals = (1.0, clip(mean), max(-1.0, min(1.0, mean * 2)), clip(x), min(4.0, sd), votes, math.log1p(rank))
    return (mean + math.fsum((a * b for a, b in zip(WEIGHTS, vals, strict=True)))) / 100

def choose(rows):
    orig = rows[0][0]
    base = orig[0]
    if len(rows) < 3:
        return base
    assert len(rows) == 3 and all((ids[0] == base and q[base] == 0 for ids, n, q in rows))
    final = rows[-1][0]
    assert 2 <= len(final) <= 3 and set(final) <= set(rows[1][0]) <= set(orig)
    vals = [(i, adjusted(orig.index(i), [f[i] for _, _, f in rows])) for i in final[1:]]
    pick, lead = max(vals, key=lambda t: t[1])
    return pick if lead > 1e-05 else base
