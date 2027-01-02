"""Share exact visible observations inside a single inference call. No hidden state or reuse across turns."""
import numpy as np

def reduce_rows(view, rows):
    n = len(rows)
    if n < 8:
        return (rows, None)
    world = view['global']
    counts = view['counts']
    groups = {}
    for j, s in enumerate(rows):
        key = (int(counts[s]), world[s].tobytes())
        groups.setdefault(key, []).append(j)
    if len(groups) * 5 > 4 * n:
        return (rows, None)
    ends = counts.cumsum()
    inverse = np.arange(n, dtype=np.int64)
    for group in groups.values():
        if len(group) < 2:
            continue
        seen = {}
        for j in group:
            s = rows[j]
            b = ends[s]
            a = b - counts[s]
            key = (view['offered'][s].tobytes(), view['came'][s].tobytes(), view['place'][s].tobytes(), view['ids'][a:b].tobytes(), view['areas'][a:b].tobytes(), view['items'][a:b].tobytes())
            inverse[j] = seen.setdefault(key, j)
    take = np.flatnonzero(inverse == np.arange(n))
    if len(take) * 5 > 4 * n:
        return (rows, None)
    return (rows[take], np.searchsorted(take, inverse))

def shared(ask):

    def run(net, view, rows):
        unique, back = reduce_rows(view, rows)
        y, w = ask(net, view, unique)
        if back is None:
            return (y, w)
        import torch
        index = torch.from_numpy(back).to(y.device)
        return (y.index_select(0, index), w.index_select(0, index))
    return run
