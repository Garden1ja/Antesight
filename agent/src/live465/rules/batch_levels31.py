from . import roles38
'Batch independent roots at each stage. Never exchange actions or deals between seats.'
import numpy as np
from collections import defaultdict
from dataclasses import dataclass
from . import levels31 as policy

@dataclass
class Job:
    seat: int
    actions: list
    start: int
    n: int
    depth: int = 1

    def size(self):
        return len(self.actions) * self.n

def groups(jobs, cap):
    """Keep the entire paired comparison together. The cap counts branches, not action IDs."""
    by = defaultdict(list)
    for job in jobs:
        if not 0 < job.size() <= cap or job.depth not in (1, 2, 3):
            raise ValueError(job)
        by[job.depth].append(job)
    for depth, qs in by.items():
        group = []
        used = 0
        for job in qs:
            if used + job.size() > cap:
                yield (depth, group)
                group = []
                used = 0
            group.append(job)
            used += job.size()
        if group:
            yield (depth, group)

def pack(qs):
    seats = np.concatenate([np.full(j.size(), j.seat, 'i8') for j in qs])
    actions = np.concatenate([np.repeat(np.asarray(j.actions, 'i8'), j.n) for j in qs])
    deals = np.concatenate([np.tile(np.arange(j.start, j.start + j.n, dtype='i8'), len(j.actions)) for j in qs])
    return (seats, actions, deals)
