"""Three CPU research policies. No changes to the original comparison or release package."""
import math
import statistics as st
import time
LEVELS = ('light', 'medium', 'deep')

def ahead(place, w, names):
    verbs = {x.split()[0] for x in names.values()}
    return 2 if place < 6 and 'end_shop' in verbs or (6 <= place <= 21 and w < 0.85 and verbs & {'play', 'discard'}) else 1

def accept(diff):
    if len(diff) < 2 or not all((math.isfinite(v) for v in diff)):
        raise ValueError('missing scores')
    mu = st.mean(diff)
    se = st.stdev(diff) / math.sqrt(len(diff))
    return dict(mean=mu, se=se, accepted=mu > max(1e-05, se))
