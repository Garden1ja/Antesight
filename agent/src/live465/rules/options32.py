from . import roles38
'Search uses player-visible offers only. Every alternative sees the same deal numbers.'
import math
import time
import statistics as st
from . import trades
from . import plan33
from . import tactics36
from . import market44

def address(i, k):
    assert 0 <= i < 4096 and 0 <= k < 4096
    return (1 << 56) + (i << 28) + (k << 16)

def second(names, buy):
    return market44.second(names, buy)

def continuation(q, v, live, y, d, net, deal, log, step, count):
    """Replan on independent draws before the first blind ends."""
    import numpy as np
    acts = y.argmax(-1).cpu().numpy().astype('i8')
    seats = []
    pairs = []
    at = []
    for j, s in enumerate(live):
        inside, hands, discards = v['global'][s, 235:238]
        if count[s] or inside != 1 or hands <= 0 or (int(v['offered'][s].sum()) < 2):
            continue
        at.append(j)
        seats.extend([s, s])
        valid = np.flatnonzero(v['offered'][s]).tolist()
        pairs.extend(sorted(valid, key=lambda a: (-float(y[j, a]), a))[:2])
    if not seats:
        return acts
    seats = np.asarray(seats, 'i8')
    pairs = np.asarray(pairs, 'i8')
    assert v['offered'][seats, pairs].all()
    worlds = 3 if 'heavy' in d.review.flags else 1
    inner_seats = np.repeat(seats, worlds)
    numbers = deal[inner_seats] + (1 << 58) + (step << 44) + np.tile(np.arange(worlds, dtype='i8') << 48, len(seats))
    copy, z = q.branch(inner_seats, np.repeat(pairs, worlds), numbers, False)
    score = z['won'].astype('f8')
    left = np.flatnonzero(~z['over'])
    if len(left):
        view = copy.observe()
        _, w = d.H.ask(net, view, left)
        score[left] = w[:, -1].float().cpu().numpy()
    log['inner'] += len(inner_seats)
    score = score.reshape(-1, worlds).mean(1)
    for r, j in enumerate(at):
        if score[2 * r + 1] > score[2 * r] + 0.003:
            acts[j] = pairs[2 * r + 1]
            log['replanned'] += 1
    return acts

def duplicate_paths(rows, acts, deals, next_actions):
    found = {}
    same = []
    for j in rows:
        key = (int(acts[j]), int(deals[j]), int(next_actions[j]))
        if key[-1] < 0:
            continue
        lead = found.setdefault(key, int(j))
        if lead != j:
            same.append((int(j), lead))
    return same

def rollout(t, d, net, lines, base, n, depth, plan, log, table=None, mend=False):
    import numpy as np
    m = len(lines)
    assert 0 < m and depth in (1, 2, 3)
    share = 'share' in d.review.flags and any((b for a, b in lines)) and (not plan) and (not mend) and (not table) and ('retry4' not in d.review.flags)
    if share:
        rank = {a: j for j, a in enumerate(dict.fromkeys((a for a, _ in lines)))}
        order = sorted(range(m), key=lambda j: rank[lines[j][0]])
        lines = [lines[j] for j in order]
    local = np.empty((m, n), 'f8')
    distant = np.empty_like(local)
    failed = np.zeros_like(local, dtype=bool)
    later = np.zeros_like(failed)
    can_retry = np.zeros_like(failed)
    for j in range(0, m, 8):
        chunk = lines[j:j + 8]
        width = len(chunk)
        batch = min(96, 256 // width)
        for at in range(0, n, batch):
            size = min(batch, n - at)
            acts = np.repeat(np.asarray([a for a, b in chunk], 'i8'), size)
            deals = np.tile(np.arange(base + at, base + at + size, dtype='i8'), width)
            q, z = t.branch(np.zeros_like(acts), acts, deals, False)
            log['branches'] += len(acts)
            opportunity = np.zeros(len(acts), bool)
            aliases = []
            count = np.zeros_like(acts)
            near = np.full(len(acts), np.nan)
            score = near.copy()
            for step in range(4096):
                active = np.isnan(score)
                end = active & z['over']
                score[end] = z['won'][end]
                first = end & np.isnan(near)
                for mask, loss_mask in ((first, failed), (end & ~first, later)):
                    lost = np.flatnonzero(mask & ~z['won'])
                    loss_mask[j + lost // size, at + lost % size] = True
                near[first] = score[first]
                live = np.flatnonzero(np.isnan(score))
                if not len(live):
                    break
                count[live] += z['fought'][live]
                v = q.observe()
                hit = (count[live] >= 1) & np.isnan(near[live])
                done = count[live] >= depth
                stopping = hit | done
                y, w = roles38.request(d, net, v, live, stopping, ~done)
                p = w[:, -1].float().cpu().numpy() if w is not None else np.zeros(len(live))
                if stopping.any():
                    p = p.astype('f8')
                    p[stopping] = d.review.scores(v, live[stopping], p[stopping], log)
                near[live[hit]] = p[hit]
                score[live[done]] = p[done]
                if done.all():
                    break
                selected = continuation(q, v, live, y, d, net, deals, log, step, count) if plan and step < (3 if 'heavy' in d.review.flags else 1) else y.argmax(-1).cpu().numpy().astype('i8')
                a = np.full_like(acts, -1)
                a[live[~done]] = selected[~done]
                if step == 0 and any((x[1] for x in chunk)):
                    opts = q.deeds()
                    for seat in live[~done]:
                        follow = chunk[seat // size][1]
                        if not follow:
                            continue
                        target = second(dict(opts[seat][0]), follow)
                        if target is None:
                            log['fallback'] += 1
                        else:
                            log['forced'] += 1
                            log['different'] += int(target != a[seat])
                            a[seat] = target
                go = live[~done]
                if False:
                    pass
                assert v['offered'][go, a[go]].all()
                if mend and plan:
                    special = tactics36.mend(q, v, go, a, count, step, deals, size, at, log, 'heavy' in d.review.flags)
                    assert all((special.get(int(s)) == int(a[s]) if a[s] >= v['offered'].shape[1] else 0 <= a[s] and v['offered'][s, a[s]] for s in go))
                if step == 0 and share:
                    eligible = go[count[go] == 0]
                    aliases = duplicate_paths(eligible, acts, deals, a)
                    for duplicate, source in aliases:
                        a[duplicate] = -1
                        score[duplicate] = near[duplicate] = 0.0
                    log['shared_paths'] = log.get('shared_paths', 0) + len(aliases)
                z = q.step(a)
                q.past()
            for duplicate, source in aliases:
                near[duplicate] = near[source]
                score[duplicate] = score[source]
                assert duplicate % size == source % size
                for mask in (failed, later):
                    mask[j + duplicate // size, at + duplicate % size] = mask[j + source // size, at + source % size]
            assert np.isfinite(score).all() and np.isfinite(near).all()
            can_retry[j:j + width, at:at + size] = opportunity.reshape(width, size)
            local[j:j + width, at:at + size] = near.reshape(width, size)
            distant[j:j + width, at:at + size] = score.reshape(width, size)
    if table is not None:
        return plan33.screen(local, lines, table)
    if 'saves' in d.review.flags:
        inside, hands, discards = t.observe()['global'][0, 235:238]
        names = dict(t.deeds()[0][0])

        def label(a):
            return names.get(a, 'line ' if names[lines[0][0]].startswith('play ') else 'use ')

        def share(a):
            if not inside:
                return 0.2
            left = round(float(hands) * 4) - int(label(a).startswith(('play ', 'line ')))
            return (0.0, 0.0, 0.15, 0.3, 0.3, 0.35)[max(0, min(5, left))]
        shares = np.array([share(a) for a, _ in lines]).reshape(-1, 1)
        if False:
            pass
        for board, loss, ratio in ((local, failed, shares), (distant, failed | later, np.where(later, 0.2, shares))):
            ok = board > 0
            if ok.any() and loss.any():
                board[loss] = np.broadcast_to(ratio, board.shape)[loss] * board[ok].mean()
        log['loss_adjusted'] += int(((failed | later) & (distant > 0)).sum())
    scores = (local + distant) * 0.5
    if share:
        unsorted = np.empty_like(scores)
        unsorted[order] = scores
        return unsorted
    return scores

def offer376(lines, names, kind):
    if kind == 'shop' and 2 <= len(lines) <= 3 and names[lines[0][0]].startswith(('buy ', 'open ')):
        return addpacks280(lines, names)
    return lines

def addpacks280(lines, names):
    existing = set(lines)
    return lines + [(j, None) for j in sorted(names) if names[j].startswith('open ') and (j, None) not in existing]

def pool(names, p, base, other, extra, kind, metrics383=None):

    def order(j):
        return (-float(p[j]), j)
    acts = [(base, None)]
    acts += [(j, None) for j in other if j in names]
    if kind in ('shop', 'pack', 'unlock'):
        ranked = extra[:8] if extra and 'prob' in extra[0] else sorted(extra, key=lambda x: (order(x['old']), order(x['a'])))[:8]
        acts += [(a, None) for a, j in trades.sales(names)]
        acts += [(j, None) for j, line in names.items() if line.startswith('swap ')]
        acts += [(r['a'], r['buy']) for r in ranked]
    elif kind == 'last':
        acts.extend(((j, None) for j in sorted(names, key=order)))
    elif kind == 'plan':
        ordered = sorted(names, key=order)
        for verb in ('discard', 'play', 'use', 'copy'):
            acts.extend(((j, None) for j in [j for j in ordered if names[j].split()[0] == verb][:6]))
    else:
        acts.extend(((j, None) for j in sorted(names, key=order)[:4]))
        acts.extend(((j, None) for j in names if names[j].split()[0] in ('sell_consumable', 'reroll_boss')))
    lines = list(dict.fromkeys(acts))
    if metrics383 is not None and kind == 'shop':
        metrics383['original_count383'] = len(lines)
    return offer376(lines, names, kind)

def pooled263(log, alt):
    assert [v['n'] for v in log] == [8, 24, 48]
    return math.fsum((v['n'] * (v['means'][v['ids'].index(alt)] - v['means'][0]) for v in log)) / 80

def skip224(log, labels, protect):
    a, b = log
    if protect and labels[0].split()[0] in ('open', 'end_shop'):
        return False
    assert a['n'] == 8 and b['n'] == 24 and (a['ids'] == list(range(len(labels)))) and (b['ids'][0] == 0)
    assert len(b['ids']) == min(len(labels), 5)
    v = [(a['means'][j] + 3 * b['means'][index]) / 4 for index, j in enumerate(b['ids'])]
    for value, j in zip(v[1:], b['ids'][1:]):
        fee = 0.04 * v[0] * (1 - v[0]) if labels[j].split()[0] in ('swap', 'sell_joker') else 0.0
        if value - v[0] >= max(0.001, fee):
            return False
    return True

def choose(lines, names, roll, start, heavy, settle, depth, plan, kind=None, sale_fee=False):
    """Preserve incumbent, keep ties through early rounds, use fresh paired confirmation."""
    assert len(lines) >= 2 and len(set(lines)) == len(lines)
    order = list(range(len(lines)))
    log = []
    offset = 0
    stages = ((16, 8), (32, 4), (128, 2)) if heavy else ((8, 4), (24, 2))
    if heavy and kind == 'last':
        stages = ((16, 32), (64, 8), (192, 4), (768, 2))
    elif heavy and kind == 'plan':
        stages = ((16, 24), (32, 8), (128, 3), (192, 2))
    elif heavy and kind in ('shop', 'unlock', 'pack'):
        stages = ((64, 4), (128, 2), (192, 2))
    if kind == 'worlds':
        stages = ((16, 6), (32, 3), (96, 2))

    def probe(ids, n, h, inner):
        nonlocal offset
        start_cpu = time.process_time()
        z = roll([lines[j] for j in ids], start + offset, n, h, inner)
        assert z.shape == (len(ids), n) and z.min() >= 0 and (z.max() <= 1)
        log.append(dict(ids=ids, start=start + offset, n=n, depth=h, plan=inner, means=z.mean(1).tolist()))
        log[-1]['probe_cpu'] = time.process_time() - start_cpu
        offset += n
        return z

    def rated(j):
        value = float(vals[j].mean())
        if not j or not sale_fee or (not names[lines[order[j]][0]].startswith(('sell_joker ', 'swap '))):
            return value
        p = float(vals[0].mean())
        return value - 0.04 * p * (1 - p)
    for n, keep in stages:
        vals = probe(order, n, 1, False)
        if kind == 'shop' and (not (heavy or settle or sale_fee or plan)) and (depth == 1) and (offset == 8 and max(log[0]['means'][1:]) < log[0]['means'][0] - 0.002 or (offset == 32 and all((max(u['means'][1:]) <= u['means'][0] + 1e-05 for u in log)))):
            return dict(pick=0, trace=log, alt=None, reason='shop_screen_' + str(offset))
        if kind == 'shop' and (not (heavy or settle or sale_fee or plan)) and (depth == 1) and (offset == 8) and (max(log[0]['means'][1:]) - log[0]['means'][0] < (-0.0002 if names[lines[0][0]].split()[0] in ('open', 'end_shop') else 0.001)):
            return dict(pick=0, trace=log, alt=None, reason='shop_190_protect197')
        if kind == 'shop' and (not (heavy or settle or sale_fee or plan)) and (depth == 1) and (offset == 32) and skip224(log, [names[a] for a, _ in lines], True):
            return dict(pick=0, trace=log, alt=None, reason='shop224_protect')
        perm = sorted(range(1, len(order)), key=lambda j: -rated(j))
        order = [0] + [order[j] for j in perm[:keep]]
    vals = probe(order, 192 if heavy else 48, depth, plan)
    j = max(range(1, len(order)), key=rated)
    alt = order[j]
    sell = names[lines[alt][0]].split()[0] in ('swap', 'sell_joker')
    if rated(j) <= rated(0):
        return dict(pick=0, trace=log, alt=alt, reason='screen')
    if kind == 'shop' and (not (heavy or settle or sale_fee or plan)) and (depth == 1) and (offset == 80):
        lead = rated(j) - rated(0)
        if lead <= 0.001 and pooled263(log, alt) <= 0.001:
            return dict(pick=0, trace=log, alt=alt, reason='shop_screen_80_A')
    diffs = []
    base_values = []
    for n in (384, 768, 1536) if heavy else (96, 192, 384):
        x, y = probe([0, alt], n, depth, plan)
        diffs.extend((y - x).tolist())
        base_values.extend(x.tolist())
        mu = st.mean(diffs)
        se = st.stdev(diffs) / math.sqrt(len(diffs))
        p = st.mean(base_values)
        fee = 0.04 * p * (1 - p) if sell else 0.0
        if not settle or abs(mu - fee) > 1.5 * se or se <= 1e-05:
            break
    return dict(pick=alt if mu > fee + max(1e-05, se) else 0, trace=log, alt=alt, mean=mu, se=se, margin=fee, confirm=len(diffs), reason='confirmed')

def decide(flags, t, d, net, v, i, k, original, first, row, used):
    if not any((opt in flags for opt in ('trade', 'plan', 'again', 'last'))):
        return
    names = dict(t.deeds()[0][0])
    if len(names) < 2:
        return
    y, w = first
    place = int(v['place'][0])
    p = float(w[0, -1])
    raw = int(y[0].argmax().item())
    other = list(dict.fromkeys([raw] + [row[key] for key in ('light', 'mid') if row and key in row]))
    inside, hands, discards = v['global'][0, 235:238]
    key = None
    extra = []
    at = time.process_time()
    metrics = dict(branches=0, inner=0, forced=0, different=0, fallback=0, replanned=0, legal_probes=0, second_values=0, second_moves=0, loss_adjusted=0)
    if 'last' in flags and inside == 1 and (hands == 0.25) and ((place, 'last') not in used):
        key = 'last'
        if names[original].startswith('play '):
            import numpy as np
            start = address(i, k) + 16384
            _, z = t.branch(np.zeros(8, 'i8'), np.full(8, original, 'i8'), np.arange(start, start + 8, dtype='i8'), True)
            metrics['last_probes'] = 8
            if np.where(z['over'], z['won'], z['fought']).all():
                key = None
    if key is None and 'unlock' in flags and (p < 0.985):
        area = market44.where(names)
        kind = 'pack' if area == 'pack' else 'unlock'
        if area and (place, kind) not in used:
            extra = market44.offers(t, names, i, k, metrics, lambda view, ids: d.H.ask(net, view, ids))
            if market44.rules(names, extra):
                key = kind
                metrics['new_pairs'] = len(market44.rules(names, extra))
            elif area == 'shop' and (place, 'shop') not in used and (extra or len(trades.sales(names)) >= 2):
                key = 'shop'
            if key:
                metrics['proposals'] = extra[:8]
    if key is None and 'trade' in flags and (p < 0.985) and ('end_shop' in names.values()) and ((place, 'shop') not in used) and ('unlock' not in flags):
        ts = trades.targets(names)
        metrics['legal_probes'] = 2 * sum((any((all((j != z for z, _ in taken)) for taken in ts.values())) for _, j in trades.sales(names)))
        extra = trades.alternatives(t, 0, names, i, k)
        if extra or len(trades.sales(names)) >= 2:
            key = 'shop'
    if key is None and 'plan' in flags and (inside == 1) and (hands + discards >= 0.5) and ((place, 'plan') not in used):
        if p < 0.955 or float(w[0, place]) < 0.96:
            key = 'plan'
    dispute = 'again' in flags and p < 0.985 and ((place, 'again') not in used)
    if key or dispute:
        other.extend(d.review.suggest(v, metrics))
    if key is None and dispute and any((a != original and a in names for a in other)):
        key = 'again'
    if not key:
        return
    plans = pool(names, y[0].float().softmax(-1).cpu().numpy(), original, other, extra, key, metrics383=metrics)
    table = None
    if key == 'plan' and 'table' in flags and (place < 6):
        plans, table = plan33.extend(t, original, names, plans, address(i, k) + 24576, 'heavy' in flags, flags)
        if table and 'after' in flags:
            tactics36.rebuild(t, names, plans, table, 'heavy' in flags)
    if len(plans) < 2:
        return
    used.add((place, key))

    def roll(lines, base, n, depth, plan):
        return rollout(t, d, net, lines, base, n, depth, plan, metrics, table if depth == 1 and (not plan) else None, mend=bool(table and 'mend' in flags))
    depth = (2 if inside else 3) if 'long' in flags else 1
    result = choose(plans, names, roll, address(i, k), 'heavy' in flags, 'settle' in flags, depth, key == 'plan', 'worlds' if table and 'worlds' in flags else key, sale_fee='sellguard' in flags)
    a, follow = plans[result['pick']]
    result.update(table=table, kind=key, base=original, place=place, action=a, follow=follow, lines=plans, metrics=metrics, labels=[names[x] for x, _ in plans], cpu=time.process_time() - at)
    return result

def followup(rows, names, place):
    if not rows:
        return
    q = rows[-1].get('addon')
    if not q or not q['follow'] or place != q['place']:
        return
    return second(names, q['follow'])

def replay_pick(r, base, used):
    z = r.get('addon')
    if not z:
        return base
    key = (r['place'], z['kind'])
    assert key not in used and z['base'] == base and (z['lines'][0][0] == base)
    assert tuple(z['lines'][z['pick']]) == (z['action'], z['follow'])
    if z['follow']:
        assert z['labels'][z['pick']].startswith('sell_joker ')
        assert market44.family(z['follow']) == ('pack' if z['kind'] == 'pack' else 'shop')
        if 'proposals' in z['metrics']:
            assert any((p['a'] == z['action'] and p['buy'] == z['follow'] for p in z['metrics']['proposals']))
    if z.get('reason') == 'shop_screen_80_A':
        log = z['trace']
        alt = z['alt']
        w = log[-1]
        assert z['kind'] == 'shop' and z['pick'] == 0 and ([v['n'] for v in log] == [8, 24, 48])
        assert not z['follow'] and all((v['depth'] == 1 and (not v['plan']) and (v['ids'][0] == 0) for v in log))
        assert alt == w['ids'][max(range(1, len(w['ids'])), key=w['means'].__getitem__)]
        lead = w['means'][w['ids'].index(alt)] - w['means'][0]
        assert lead > 0 and lead <= 0.001 and (pooled263(log, alt) <= 0.001)
    if str(z.get('reason', '')).startswith('shop_190_'):
        assert z['reason'] == 'shop_190_protect197' and z['kind'] == 'shop' and (z['pick'] == 0) and (z['alt'] is None)
        v, = z['trace']
        assert v['n'] == 8 and v['depth'] == 1 and (not v['plan']) and (not z['follow'])
        assert v['ids'] == list(range(len(z['lines']))) and len(v['means']) == len(v['ids'])
        assert all((0 <= u <= 1 for u in v['means']))
        best = max(v['means'][1:])
        base_value = v['means'][0]
        assert best >= base_value - 0.002 and best - base_value < (-0.0002 if z['labels'][0].split()[0] in ('open', 'end_shop') else 0.001)
    if str(z.get('reason', '')).startswith('shop224_'):
        assert z['reason'] == 'shop224_protect' and z['kind'] == 'shop' and (z['pick'] == 0) and (z['alt'] is None) and (not z['follow'])
        a, b = z['trace']
        assert len(z['labels']) == len(z['lines'])
        assert a['start'] + 8 == b['start']
        for t in (a, b):
            assert t['depth'] == 1 and (not t['plan']) and (len(t['ids']) == len(t['means']))
            assert all((0 <= u <= 1 for u in t['means']))
        assert b['ids'] == [0] + sorted(a['ids'][1:], key=lambda j: -a['means'][j])[:4]
        assert max(a['means'][1:]) - a['means'][0] >= (-0.0002 if z['labels'][0].split()[0] in ('open', 'end_shop') else 0.001)
        assert any((max(t['means'][1:]) > t['means'][0] + 1e-05 for t in (a, b)))
        assert skip224(z['trace'], z['labels'], True)
    before_aim = r['aim']['labels'][0] if r.get('aim') else r['name']
    assert z['labels'][z['pick']] == before_aim and z['place'] == r['place']
    assert z['metrics']['branches'] == sum((len(x['ids']) * x['n'] for x in z['trace']))
    used.add(key)
    return z['action']
