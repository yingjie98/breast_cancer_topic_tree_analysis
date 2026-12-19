from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
from common import CFG, MODELS, require, width_exponents
from kernel20 import D, features, context, available, lca, overlap_count

@njit(cache=True, inline='always')
def terminal_height(t, v, n):
    """Effective path depth: a non-leaf terminal's own J is a virtual child."""
    h = t.h[v]
    if t.width[n + v] > 0 and t.ptr[v + 1] - t.ptr[v] > 1:
        return h + 1
    return h

@njit(cache=True)
def _targets(papers, ids, t):
    rows = 0
    edges = 0
    depth = 0
    queries = 0
    for i in ids:
        m = 0
        for a in papers[i]:
            if a < 0:
                break
            m += 1
            for x in papers[i]:
                if x >= 0 and x != a:
                    rows += 1
                    depth = max(depth, t.h[x] + 1)
                    v = x
                    while True:
                        edges += t.ptr[v + 1] - t.ptr[v]
                        if v == 0:
                            break
                        v = t.par[v]
        queries += m
    return rows, edges, depth, queries

@njit(cache=True, nogil=True)
def build_batch(t, mem, papers, ids, gamma, lam, support_weights, width_beta):
    nr, ne, depth, queries = _targets(papers, ids, t)
    n = len(t.par)
    F = np.empty((ne, D), np.float64)
    group = np.empty(ne, np.int64)
    paths = np.full((nr, depth), -1, np.int64)
    ce = np.zeros((nr, 4), np.float64)
    penalty = np.zeros((nr, depth, 4), np.float64)
    qid = np.empty(nr, np.int32)
    qweight = np.empty(queries, np.float64)
    row_c = np.empty(nr, np.int32)
    row_ha = np.empty(nr, np.int32)
    row_hy = np.empty(nr, np.int32)
    row_last = np.empty(nr, np.int32)
    row = e = ng = 0
    qi = 0
    for i in ids:
        m = 0
        for s in papers[i]:
            m += int(s >= 0)
        assert 2 <= m <= papers.shape[1]
        item = papers[i, :m]
        assert np.all(item > 0)
        for a in item:
            src = context(t, mem, a, item)
            targets = np.empty(m - 1, np.int32)
            meet = np.empty((m - 1, m - 1), np.int32)
            w0 = np.empty(m - 1, np.float64)
            totals0 = 0.0
            in_support = mem.support[n + a] - 12.0 * overlap_count(t, n + a, item) / m
            if -1e-6 < in_support < 1e-6:
                in_support = 0.0
            assert in_support >= 0
            ha = terminal_height(t, a, n)
            scale = 1.0 / (len(ids) * m * (m - 1))
            j = 0
            for y in item:
                if y == a:
                    continue
                targets[j] = y
                common = lca(t, a, y)
                c = t.h[common]
                hy = terminal_height(t, y, n)
                assert t.info[a] > 0 and t.info[y] > 0 and t.width[y] > 0
                out_support = mem.support[n + y] - 12.0 * overlap_count(t, n + y, item) / m
                if -1e-6 < out_support < 1e-6:
                    out_support = 0.0
                assert out_support >= 0
                support_id = int(in_support > 0) + 2 * int(out_support > 0)
                rel = (t.h[a] - t.h[common]) / t.h[a]
                assert 0. < rel <= 1.
                # R2 route: exact round-16 weighting.
                w0[j] = (rel ** gamma / float(t.width[y]) ** width_beta[0]
                         * support_weights[0, support_id])
                totals0 += w0[j]
                ce[row + j, 0] = scale * w0[j]
                # P1..P3 use D_Y(A,y); all keep the selected Y1 width dilution.
                dy = ((ha - c) / float(ha)) * ((hy - c) / float(hy))
                ce[row + j, 1] = (scale * dy * support_weights[1, support_id]
                                   / float(t.width[y]) ** width_beta[1])
                ce[row + j, 2] = (scale * dy * support_weights[2, support_id]
                                   / float(t.width[y]) ** width_beta[2])
                ce[row + j, 3] = (scale * dy * support_weights[3, support_id]
                                   / float(t.width[y]) ** width_beta[3])
                row_c[row + j] = c
                row_ha[row + j] = ha
                row_hy[row + j] = hy
                row_last[row + j] = hy - 1
                j += 1
            for j in range(m - 1):
                for qq in range(m - 1):
                    meet[j, qq] = lca(t, targets[j], targets[qq])
            qid[row:row + m - 1] = qi
            qweight[qi] = 1.0 / (len(ids) * m)
            # Ordered terminals form disjoint intervals. Append each sibling
            # group once, reusing parent groups on the shared prefix.
            last_begin = np.empty(depth, np.int64)
            last_end = np.empty(depth, np.int64)
            for j in range(m - 1):
                y = targets[j]
                dy = t.h[y]
                prev = t.h[meet[j, j - 1]] if j else -1
                curr = n + y
                for b in range(dy, -1, -1):
                    parent = y if b == dy else t.par[curr]
                    if b <= prev:
                        if b < prev:
                            paths[row, b] = paths[row - 1, b]
                        else:
                            offset = 0
                            for ix in range(t.ptr[parent], t.ptr[parent + 1]):
                                v = t.edges[ix]
                                if v == curr:
                                    break
                                if available(t, v, a) > 0:
                                    offset += 1
                            paths[row, b] = last_begin[b] + offset
                            assert paths[row, b] < last_end[b]
                    else:
                        last_begin[b] = e
                        for ix in range(t.ptr[parent], t.ptr[parent + 1]):
                            v = t.edges[ix]
                            if available(t, v, a) <= 0:
                                continue
                            if t.ptr[parent + 1] - t.ptr[parent] == 1:
                                F[e, :] = 0.
                            else:
                                features(t, mem, a, item, src, v, F[e])
                            group[e] = ng
                            if v == curr:
                                paths[row, b] = e
                            e += 1
                        last_end[b] = e
                        ng += 1
                    assert paths[row, b] >= 0
                    curr = parent
                # R2 exact route only: E[min miss]. Y routes have no old miss.
                node = y
                for level in range(dy, prev if prev > 0 else 0, -1):
                    parent = t.par[node]
                    best = before = 0.
                    for qq in range(m - 1):
                        z = meet[j, qq]
                        u = targets[qq]
                        best = max(best, min(t.h[node], t.h[z]) / t.h[u])
                        before = max(before, min(t.h[parent], t.h[z]) / t.h[u])
                    inc = best - before
                    penalty[row, level - 1, 0] = inc * lam * scale * totals0
                    node = parent
                row += 1
            qi += 1
    assert row == nr and e > 0
    constant = np.zeros(4, np.float64)
    constant[0] = lam * ce[:, 0].sum()
    return (F[:e].copy(), group[:e].copy(), paths, ce, penalty, ng,
            constant, qid, qweight, row_c, row_ha, row_hy, row_last)

def _negative_penalty(chain, row_c, ha, hy, qid, qweight, eps):
    """Expectation of max(0,-max_T R(A,T,Z)) over the full output law.

    R is negative only outside the shallowest target LCA. For an exit at an
    ancestor of depth l, all target LCAs lie below it, so the penalty is
    min_T (H_A-c_T)/(H_A H_T) * (c_T-l). The exit masses come from the
    cumulative prefix probabilities of a target with minimum c.
    """
    import torch
    dev = chain.device
    nr, width, routes = chain.shape
    nq = qweight.shape[0]
    big = int(row_c.max().item()) + 1
    qmin = torch.full((nq,), big, device=dev, dtype=row_c.dtype)
    qmin.scatter_reduce_(0, qid, row_c, reduce='amin')
    row_index = torch.arange(nr, device=dev, dtype=row_c.dtype)
    cand = torch.where(row_c == qmin[qid], row_index,
                       torch.full_like(row_index, nr))
    row0 = torch.full((nq,), nr, device=dev, dtype=torch.long)
    row0.scatter_reduce_(0, qid, cand.to(torch.long), reduce='amin')
    require(torch.all(row0 < nr).item(), 'no minimum-c target row')
    dtype = chain.dtype
    hf = ha.to(dtype)
    hyt = hy.to(dtype)
    cc = row_c.to(dtype)
    factor = (hf - cc) / (hf * hyt)
    npl = torch.zeros((nq, routes), device=dev, dtype=dtype)
    maxc = int(qmin.max().item())
    for level in range(maxc):
        score = factor * (cc - level)
        nl = torch.full((nq,), torch.inf, device=dev, dtype=dtype)
        nl.scatter_reduce_(0, qid, score, reduce='amin', include_self=True)
        p_next = torch.exp(chain[row0, level])
        p_here = (torch.exp(chain[row0, level - 1]) if level else
                  torch.ones_like(p_next))
        qexit = (p_here - p_next).clamp_min(0.)
        active = (qmin > level)
        npl = npl + torch.where(active[:, None], qexit * nl[:, None],
                                torch.zeros_like(npl))
    npl = npl.clamp(0., 1. - eps)
    return -(torch.log1p(-npl) * qweight[:, None]).sum(0)

def torch_loss(batch, coef, mask, model_indices=None):
    import torch
    (f, group, paths, ce, inc, ng, constant, qid, qweight,
     row_c, ha, hy, last) = batch
    dev = coef.device
    routes = len(coef)
    if model_indices is None:
        model_indices = list(range(routes))
    model_indices = list(model_indices)
    require(len(model_indices) == routes, 'model index length')
    f = torch.as_tensor(f, device=dev)
    g = torch.as_tensor(group, device=dev)
    p = torch.as_tensor(paths, device=dev)
    w = torch.as_tensor(ce[:, model_indices], device=dev)
    delta = torch.as_tensor(inc[:, :, model_indices], device=dev)
    c = torch.as_tensor(constant[model_indices], device=dev)
    q = torch.as_tensor(qid, device=dev, dtype=torch.long)
    qw = torch.as_tensor(qweight, device=dev, dtype=coef.dtype)
    rc = torch.as_tensor(row_c, device=dev, dtype=torch.long)
    hat = torch.as_tensor(ha, device=dev, dtype=coef.dtype)
    hyt = torch.as_tensor(hy, device=dev, dtype=coef.dtype)
    lt = torch.as_tensor(last, device=dev, dtype=torch.long)
    logits = f[:, :1] + f @ (coef * mask).T
    ij = g[:, None].expand(-1, routes)
    high = logits.new_full((ng, routes), -torch.inf)
    high.scatter_reduce_(0, ij, logits.detach(), reduce='amax', include_self=True)
    shifted = logits - high[g]
    normal = logits.new_zeros((ng, routes)).index_add_(0, g, shifted.exp()).log()
    steps = shifted - normal[g]
    padded = torch.cat((steps, steps.new_zeros((1, routes))), 0)
    edges = padded[p]
    chain = edges.cumsum(1)
    logp = chain[:, -1]
    kinds = [CFG['loss_kind'][MODELS[i]] for i in model_indices]
    powers = [CFG['path_power'].get(MODELS[i], 1) for i in model_indices]
    values = torch.zeros(routes, device=dev, dtype=coef.dtype)
    has_y = any(k != 'exact' for k in kinds)
    if has_y:
        idx = torch.arange(chain.shape[1], device=dev)
        valid = ((idx[None, :] >= rc[:, None]) &
                 (idx[None, :] <= lt[:, None]))
        b = (lt - rc + 1).to(coef.dtype)
        neg = _negative_penalty(chain, rc, hat, hyt, q, qw, 1e-7)
        # j=1..b are the target-exclusive path decisions, including a virtual
        # STOP at j=b for an internal terminal.  For integer p,
        # E[q^p] = sum_j (j^p-(j-1)^p)/b^p * P(reach j).
        jj = (idx[None, :] - rc[:, None] + 1).clamp_min(1).to(coef.dtype)
    for r, kind in enumerate(kinds):
        if kind == 'exact':
            nll = -(logp[:, r] * w[:, r]).sum()
            miss = c[r] - (chain[:, :, r].exp() * delta[:, :, r]).sum((0, 1))
            values[r] = nll + miss
        elif kind == 'power':
            p = powers[r]
            log_coeff = torch.log(jj ** p - (jj - 1) ** p) - p * torch.log(b)[:, None]
            log_g = torch.logsumexp(torch.where(valid,
                                                chain[:, :, r] + log_coeff,
                                                torch.full_like(chain[:, :, r], -torch.inf)),
                                    dim=1)
            values[r] = -(log_g * w[:, r]).sum() + neg[r]
        else:
            raise ValueError('unknown loss kind: ' + str(kind))
    return values

def route_mask():
    mask = np.ones((len(MODELS), D), 'd')
    # All five arms use the same A0 feature set.
    mask[:, 15:19] = 0
    mask[:, 19] = 0
    return mask

def batches(tree, mem, papers, groups, workers):
    def build(ids):
        return build_batch(tree, mem, papers, ids, CFG['gamma'],
                           CFG['miss_lambda'],
                           np.asarray([CFG['support_weights'][m] for m in MODELS],
                                      dtype='d'),
                           width_exponents())
    with ThreadPoolExecutor(workers) as pool:
        waiting = deque()
        for ids in groups:
            waiting.append(pool.submit(build, ids))
            if len(waiting) >= workers + 1:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()
