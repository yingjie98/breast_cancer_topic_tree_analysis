"""Train the final P2 path-recovery model (full or historical-cutoff version).

Only P2 is trained and written.  The main full model uses the all-year corpus
and the historical-width cutoff models use the original ``input/`` tree; both
use the *same* chain cap inferred once from the full all-year chain-count
distribution and stored in ``chain_cap.json``.  Thus the cutoff runs never
recompute the cap on their own year-restricted library.  All working files
(prepared tree, history, id list) are created inside a temporary ``runs/``
directory and removed before exit; the only retained output is the requested
model .npz file.

Examples
--------
python -B train_p2.py --mode full --output models/P2_full_all.npz
python -B train_p2.py --mode holdout --output models/P2_full_all_holdout.npz
python -B train_p2.py --mode hist --cutoff 2020 --output models/P2_cutoff_2020.npz
"""
from __future__ import annotations

import argparse
import atexit
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
# Keep Numba's compiled-cache files outside the delivery directory.
_NUMBA_CACHE = Path(tempfile.mkdtemp(prefix='p2_numba_'))
os.environ['NUMBA_CACHE_DIR'] = str(_NUMBA_CACHE)
atexit.register(shutil.rmtree, _NUMBA_CACHE, ignore_errors=True)
from common import (BAD, BASE, CACHE, CFG, arr, log, mmap, require,
                    verify_sources)
from data20 import (History, Tree, _place_papers, block_keys, dump, geometry,
                    history, load, prepare)
from fit20 import batches, route_mask, torch_loss
from kernel20 import D
from all_year import (INPUT as ALL_YEAR_INPUT, _retain_longest, ensure_chain_cap,
                      load_chain_cap, prepare_all_year, verify_all_year_sources)

P2_MODEL_INDEX = 2  # MODELS = ('R2', 'P1', 'P2', 'P3')


def _prepare_full(work):
    d = work / 'prepare_full'
    prepare(work, d, {})
    return d


def _historical_prepare(work, cutoff, full_dir, chain_cap):
    """T2 historical-width reconstruction with the global automatically inferred cap.

    The topology and years are restricted exactly as before (old frozen
    ``input/`` tree through the cutoff).  What changes is the chain selection:
    the hard-coded 9-chain exclusion is replaced by the same fixed chain cap
    used by the all-year main model.  The cap itself is read from
    ``chain_cap.json`` and is never re-estimated on a cutoff-year subset.
    """
    from scipy import sparse

    d = work / 'prepare_hist'
    d.mkdir(parents=True, exist_ok=True)
    par = mmap(CACHE / 'par.npy')
    lev = mmap(CACHE / 'lev.npy')
    h = lev.astype('i4') - 1
    year = mmap(CACHE / 'year.npy')
    bad = mmap(BAD)
    rawptr = mmap(full_dir / 'rawptr.npy')
    rawends = mmap(full_dir / 'rawends.npy')
    counts = mmap(full_dir / 'raw_counts.npy')
    require(len(counts) == len(year) == len(bad), 'historical year cardinality')
    end = sparse.csr_matrix(
        (np.ones(len(rawends), dtype=np.int32), rawends, rawptr),
        shape=(len(year), len(par)),
    )
    clean = (~bad) & (counts > 0) & (year <= cutoff)
    retained, kept_indices = _retain_longest(end, lev, clean, chain_cap)
    indptr = np.r_[0, np.cumsum(retained, dtype=np.int64)].astype(np.int64)
    kept = sparse.csr_matrix(
        (np.ones(len(kept_indices), dtype=np.int32), kept_indices, indptr),
        shape=end.shape,
    )
    kept.sum_duplicates()
    u = np.bincount(kept[clean].indices, minlength=len(par)).astype(np.int64)
    t = geometry(par, h, u)
    ids = np.flatnonzero(clean & (retained >= 2)).astype('i4')
    require(len(ids) > 0 and int(retained[ids].max()) <= chain_cap, 'historical papers')
    papers = np.full((len(year), chain_cap), -1, 'i4')
    invalid = _place_papers(papers, ids, kept.indptr, kept.indices, t.left, t.width)
    require(not invalid.any(), ('historical placement', ids[invalid != 0][:5]))
    dump(d, t)
    arr(d / 'papers.npy', papers)
    arr(d / 'rawptr.npy', kept.indptr.astype('i4'))
    arr(d / 'rawends.npy', kept.indices.astype('i4'))
    arr(d / 'raw_counts.npy', retained.astype('i4'))
    log('historical_geometry', dict(cutoff=cutoff, chain_cap=chain_cap,
        clean_papers=int(clean.sum()), eligible=int(len(ids)),
        retained_terminals=int(retained[clean].sum()),
        dropped_by_cap=int((counts[clean] - retained[clean]).sum())))
    return d


def _build_history(work, tree, papers, ids, rawptr, rawends):
    split = work / 'split'
    split.mkdir(parents=True, exist_ok=True)
    mem = history(tree, papers, ids.astype('i4'))
    for field in History._fields:
        arr(split / (field + '.npy'), getattr(mem, field))
    arr(split / 'learn.npy', ids.astype('i4'))
    arr(split / 'blocked.npy', block_keys(ids.astype('i4'), rawptr, rawends,
                                          len(tree.par)))
    return mem


def _train(work, output_path, device, loaders):
    import torch
    if device == 'cuda':
        require(torch.cuda.is_available(), 'CUDA unavailable; use --device cpu')
    torch.set_num_threads(1)
    torch.manual_seed(CFG['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    tree = load(work / 'prepare', Tree)
    papers = mmap(work / 'prepare/papers.npy')
    mem = History(*(mmap(work / 'split' / (f + '.npy'))
                    for f in History._fields))
    ids = mmap(work / 'split/learn.npy')
    mask = torch.as_tensor(route_mask()[[P2_MODEL_INDEX]], device=device)
    coef = torch.zeros((1, D), device=device, dtype=torch.float64,
                       requires_grad=True)
    optim = torch.optim.Adam([coef], lr=CFG['lr'])
    bs = CFG['batch_papers']
    nb = (len(ids) + bs - 1) // bs
    start = time.monotonic()
    for epoch in range(CFG['epochs']):
        perm = np.random.default_rng(CFG['seed'] + epoch).permutation(ids)
        work_batches = [perm[j * bs:(j + 1) * bs] for j in range(nb)]
        part = 0.0
        for paper_batch, batch in zip(
                work_batches,
                batches(tree, mem, papers, work_batches, loaders), strict=True):
            optim.zero_grad(set_to_none=True)
            values = torch_loss(batch, coef, mask, [P2_MODEL_INDEX])
            obj = values.sum() + .5 * CFG['ridge'] * (coef * mask).square().sum()
            obj.backward()
            with torch.no_grad():
                norms = coef.grad.norm(dim=1, keepdim=True)
                require(torch.isfinite(norms).all().item() and
                        torch.isfinite(obj).item(), 'nonfinite gradient or loss')
                coef.grad.mul_((20. / norms.clamp_min(20.)))
            optim.step()
            part += float(values.detach().cpu().numpy()[0]) * len(paper_batch)
        log('epoch', epoch + 1, 'P2_loss', part / len(ids),
            'elapsed_seconds', round(time.monotonic() - start, 1))
    final = (coef * mask).detach().cpu().numpy()
    masked = route_mask()[[P2_MODEL_INDEX]] == 0
    # Features disabled by route_mask must have exactly zero coefficient.
    require(np.isfinite(final).all() and not final[masked].any(), 'fit')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, coef=final, names=np.asarray(['P2']))
    return final


def _run_job(work, mode, cutoff, output, device, loaders):
    if mode in ('full', 'holdout'):
        prep = work / 'prepare'
        prepare_all_year(prep)
        tree = load(prep, Tree)
        papers = mmap(prep / 'papers.npy')
        ids = np.flatnonzero((papers > 0).sum(1) >= 2).astype('i4')
        if mode == 'holdout':
            holdout = np.load(BASE.parent / 'analysis' / 'data' / 'main_holdout_pids.npy')
            pid = np.load(ALL_YEAR_INPUT / 'pid.npy')
            hold_idx = np.searchsorted(pid, holdout).astype('i4')
            require(np.array_equal(pid[hold_idx], holdout), 'holdout PMIDs')
            ids = np.setdiff1d(ids, hold_idx).astype('i4')
            require(len(ids) == 256768, ('holdout training count', len(ids)))
        rawptr = mmap(prep / 'rawptr.npy')
        rawends = mmap(prep / 'rawends.npy')
        _build_history(work, tree, papers, ids, rawptr, rawends)
        _train(work, output, device, loaders)
        return
    full = _prepare_full(work)
    require(mode == 'hist' and cutoff is not None, 'need --cutoff')
    prep = _historical_prepare(work, cutoff, full, load_chain_cap())
    tree = load(prep, Tree)
    papers = mmap(prep / 'papers.npy')
    year = mmap(CACHE / 'year.npy')
    ids = np.flatnonzero(((papers > 0).sum(1) >= 2) &
                         (year <= cutoff)).astype('i4')
    require(year[ids].max() <= cutoff if mode == 'hist' else True,
            'future training paper')
    rawptr = mmap(prep / 'rawptr.npy')
    rawends = mmap(prep / 'rawends.npy')
    _build_history(work, tree, papers, ids, rawptr, rawends)
    # The trainer reads prepare/ and split/ from work.
    if mode == 'hist':
        shutil.rmtree(work / 'prepare', ignore_errors=True)
        shutil.copytree(prep, work / 'prepare')
    _train(work, output, device, loaders)


def train(mode, cutoff, output, device='cuda', loaders=4):
    # Compute the all-year threshold at most once and persist it in
    # chain_cap.json; both the all-year and every cutoff run read that value.
    ensure_chain_cap()
    if mode in ('full', 'holdout'):
        verify_all_year_sources()
    else:
        verify_sources()
    output = Path(output).resolve()
    # Work files must stay under training/runs because common.atomic enforces it.
    runs = BASE / 'runs'
    runs.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='p2_', dir=runs))
    try:
        log('BEGIN', dict(mode=mode, cutoff=cutoff, output=str(output)))
        _run_job(work, mode, cutoff, output, device, loaders)
        log('DONE', dict(output=str(output)))
    finally:
        # all memmaps are local to _run_job and are released on its return.
        shutil.rmtree(work, ignore_errors=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['full', 'holdout', 'hist'], required=True)
    p.add_argument('--cutoff', type=int, default=None)
    p.add_argument('--output', required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--loaders', type=int, default=4)
    a = p.parse_args()
    if a.mode == 'hist' and a.cutoff not in (2010, 2015, 2020):
        p.error('--cutoff must be 2010, 2015 or 2020 for the final T2 models')
    train(a.mode, a.cutoff, a.output, a.device, a.loaders)


if __name__ == '__main__':
    main()
