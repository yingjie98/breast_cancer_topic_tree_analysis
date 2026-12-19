from time import perf_counter

from typing import NamedTuple

import numpy as np

from numba import get_num_threads, njit, prange

from common import CACHE, BAD, CFG, arr, mmap, require, save, log

class Tree(NamedTuple):
    par: np.ndarray
    h: np.ndarray
    width: np.ndarray
    left: np.ndarray
    ptr: np.ndarray
    edges: np.ndarray
    order: np.ndarray
    tie: np.ndarray
    info: np.ndarray

class History(NamedTuple):
    ptr: np.ndarray
    col: np.ndarray
    prefix: np.ndarray
    support: np.ndarray

def dump(d,x):
    for field,v in x._asdict().items():
        arr(d/(field+'.npy'),v)

def load(d,typ):
    return typ(*(mmap(d/(s+'.npy')) for s in typ._fields))

@njit(cache=True,parallel=True)
def _place_level(parents,width,ptr,edges,left):
    # Each parent has already been placed. Its child list is private to it.
    errors=0
    for i in prange(len(parents)):
        p=parents[i]
        cursor = left[p]
        for j in range(ptr[p],ptr[p+1]):
            child = edges[j]
            left[child] = cursor
            cursor += width[child]
        errors+=int(cursor!=left[p]+width[p])
    return errors

def geometry(par,h,u):
    n=len(par)
    require(par[0]==h[0]==0 and np.all(h[1:]==h[par[1:]]+1), 'parent levels')
    # A root-only paper owns a geometric STOP, never a conditional example.
    # One paper-terminal occurrence is one unit. Never truncate fractional
    # angles or allocate the parent's own STOP units to the last child.
    require(u.shape==(n,) and np.issubdtype(u.dtype,np.integer) and (u>=0).all(),
            'expected nonnegative integer terminal counts')
    limit=np.iinfo(np.int32).max
    require(u.max()<=limit,'terminal count exceeds coordinate capacity')
    units=int(u.sum(dtype=np.int64))
    require(0<units<=limit,'invalid or overflowing root width')
    par=par.astype('i4')
    h=h.astype('i4')
    w=np.r_[u,u].astype('i4')
    # Only terminal identities are doubled, never their contribution to the root.
    order=np.argsort(h,kind='stable').astype('i4')
    cuts=np.searchsorted(h[order],np.arange(h.max()+2))
    for level in reversed(range(1,len(cuts)-1)):
        vertices=order[cuts[level]:cuts[level+1]]
        np.add.at(w,par[vertices],w[vertices])
    order=order[w[order]>0]
    children=order[1:]
    children=children[np.lexsort((children,-w[children],par[children]))]
    stops=np.flatnonzero(u).astype('i4')
    parents=np.r_[par[children],stops]
    edges=np.r_[children,n+stops][np.argsort(parents,kind='stable')].astype('i4')
    ptr=np.r_[0,np.cumsum(np.bincount(parents,minlength=n))].astype('i4')
    left=np.full(2*n,-1,'i4')
    left[0]=0
    # Recompute boundaries after pruning. Complete each depth before the next.
    cuts=np.searchsorted(h[order],np.arange(h.max()+2))
    for lo,hi in zip(cuts[:-1],cuts[1:]):
        if hi>lo:
            require(_place_level(order[lo:hi],w,ptr,edges,left)==0,'child mass')
    require(int(w[0])==units and (left[order]>=0).all(),'angular mass or placement')
    sj=stops[np.argsort(left[n+stops])]
    require(np.array_equal(left[n+sj],np.cumsum(u[sj])-u[sj]), 'J gap or overlap')
    tie=np.random.default_rng(CFG['seed']).permutation(n).astype('i4')
    # info is a width-based coordinate. Effective STOP depth is defined in fit20.
    total=units-int(u[0])
    info=np.zeros(n,'d')
    if total>1:
        v=order[1:]
        info[v]=np.log(total/w[v].astype('d'))/np.log(total)
    require((info[order]>=0).all() and (info[order]<=1+1e-12).all(),'H bounds')
    return Tree(par,h,w,left,ptr,edges,order,tie,info)

def geometry_stats(tree):
    n=len(tree.par)
    stops=tree.width[n+1:]  # J(root) is geometric only.
    present=stops>0
    internal=present&(tree.width[1:n]>stops)
    return dict(active=len(tree.order),units=int(tree.width[0]),
                root_stop_units=int(tree.width[n]),model_units=int(stops.sum()),
                endpoints=int(present.sum()),leaf=int((present&~internal).sum()),
                internal=int(internal.sum()),internal_mass=int(stops[internal].sum()))

@njit(cache=True,parallel=True)
def _place_papers(papers,ids,indptr,indices,left,width):
    # Each iteration owns a unique paper row. Round 17 keeps every terminal
    # chain; rows are right-padded with -1 and sorted by the left coordinate.
    invalid=np.zeros(len(ids),np.uint8)
    for j in prange(len(ids)):
        i=ids[j]
        m=indptr[i+1]-indptr[i]
        # An assertion in the worker loop forces Numba to serialize it.
        if m>papers.shape[1]:
            invalid[j]=2
            continue
        for k in range(m):
            papers[i,k]=indices[indptr[i]+k]
        for k in range(1,m):
            v=papers[i,k]
            r=k
            while r>0 and left[papers[i,r-1]]>left[v]:
                papers[i,r]=papers[i,r-1]
                r-=1
            papers[i,r]=v
        for k in range(m):
            v=papers[i,k]
            if v<=0 or (k+1<m and left[v]+width[v]>left[papers[i,k+1]]):
                invalid[j]=1
    return invalid

def prepare(out,d,opt):
    from scipy import sparse
    par,h,yr,pm=(mmap(CACHE/(f+'.npy')) for f in ['par','lev','year','pid'])
    h=h.astype('i4')-1
    bad=mmap(BAD)
    n=len(par)
    require(n==1012341 and len(pm)==len(np.unique(pm))==len(yr)==248366
            and bad.shape==yr.shape and bad.dtype==np.bool_, 'source cardinality')
    x=sparse.load_npz(CACHE/'X.npz').tocsr().astype('i4')
    require(x.shape==(n,len(pm)) and x.has_canonical_format and
            x.nnz==7413622 and (x.data==1).all() and x.minimum(x[par]).nnz==x.nnz,
            'non-binary or not ancestor closed')
    # Closure makes the union of direct child papers equal to all descendants.
    xx=x.tocoo()
    mask=xx.row!=0
    cover=sparse.csr_matrix((np.ones(int(mask.sum()),'i4'),
                            (par[xx.row[mask]],xx.col[mask])),shape=x.shape)
    cover.data[:]=1
    end=(x-cover).T.tocsr()
    end.eliminate_zeros()
    end.sort_indices()
    require((end.data==1).all() and end.nnz+cover.nnz==x.nnz,'bad frontier')
    del x,xx,cover,mask
    count=np.diff(end.indptr)
    clean=(count<=9)&~bad&(yr<=2025)
    require((count[clean]>0).all() and clean.sum()==238108,'quality counts')
    # The canonical CSR rows are sorted, so only the first entry can be zero.
    nonempty=np.flatnonzero(count)
    root_rows=nonempty[end.indices[end.indptr[nonempty]]==0]
    require((count[root_rows]==1).all(),'root STOP must be the only terminal')
    u=np.bincount(end[clean].indices,minlength=n)
    start=perf_counter()
    tree=geometry(par,h,u)
    timings=dict(geometry_seconds=perf_counter()-start)
    dump(d,tree)
    ids=np.flatnonzero(clean&(count>=2))
    max_chains=int(count[ids].max())
    papers=np.full((len(pm),max_chains),-1,'i4')
    timings.update(max_chains=max_chains)
    start=perf_counter()
    invalid=_place_papers(papers,ids,end.indptr,end.indices,tree.left,tree.width)
    timings['placement_seconds']=perf_counter()-start
    require(not invalid.any(),('root, nested terminal or row overflow',ids[invalid!=0][:5]))
    stats=geometry_stats(tree)
    stats.update(eligible=len(ids),max_chains=max_chains,clean_papers=int(clean.sum()))
    # These sentinels belong to the pinned input version, including apply.
    # 63 is the maximum over all raw papers; the eligible multi-chain rows
    # (clean and count<=9) have a maximum of 9.  The matrix is allocated from
    # this observed eligible maximum, not from the unfiltered raw maximum.
    require(stats==dict(active=939517,units=710127,root_stop_units=0,model_units=710127,
                        endpoints=673602,leaf=648309,internal=25293,internal_mass=52890,
                        eligible=233968,max_chains=9,clean_papers=238108),stats)
    arr(d/'papers.npy',papers)
    arr(d/'raw_counts.npy',count)
    keep=(papers>0).sum(1)
    save(d/'retention.json',dict(source=len(pm),removed=int((~clean).sum()),
        kept_single=int((clean&(count==1)).sum()),eligible_multi=len(ids),
        raw_multi_terminals=int(count[ids].sum()),kept_multi_terminals=int(keep.sum()),
        cut_terminals=0,directed=int((keep*(keep-1)).sum())))
    # Raw terminal maps are retained for frozen edge exclusions. Only
    # eligible PMID rows are ever read by block_keys.
    arr(d/'rawptr.npy',end.indptr)
    arr(d/'rawends.npy',end.indices)
    require((tree.info[papers[papers>0]]>0).all(),'zero information in a multi-chain paper')
    save(d/'geometry.json',stats)
    save(d/'timing.json',timings)
    log('geometry',stats)

@njit(cache=True,parallel=True)
def _make_rows(papers,ids,offsets):
    total=offsets[-1]
    src=np.empty(total,'i4')
    dst=np.empty(total,'i4')
    mass=np.empty(total,'f8')
    for j in prange(len(ids)):
        i=ids[j]
        k=offsets[j]
        m=0
        for a in papers[i]:
            if a>=0:
                m+=1
        for a in papers[i]:
            if a<0:
                break
            for b in papers[i]:
                if b>=0 and a!=b:
                    src[k],dst[k],mass[k]=a,b,12.0/(m*(m-1))
                    k+=1
    return src,dst,mass

@njit(cache=True,parallel=True)
def _count_blocks(par,src,bounds,cursors):
    n=len(par)
    for block in prange(len(bounds)-1):
        for k in range(bounds[block],bounds[block+1]):
            a=src[k]
            cursors[block,n+a]+=1
            while a:
                cursors[block,a]+=1
                a=par[a]

@njit(cache=True,parallel=True)
def _row_offsets(cursors,ptr):
    # Reuse block counts as relative write offsets. Only the global CSR
    # offsets can exceed the number of original pairs, so those use int64.
    for v in prange(cursors.shape[1]):
        size=0
        for block in range(cursors.shape[0]):
            count=cursors[block,v]
            cursors[block,v]=size
            size+=count
        ptr[v+1]=size

@njit(cache=True,parallel=True)
def _fill_blocks(par,left,src,dst,mass,bounds,cursors,ptr,col,weights):
    n=len(par)
    for block in prange(len(bounds)-1):
        for k in range(bounds[block],bounds[block+1]):
            a=src[k]
            target=left[n+dst[k]]
            v=n+a
            while v:
                j=ptr[v]+cursors[block,v]
                col[j]=target
                weights[j]=mass[k]
                cursors[block,v]+=1
                v=a if v>=n else par[v]

def _expand(tree,src,dst,mass,timings=None):
    # Consecutive blocks preserve stable target order, including equal targets.
    # Even if several blocks share an ancestor, their write spans are disjoint.
    n=len(tree.par)
    require(len(src)==len(dst)==len(mass)<=np.iinfo(np.int32).max,'pair count')
    blocks=min(get_num_threads(),max(1,len(src)),max(1,(192*1024**2)//(2*n*4)))
    bounds=np.arange(blocks+1,dtype=np.int64)*len(src)//blocks
    cursors=np.zeros((blocks,2*n),np.int32)
    ptr=np.empty(2*n+1,np.int64)
    ptr[0]=0
    _count_blocks(tree.par,src,bounds,cursors)
    _row_offsets(cursors,ptr)
    np.cumsum(ptr,out=ptr)
    col=np.empty(ptr[-1],np.int32)
    weights=np.empty(ptr[-1],np.float64)
    _fill_blocks(tree.par,tree.left,src,dst,mass,bounds,cursors,ptr,col,weights)
    if timings is not None:
        timings.update(blocks=blocks,cursor_bytes=cursors.nbytes,pairs=len(src),entries=len(col))
    return ptr,col,weights

def history(tree,papers,ids,timings=None):
    start=perf_counter()
    rows=papers[ids]
    sizes=(rows>0).sum(axis=1)
    require((sizes>=2).all() and not (rows==0).any(),'root or incomplete history row')
    offsets=np.r_[np.int64(0),np.cumsum(sizes*(sizes-1),dtype=np.int64)]
    src,dst,mass=_make_rows(papers,ids,offsets)
    built=perf_counter()
    order=np.argsort(tree.left[len(tree.par)+dst],kind='stable')
    src,dst,mass=src[order],dst[order],mass[order]
    del order
    sorted_at=perf_counter()
    ptr,col,weight=_expand(tree,src,dst,mass,timings)
    expanded=perf_counter()
    prefix=np.empty(len(weight)+1,np.float64)
    prefix[0]=0
    np.cumsum(weight,dtype=np.float64,out=prefix[1:])
    support=np.diff(prefix[ptr]).astype('f8')
    require(np.isclose(support[len(tree.par):].sum(),len(ids)*12,
                       rtol=1e-10,atol=1e-5),'pair mass')
    support[0]=len(ids)*12
    if timings is not None:
        timings.update(pairs_seconds=built-start,sort_seconds=sorted_at-built,
                       expand_seconds=expanded-sorted_at,prefix_seconds=perf_counter()-expanded)
    return History(ptr,col,prefix,support)

@njit(cache=True,parallel=True)
def _raw_pairs(ids,ptr,ends,n,offsets):
    keys=np.empty(offsets[-1],np.int64)
    for i in prange(len(ids)):
        p=ids[i]
        start=offsets[i]
        for j in range(ptr[p],ptr[p+1]):
            for k in range(ptr[p],ptr[p+1]):
                if j!=k:
                    keys[start]=np.int64(ends[j])*n+ends[k]
                    start+=1
    return keys

def block_keys(ids,ptr,ends,n):
    m=ptr[ids+1]-ptr[ids]
    require(len(m)>0 and m.min()>=2 and m.max()<=63,'raw terminal counts')
    offsets=np.r_[np.int64(0),np.cumsum(m*(m-1),dtype='i8')]
    keys=np.unique(_raw_pairs(ids,ptr,ends,n,offsets))
    require(len(keys)>0 and len(keys)%2==0,'raw directed pairs')
    require(known(keys,n,keys%n,keys//n).all(),'asymmetric pre-truncation blockers')
    require(keys.min()>=n and keys.max()<n*n and np.all(keys%n>0),'invalid blocking key')
    return keys

def known(keys,n,a,b):
    q=np.asarray(a,dtype='i8')*n+b
    # Sorted unique directed keys. Do not allocate a dense endpoint matrix.
    i=np.searchsorted(keys,q)
    return keys[np.minimum(i,len(keys)-1)]==q if len(keys) else np.zeros_like(q,dtype=bool)
