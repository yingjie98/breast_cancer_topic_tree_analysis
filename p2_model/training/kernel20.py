"""Common training / inference features. Only numerical inputs enter the scorer."""
import heapq
import numpy as np
from numba import njit

NAMES=('log_area','stop','depth','ascend','descend','relative_ascend',
       'ic_distance','shared_info','toward_input','log_support','has_history',
       'direct_lift','area_lift','ancestor_mean','ancestor_max',
       'H_depth','H_ascend','H_descend','H_relative','log_node_size')
D=len(NAMES)


@njit(cache=True)
def lca(t,a,b):
    while t.h[a]>t.h[b]:
        a=t.par[a]
    while t.h[b]>t.h[a]:
        b=t.par[b]
    while a!=b:
        a=t.par[a]
        b=t.par[b]
    return a

@njit(cache=True,inline='always')
def within(t,v,x):
    # x is an actual endpoint, v may be a region or a STOP.
    j=t.left[len(t.par)+x]
    return t.left[v]<=j<t.left[v]+t.width[v]

@njit(cache=True,inline='always')
def model_width(t,v):
    # Keep J(root) on the geometric axis only. IC uses the same reference
    # population for every query, before removing its known STOP.
    n=len(t.par)
    if v==n:
        return 0
    return t.width[v]-(t.width[n] if v==0 else 0)

@njit(cache=True,inline='always')
def available(t,v,a):
    n=len(t.par)
    return model_width(t,v)-(t.width[n+a] if within(t,v,a) else 0)

@njit(cache=True,inline='always')
def lower(col,lo,hi,x):
    while lo<hi:
        mid=(lo+hi)//2
        if col[mid]<x:
            lo=mid+1
        else:
            hi=mid
    return lo

@njit(cache=True)
def history_mass(t,mem,s,v):
    lo=mem.ptr[s]
    hi=mem.ptr[s+1]
    left=t.left[v]
    right=left+t.width[v]
    if hi==lo or mem.col[lo]>=right or mem.col[hi-1]<left:
        return 0
    i=lower(mem.col,lo,hi,left)
    j=lower(mem.col,i,hi,right)
    return mem.prefix[j]-mem.prefix[i]

@njit(cache=True,inline='always')
def overlap_count(t,v,excluded):
    k=0
    for x in excluded:
        k+=int(within(t,v,x))
    return k

@njit(cache=True)
def context(t,mem,a,excluded):
    # Each history paper contributes 12 units. Training excludes the ENTIRE
    # current PMID, including siblings/ancestors, from both marginals and pairs.
    m=len(excluded)
    n=len(t.par)
    assert 0<a<n and t.width[n+a]>0
    src=np.empty((int(t.h[a])+1,3),np.float64)
    s=n+a
    for j in range(len(src)):
        c=overlap_count(t,s,excluded)
        src[j,0]=float(s)
        src[j,1]=float(c)
        val=mem.support[s]-(12.0*c/m if m else 0.0)
        if -1e-6<val<1e-6:
            val=0.0
        src[j,2]=val
        assert src[j,2]>=0
        s=a if s>=n else t.par[s]
    return src

@njit(cache=True)
def features(t,mem,a,excluded,src,v,f):
    n=len(t.par)
    x=v-n if v>=n else v
    l=lca(t,a,x)
    h=t.h[a]
    w=available(t,v,a)
    assert w>0 and h>0
    f[0]=np.log(w)
    f[1]=1.0 if v>=n else 0.0
    f[2]=t.h[x]/10.
    f[3]=(h-t.h[l])/10.
    f[4]=(t.h[x]-t.h[l])/10.
    f[5]=(h-t.h[l])/h
    ha=t.info[a]
    f[15]=t.info[x]
    f[16]=max(0.,ha-t.info[l])
    f[17]=max(0.,t.info[x]-t.info[l])
    f[18]=f[16]/ha if ha>0 else 0.
    # Static node existence/scale from the complete frozen tree.  This is
    # deliberately separate from dynamic pair support in f9:f15.
    f[19]=np.log1p(float(t.width[x]))
    wl=float(model_width(t,l))
    f[6]=np.log(wl**2/(float(model_width(t,a))*model_width(t,x)))
    f[7]=np.log(model_width(t,0)/wl)
    f[8]=1.0 if x==l else 0.0
    m=len(excluded)
    cv=overlap_count(t,v,excluded)
    support=mem.support[v]-(12.0*cv/m if m else 0.0)
    if -1e-6<support<1e-6:
        support=0.0
    assert support>=0
    f[9]=np.log1p(support/12.)
    f[10]=1.0 if support>0 else 0.0
    f[11]=f[12]=f[13]=f[14]=0.
    if not support:
        return
    total=mem.support[0]-(12.0 if m else 0.0)
    for i in range(len(src)):
        s=int(src[i,0])
        ss=src[i,2]
        if ss==0:
            continue
        mass=history_mass(t,mem,s,v)
        if m and cv and src[i,1]:
            both=0
            for item in excluded:
                if within(t,v,item) and within(t,s,item):
                    both+=1
            mass-=(src[i,1]*cv-both)*(12.0/(m*(m-1)))
            if -1e-6<mass<1e-6:
                mass=0.0
        assert mass>=0
        if mass:
            lift=np.log1p(float(mass)*total/(float(ss)*support))
            if i<2:
                f[11+i]=lift
            else:
                f[13]+=lift
                f[14]=max(f[14],lift)
    f[13]/=max(1,len(src)-2)

@njit(cache=True,nogil=True)
def search(t,mem,a,beta,k,blocked):
    """One union traversal of up to five mass-bounded priority queues. Ties use
    a fixed per-node permutation. Frontier entries bound every descendant."""
    n=len(t.par)
    routes=len(beta)
    assert 1<=routes<=5 and beta.shape[1]==D and 0<a<n and t.width[n+a]>0
    empty=np.empty(0,np.int32)
    src=context(t,mem,a,empty)
    top=np.empty((routes,k),np.int32)
    logp=np.empty((routes,k),np.float64)
    keep=[[(np.float64(0.),np.int64(0),np.int64(0))] for i in range(routes)]
    for j in range(routes):
        keep[j].pop()
    frontier=[(0.,np.int64(0),0.,0.,0.,0.,0.)]
    f=np.empty(D,np.float64)
    buf=np.empty((16,5),np.float64)
    mx=np.empty(5,np.float64)
    z=np.empty(5,np.float64)
    cut=np.full(5,np.inf)
    cut[:routes]=-np.inf
    work=np.empty(5,np.float64)
    while frontier:
        neg,v,b0,b1,b2,b3,b4=heapq.heappop(frontier)
        mc=cut[0]
        for j in range(1,5):
            if cut[j]<mc:
                mc=cut[j]
        if -neg<mc:
            break
        work[0],work[1],work[2],work[3],work[4]=b0,b1,b2,b3,b4
        all_below=True
        for j in range(routes):
            if work[j]>=cut[j]:
                all_below=False
        if all_below:
            continue
        if v>=n:
            x=np.int64(v-n)
            assert x!=a and x>0
            # Skip only the terminal, never its subtree or the softmax denominator.
            key_id=np.int64(a)*n+x
            pos=lower(blocked,0,len(blocked),key_id)
            if pos<len(blocked) and blocked[pos]==key_id:
                continue
            for j in range(routes):
                if work[j]<cut[j]:
                    continue
                key=(work[j],-np.int64(t.tie[x]),x)
                if len(keep[j])<k:
                    heapq.heappush(keep[j],key)
                elif key>keep[j][0]:
                    heapq.heapreplace(keep[j],key)
                if len(keep[j])==k:
                    cut[j]=keep[j][0][0]
            continue
        start=t.ptr[v]
        size=t.ptr[v+1]-start
        # Every remaining deterministic transition has probability one.
        # In particular, avoid evaluating an entire feature row at each leaf.
        if size==1:
            u=np.int64(t.edges[start])
            assert available(t,u,a)>0
            heapq.heappush(frontier,(neg,u,b0,b1,b2,b3,b4))
            continue
        if size>len(buf):
            buf=np.empty((size,5),np.float64)
        if routes<5:
            buf[:size,routes:]=-np.inf
        mx[:]=-np.inf
        for i in range(size):
            u=t.edges[start+i]
            if available(t,u,a)==0:
                for j in range(routes):
                    buf[i,j]=-np.inf
                continue
            features(t,mem,a,empty,src,u,f)
            for j in range(routes):
                y=f[0]
                for d in range(D):
                    y+=beta[j,d]*f[d]
                buf[i,j]=y
                mx[j]=max(mx[j],y)
        for j in range(routes):
            s=0.
            for i in range(size):
                s+=np.exp(buf[i,j]-mx[j])
            z[j]=np.log(s)
        for i in range(size):
            bound=-np.inf
            for j in range(routes):
                p=work[j]+((buf[i,j]-mx[j])-z[j])
                buf[i,j]=p
                if p>=cut[j]:
                    bound=max(bound,p)
            if bound>-np.inf:
                u=np.int64(t.edges[start+i])
                while u<n and t.ptr[u+1]-t.ptr[u]==1:
                    u=np.int64(t.edges[t.ptr[u]])
                heapq.heappush(frontier,(-bound,u,buf[i,0],buf[i,1],buf[i,2],
                                         buf[i,3],buf[i,4]))
    for j in range(routes):
        assert len(keep[j])==k
        for i in range(k-1,-1,-1):
            p,_,x=heapq.heappop(keep[j])
            logp[j,i]=p
            top[j,i]=x
    return top,logp

@njit(cache=True,nogil=True)
def search_many(t,mem,known,beta,k,blocked):
    top=np.empty((len(known),len(beta),k),np.int32)
    scores=np.empty((len(known),len(beta),k),np.float64)
    for i in range(len(known)):
        top[i],scores[i]=search(t,mem,int(known[i]),beta,k,blocked)
    return top,scores
