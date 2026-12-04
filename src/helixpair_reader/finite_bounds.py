"""Finite-input bounds for independent, positive single-factor selection weights."""
from itertools import product
import math

import numpy as np
from scipy.special import rel_entr


def bern_kl(p, x):
    return float(rel_entr(p, x) + rel_entr(1-p, 1-x))


def mass_interval(p, radius):
    """Outer bracket for {x: d(p||x) <= radius}, including p=0 and p=1."""
    if not 0 <= p <= 1 or radius < 0:
        raise ValueError("Invalid probability or KL radius")
    if radius == 0:
        return p, p
    ends = []
    for exterior in [0., 1.]:
        inner, outer = p, exterior
        if bern_kl(p, outer) > radius:
            for _ in range(64):
                mid = (inner + outer) / 2
                if bern_kl(p,mid) <= radius:
                    inner = mid
                else:
                    outer = mid
        ends.append(outer)
    return tuple(ends)


def kl_box(q, selected, centre, tau):
    q, p, w0 = map(lambda x: np.asarray(x,dtype=float), (q,selected,centre))
    if np.any(q<=0) or np.any(w0<=0) or np.any(p<0) or tau<0:
        raise ValueError("Positive known input support and normalized reference required")
    if not (np.isclose(q.sum(),1) and np.isclose(p.sum(),1) and np.isclose(q @ w0,1)):
        raise ValueError("Distributions and centre weights must be normalized")
    radius = max(0.,float(rel_entr(p,q*w0).sum()))+tau
    return np.array([mass_interval(x,radius) for x in p])/q[:,None]


def box_max(matrix, left, right):
    """max f^T matrix h. Enumerate the shorter side; solve the other side by its signs."""
    matrix, left, right = (np.asarray(x,dtype=float) for x in (matrix,left,right))
    if matrix.shape!=(len(left),len(right)) or np.any(left[:,0]>left[:,1]) or np.any(right[:,0]>right[:,1]):
        raise ValueError("Check dimensions and interval ordering")
    if len(left)>len(right):
        value,h,f = box_max(matrix.T,right,left)
        return value,f,h
    best = -math.inf
    for f in product(*left):
        f=np.array(f)
        a=f@matrix
        h=np.where(a>=0,right[:,1],right[:,0])
        value=float(a@h)
        if value>best:
            best, best_f,best_h=value,f,h
    return best,best_f,best_h


def log_upper(pg,pb,left,right):
    """Conservative numerical upper bracket, conditional on positive background mass."""
    pg,pb=map(lambda x:np.asarray(x,dtype=float),(pg,pb))
    if pg.shape!=pb.shape or np.any(pg<0) or np.any(pb<0) or not np.isclose(pg.sum(),1) or not np.isclose(pb.sum(),1):
        raise ValueError("Expected two normalized joint opportunity tables")
    if np.array_equal(pg,pb):
        return 0.
    if left[:,0] @ pb @ right[:,0] <=0:
        return math.inf
    # Add a rounding guard before accepting a negative sign (all terms are bounded).
    def upper_sign(t):
        value=box_max(pg-t*pb,left,right)[0]
        guard=32*np.finfo(float).eps*(pg.size+len(left)+len(right))*(left[:,1]@(pg+t*pb)@right[:,1])
        return value+guard
    lo,hi=0.,1.
    while upper_sign(hi)>=0:
        hi*=2
        if not math.isfinite(hi):
            return math.inf
    for _ in range(55):
        mid=(lo+hi)/2
        if upper_sign(mid)>=0: lo=mid
        else: hi=mid
    return math.log(hi)


def unrestricted_interval(pg,pb):
    pg,pb=np.array(pg),np.array(pb)
    mask=(pg+pb)>0
    ratios=np.divide(pg[mask],pb[mask],out=np.full(mask.sum(),np.inf),where=pb[mask]>0)
    with np.errstate(divide="ignore"):
        return tuple(np.log([ratios.min(),ratios.max()]))


def binary_ends(q,p,tau):
    """Exact normalized KL feasible line segment for two input states, neutral centre."""
    k=bern_kl(p[0],q[0])+tau
    return [np.array([x,1-x])/q for x in mass_interval(p[0],k)]


def log_ratio(pg,pb,f,h):
    return float(np.log((f@pg@h)/(f@pb@h)))


def control_results():
    import pandas as pd
    rows=[]
    for name,q,pg,pb in [
        ("jointly balanced",np.array([.5,.5]),np.full((2,2),.25),np.full((2,2),.25)),
        ("margins only",np.array([.5,.5]),np.diag([.5,.5]),np.array([[0,.5],[.5,0]])),
        ("shared rare input",np.array([.995,.005]),np.diag([.995,.005]),np.outer([.995,.005],[.995,.005]))]:
        for tau in [0.,.005,.02,.05]:
            boxes=kl_box(q,q,np.ones(2),tau)
            ends=binary_ends(q,q,tau)
            true=max(log_ratio(pg,pb,f,h) for f,h in product(ends,repeat=2))
            near=[.95*f+.05 for f in ends]
            search=max(log_ratio(pg,pb,f,h) for f,h in product(near,repeat=2))
            upper=log_upper(pg,pb,boxes,boxes)
            assert search<=true+1e-11 and true<=upper+1e-11
            rows.append(dict(design=name,tau=tau,L=search,exact_supremum=true,U=upper,gap=upper-search,
                             unrestricted_lower=unrestricted_interval(pg,pb)[0],unrestricted_upper=unrestricted_interval(pg,pb)[1]))
    data=pd.DataFrame(rows)
    a=data[(data.design=="margins only")&(data.tau==.02)].iloc[0]
    assert abs(a.exact_supremum-np.log(2*np.exp(.04)-1))<1e-12
    assert a.U<.10 and a.L>=.05
    assert abs(log_ratio(np.diag([.5,.5]),np.array([[0,.5],[.5,0]]),np.array([1,2]),np.array([1,2]))-math.log(1.25))<1e-12
    rng=np.random.default_rng(20261201)
    for n,m in [(2,2),(2,3),(3,2),(3,4),(4,3)]:
        for _ in range(12):
            c=rng.normal(size=(n,m)); f=np.sort(rng.uniform(.15,3,(n,2)),axis=1); h=np.sort(rng.uniform(.15,3,(m,2)),axis=1)
            exhaustive=max(np.array(a)@c@b for a in product(*f) for b in product(*h))
            assert np.isclose(box_max(c,f,h)[0],exhaustive,rtol=1e-12,atol=1e-12)
    return data
