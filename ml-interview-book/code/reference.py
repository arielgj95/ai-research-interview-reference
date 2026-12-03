"""Small FP64 reference algorithms used for numerical checks of the manuscript.

These prioritize explicit contracts over speed. No framework/GPU dependency.
"""
from __future__ import annotations
import numpy as np

def softmax(x, axis=-1):
    """Finite logits/-inf only; all--inf slices have the defined output zero."""
    x=np.asarray(x,dtype=np.float64)
    if x.shape[axis]==0:raise ValueError('Empty normalization dimension')
    if np.isnan(x).any() or np.isposinf(x).any():raise ValueError('NaN/+inf unsupported')
    maximum=np.max(x,axis=axis,keepdims=True)
    safe=np.where(np.isneginf(maximum),0,maximum)
    values=np.exp(x-safe);den=values.sum(axis=axis,keepdims=True)
    return np.divide(values,den,out=np.zeros_like(values),where=den!=0)

def cross_entropy(logits,targets):
    """Mean over rows; finite (N,C) logits, integer targets in [0,C)."""
    z=np.asarray(logits,dtype=np.float64);t=np.asarray(targets)
    if z.ndim!=2 or z.shape[0]==0 or z.shape[1]==0:raise ValueError('Nonempty N,C required')
    if not np.isfinite(z).all() or t.shape!=(z.shape[0],):raise ValueError('Bad inputs')
    if not np.issubdtype(t.dtype,np.integer) or (t<0).any() or (t>=z.shape[1]).any():raise ValueError('Bad target')
    maximum=z.max(axis=1);shift=z-maximum[:,None]
    return np.mean(np.log(np.exp(shift).sum(axis=1))-shift[np.arange(len(t)),t])

def attention(q,k,v,query_positions=None,key_positions=None):
    """Causal grouped-query reference. Tensors are B,H,T,D, head groups contiguous."""
    q,k,v=[np.asarray(a,dtype=np.float64) for a in (q,k,v)]
    if q.ndim!=4 or k.ndim!=4 or v.ndim!=4:raise ValueError('Expected B,H,T,D')
    b,hq,tq,d=q.shape;bk,hk,tk,dk=k.shape
    if not hk or hq%hk or d!=dk or b!=bk or v.shape[:3]!=(b,hk,tk):raise ValueError('Incompatible shapes')
    qp=np.arange(tq) if query_positions is None else np.asarray(query_positions)
    kp=np.arange(tk) if key_positions is None else np.asarray(key_positions)
    if qp.shape!=(tq,) or kp.shape!=(tk,):raise ValueError('Position shapes')
    kr=np.repeat(k,hq//hk,axis=1);vr=np.repeat(v,hq//hk,axis=1)
    scores=np.einsum('bhqd,bhkd->bhqk',q,kr)/np.sqrt(d)
    scores=np.where(kp[None,:]<=qp[:,None],scores,-np.inf)
    return np.einsum('bhqk,bhkv->bhqv',softmax(scores),vr)

def online_attention(q,k,v,tile=3,mask=None):
    """2-D attention, no dropout, bool mask True=allowed; zero for empty rows."""
    q,k,v=[np.asarray(a,dtype=np.float64) for a in (q,k,v)]
    if q.ndim!=2 or k.ndim!=2 or v.ndim!=2 or q.shape[1]!=k.shape[1] or len(k)!=len(v):raise ValueError('Bad shapes')
    if tile<=0 or not len(k) or not q.shape[1]:raise ValueError('Positive dimensions required')
    if mask is None:mask=np.ones((len(q),len(k)),dtype=bool)
    mask=np.asarray(mask,dtype=bool)
    if mask.shape!=(len(q),len(k)):raise ValueError('Mask shape')
    result=np.zeros((len(q),v.shape[1]))
    for row,query in enumerate(q):
        maximum=-np.inf;den=0.;weighted=np.zeros(v.shape[1])
        for start in range(0,len(k),tile):
            end=min(start+tile,len(k));valid=mask[row,start:end]
            if not valid.any():continue
            score=(k[start:end]@query)/np.sqrt(q.shape[1])
            score=np.where(valid,score,-np.inf)
            new_max=max(maximum,score.max())
            scale=0. if den==0 else np.exp(maximum-new_max)
            weights=np.exp(score-new_max)
            weighted=scale*weighted+weights@v[start:end]
            den=scale*den+weights.sum();maximum=new_max
        if den:result[row]=weighted/den
    return result

def mlp_loss_grads(x,y,w1,b1,w2,b2):
    """Tanh MLP, mean squared error averaged over ALL batch/output entries."""
    h=np.tanh(x@w1+b1);pred=h@w2+b2;error=pred-y
    loss=np.mean(error**2);gp=2*error/error.size
    gh=(gp@w2.T)*(1-h*h)
    return loss,(x.T@gh,gh.sum(axis=0),h.T@gp,gp.sum(axis=0))

def merge_moments(a,b):
    """States are (nonnegative integer count, mean, sum squared deviations)."""
    na,ma,sa=a;nb,mb,sb=b
    if na==0:return b
    if nb==0:return a
    n=na+nb;delta=mb-ma
    return n,ma+delta*nb/n,sa+sb+delta*delta*na*nb/n

def gae(rewards,values,next_values,terminated,episode_end,gamma=.99,lam=.95):
    """Bootstrap across truncation; stop the eligibility trace at every episode end."""
    arrays=[np.asarray(a) for a in (rewards,values,next_values,terminated,episode_end)]
    r,v,nv,term,end=arrays
    if any(a.shape!=r.shape for a in arrays) or r.ndim!=1:raise ValueError('Expected equal 1-D arrays')
    if np.any(term & ~end):raise ValueError('Termination must end an episode')
    delta=r+gamma*(~term)*nv-v;adv=np.zeros_like(delta,dtype=float);carry=0.
    for t in range(len(r)-1,-1,-1):
        carry=delta[t]+gamma*lam*(not end[t])*carry;adv[t]=carry
    return adv

def token_weighted_ddp(local_gradient_sums,local_counts):
    """Algebraic model: averaged reducer applied to R/N-scaled local sums."""
    count=sum(local_counts)
    if count<=0:raise ValueError('Step contains no valid tokens')
    ranks=len(local_counts)
    if len(local_gradient_sums)!=ranks:raise ValueError('Rank mismatch')
    return np.mean([np.asarray(g)*ranks/count for g in local_gradient_sums],axis=0)
