"""Independent invariants and finite-difference checks; run with unittest."""
import unittest
import numpy as np
from numpy.testing import assert_allclose
from reference import (softmax,cross_entropy,attention,online_attention,
                       mlp_loss_grads,merge_moments,gae,token_weighted_ddp)

class NumericalChecks(unittest.TestCase):
    def test_softmax_extremes_and_shift_invariance(self):
        x=np.array([[1000,1001],[-np.inf,-np.inf],[1,-np.inf]])
        p=softmax(x);assert_allclose(p[0],[1/(1+np.e),np.e/(1+np.e)])
        assert_allclose(p[1],[0,0]);assert_allclose(p[2],[1,0])
        assert_allclose(softmax(x[:1]-1000),p[:1])
        for value in [np.nan,np.inf]:
            with self.assertRaises(ValueError):softmax([[value,0]])

    def test_cross_entropy_gradient(self):
        rng=np.random.default_rng(2);z=rng.normal(size=(5,7));t=np.arange(5)
        direction=rng.normal(size=z.shape);gradient=softmax(z)
        gradient[np.arange(len(t)),t]-=1;gradient/=len(t)
        eps=1e-5;fd=(cross_entropy(z+eps*direction,t)-cross_entropy(z-eps*direction,t))/(2*eps)
        assert_allclose(fd,np.sum(gradient*direction),rtol=1e-8,atol=1e-9)

    def test_online_attention_matches_independent_dense_formula(self):
        rng=np.random.default_rng(3);q=rng.normal(size=(7,5))*20;k=rng.normal(size=(11,5))*20;v=rng.normal(size=(11,4))
        mask=rng.random((7,11))>.4;mask[0]=False
        score=q@k.T/np.sqrt(5);expected=softmax(np.where(mask,score,-np.inf))@v
        for tile in [1,2,3,7,16]:assert_allclose(online_attention(q,k,v,tile,mask),expected,atol=1e-12)

    def test_gqa_cached_decoding_preserves_positions(self):
        rng=np.random.default_rng(4);b,hq,hk,t,d=2,6,2,9,4
        q=rng.normal(size=(b,hq,t,d));k=rng.normal(size=(b,hk,t,d));v=rng.normal(size=(b,hk,t,3))
        full=attention(q,k,v);steps=[]
        for i in range(t):
            steps.append(attention(q[:,:,i:i+1],k[:,:,:i+1],v[:,:,:i+1],np.array([i]),np.arange(i+1)))
        assert_allclose(np.concatenate(steps,axis=2),full,atol=1e-12)
        # Two-token chunk after a prefix also needs absolute query positions.
        chunk=attention(q[:,:,5:7],k[:,:,:7],v[:,:,:7],np.arange(5,7),np.arange(7))
        assert_allclose(chunk,full[:,:,5:7],atol=1e-12)

    def test_mlp_every_parameter_direction(self):
        rng=np.random.default_rng(5);x=rng.normal(size=(6,3));y=rng.normal(size=(6,2))
        params=[rng.normal(size=s)*.2 for s in [(3,4),(4,),(4,2),(2,)]]
        _,gradients=mlp_loss_grads(x,y,*params)
        for i,(parameter,gradient) in enumerate(zip(params,gradients)):
            direction=rng.normal(size=parameter.shape);eps=1e-5
            plus=[a.copy() for a in params];minus=[a.copy() for a in params]
            plus[i]+=eps*direction;minus[i]-=eps*direction
            fd=(mlp_loss_grads(x,y,*plus)[0]-mlp_loss_grads(x,y,*minus)[0])/(2*eps)
            assert_allclose(fd,np.sum(gradient*direction),rtol=2e-7,atol=1e-9)

    def test_welford_large_offset_and_empty_identity(self):
        x=1e9+np.array([-3,-1,1,3],dtype=float);state=(0,0.,0.)
        for value in x:state=merge_moments(state,(1,value,0.))
        self.assertEqual(state[0],4);assert_allclose(state[1],1e9);assert_allclose(state[2]/4,5)
        self.assertEqual(merge_moments(state,(0,0.,0.)),state)

    def test_gae_termination_differs_from_truncation(self):
        args=([0.],[2.],[3.])
        assert_allclose(gae(*args,np.array([False]),np.array([True]),gamma=.9),[.7])
        assert_allclose(gae(*args,np.array([True]),np.array([True]),gamma=.9),[-2])
        # A second episode must not leak its advantage through the first end.
        a=gae([0.,100.],[2.,0.],[3.,0.],np.array([False,True]),np.array([True,True]),gamma=.9)
        assert_allclose(a,[.7,100.])

    def test_unequal_token_counts_and_repartition(self):
        assert_allclose(token_weighted_ddp([np.array([2.]),np.array([0.])],[1,3]),[.5])
        gradients=np.arange(30,dtype=float).reshape(10,3)
        for cuts in [(1,4),(2,7),(3,9)]:
            parts=np.split(gradients,cuts)
            assert_allclose(token_weighted_ddp([p.sum(0) for p in parts],[len(p) for p in parts]),gradients.mean(0))

if __name__=='__main__':unittest.main()
