"""Fixed discounted-return atoms with expectation-preserving interpolation.

No silent clipping: Bellman mass leaving the declared support is an error.
"""
import torch
from torch import nn


class ReturnSupport(nn.Module):
    def __init__(self, atoms=51, r_max=15., gamma=.99):
        super().__init__()
        if atoms<2 or r_max<=0 or not 0<gamma<=1:
            raise ValueError('Invalid return support')
        self.atoms,self.r_max,self.gamma=atoms,float(r_max),float(gamma)
        self.register_buffer('values',torch.linspace(0,r_max,atoms))

    def mean(self,p):
        return p@self.values

    def _indices(self,y):
        if not torch.isfinite(y).all() or (y<0).any() or (y>self.r_max).any():
            raise ValueError('Return/Bellman target outside fixed support')
        x=y/self.r_max*(self.atoms-1)
        lo=x.floor().long();hi=x.ceil().long()
        return lo,hi,x-lo

    def labels(self,y):
        lo,hi,alpha=self._indices(y.float())
        p=y.new_zeros(*y.shape,self.atoms,dtype=torch.float32)
        p.scatter_add_(-1,lo[...,None],(1-alpha)[...,None])
        p.scatter_add_(-1,hi[...,None],alpha[...,None])
        return p

    def bellman_project(self,p,reward,done):
        if p.shape!=(*reward.shape,self.atoms) or done.shape!=reward.shape:
            raise ValueError('Bellman batch shapes disagree')
        if not torch.isfinite(p).all() or (p<0).any():
            raise ValueError('Invalid next-state probability')
        torch.testing.assert_close(p.sum(-1),torch.ones_like(reward),atol=2e-5,rtol=2e-5)
        shifted=reward[...,None].float()+self.gamma*(~done.bool())[...,None]*self.values
        lo,hi,alpha=self._indices(shifted)
        result=torch.zeros_like(p)
        result.scatter_add_(-1,lo,p*(1-alpha))
        result.scatter_add_(-1,hi,p*alpha)
        return result
