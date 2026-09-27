import unittest
import torch
import numpy as np
from verl.workers.actor.causal_window_probe import gather_window
from tools.rcvt_representation_probe import ValueProbe,ARMS


class TestRepresentationProbe(unittest.TestCase):
    def test_window_never_uses_action_or_padding(self):
        h=torch.arange(12.).view(1,12,1);starts=torch.tensor([[3,8]])
        attn=torch.tensor([[0,1,1,1,1,1,1,1,1,1,0,0]])
        w,m=gather_window(h,starts,attn,torch.ones_like(starts,dtype=torch.bool),4)
        self.assertEqual(w[0,0,:,0].tolist(),[0.,0.,1.,2.])
        self.assertEqual(w[0,1,:,0].tolist(),[4.,5.,6.,7.])
        h[:,8:]=999
        new,_=gather_window(h,starts,attn,torch.ones_like(starts,dtype=torch.bool),4)
        torch.testing.assert_close(w,new,atol=0,rtol=0)
        self.assertEqual(m[0,0].tolist(),[False,False,True,True])

    def test_clock_residual_initialization_and_categorical_mean(self):
        h=torch.randn(2,3,4)
        model=ValueProbe(4,ARMS['scalar_clock_residual_w32'],4.,[3.,4.,5.])
        torch.testing.assert_close(model(h),torch.tensor([[3.,4.,5.],[3.,4.,5.]]))
        categorical=ValueProbe(4,ARMS['categorical_vonly_w32'],4.,[3.,4.,5.])
        torch.testing.assert_close(categorical(h),torch.full((2,3),7.5))

    def test_parameter_matching_and_complete_shuffle(self):
        count=lambda a:sum(p.numel() for p in ValueProbe(2048,ARMS[a],4.,[4.]*41).parameters())
        self.assertLess(abs(count('scalar_w33_d1_matched')/count('categorical_vonly_w32')-1),.02)
        rng=np.random.default_rng(2026);visits=np.zeros(384)
        for _ in range(20):
            order=rng.permutation(384)
            for start in range(0,384,8):visits[order[start:start+8]]+=1
        np.testing.assert_array_equal(visits,np.full(384,20))


if __name__=='__main__':unittest.main()
