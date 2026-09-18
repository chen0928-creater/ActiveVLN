"""CPU-only tests: LR override must not reset Adam or scheduler position."""
import copy
import importlib.util
import pathlib
import unittest

import torch

path = pathlib.Path(__file__).resolve().parents[2] / 'verl/utils/checkpoint/resume_lr.py'
spec = importlib.util.spec_from_file_location('resume_lr', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ResumeLRTest(unittest.TestCase):
    def make(self, lr=1e-6):
        p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
        opt = torch.optim.AdamW([p], lr=lr)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
        return p, opt, sched

    def test_full_restore_preserves_state_and_future_lr(self):
        p, opt, sched = self.make()
        p.square().sum().backward()
        opt.step()
        sched.step()
        before = copy.deepcopy(opt.state_dict()['state'])
        position = (sched.last_epoch, sched._step_count)
        rng = torch.get_rng_state().clone()
        module.override_resumed_constant_lr(opt, sched, 2e-7, 'constant')
        self.assertEqual(position, (sched.last_epoch, sched._step_count))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for k, v in before[0].items():
            self.assertTrue(torch.equal(v, opt.state_dict()['state'][0][k]))
        for _ in range(50):
            opt.step()
            sched.step()
            module.assert_constant_lr(opt, sched, 2e-7)
        _, restored, restored_sched = self.make()
        restored.load_state_dict(opt.state_dict())
        restored_sched.load_state_dict(sched.state_dict())
        module.override_resumed_constant_lr(restored, restored_sched, 2e-7, 'constant')
        restored.step()
        restored_sched.step()
        module.assert_constant_lr(restored, restored_sched, 2e-7)

    def test_invalid_and_nonconstant_are_rejected(self):
        _, opt, sched = self.make()
        for lr in [0, -1, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                module.override_resumed_constant_lr(opt, sched, lr, 'constant')
        with self.assertRaises(ValueError):
            module.override_resumed_constant_lr(opt, sched, 2e-7, 'cosine')
        opt.param_groups[0]['lr'] = 1e-6
        with self.assertRaises(RuntimeError):
            module.assert_constant_lr(opt, sched, 2e-7)


if __name__ == '__main__':
    unittest.main()
