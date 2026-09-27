"""CPU-only tests: python -m unittest discover -s tests/trainer -p test_residual_credit.py."""
import copy
import unittest

import numpy as np
import torch

from verl import DataProto
from verl.trainer.ppo.residual_credit import redistribute_group, apply_residual_credit_advantage, _group_edges


def edge(t=(1, 1, 0, 0), risk=(1, 1, 1, 1), start=0, end=2):
    return {"key": "route", "risk": risk, "transition": t,
            "spans": [[[start, end]] if r else [] for r in risk]}


def batch():
    mask = torch.zeros(4, 12, dtype=torch.long)
    mask[:, 0:2] = mask[:, 4:6] = mask[:, 8:10] = 1
    advantages = torch.tensor([1., .5, -1., -.5])[:, None] * mask
    plan = [{"milestone_index": 0, "type": "turn_completion", "route_s": 2.},
            {"milestone_index": 1, "type": "goal_entry", "route_s": 4.},
            {"milestone_index": 2, "type": "correct_stop", "route_s": 4.}]
    infos = []
    for i in range(4):
        terminals = []
        if i < 3:
            terminals.append({"type": "goal_entry", "decision_turn": 1})
        if i < 2:
            terminals.append({"type": "correct_stop", "decision_turn": 2})
        infos.append({"episode_id": 19, "task_success": i < 2, "rbs_is_sample": False,
                      "initial_normal_length_bin": 1, "initial_normal_frontier_role": "moving_reference_uniform",
                      "policy_action_token_spans": [{"turn_index": j, "start": j*4, "end": j*4+2} for j in range(3)],
                      "structural_milestones": {"independent_terminal_edges": True, "plan": copy.deepcopy(plan),
                          "events": [{"milestone_index": 0, "type": "turn_completion", "decision_turn": 0}] if i < 2 else [],
                          "terminal_events": terminals, "prefix_completed_count": 0, "terminal_prefix_goal_entry": False}})
    return DataProto.from_dict(tensors={"advantages": advantages, "returns": advantages.clone(),
        "loss_mask": mask, "replay_prefix_mask": torch.zeros_like(mask)},
        non_tensors={"uid": np.array(["g"]*4, dtype=object), "info": np.array(infos, dtype=object)})


class ResidualTests(unittest.TestCase):
    def setUp(self):
        self.a = torch.tensor([1., 1., -1., -1.])
        self.mask = torch.ones(4, 6, dtype=torch.bool)

    def test_all_zero(self):
        f, d = redistribute_group(self.a, self.mask, [edge(t=(0,0,0,0))])
        torch.testing.assert_close(f, self.a.double()[:,None].expand_as(f))
        self.assertEqual(d["edges"][0]["D"], [0]*4)

    def test_all_one(self):
        f, d = redistribute_group(self.a, self.mask, [edge(t=(1,1,1,1))])
        self.assertEqual(d["residual"], self.a.tolist())

    def test_negative_beta(self):
        _, d = redistribute_group(-self.a, self.mask, [edge()])
        self.assertLess(d["edges"][0]["beta_raw"], 0)
        self.assertEqual(d["edges"][0]["D"], [0]*4)

    def test_two_vs_two_localizes(self):
        f, d = redistribute_group(self.a, self.mask, [edge()])
        self.assertEqual(d["residual"], [0]*4)
        torch.testing.assert_close(f[:,:2], self.a.double()[:,None].expand(4,2))
        self.assertEqual(float(f[:,2:].abs().sum()), 0)

    def test_one_vs_three_shrinkage(self):
        a = torch.tensor([3., -1., -1., -1.])
        _, d = redistribute_group(a, self.mask, [edge(t=(1,0,0,0))])
        self.assertEqual(d["edges"][0]["balance"], .75)
        self.assertEqual(d["residual"], [.75,-.25,-.25,-.25])

    def test_without_shrinkage(self):
        _, d = redistribute_group([3.,-1.,-1.,-1.], self.mask, [edge(t=(1,0,0,0))], shrinkage=False)
        self.assertEqual(d["residual"], [0]*4)

    def test_uses_remaining_residual(self):
        _, d = redistribute_group(self.a, self.mask, [edge(), edge(start=2,end=4)])
        self.assertEqual(d["edges"][1]["beta_raw"], 0)
        self.assertLess(d["decomposition_error"], 1e-6)

    def test_entrant_only(self):
        _, d = redistribute_group(self.a, self.mask, [edge(t=(1,0,0,0), risk=(1,0,1,0))])
        self.assertEqual(d["edges"][0]["D"], [1,0,-1,0])

    def test_overlap_fails(self):
        with self.assertRaisesRegex(ValueError, "overlapping"):
            redistribute_group(self.a, self.mask, [edge(), edge(start=1,end=3)])

    def test_prefix_observation_padding_fails(self):
        for token in (0,1):
            mask = self.mask.clone()
            mask[0,token] = False
            with self.assertRaises(ValueError):
                redistribute_group(self.a, mask, [edge()])

    def test_unsupported_whole_edge_suppressed(self):
        e = edge(); e["spans"][2] = []
        _, d = redistribute_group(self.a, self.mask, [e])
        self.assertEqual(d["edges"][0]["D"], [0]*4)
        self.assertFalse(d["edges"][0]["supported"])

    def test_invalid_risk(self):
        with self.assertRaises(ValueError):
            redistribute_group(self.a, self.mask, [edge(risk=(0,1,1,1))])

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            redistribute_group([float("nan"),0,0,0], self.mask, [])

    def test_no_edges_exact(self):
        f, d = redistribute_group(self.a, self.mask, [])
        self.assertTrue(torch.equal(f.float(), self.a[:,None].expand_as(f)))

    def test_adapter(self):
        b = batch(); original = b.batch["advantages"].clone()
        b, m, e = apply_residual_credit_advantage(b, {}, step=1)
        self.assertGreater(m["residual_credit/nonzero_edges"], 0)
        self.assertTrue(torch.equal(b.batch["task_trajectory_advantages"], original))
        self.assertEqual(float(b.batch["advantages"][~b.batch["loss_mask"].bool()].abs().sum()), 0)
        self.assertFalse(b.batch["advantages"].requires_grad)
        terminal = e["groups"][0]["edges"][-1]
        self.assertEqual(terminal["risk"], [True,True,True,False])
        self.assertEqual(terminal["span_token_counts"], [2,2,2,0])

    def test_task_only_exact(self):
        b = batch(); original = b.batch["advantages"].clone()
        b, _, _ = apply_residual_credit_advantage(b, {"mode":"task_only"}, step=1)
        self.assertTrue(torch.equal(original, b.batch["advantages"]))

    def test_zero_loss_not_resurrected(self):
        b = batch(); b.batch["loss_mask"].zero_()
        b, m, e = apply_residual_credit_advantage(b, {}, step=1)
        self.assertEqual(float(b.batch["advantages"].abs().sum()), 0)
        self.assertEqual(m["residual_credit/actor_groups"], 0)

    def test_token_varying_task_rejected(self):
        b = batch(); b.batch["advantages"][0,1] = 7
        with self.assertRaisesRegex(ValueError,"scalar"):
            apply_residual_credit_advantage(b, {}, step=1)

    def test_incomplete_group_rejected(self):
        b = batch(); b.non_tensor_batch["uid"][0] = "different"
        with self.assertRaisesRegex(ValueError,"incomplete G4"):
            apply_residual_credit_advantage(b, {}, step=1)

    def test_sibling_metadata_rejected(self):
        b = batch(); b.non_tensor_batch["info"][0]["episode_id"] = 99
        with self.assertRaisesRegex(ValueError,"episode_id"):
            apply_residual_credit_advantage(b, {}, step=1)

    def test_prefix_loss_rejected(self):
        b = batch(); b.batch["replay_prefix_mask"][0,0] = 1
        with self.assertRaisesRegex(ValueError,"prefix"):
            apply_residual_credit_advantage(b, {}, step=1)

    def test_same_chunk_route_and_goal(self):
        b = batch()
        for info in b.non_tensor_batch["info"][:2]:
            info["structural_milestones"]["events"][0]["decision_turn"] = 1
        _, _, e = apply_residual_credit_advantage(b, {}, step=1)
        self.assertFalse(e["groups"][0]["edges"][1]["supported"])

    def test_terminal_entry_stop_same_chunk(self):
        b = batch()
        for info in b.non_tensor_batch["info"][:2]:
            info["structural_milestones"]["terminal_events"][0]["decision_turn"] = 2
        _, _, e = apply_residual_credit_advantage(b, {}, step=1)
        self.assertFalse(e["groups"][0]["edges"][-1]["supported"])

    def test_replay_completed_route_not_owned(self):
        b = batch()
        for index, info in enumerate(b.non_tensor_batch["info"]):
            info["rbs_is_sample"] = True
            info["recovery_sampling"] = {"branch_type":"current_policy_suffix", "branch_index":index,
                                         "candidate_id":"same", "source_episode_id":19,
                                         "replay_prefix_actions":3,"replay_prefix_turns":1}
            info["structural_milestones"]["prefix_completed_count"] = 1
            info["structural_milestones"]["events"] = []
        _, _, e = apply_residual_credit_advantage(b, {}, step=1)
        self.assertEqual(e["groups"][0]["edges"][0]["risk_count"], 0)

    def test_historical_anchor_rejected(self):
        b = batch()
        for info in b.non_tensor_batch["info"]:
            info["rbs_is_sample"] = True
            info["recovery_sampling"] = {"branch_type":"historical_anchor"}
        with self.assertRaisesRegex(ValueError,"four NEW"):
            apply_residual_credit_advantage(b, {}, step=1)

    def test_history_cannot_affect_credit(self):
        b1, b2 = batch(), batch()
        for info in b2.non_tensor_batch["info"]:
            info["history_diagnostic_posterior"] = {"success":999999}
        apply_residual_credit_advantage(b1, {}, step=1)
        apply_residual_credit_advantage(b2, {}, step=350)
        self.assertTrue(torch.equal(b1.batch["advantages"], b2.batch["advantages"]))

    def test_row_permutation(self):
        b1, b2 = batch(), batch()
        permutation = torch.tensor([3,1,0,2])
        b2 = b2[permutation]
        apply_residual_credit_advantage(b1, {}, step=1)
        apply_residual_credit_advantage(b2, {}, step=1)
        self.assertTrue(torch.equal(b1.batch["advantages"][permutation], b2.batch["advantages"]))

    def test_random_decompositions(self):
        generator = torch.Generator().manual_seed(27)
        for _ in range(100):
            a = torch.randn(4, generator=generator)
            t = torch.randint(0,2,(4,), generator=generator)
            f, d = redistribute_group(a, self.mask, [edge(t=t), edge(t=(1,0,1,0),start=2,end=4)])
            self.assertLess(d["decomposition_error"], 1e-6)


if __name__ == "__main__":
    unittest.main()
