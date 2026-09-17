"""Small CPU tests, no simulator/model loading required."""
import copy
import io
import unittest

import numpy as np
import torch

from test_residual_credit import batch, edge
from verl.trainer.ppo.residual_credit import apply_residual_credit_advantage, redistribute_group
from verl.trainer.ppo.residual_credit_history import (
    ResidualCreditHistory, make_credit_checkpoint, restore_credit_checkpoint,
)


CONFIG = dict(enable=True, mode="residual", shrinkage=True, history_cap=dict(enable=True))


def observation(key, beta, **kwargs):
    return dict(history_key=key, beta_raw=beta, mixed=True, supported=True, **kwargs)


def populate(h, values, key="normal|B1|turn_completion"):
    h.begin_step(h.last_step + 1)
    for i, v in enumerate(values):
        h.observe_group(str(i), [observation(key, v)])
    h.commit(h.last_step + 1)


class HistoryTests(unittest.TestCase):
    def test_cold_is_exact_task_and_signed_observations_are_pending(self):
        h = ResidualCreditHistory(CONFIG)
        data = batch()
        before = data.batch["advantages"].clone()
        out, _, evidence = apply_residual_credit_advantage(data, CONFIG, step=1, history=h)
        torch.testing.assert_close(out.batch["advantages"], before, rtol=0, atol=0)
        self.assertTrue(evidence["groups"][0]["history_used_for_actor_credit"])
        self.assertEqual(h.records, {})
        self.assertTrue(h.pending)
        with self.assertRaisesRegex(RuntimeError, "before actor"):
            h.state_dict()
        h.commit(1)
        self.assertTrue(h.records)

    def test_frozen_within_step(self):
        h = ResidualCreditHistory(CONFIG)
        key = h.key("turn_completion", 1, False)
        h.begin_step(1)
        for i in range(8):
            h.observe_group(str(i), [observation(key, 2)])
            self.assertEqual(h.cap(key)["cap"], 0)
        h.commit(1)
        h.begin_step(2)
        self.assertEqual(h.cap(key)["cap"], 2)

    def test_negative_and_zero_are_not_clipped_before_storage(self):
        h = ResidualCreditHistory(CONFIG)
        populate(h, [-1, -1, -1, -1, -1, -1, -1, 0])
        self.assertEqual([r["beta"] for r in next(iter(h.records.values()))], [-1]*7+[0])
        h.begin_step(2)
        cap = h.cap(h.key("turn_completion", 1, False))
        self.assertLess(cap["lower"], 0)
        self.assertEqual(cap["cap"], 0)

    def test_one_group_per_kind_no_unidentified_zeros(self):
        h = ResidualCreditHistory(CONFIG)
        h.begin_step(1)
        key = h.key("route", 1, False)
        valid = [observation(key, -1), observation(key, 3)]
        unsupported = dict(observation(key, 999), supported=False)
        homogeneous = dict(observation(key, 999), mixed=False)
        h.observe_group("g", valid + [unsupported, homogeneous])
        h.observe_group("h", [unsupported, homogeneous])
        h.commit(1)
        self.assertEqual(h.records[key], [dict(step=1, uid="g", beta=1.)])

    def test_strata_do_not_mix(self):
        h = ResidualCreditHistory(CONFIG)
        populate(h, [2]*8)
        h.begin_step(2)
        self.assertEqual(h.cap(h.key("turn_completion", 1, False))["cap"], 2)
        for kind, b, rbs in [("goal_entry", 1, False), ("turn_completion", 2, False), ("turn_completion", 1, True)]:
            self.assertEqual(h.cap(h.key(kind, b, rbs))["cap"], 0)

    def test_rbs_adapter_uses_source_bin_and_never_replay_tokens(self):
        h = ResidualCreditHistory(CONFIG)
        data = batch()
        for i, info in enumerate(data.non_tensor_batch["info"]):
            info["rbs_is_sample"] = True
            info["recovery_sampling"] = dict(branch_type="current_policy_suffix", branch_index=i,
                candidate_id="c", source_episode_id=19, replay_prefix_actions=6,
                replay_prefix_turns=2, source_length_bin=3)
            info["structural_milestones"]["prefix_completed_count"] = 1
        data.batch["replay_prefix_mask"][:,2:4] = 1
        out, m, e = apply_residual_credit_advantage(data, CONFIG, step=1, history=h)
        for edge_info in e["groups"][0]["edges"]:
            self.assertTrue(edge_info["history_key"].startswith("rbs|B3|"))
        self.assertEqual(m["residual_credit/prefix_loss_tokens"], 0)
        self.assertEqual(float(out.batch["advantages"][:,2:4].abs().sum()), 0)

    def test_actual_positive_cap_adapter_path(self):
        h = ResidualCreditHistory(CONFIG)
        populate(h, [.5]*8)
        out, m, e = apply_residual_credit_advantage(batch(), CONFIG, step=2, history=h)
        first = e["groups"][0]["edges"][0]
        self.assertEqual(first["beta_used_before_balance"], .5)
        self.assertGreater(m["residual_credit/nonzero_edges"], 0)
        self.assertGreater(m["residual_credit/changed_tokens"], 0)

    def test_invalid_history_caps_rejected(self):
        for cap in (-1., float("nan"), float("inf")):
            e = edge(); e["history"] = dict(cap=cap)
            with self.assertRaises(ValueError):
                redistribute_group([1,1,-1,-1], torch.ones(4,6,dtype=torch.bool), [e])

    def test_bounded_history_and_expiry(self):
        h = ResidualCreditHistory(CONFIG)
        populate(h, list(range(40)))
        rows = next(iter(h.records.values()))
        self.assertEqual(len(rows), 32)
        self.assertEqual(rows[0]["beta"], 8)
        for step in range(2, 23):
            h.begin_step(step)
            if step == 22:
                self.assertEqual(h.cap(h.key("turn_completion", 1, False))["count"], 0)
            h.commit(step)

    def test_current_beta_caps_and_no_extra_coverage_factor(self):
        mask = torch.ones(4, 6, dtype=torch.bool)
        e = edge(t=(1,0,0,0), risk=(1,0,1,0))
        e["history"] = dict(cap=.5)
        _, d = redistribute_group([1,1,-1,-1], mask, [e])
        self.assertEqual(d["edges"][0]["D"], [.25,0,-.25,0])
        e["history"]["cap"] = 100
        _, d = redistribute_group([1,1,-1,-1], mask, [e])
        self.assertEqual(d["edges"][0]["beta_used_before_balance"], 2)
        _, d = redistribute_group([-1,-1,1,1], mask, [e])
        self.assertEqual(d["edges"][0]["D"], [0]*4)

    def test_recompute_after_capped_upstream(self):
        first, second = edge(), edge(start=2, end=4)
        first["history"] = dict(cap=.5)
        second["history"] = dict(cap=100)
        _, d = redistribute_group([1,1,-1,-1], torch.ones(4,6,dtype=torch.bool), [first, second])
        self.assertEqual(d["edges"][1]["beta_raw"], 1.5)
        self.assertLess(d["decomposition_error"], 1e-10)

    def test_random_variance_identity(self):
        rng = np.random.default_rng(50)
        mask = torch.ones(4,6,dtype=torch.bool)
        for _ in range(100):
            edges = []
            for j in range(3):
                e = edge(t=rng.integers(0,2,4), start=j*2, end=j*2+2)
                e["history"] = dict(cap=float(rng.uniform(0,3)))
                edges.append(e)
            _, d = redistribute_group(rng.normal(size=4), mask, edges)
            self.assertLess(d["decomposition_error"], 1e-10)
            for e in d["edges"]:
                self.assertLessEqual(e["variance_after"], e["variance_before"] + 1e-10)

    def test_checkpoint_rng_continuation_matches_uninterrupted(self):
        h = ResidualCreditHistory(CONFIG)
        populate(h, [-1,0,1,2,3,4,5,6])
        buf = io.BytesIO()
        torch.save(make_credit_checkpoint(CONFIG, 1, h), buf)
        buf.seek(0)
        restored = ResidualCreditHistory(CONFIG)
        restore_credit_checkpoint(torch.load(buf, weights_only=False), CONFIG, 1, restored)
        for step in range(2, 7):
            a, _, ae = apply_residual_credit_advantage(batch(), CONFIG, step=step, history=h)
            b, _, be = apply_residual_credit_advantage(batch(), CONFIG, step=step, history=restored)
            self.assertEqual(ae, be)
            torch.testing.assert_close(a.batch["advantages"], b.batch["advantages"], rtol=0, atol=0)
            h.commit(step); restored.commit(step)
            self.assertEqual(h.state_dict(), restored.state_dict())

    def test_global_rng_not_consumed(self):
        np.random.seed(12)
        before = np.random.get_state()
        h = ResidualCreditHistory(CONFIG)
        populate(h, list(range(8)))
        h.begin_step(2)
        after = np.random.get_state()
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])

    def test_legacy_checkpoint_compat_and_no_silent_switch(self):
        old = dict(enable=True, mode="residual", shrinkage=True)
        state = make_credit_checkpoint(old, 50)
        disabled = dict(old, history_cap=dict(enable=False, capacity=32))
        restore_credit_checkpoint(state, disabled, 50)
        self.assertEqual(make_credit_checkpoint(disabled, 50), state)
        with self.assertRaises(RuntimeError):
            restore_credit_checkpoint(state, CONFIG, 50, ResidualCreditHistory(CONFIG))
        h = ResidualCreditHistory(CONFIG)
        populate(h, [1]*8)
        with self.assertRaises(RuntimeError):
            restore_credit_checkpoint(make_credit_checkpoint(CONFIG, 1, h), old, 1)

    def test_fail_closed_state_steps_and_configs(self):
        h = ResidualCreditHistory(CONFIG)
        with self.assertRaises(RuntimeError): h.begin_step(2)
        h.begin_step(1)
        with self.assertRaises(RuntimeError): h.begin_step(1)
        with self.assertRaises(RuntimeError): h.commit(2)
        h.commit(1)
        state = make_credit_checkpoint(CONFIG, 1, h)
        with self.assertRaises(RuntimeError): restore_credit_checkpoint(state, CONFIG, 2, h)
        bad = copy.deepcopy(CONFIG); bad["history_cap"]["max_age_steps"] = 21
        with self.assertRaises(RuntimeError):
            restore_credit_checkpoint(state, bad, 1, ResidualCreditHistory(bad))
        with self.assertRaises(ValueError):
            apply_residual_credit_advantage(batch(), CONFIG, step=2)


if __name__ == "__main__":
    unittest.main()
