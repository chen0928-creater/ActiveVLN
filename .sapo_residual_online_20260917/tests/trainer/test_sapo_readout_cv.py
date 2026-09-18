import unittest
import tempfile
import json
from pathlib import Path

import torch

from tools.sapo_readout_cv import ARMS, SEEDS, Readout, fit_one, fold_of, score_records, summarize


def tiny_records():
    torch.manual_seed(42)
    records = []
    for i in range(24):
        v = torch.randn(4, 8)
        q = v + .1*torch.randn(4, 8)
        records.append(dict(episode_id=str(i), vh=v, qh=q,
                            target=3+v[:, 0], done=torch.tensor([False, False, False, True])))
    return records


class TestReadoutCV(unittest.TestCase):
    def test_summary_serializes_numpy_derived_counts(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory(dir='/userdata/chenkq/tmp') as tmp:
            out = Path(tmp)
            (out/'smoke').mkdir()
            for arm in ARMS:
                for seed in SEEDS:
                    for fold in range(4):
                        rows = [dict(episode_id=str(i), y=[float(i%2)*10, 0.],
                                     v=[5., 5.], q=[5., 5.], done=[False, True], constant=5.)
                                for i in range(fold*32, (fold+1)*32)]
                        result = dict(arm=arm, seed=seed, fold=fold, iterations=3, oof=rows,
                                      metrics={h: {'nonterminal': {'skill_vs_fit_mean': 0.}}
                                               for h in ('v', 'q')})
                        (out/'smoke'/f'fold{fold}_{arm}_seed{seed}.json').write_text(json.dumps(result))
            with contextlib.redirect_stdout(io.StringIO()):
                summarize(out, True)
            report = json.loads((out/'smoke_report.json').read_text())
            self.assertEqual(report['jobs'], 36)
            for arm in ARMS:
                self.assertFalse(report['arms'][arm]['promising'])

    def test_fold_groups_are_disjoint_and_exhaustive(self):
        rows = tiny_records()
        groups = [{r['episode_id'] for r in rows if fold_of(r['episode_id']) == f} for f in range(4)]
        self.assertEqual(len(set.union(*groups)), len(rows))
        for i in range(4):
            self.assertGreater(len(groups[i]), 0)
            for j in range(i):
                self.assertFalse(groups[i] & groups[j])

    def test_initial_predictions_identical_for_all_arms(self):
        torch.manual_seed(5)
        delta = torch.randn(8)*.01
        scale = torch.rand(8)+.1
        v, q = torch.randn(3, 8), torch.randn(3, 8)
        for arm in ARMS:
            model = Readout(arm, delta, scale)
            predicted = model(v, q)
            for p, h in zip(predicted, (v, q)):
                torch.testing.assert_close(p, 15*(h@delta/5).clamp(-1, 1))

    def test_holdout_targets_cannot_affect_fit(self):
        rows = tiny_records()
        alternate = [{**r, 'target': r['target']+100 if fold_of(r['episode_id']) == 0 else r['target']}
                     for r in rows]
        for arm in ARMS:
            a, state_a = fit_one(rows, torch.zeros(8), 15., 5., 0, arm, 2026, torch.device('cpu'), 3)
            b, state_b = fit_one(alternate, torch.zeros(8), 15., 5., 0, arm, 2026, torch.device('cpu'), 3)
            for key in state_a:
                torch.testing.assert_close(state_a[key], state_b[key], atol=0, rtol=0)
            self.assertEqual(a['fit_curve'], b['fit_curve'])
            self.assertGreater(a['max_parameter_change'], 0)

    def test_constant_predictor_has_no_gain_and_terminal_excluded(self):
        rows = [dict(y=[0., 100.], v=[5., -100.], q=[5., -100.], done=[False, True], constant=5.),
                dict(y=[10., 100.], v=[5., -100.], q=[5., -100.], done=[False, True], constant=5.)]
        m, improvement = score_records(rows, 'v')
        self.assertEqual(m['turns'], 2)
        self.assertEqual(m['skill_vs_fit_mean'], 0.)
        self.assertTrue((improvement == 0).all())

    def test_source_features_are_unchanged(self):
        rows = tiny_records()
        before = [{k: r[k].clone() for k in ('vh', 'qh', 'target')} for r in rows]
        fit_one(rows, torch.zeros(8), 15., 5., 0, ARMS[2], 2026, torch.device('cpu'), 3)
        for r, expected in zip(rows, before):
            for k, v in expected.items():
                torch.testing.assert_close(r[k], v, atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
