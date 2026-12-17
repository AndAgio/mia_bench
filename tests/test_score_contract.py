"""Deterministic scoring regressions; no datasets or model training required."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.mia.attacks.base_mia import (BaseMIA, OperatingPoints, lowest_fpr, metric_ranges, operating_point_roc,
                                     reliable_tpr, tpr_at_fpr)
from src.mia.attacks.black_box.attack_p import AttackPMIA
from src.mia.attacks.black_box.attack_r import AttackRMIA
from src.mia.attacks.label_only.yoqo import Yoqo


class ScoreContractTests(unittest.TestCase):
    def test_reference_attacks_measure_with_real_float32_thresholds(self):
        dataset = TensorDataset(torch.zeros(4, 2), torch.zeros(4, dtype=torch.long),
                                torch.arange(4), torch.zeros(4))
        for cls, prefix in ((AttackPMIA, 'p'), (AttackRMIA, 'r')):
            for mode in ('loss', 'entropy', 'confidence'):
                with self.subTest(attack=prefix, mode=mode):
                    attack = object.__new__(cls)
                    attack.logger = Mock()
                    attack.name = prefix
                    attack.attack_configs = SimpleNamespace(
                        **{f'{prefix}_score_type': mode, f'{prefix}_alpha': .2})
                    attack.shadow_manager = Mock()
                    attack.shadow_manager.get_dataset.return_value = dataset
                    attack.shadow_manager.get_all_models.return_value = {0: torch.nn.Identity()}
                    attack.defender_model = torch.nn.Identity()
                    population = [1.5, 2., 2.5, 3.]
                    audit = [2.9, 2.4, .3, .1]
                    if mode == 'confidence':
                        population, audit = [.1, .2, .3, .4], [.05, .1, .8, .9]
                    attack.compute_batch_scores = Mock(side_effect=[
                        np.asarray(population, dtype=np.float32), np.asarray(audit, dtype=np.float32)])
                    [(scores, decisions, _)] = attack.score(dataset)
                    self.assertTrue(np.isfinite(scores).all())
                    self.assertEqual(roc_auc_score([0, 0, 1, 1], scores), 1.)
                    np.testing.assert_array_equal(decisions, [False, False, True, True])

    def test_scores_follow_the_loss_and_members_are_the_samples_with_alpha_star_at_most_alpha(self):
        # Attack-P compares every sample with the same population, so alpha_star grows with the loss: the ranking is the
        # loss's, and the members are exactly the samples whose alpha_star, minus their score, is at most alpha.
        dataset = TensorDataset(torch.zeros(5, 2), torch.zeros(5, dtype=torch.long), torch.arange(5), torch.zeros(5))
        population, audit = np.linspace(.5, 3., 20), np.array([.1, .6, 1.2, 2.5, 4.])
        for mode in ('loss', 'entropy', 'confidence'):
            with self.subTest(mode=mode):
                attack = object.__new__(AttackPMIA)
                attack.logger = Mock()
                attack.name = 'p'
                attack.attack_configs = SimpleNamespace(p_score_type=mode, p_alpha=.1)
                attack.shadow_manager = Mock()
                attack.shadow_manager.get_dataset.return_value = dataset
                attack.defender_model = torch.nn.Identity()
                # A confidence c reads as the loss -log c, so the confidences are e^-loss.
                inputs = (np.exp(-population), np.exp(-audit)) if mode == 'confidence' else (population, audit)
                attack.compute_batch_scores = Mock(side_effect=list(inputs))
                [(scores, decisions, _)] = attack.score(dataset)
                self.assertTrue((np.diff(scores) < 0).all())
                np.testing.assert_array_equal(decisions, -scores <= .1)

    def test_yoqo_scores_use_only_label_agreement(self):
        attack = object.__new__(Yoqo)
        attack.defender_model = torch.nn.Identity()
        labels = torch.zeros(2, dtype=torch.long)
        # The incorrect prediction has a larger true-class logit. A per-sample
        # common logit shift must have no effect on label-only evidence.
        logits = torch.tensor([[1., 0.], [100., 101.]])
        for queries in (logits, logits + torch.tensor([[500.], [-500.]])):
            scores = attack.query_target(queries, labels, torch.device('cpu'))
            np.testing.assert_array_equal(scores, [1, 0])
            self.assertEqual(roc_auc_score([1, 0], scores), 1.0)



class OperatingPointRocTests(unittest.TestCase):
    """An ROC from several runs of an attack, each giving 0/1 decisions, as OSLO's from its tau."""
    labels = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    # Runs at 0.9 (FPR 0.25, TPR 0.5), 0.5 (FPR 0.5, TPR 0.25: worse than the first on both) and 0.1 (FPR 0.5, TPR 1).
    runs = OperatingPoints(np.array([[1, 1, 0, 0, 1, 0, 0, 0],
                                     [1, 0, 0, 0, 1, 1, 0, 0],
                                     [1, 1, 1, 1, 1, 1, 0, 0]]), [0.9, 0.5, 0.1])

    def test_points_join_from_0_0_to_1_1_without_the_runs_another_beats(self):
        fpr, tpr, settings = operating_point_roc(self.labels, self.runs)
        np.testing.assert_allclose(fpr, [0, 0.25, 0.5, 1])
        np.testing.assert_allclose(tpr, [0, 0.5, 1, 1])
        self.assertEqual(settings, [None, 0.9, 0.1, None])

    def test_the_metrics_come_from_the_runs_not_from_the_scores(self):
        attack = fake_attack(self.labels)
        decisions = self.runs.decisions[0]
        results = BaseMIA.compute_stats(attack, decisions.astype(float), decisions=decisions,
                                        operating_points=self.runs)
        self.assertAlmostEqual(results['auc'], 0.75)
        self.assertAlmostEqual(results['membership_advantage'], 0.5)
        # The run that flags the fewest non-members flags a quarter of them: no run reaches an FPR of 10%.
        self.assertEqual(results['lowest_fpr'], 0.25)
        self.assertEqual(results['tpr_at_lowest_fpr'], 0.5)
        self.assertIsNone(results['tpr_at_fpr_0.1'])
        self.assertIsNone(results['tpr_at_fpr_0.1_low'])
        self.assertEqual(results['roc'], [None, 0.9, 0.1, None])
        self.assertAlmostEqual(results['per_class']['0']['auc'], 0.75)
        # From the scores alone, the decisions of the run at 0.9, the AUC would be its balanced accuracy.
        self.assertAlmostEqual(BaseMIA.compute_stats(attack, decisions.astype(float), decisions=decisions)['auc'],
                               0.625)


def fake_attack(labels):
    """Return a stand-in attack whose auditing samples have these membership labels, one class, all classified
    correctly, for BaseMIA.compute_stats."""
    n, membership = len(labels), labels
    return SimpleNamespace(
        audit_manager=SimpleNamespace(get=lambda labels: [(None, y, i, None) for i, y in enumerate(membership)]),
        reset_logger=lambda: None, audit_class_labels=[0] * n, audit_model_correctness=[True] * n,
        results_manager=SimpleNamespace(add_results=lambda **kwargs: None))


class LowestFprTests(unittest.TestCase):
    """The lowest FPR at which an attack flags any sample, below which its TPR is unreachable."""

    def test_scores_tied_at_the_top_set_the_lowest_fpr(self):
        labels = np.array([1, 1, 0, 0])
        self.assertEqual(lowest_fpr(labels, np.array([.9, .9, .9, .1])), 0.5)
        self.assertEqual(lowest_fpr(labels, np.array([.9, .8, .7, .1])), 0.0)
        self.assertIsNone(lowest_fpr(np.array([1, 1]), np.array([.9, .1])))

    def test_runs_that_flag_nobody_do_not_count(self):
        labels = np.array([1, 1, 0, 0])
        runs = OperatingPoints(np.array([[0, 0, 0, 0], [1, 0, 1, 0], [1, 1, 1, 1]]), [0.9, 0.5, 0.1])
        self.assertEqual(lowest_fpr(labels, None, runs), 0.5)
        self.assertIsNone(lowest_fpr(labels, None, OperatingPoints(np.zeros((2, 4)), [0.9, 0.1])))

    def test_tpr_is_none_below_the_lowest_fpr_only(self):
        fpr, tpr = np.array([0, .25, 1]), np.array([0, .5, 1])
        self.assertIsNone(tpr_at_fpr(fpr, tpr, 0.1, 0.25))
        self.assertEqual(tpr_at_fpr(fpr, tpr, 0.25, 0.25), 0.5)
        # A score attack whose top score is a non-member reaches FPR 0.25 with TPR 0: a TPR of 0, not unreachable.
        self.assertEqual(tpr_at_fpr(np.array([0, .25, .25, 1]), np.array([0, 0, .5, 1]), 0.1, 0.0), 0.0)

    def test_the_tpr_reads_every_threshold(self):
        # Three scores, each shared by one member and one non-member, then members and non-members apart. The second
        # point, at FPR 10%, lies on the line between its neighbours, which roc_curve drops by default.
        labels = np.r_[np.ones(20, dtype=int), np.zeros(20, dtype=int)]
        scores = np.r_[[10., 9., 8.], np.arange(-17., 0.), [10., 9., 8.], np.arange(-100., -83.)]
        results = BaseMIA.compute_stats(fake_attack(labels), scores, decisions=(scores >= 9).astype(int))
        self.assertEqual(results['tpr_at_fpr_0.1'], 0.1)

    def test_yoqo_like_decisions_reach_no_low_fpr(self):
        labels = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        scores = np.array([1, 1, 1, 0, 1, 1, 0, 0])
        results = BaseMIA.compute_stats(fake_attack(labels), scores.astype(float), decisions=scores)
        self.assertEqual(results['lowest_fpr'], 0.5)
        self.assertEqual(results['tpr_at_lowest_fpr'], 0.75)
        for level in ('0.001', '0.01', '0.1'):
            self.assertIsNone(results[f'tpr_at_fpr_{level}'])
            self.assertIsNone(results['per_class']['0'][f'tpr_at_fpr_{level}'])
        self.assertIsNone(results['worst_class_tpr_at_fpr_0.1'])


class MetricRangeTests(unittest.TestCase):
    """The 90% ranges from resampling the auditing samples, and the flag on the TPRs that rest on few non-members."""

    def setUp(self):
        rng = np.random.default_rng(0)
        self.labels = np.r_[np.ones(300, dtype=int), np.zeros(300, dtype=int)]
        self.scores = np.r_[rng.normal(1, 1, 300), rng.normal(0, 1, 300)]
        self.decisions = (self.scores > 1).astype(int)

    def test_ranges_are_repeatable_and_contain_the_estimate(self):
        ranges = metric_ranges(self.labels, self.scores, self.decisions)
        self.assertEqual(ranges, metric_ranges(self.labels, self.scores, self.decisions))
        results = BaseMIA.compute_stats(fake_attack(self.labels), self.scores, decisions=self.decisions)
        for name in ('auc', 'tpr_at_fpr_0.1', 'recall', 'specificity'):
            with self.subTest(metric=name):
                self.assertLess(results[f'{name}_low'], results[name])
                self.assertLess(results[name], results[f'{name}_high'])

    def test_ranges_from_runs(self):
        labels = OperatingPointRocTests.labels
        runs = OperatingPointRocTests.runs
        ranges = metric_ranges(labels, runs.decisions[0], runs.decisions[0], runs)
        self.assertLessEqual(ranges['auc_low'], 0.75)
        self.assertGreaterEqual(ranges['auc_high'], 0.75)

    def test_no_range_without_both_members_and_non_members(self):
        ranges = metric_ranges(np.ones(4, dtype=int), np.arange(4.), np.ones(4, dtype=int))
        self.assertTrue(all(value is None for value in ranges.values()))

    def test_tpr_is_reliable_from_ten_false_positives(self):
        self.assertTrue(reliable_tpr(1000, 0.01))
        self.assertFalse(reliable_tpr(1000, 0.001))
        self.assertFalse(reliable_tpr(999, 0.01))
        results = BaseMIA.compute_stats(fake_attack(self.labels), self.scores, decisions=self.decisions)
        self.assertEqual([results[f'tpr_at_fpr_{level}_reliable'] for level in ('0.001', '0.01', '0.1')],
                         [False, False, True])


if __name__ == '__main__':
    unittest.main()
