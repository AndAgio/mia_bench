"""OSLO: Alg. 1's search and its stops, pixels, the transfer methods, batching, surrogates, and optional smoke runs.

Regression only: python3 -m unittest tests.test_oslo_mia
One-epoch smoke runs: python3 tests/test_oslo_mia.py --smoke --device cpu
"""

import argparse
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.helpers import IndexedDataset
from src.mia.attacks.label_only import oslo
from src.mia.attacks.label_only.oslo import Ensemble, OsloMIA
from src.utils.configs import OsloAttackConfig, generate_configs_from_settings
from src.utils.settings import build_parser
from src.utils.variables import SYNTHETIC_DATASETS, UNIT_RANGE_TABULAR_DATASETS


class Silent:
    """A logger that prints nothing."""
    def __getattr__(self, name):
        return lambda *args, **kwargs: None


class CountingModel(torch.nn.Module):
    """Wraps a model and records the inputs it is queried on."""
    def __init__(self, model):
        super().__init__()
        self.model, self.queries = model, []

    def forward(self, x):
        self.queries.append(x.detach().clone())
        return self.model(x)


def linear(seed, dims=4, classes=3):
    torch.manual_seed(seed)
    return torch.nn.Linear(dims, classes).double().eval()


def cnn(seed, classes=3):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, padding=1), torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1),
                               torch.nn.Flatten(), torch.nn.Linear(4, classes)).double().eval()


def attack(source, validation, normalization=None, target=None, unit_range=True, **configs):
    """An OSLO attack with the given source and validation models; normalization=None means tabular data, whose
    features lie in [0, 1] unless unit_range is False."""
    instance = object.__new__(OsloMIA)
    instance.logger, instance.seed = Silent(), 0
    instance.attack_configs = OsloAttackConfig(**{'K': 2, 'N': 3, 'max_epsilon': 0.3, 'ga_mode': 'ifgsm', **configs})
    instance.normalization = normalization
    instance.unit_range = normalization is not None or unit_range
    instance.source_ensemble, instance.validation_ensemble = Ensemble(source), Ensemble(validation)
    instance.defender_model = target
    instance.evaluation_configs = SimpleNamespace(decision_rules=['attack'], calibration_fpr=0.1)
    return instance


def reference_query(x, y, source, validation, K, N, max_epsilon, tau, unit_range=True):
    """Alg. 1 for one sample, with GA-Attack's signed steps of 1.25 eps_k / N and plain gradients; it stops once every
    validation model's confidence in the label is below tau. Inputs stay in [0, 1] when unit_range is True."""
    def valid(inputs):
        return inputs.clamp(0, 1) if unit_range else inputs
    delta = torch.zeros_like(x)
    for stage in range(1, K + 1):
        budget = stage * max_epsilon / K
        for _ in range(N):
            delta.requires_grad_(True)
            loss = F.cross_entropy(source(valid(x + delta)), y)
            gradient, = torch.autograd.grad(loss, delta)
            delta = (delta.detach() + 1.25 * budget / N * gradient.sign()).clamp(-budget, budget)
            query = valid(x + delta)
            with torch.no_grad():
                if all(F.softmax(model(query), dim=1)[0, y].item() < tau for model in validation):
                    return query
    return valid(x + delta)


class OsloSearchTests(unittest.TestCase):
    def test_each_sample_stops_at_the_first_step_below_the_threshold_as_in_alg_1(self):
        # With these validation models, half of the samples would stop elsewhere at tau 0.3 on their mean logits.
        source, validation = linear(0), [linear(1), linear(3)]
        generator = torch.Generator().manual_seed(0)
        x = torch.rand(6, 4, generator=generator, dtype=torch.float64)
        y = torch.tensor([0, 1, 2, 0, 1, 2])
        for tau in (0.05, 0.3, 0.6):
            with self.subTest(tau=tau):
                found = attack([source], validation, threshold=tau).search_batch(x, y, [tau])[tau]
                for i in range(len(x)):
                    expected = reference_query(x[i:i + 1], y[i:i + 1], source, validation, 2, 3, 0.3, tau)
                    torch.testing.assert_close(found[i:i + 1], expected)

    def test_the_validation_confidence_is_the_highest_of_the_models_not_that_of_their_mean_logits(self):
        # The first model is sure of label 0, the second sure against it: their mean logits are not.
        sure, against = torch.nn.Linear(1, 2).double(), torch.nn.Linear(1, 2).double()
        with torch.no_grad():
            sure.weight.zero_(), against.weight.zero_()
            sure.bias.copy_(torch.tensor([4., -4.])), against.bias.copy_(torch.tensor([-8., 8.]))
        instance = attack([linear(0, dims=1, classes=2)], [sure, against])
        x, y = torch.zeros(3, 1, dtype=torch.float64), torch.zeros(3, dtype=torch.long)
        confidence = instance.validation_confidence(x, y)
        self.assertEqual(confidence.shape, (3, 1))
        torch.testing.assert_close(confidence, torch.full((3, 1), torch.tensor([4., -4.]).softmax(0)[0].item(),
                                                          dtype=torch.float64))
        self.assertLess(instance.validation_ensemble(x).softmax(dim=1)[0, 0].item(), 0.02)

    def test_one_search_serves_every_threshold(self):
        source, validation = linear(2), linear(3)
        x, y = torch.rand(8, 4, dtype=torch.float64), torch.randint(0, 3, (8,))
        together = attack([source], [validation]).search_batch(x, y, [0.6, 0.2])
        for tau in (0.6, 0.2):
            alone = attack([source], [validation]).search_batch(x, y, [tau])[tau]
            torch.testing.assert_close(together[tau], alone)

    def test_the_perturbation_stays_within_the_budget_and_the_valid_range(self):
        x, y = torch.rand(5, 4, dtype=torch.float64), torch.randint(0, 3, (5,))
        queries = attack([linear(4)], [linear(5)], max_epsilon=0.1, threshold=0.).search_batch(x, y, [0.])[0.]
        self.assertLessEqual((queries - x).abs().max().item(), 0.1 + 1e-12)
        self.assertTrue(((queries >= 0) & (queries <= 1)).all())

    def test_unbounded_tabular_features_are_perturbed_as_they_are(self):
        # Gaussian features, like the synthetic datasets': most lie outside [0, 1], and no clamp moves them there.
        source, validation = linear(0), [linear(1), linear(3)]
        x = torch.randn(6, 4, generator=torch.Generator().manual_seed(0), dtype=torch.float64) * 2
        y = torch.tensor([0, 1, 2, 0, 1, 2])
        found = attack([source], validation, unit_range=False, threshold=0.3).search_batch(x, y, [0.3])[0.3]
        for i in range(len(x)):
            expected = reference_query(x[i:i + 1], y[i:i + 1], source, validation, 2, 3, 0.3, 0.3, unit_range=False)
            torch.testing.assert_close(found[i:i + 1], expected)
        self.assertLessEqual((found - x).abs().max().item(), 0.3 + 1e-12)
        self.assertTrue(((found < 0) | (found > 1)).any())

    def test_only_tabular_datasets_with_features_in_0_1_are_kept_there(self):
        # The synthetic datasets' Gaussian features lie mostly outside [0, 1]: a clamp would rewrite them.
        self.assertFalse(set(SYNTHETIC_DATASETS) & set(UNIT_RANGE_TABULAR_DATASETS))
        x = torch.tensor([[-0.5, 0.5, 1.5]])
        torch.testing.assert_close(attack([linear(0)], [linear(1)]).to_valid_range(x), torch.tensor([[0., 0.5, 1.]]))
        torch.testing.assert_close(attack([linear(0)], [linear(1)], unit_range=False).to_valid_range(x), x)

    def test_batched_queries_equal_queries_searched_one_sample_at_a_time(self):
        mean, std = torch.tensor([.4, .5, .6]).view(1, 3, 1, 1), torch.tensor([.2, .25, .3]).view(1, 3, 1, 1)
        images = torch.randn(7, 3, 8, 8, dtype=torch.float64)
        records = torch.rand(7, 4, dtype=torch.float64)
        labels = torch.tensor([0, 1, 2, 0, 1, 2, 0])
        cases = [('ifgsm', None, records), ('mifgsm', None, records)] + [
            (method, (mean.double(), std.double()), images) for method in ('difgsm', 'mifgsm', 'tifgsm', 'tdmifgsm')]
        for method, normalization, inputs in cases:
            with self.subTest(method=method, images=normalization is not None):
                models = (lambda s: cnn(s)) if normalization is not None else (lambda s: linear(s))
                instance = attack([models(6), models(7)], [models(8)], normalization, ga_mode=method,
                                  threshold=0.3)
                data = IndexedDataset(torch.utils.data.TensorDataset(inputs, labels))
                batched, _ = instance.search_queries(data, [0.3], torch.device('cpu'))
                for size in (1, 3):
                    # With 3 at a time, the samples that end make room for the next ones, at earlier stages.
                    with patch.object(oslo, 'SEARCH_BATCH_SIZE', size):
                        alone, _ = instance.search_queries(data, [0.3], torch.device('cpu'))
                    torch.testing.assert_close(batched[0.3], alone[0.3], rtol=0, atol=1e-12)

    def test_images_are_searched_as_pixels_and_sent_normalised_once_per_tau(self):
        mean, std = torch.tensor([.4, .5, .6]).view(1, 3, 1, 1), torch.tensor([.2, .25, .3]).view(1, 3, 1, 1)
        target = CountingModel(cnn(9))
        pixels = torch.rand(4, 3, 8, 8, dtype=torch.float64)
        data = IndexedDataset(torch.utils.data.TensorDataset((pixels - mean) / std, torch.tensor([0, 1, 2, 0])))
        instance = attack([cnn(10)], [cnn(11)], (mean.double(), std.double()), target=target, max_epsilon=0.)
        torch.testing.assert_close(instance.to_search_space(data.dataset.tensors[0]), pixels)
        outputs = instance.score(data, device='cpu')
        self.assertEqual(len(outputs), len(oslo.TAU_GRID))
        sent = torch.cat(target.queries).view(len(outputs), *pixels.shape)
        # With no budget, each query is the sample itself, normalised as the target trained on it.
        for queries in sent:
            torch.testing.assert_close(queries, (pixels - mean) / std)
        for output in outputs:
            np.testing.assert_array_equal(output.scores, output.decisions)

    def test_input_diversity_resizes_and_pads_as_ga_attack(self):
        x = torch.rand(2, 3, 32, 32)
        generator = torch.Generator().manual_seed(0)
        outputs = [OsloMIA.apply_diversity(x, OsloMIA.diversity_draw(32, 32, generator)) for _ in range(20)]
        self.assertTrue(all(out.shape == x.shape for out in outputs))
        changed = sum(not torch.equal(out, x) for out in outputs)
        self.assertTrue(0 < changed < 20)

    def test_the_gathered_diversity_equals_resizing_and_padding(self):
        for height, width in ((32, 32), (28, 28), (64, 64), (32, 48)):
            with self.subTest(size=(height, width)):
                instance = attack([cnn(0), cnn(1)], [cnn(2)], K=3, N=4)
                rows, columns, valid_rows, valid_columns = instance.diversity_table(height, width, torch.device('cpu'))
                generator = torch.Generator().manual_seed(instance.seed)
                x = torch.rand(1, 3, height, width)
                for position in range(12):
                    for m in range(2):
                        draw = OsloMIA.diversity_draw(height, width, generator)
                        valid = valid_rows[position, m][:, None] & valid_columns[position, m][None, :]
                        gathered = x[:, :, rows[position, m][:, None], columns[position, m][None, :]] * valid
                        torch.testing.assert_close(gathered, OsloMIA.apply_diversity(x, draw), rtol=0, atol=0)

    def test_translation_kernel_is_a_normalised_gaussian_per_channel(self):
        kernel = OsloMIA.translation_kernel(3, torch.device('cpu'))
        self.assertEqual(kernel.shape, (3, 1, 5, 5))
        torch.testing.assert_close(kernel.sum(dim=(1, 2, 3)), torch.ones(3))
        self.assertEqual(kernel[0, 0].argmax().item(), 12)


class OsloSurrogateTests(unittest.TestCase):
    def test_random_architectures_fit_the_data_and_leave_out_the_target_and_vit(self):
        instance = object.__new__(OsloMIA)
        instance.normalization = (torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1))
        instance.attack_configs = OsloAttackConfig(target_architecture='resnet18')
        instance.base_dataset_configs = SimpleNamespace(name='cifar10')
        instance.model_configs = SimpleNamespace(im_channels=3, im_size=(32, 32), num_classes=10)
        drawn = instance.resolve_architectures(['random'] * 30 + ['vgg13'], np.random.default_rng(0))
        self.assertEqual(drawn[-1], 'vgg13')
        self.assertFalse({'resnet18', 'vit'} & set(drawn))
        self.assertGreater(len(set(drawn)), 5)

    def test_surrogates_that_do_not_build_for_the_data_are_refused(self):
        instance = object.__new__(OsloMIA)
        instance.normalization = (torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1))
        instance.attack_configs = OsloAttackConfig()
        instance.base_dataset_configs = SimpleNamespace(name='imagenet')
        # An image size of no dataset: VGG takes images of at most 64 pixels a side, or of 224x224.
        instance.model_configs = SimpleNamespace(im_channels=3, im_size=(96, 96), num_classes=1000)
        with self.assertRaisesRegex(ValueError, 'vgg13'):
            instance.resolve_architectures(['vgg13', 'resnet18'], np.random.default_rng(0))

    def test_each_surrogate_trains_with_its_own_seed(self):
        instance = object.__new__(OsloMIA)
        instance.logger = Silent()
        instance.reset_logger = lambda: None
        instance.build_ensembles = lambda: None
        seeds = []
        instance.shadow_manager = SimpleNamespace(
            get_all_model_indeces=lambda: [0, 1, 2],
            train_single_model=lambda id, train_configs, labels_mode: seeds.append(train_configs.seed))
        settings = build_parser().parse_args(['--attacker_mode', 'oslo'])
        train = generate_configs_from_settings(settings).attacker.train
        instance.optimize(train)
        self.assertEqual(seeds, [train.seed, train.seed + 1, train.seed + 2])

    def test_unset_surrogates_are_the_paper_s_for_the_dataset(self):
        def surrogates(*argv):
            attack_configs = generate_configs_from_settings(
                build_parser().parse_args(['--attacker_mode', 'oslo', *argv])).attacker.attack
            return attack_configs.source_models, attack_configs.validation_models
        source, validation = surrogates('--dataset', 'cifar10')
        self.assertEqual(source, ['inception_v3', 'resnext50', 'preact_resnet18'])
        self.assertEqual(validation, ['densenet121'] * 3 + ['vgg13'] * 3 + ['shufflenet_v2'] * 3)
        self.assertEqual(len(surrogates('--dataset', 'cifar100')[1]), 15)
        self.assertEqual(len(surrogates('--dataset', 'svhn')[1]), 3)
        # Against a DenseNet121 target, the paper validates on ResNet18 instead.
        self.assertEqual(surrogates('--dataset', 'cifar10', '--defender_model', 'densenet121')[1][:3],
                         ['resnet18'] * 3)
        tabular = surrogates('--dataset', 'purchase', '--defender_model', 'tabular_mlp',
                             '--attacker_model', 'tabular_mlp')
        self.assertEqual(set(tabular[0] + tabular[1]), {'tabular_mlp'})
        self.assertEqual(surrogates('--dataset', 'cifar10', '--attacker_oslo_source_models', 'vgg11', 'random')[0],
                         ['vgg11', 'random'])

    def test_image_only_methods_are_refused_on_tabular_data(self):
        for mode, allowed in (('oslo', True), ('oslo_mifgsm', True), ('oslo_difgsm', False), ('oslo_tdmifgsm', False)):
            with self.subTest(mode=mode):
                settings = build_parser().parse_args(['--attacker_mode', mode, '--dataset', 'purchase',
                                                      '--defender_model', 'tabular_mlp',
                                                      '--attacker_model', 'tabular_mlp'])
                if allowed:
                    method = generate_configs_from_settings(settings).attacker.attack.ga_mode
                    self.assertEqual(method, 'ifgsm' if mode == 'oslo' else 'mifgsm')
                else:
                    with self.assertRaisesRegex(ValueError, 'transforms images'):
                        generate_configs_from_settings(settings)


class OsloRuleTests(unittest.TestCase):
    """The decision rules each query the auditing samples at their own tau."""
    def instance(self, rules, fpr=0.1, shots=1):
        instance = object.__new__(OsloMIA)
        instance.logger = Silent()
        instance.attack_configs = OsloAttackConfig(shots=shots)
        instance.evaluation_configs = SimpleNamespace(decision_rules=rules, calibration_fpr=fpr)
        instance.calibrated_tau = None
        instance.calibration_manager = SimpleNamespace(get=lambda: list(range(10)))
        instance.has_own_decisions = True
        return instance

    def fake_search(self, instance, answers):
        """Search and query stubs: answers[tau] is the array of 0/1 answers the target gives at tau."""
        instance.search_queries = lambda dataset, thresholds, device: (
            {tau: torch.full((len(answers[tau]),), float(tau), dtype=torch.float64) for tau in thresholds},
            torch.zeros(10))
        instance.query_target = lambda queries, labels, device: answers[float(queries[0])]

    def test_calibrated_tau_is_the_largest_whose_calibration_rate_meets_the_fpr(self):
        # Of 10 calibration samples, the target keeps the label of fewer as tau falls along the grid.
        kept = [6] * 5 + [5] * 5 + [4] * 5 + [3] * 5 + [1] * 5
        for fpr, expected in ((0.3, oslo.TAU_GRID[15]), (0.1, oslo.TAU_GRID[20]), (0.0, min(oslo.TAU_GRID))):
            with self.subTest(fpr=fpr):
                instance = self.instance(['calibrated'], fpr)
                self.fake_search(instance, {tau: (np.arange(10) < count).astype(np.int64)
                                            for tau, count in zip(oslo.TAU_GRID, kept)})
                instance.score_calibration(device='cpu')
                self.assertEqual(instance.calibrated_tau, expected)

    def test_each_rule_queries_its_own_tau_and_the_oracle_takes_the_best(self):
        instance = self.instance(['attack', 'calibrated', 'oracle'])
        instance.calibrated_tau = 0.05
        member = np.r_[np.ones(5), np.zeros(5)].astype(bool)
        answers = {tau: np.r_[np.ones(5), np.ones(5)].astype(np.int64) for tau in oslo.TAU_GRID}
        answers[0.002] = member.astype(np.int64)           # a perfect separation, which the oracle finds
        answers[0.05] = np.r_[np.ones(5), np.zeros(5)][::-1].astype(np.int64)
        self.fake_search(instance, answers)
        instance.audit_scores = instance.score(list(range(10)), device='cpu')
        self.assertEqual(sorted(o.params['tau'] for o in instance.audit_scores), sorted(oslo.TAU_GRID))
        instance.audit_manager = SimpleNamespace(get_membership_labels=lambda: member.astype(np.int64))
        instance.results_manager = SimpleNamespace(set_result=lambda *args: None)
        recorded, curves = {}, []
        instance.compute_stats = lambda scores, decisions, params, decision_source, decision_threshold, \
            operating_points: (curves.append(operating_points),
                               recorded.setdefault(params['decision_rule'], (decision_threshold, decisions.tolist())))
        instance.evaluate()
        self.assertEqual(recorded['attack'][0], 0.01)
        self.assertEqual(recorded['calibrated'], (0.05, answers[0.05].tolist()))
        self.assertEqual(recorded['oracle'], (0.002, answers[0.002].tolist()))
        # Every rule's ROC joins the runs at every tau of the grid; the queries at the 22 tau that no rule decides
        # with are counted apart.
        for curve in curves:
            self.assertEqual(list(curve.settings), list(oslo.TAU_GRID))
            np.testing.assert_array_equal(curve.decisions, [answers[tau] for tau in oslo.TAU_GRID])
        self.assertEqual(instance.curve_queries, 10 * (len(oslo.TAU_GRID) - 3))

    def test_the_auditing_samples_are_queried_at_every_tau_for_the_roc(self):
        instance = self.instance(['attack'], fpr=0.1)
        instance.attack_configs = OsloAttackConfig(threshold=0.03)
        self.assertEqual(instance.queried_thresholds(), sorted(set(oslo.TAU_GRID) | {0.03}, reverse=True))

    def test_the_attack_rule_alone_costs_one_query_per_sample_and_no_calibration(self):
        instance = self.instance(['attack'])
        self.assertFalse(instance.needs_calibration())
        self.assertEqual(instance.rule_thresholds(), [0.01])

    def test_the_calibrated_rule_needs_the_calibration_samples_first(self):
        instance = self.instance(['calibrated'])
        self.assertTrue(instance.needs_calibration())
        with self.assertRaisesRegex(RuntimeError, 'calibration samples'):
            instance.rule_thresholds()


class OsloMultiShotTests(unittest.TestCase):
    """The paper's multi-shot extension (Sec. 5.4): a member keeps its label on the query at tau and at the higher
    taus just above it."""
    instance = OsloRuleTests.instance
    fake_search = OsloRuleTests.fake_search

    def test_the_shots_are_tau_and_the_values_of_the_grid_just_above_it(self):
        for shots, tau, expected in ((1, 0.01, [0.01]), (3, 0.01, [0.05, 0.02, 0.01]), (3, 0.7, [0.9, 0.8, 0.7]),
                                     (2, 0.015, [0.02, 0.015]), (3, 0.9998, [0.9999, 0.9998]),
                                     (3, 0.9999, [0.9999])):
            with self.subTest(shots=shots, tau=tau):
                self.assertEqual(self.instance(['attack'], shots=shots).shot_thresholds(tau), expected)

    def test_the_attack_rule_queries_each_shot_and_calls_members_only_the_samples_that_keep_every_label(self):
        instance = self.instance(['attack'], shots=3)
        self.assertEqual(instance.rule_thresholds(), [0.05, 0.02, 0.01])
        answers = {tau: np.ones(10, dtype=np.int64) for tau in oslo.TAU_GRID}
        answers[0.05][0], answers[0.02][1], answers[0.01][2] = 0, 0, 0
        answers[0.1][3] = 0                                # not a shot at tau 0.01 with three shots
        self.fake_search(instance, answers)
        instance.audit_scores = instance.score(list(range(10)), device='cpu')
        self.assertEqual(sorted(o.params['tau'] for o in instance.audit_scores), sorted(oslo.TAU_GRID))
        instance.audit_manager = SimpleNamespace(get_membership_labels=lambda: np.r_[np.ones(5), np.zeros(5)])
        recorded = {}
        instance.compute_stats = lambda scores, decisions, params, decision_source, decision_threshold, **_: \
            recorded.setdefault(params['decision_rule'], (decision_threshold, decisions.tolist()))
        instance.evaluate()
        self.assertEqual(recorded['attack'], (0.01, [0, 0, 0] + [1] * 7))
        self.assertEqual(instance.curve_queries, 10 * (len(oslo.TAU_GRID) - 3))

    def test_the_calibration_and_the_oracle_combine_the_shots_as_the_attack_rule(self):
        # Each tau of the grid loses a different calibration sample: one shot calls 9 of 10 members at every tau, two
        # shots call 8 below the top of the grid.
        answers = {tau: np.ones(10, dtype=np.int64) for tau in oslo.TAU_GRID}
        for position, tau in enumerate(oslo.TAU_GRID):
            answers[tau][position % 10] = 0
        for shots, expected in ((1, min(oslo.TAU_GRID)), (2, oslo.TAU_GRID[1])):
            with self.subTest(shots=shots):
                instance = self.instance(['calibrated', 'oracle'], fpr=0.8, shots=shots)
                self.fake_search(instance, answers)
                instance.score_calibration(device='cpu')
                self.assertEqual(instance.calibrated_tau, expected)
        # The oracle: the auditing samples 0-4 are members; only the shots at 0.9 and 0.8 together leave out every
        # non-member but one, while each alone leaves out two.
        member = np.r_[np.ones(5), np.zeros(5)].astype(bool)
        answers = {tau: np.ones(10, dtype=np.int64) for tau in oslo.TAU_GRID}
        answers[0.9][5:7] = 0
        answers[0.8][7:9] = 0
        for shots, expected in ((1, 0.9), (2, 0.8)):
            with self.subTest(oracle_shots=shots):
                instance = self.instance(['oracle'], shots=shots)
                self.fake_search(instance, answers)
                instance.audit_scores = instance.score(list(range(10)), device='cpu')
                instance.audit_manager = SimpleNamespace(get_membership_labels=lambda: member.astype(np.int64))
                recorded = {}
                instance.compute_stats = lambda scores, decisions, params, decision_source, decision_threshold, **_: \
                    recorded.setdefault(params['decision_rule'], decision_threshold)
                instance.evaluate()
                self.assertEqual(recorded['oracle'], expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true',
                        help='Also train and evaluate OSLO using three tiny one-epoch profiles')
    parser.add_argument('--device', default='cpu', help='cpu or CUDA device index (e.g. 0)')
    parser.add_argument('--dataset', default='cifar10')
    parser.add_argument('--datasets-folder', type=Path, default=REPO_ROOT / 'datas')
    parser.add_argument('--output-dir', type=Path, default=REPO_ROOT / 'smoke_test_results' / 'oslo_mia')
    parser.add_argument('--mode', choices=('ifgsm', 'difgsm', 'mifgsm', 'tifgsm', 'tdmifgsm'), default='difgsm')
    parser.add_argument('--timeout', type=int, default=1800, help='Maximum seconds per smoke profile')
    parser.add_argument('--keep-work', action='store_true', help='Retain checkpoints and detailed result artifacts')
    parser.add_argument('--dry-run', action='store_true',
                        help='Print smoke commands without training (implies --smoke)')
    args = parser.parse_args()

    suite = unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(case)
                                for case in (OsloSearchTests, OsloSurrogateTests, OsloRuleTests)])
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        return 1
    if not (args.smoke or args.dry_run):
        return 0

    from tests import smoke_test_all

    smoke_args = [
        '--preset', 'quick', '--device', args.device,
        '--dataset', args.dataset, '--datasets-folder', str(args.datasets_folder),
        '--output-dir', str(args.output_dir), '--timeout', str(args.timeout),
        '--only', f'attack:oslo_{args.mode}',
    ]
    if args.keep_work:
        smoke_args.append('--keep-work')
    if args.dry_run:
        smoke_args.append('--dry-run')
    print('OSLO smoke: three small dataset subsets; one epoch per defender and surrogate; '
          'two drawn surrogates (one source, one validation); K=1, N=1. '
          'This checks execution, not attack quality.', flush=True)
    return smoke_test_all.main(smoke_args)


if __name__ == '__main__':
    raise SystemExit(main())
