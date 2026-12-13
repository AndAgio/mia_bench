"""Seeding: a model built outside a trainer starts from the same weights in every run with the same seed."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.mia.defenses.base import BaseDefender
from src.mia.helpers.shadow_manager import ShadowManager
from src.utils.configs import generate_configs_from_settings
from src.utils.seeding import purpose_seed
from src.utils.settings import build_parser


def configs(seed):
    """Return the configs of a LiRA run against vanilla on Purchase, where the target and the shadow models share
    their architecture."""
    settings = build_parser().parse_args(['--dataset', 'purchase', '--attacker_mode', 'lira',
                                          '--defender_mode', 'vanilla', '--defender_model', 'tabular_mlp',
                                          '--attacker_model', 'tabular_mlp', '--seed', str(seed)])
    return generate_configs_from_settings(settings)


def target_weights(seed):
    """Return the initial weights of the target model that BaseDefender builds, without loading the data."""
    with patch('src.mia.defenses.base.get_defender_datas'), \
            patch('src.mia.defenses.base.get_logger_from_configs', return_value=Mock()):
        return BaseDefender(defender_configs=configs(seed).defender).untrained_model.state_dict()


def shadow_weights(seed, n_models=2):
    """Return the initial weights of the shadow models of the attacker's architecture."""
    manager = ShadowManager(logger=Mock())
    manager.build_shadow_models(seed=seed, n_models=n_models, model_configs=configs(seed).attacker.model)
    return [model.state_dict() for model in manager.get_all_models().values()]


def same(first, second):
    """Return whether two state dicts hold the same tensors."""
    return first.keys() == second.keys() and all(torch.equal(first[name], second[name]) for name in first)


class SeedingTests(unittest.TestCase):
    def test_the_target_starts_from_the_same_weights_whatever_ran_before(self):
        first = target_weights(3)
        torch.rand(1000)  # Random draws of whatever ran before, e.g. a training.
        self.assertTrue(same(first, target_weights(3)))
        self.assertFalse(same(first, target_weights(4)))

    def test_shadow_models_start_from_the_same_weights_whatever_ran_before(self):
        first = shadow_weights(3)
        torch.rand(1000)
        second = shadow_weights(3)
        self.assertTrue(all(same(a, b) for a, b in zip(first, second)))
        # Each shadow model has weights of its own.
        self.assertFalse(same(first[0], first[1]))

    def test_no_shadow_model_starts_from_the_target_weights(self):
        target = target_weights(3)
        self.assertFalse(any(same(target, shadow) for shadow in shadow_weights(3)))

    def test_purpose_seeds_depend_on_the_seed_and_the_purpose(self):
        self.assertEqual(purpose_seed(3, 'shadow models'), purpose_seed(3, 'shadow models'))
        self.assertNotEqual(purpose_seed(3, 'shadow models'), purpose_seed(3, 'target model'))
        self.assertNotEqual(purpose_seed(3, 'shadow models'), purpose_seed(4, 'shadow models'))
        self.assertLess(purpose_seed(3, 'shadow models'), 2 ** 32)


if __name__ == '__main__':
    unittest.main()
