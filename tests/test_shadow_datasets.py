"""The shadow datasets: copies of one dataset count as shadow datasets, and they come with their class labels."""
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch
from torch.utils.data import TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.helpers import IndexedDataset, MultiDatasets
import src.mia.helpers.shadow_data_manager as shadow_data_manager

AUDIT_IDS = list(range(1000, 1020))


class QuietLogger:
    """Swallows the manager's messages."""
    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def build(n_shadow_datasets, folder):
    """A shadow data manager over a pool of 1000 samples, with 20 auditing samples, cached in `folder`."""
    pool = IndexedDataset(TensorDataset(torch.zeros(1000, 1), torch.zeros(1000, dtype=torch.long)))
    auditing = Mock(get_all_ids=lambda: AUDIT_IDS)
    auditing.get.return_value.get_indices.return_value = AUDIT_IDS
    with patch.object(shadow_data_manager, 'DEFAULT_SHADOW_DATASETS_FOLDER', folder):
        return shadow_data_manager.ShadowDatasetsManager(
            attacker_data_distribution=MultiDatasets([pool], ids=['all']), auditing_dataset=auditing,
            shadow_configs=SimpleNamespace(mode='offline', n_shadow_datasets=n_shadow_datasets, seed=0),
            attacker_hash='test_replicas', logger=QuietLogger())


class ShadowDatasetsTests(unittest.TestCase):
    def test_copies_of_one_shadow_dataset_count_as_shadow_datasets(self):
        with tempfile.TemporaryDirectory() as folder:
            manager = build(1, folder)
        original = list(manager.get_map(0))
        manager.replicate_dataset(index=0, n_replicas=5)
        self.assertEqual(manager.get_num_dataset(), 5)
        self.assertEqual(manager.n_shadow_datasets, 5)
        self.assertTrue(all(manager.get_map(i) == original for i in range(5)))
        # The methods that go through every shadow dataset see the copies.
        self.assertEqual(manager.find_shadow_datasets_containing_sample_id(original[0]), list(range(5)))

    def test_only_class_labels_are_offered(self):
        with tempfile.TemporaryDirectory() as folder:
            manager = build(2, folder)
        with self.assertRaises(AssertionError):
            manager.get(0, labels='shadow')
        with self.assertRaises(AssertionError):
            manager.get_all_samples_in_all_shadow_datasets(labels='shadow')
        with self.assertRaises(ValueError):
            manager.get_random_population(num_data=10, labels='shadow')
        population = manager.get_random_population(num_data=10)
        self.assertEqual(len(population), 10)
        self.assertFalse(set(population.original_indices) & set(AUDIT_IDS))


if __name__ == "__main__":
    unittest.main()
