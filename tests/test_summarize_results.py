"""summarize_results.py --aggregate: the comparison settings of a run, and the groups of results they make."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.configs import comparison_settings, generate_configs_from_settings, run_key, run_key_settings
from src.utils.settings import build_parser
from summarize_results import aggregate_rows, group_heading, save_aggregates


def experiment_settings(*options, dataset='purchase', attack='lira'):
    """Return the settings of an experiment's run key, for an attack, LiRA unless given, against vanilla."""
    settings = build_parser().parse_args(['--dataset', dataset, '--attacker_mode', attack, '--defender_mode', 'vanilla',
                                          '--defender_model', 'tabular_mlp', '--attacker_model', 'tabular_mlp',
                                          *options])
    return run_key_settings(settings, generate_configs_from_settings(settings))['experiment']


def row(seed, lr=0.1, rule='calibrated', attack='lira', auc=0.6):
    """Return a result as summarize_results.py loads it, of a run that records its comparison settings."""
    settings = {'defender': {'train': {'optimizer_config': {'lr': lr}}}}
    return {'__params__': {'decision_rule': rule}, 'seed': seed, 'auc': auc, 'dataset_name': 'purchase',
            'attacker_mode': attack, 'attack_version': 1, 'attacker_model_name': 'tabular_mlp',
            'defender_mode': 'vanilla', 'defense_version': 1, 'defender_model_name': 'tabular_mlp',
            'shared_code_version': 1, 'comparison_key': run_key({'attack': attack, **settings}),
            'comparison_settings': settings}


def older_row(seed, auc=0.6):
    """Return a result of an older run, without comparison settings."""
    return {'__params__': {'decision_rule': 'calibrated'}, 'seed': seed, 'auc': auc, 'dataset_name': 'purchase',
            'attacker_mode': 'lira', 'defender_mode': 'vanilla'}


class ComparisonSettingsTests(unittest.TestCase):
    def test_runs_that_differ_only_in_their_seed_compare(self):
        # Quantile's attacker key holds the target's settings, and their seed (run_key_settings).
        for attack in ('lira', 'quantile'):
            with self.subTest(attack=attack):
                first = experiment_settings('--seed', '1', attack=attack)
                second = experiment_settings('--seed', '2', attack=attack)
                self.assertNotEqual(run_key(first), run_key(second))
                self.assertEqual(comparison_settings(first), comparison_settings(second))

    def test_any_other_setting_keeps_runs_apart(self):
        self.assertNotEqual(comparison_settings(experiment_settings('--defender_lr', '0.5')),
                            comparison_settings(experiment_settings('--defender_lr', '0.05')))
        self.assertNotEqual(comparison_settings(experiment_settings('--synthetic_seed', '1', dataset='synthetic')),
                            comparison_settings(experiment_settings('--synthetic_seed', '2', dataset='synthetic')))

    def test_the_run_key_settings_are_left_as_they_were(self):
        settings = experiment_settings('--seed', '1')
        key = run_key(settings)
        comparison_settings(settings)
        self.assertEqual(run_key(settings), key)


class AggregateTests(unittest.TestCase):
    def test_runs_of_one_key_form_one_group(self):
        [group] = aggregate_rows([row(0, auc=0.6), row(1, auc=0.8)])
        self.assertEqual((group['num_runs'], group['seeds']), (2, [0, 1]))
        self.assertAlmostEqual(group['metrics']['auc']['mean'], 0.7)
        self.assertNotIn('differs_in', group)
        self.assertIn('settings', group)

    def test_groups_of_the_same_name_list_the_settings_they_differ_in(self):
        groups = aggregate_rows([row(0, lr=0.1), row(1, lr=0.1), row(0, lr=0.01)])
        self.assertEqual(sorted(group['differs_in']['defender.train.optimizer_config.lr'] for group in groups),
                         [0.01, 0.1])
        self.assertEqual(group_heading(groups[0])[1].strip()[:len('differs in:')], 'differs in:')

    def test_groups_of_different_names_list_no_difference(self):
        groups = aggregate_rows([row(0, attack='lira'), row(0, attack='online_lira')])
        self.assertEqual(len(groups), 2)
        self.assertFalse(any('differs_in' in group for group in groups))

    def test_each_decision_rule_has_its_group(self):
        groups = aggregate_rows([row(0, rule='calibrated'), row(0, rule='oracle')])
        self.assertEqual(len(groups), 2)
        self.assertFalse(any('differs_in' in group for group in groups))

    def test_older_results_are_grouped_by_their_recorded_settings(self):
        groups = aggregate_rows([older_row(0), older_row(1), row(0)])
        older = [group for group in groups if 'settings' not in group]
        self.assertEqual(len(groups), 2)
        self.assertEqual(older[0]['num_runs'], 2)
        self.assertEqual(older[0]['group']['attacker_mode'], 'lira')

    def test_the_csv_holds_the_differences(self):
        groups = aggregate_rows([row(0, lr=0.1), row(0, lr=0.01)])
        with tempfile.TemporaryDirectory() as folder:
            save_aggregates(groups, Path(folder))
            with (Path(folder) / 'aggregate_summary.csv').open(encoding='utf-8') as handle:
                differences = sorted(line['differs_in'] for line in csv.DictReader(handle))
        self.assertEqual(differences, ['defender.train.optimizer_config.lr=0.01',
                                       'defender.train.optimizer_config.lr=0.1'])


if __name__ == '__main__':
    unittest.main()
