"""Run keys and the reuse of finished trainings: what each key hashes, that train_defender.py and run.py find the same
defender, that the defenses acting only at inference share vanilla's trained model, and the rules of TrainManager for
finished, interrupted and retrained trainings, and the times run.py reports."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.helpers import IndexedDataset, MultiDatasets
from src.mia.defenses.training.differential_privacy import DifferentialPrivacyDefender
from src.trainer.train_manager import TrainManager
from src.utils import configs as configs_module
from src.utils.configs import OptimizerConfigs, SchedulerConfigs, TrainConfigs, generate_configs_from_settings
from src.utils.settings import build_parser, setup_configs_and_folder_from_settings
import run


def keys(*argv):
    """The defender, attacker and experiment keys of a run on CIFAR-10 with the given options."""
    configs = generate_configs_from_settings(build_parser().parse_args(['--dataset', 'cifar10', *argv]))
    return {'defender': configs.defender.hash, 'attacker': configs.attacker.hash, 'experiment': configs.hash}


class DefenderKeyTests(unittest.TestCase):
    def test_train_defender_and_run_find_the_same_defender(self):
        defender_only = keys('--defender_mode', 'dp', '--defender_dp_noise_multiplier', '2', '--seed', '0')
        for attack in (('--attacker_mode', 'lira', '--n_shadows', '8'),
                       ('--attacker_mode', 'sba', '--attacker_boundary_n_queries', '50', '--attacker_lr', '0.5'),
                       ('--attacker_mode', 'quantile', '--n_auditing_samples', '200', '--decision_rule', 'oracle',
                        '--attacker_data_split_perc', '0.3', '--n_calibration_samples', '10')):
            with self.subTest(attack=attack):
                full_run = keys('--defender_mode', 'dp', '--defender_dp_noise_multiplier', '2', '--seed', '0', *attack)
                self.assertEqual(full_run['defender'], defender_only['defender'])

    def test_both_scripts_write_the_same_defender_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            def defender_folder(argv, sides):
                settings = build_parser().parse_args(['--dataset', 'cifar10', '--out_folder', folder, *argv])
                configs, _ = setup_configs_and_folder_from_settings(settings, sides=sides)
                return configs.defender.folder, json.loads((configs.defender.folder / 'settings.json').read_text())
            train_defender = defender_folder([], sides=('defender',))
            run = defender_folder(['--attacker_mode', 'offline_lira', '--n_shadows', '4'],
                                  sides=('defender', 'attacker', 'experiment'))
            self.assertEqual(train_defender, run)

    def test_the_seed_the_data_the_model_and_the_training_change_the_key(self):
        base = keys()['defender']
        for argv in (('--seed', '1'), ('--dataset', 'cifar100'), ('--defender_model', 'vgg11'),
                     ('--defender_lr', '0.1'), ('--defender_epochs', '7'), ('--defender_data_split_perc', '0.4'),
                     ('--defender_optimizer', 'sam')):
            with self.subTest(argv=argv):
                self.assertNotEqual(keys(*argv)['defender'], base)

    def test_where_and_how_a_run_runs_does_not_change_the_keys(self):
        base = keys()
        for argv in (('--out_folder', '/elsewhere'), ('--datasets_folder', '/elsewhere'), ('--device', 'cpu'),
                     ('--retrain', 'all'), ('--attacker_data_split_perc', '0.3')):
            with self.subTest(argv=argv):
                changed = keys(*argv)
                if argv[0] == '--attacker_data_split_perc':
                    # The attacker's share changes the attacker's pool, never the defender's sets.
                    self.assertEqual(changed['defender'], base['defender'])
                    self.assertNotEqual(changed['attacker'], base['attacker'])
                else:
                    self.assertEqual(changed, base)

    def test_the_options_of_other_defenses_do_not_change_the_key(self):
        vanilla = keys()['defender']
        for argv in (('--defender_dp_noise_multiplier', '3'), ('--defender_mixup_alpha', '0.2'),
                     ('--defender_hamp_gamma', '0.5'), ('--defender_sam_rho', '0.2')):
            with self.subTest(argv=argv):
                self.assertEqual(keys(*argv)['defender'], vanilla)
        self.assertNotEqual(keys('--defender_mode', 'mixup', '--defender_mixup_alpha', '0.2')['defender'],
                            keys('--defender_mode', 'mixup')['defender'])
        self.assertEqual(keys('--defender_mode', 'mmd', '--defender_mixup_alpha', '0.2')['defender'],
                         keys('--defender_mode', 'mmd')['defender'])

    def test_the_settings_of_a_sam_like_optimizer_and_their_defaults_change_the_key(self):
        sam = keys('--defender_optimizer', 'sam')['defender']
        self.assertNotEqual(keys('--defender_optimizer', 'sam', '--defender_sam_rho', '0.2')['defender'], sam)
        with patch.dict(configs_module.SAM_VARIANT_DEFAULTS, {'sam_rho': 0.2}):
            self.assertNotEqual(keys('--defender_optimizer', 'sam')['defender'], sam)

    def test_defenses_acting_only_at_inference_share_vanillas_trained_model(self):
        vanilla = keys()
        for mode in ('ldl', 'memguard', 'purifier', 'hamp_test'):
            with self.subTest(mode=mode):
                defended = keys('--defender_mode', mode)
                self.assertEqual(defended['defender'], vanilla['defender'])
                self.assertNotEqual(defended['experiment'], vanilla['experiment'])
        # LDL's settings change its results, not the trained model.
        self.assertEqual(keys('--defender_mode', 'ldl', '--defender_ldl_n_queries', '5')['defender'],
                         vanilla['defender'])
        hamp_train, hamp_full = keys('--defender_mode', 'hamp_train'), keys('--defender_mode', 'hamp_full')
        self.assertEqual(hamp_train['defender'], hamp_full['defender'])
        self.assertNotEqual(hamp_train['defender'], vanilla['defender'])
        self.assertNotEqual(hamp_train['experiment'], hamp_full['experiment'])

    def test_a_paper_value_left_unset_changes_the_key_when_its_table_changes(self):
        adv_reg = keys('--defender_mode', 'adv_reg')['defender']
        with patch.dict(configs_module.ADV_REG_PAPER_LAMBDAS, {'cifar10': 123.0}):
            self.assertNotEqual(keys('--defender_mode', 'adv_reg')['defender'], adv_reg)

    def test_a_new_version_of_a_defense_or_of_the_shared_code_changes_the_keys(self):
        vanilla, dp = keys(), keys('--defender_mode', 'dp')
        with patch.object(DifferentialPrivacyDefender, 'version', 2):
            self.assertNotEqual(keys('--defender_mode', 'dp')['defender'], dp['defender'])
            self.assertEqual(keys()['defender'], vanilla['defender'])
        with patch.object(configs_module, 'SHARED_CODE_VERSION', 2):
            changed = keys()
            self.assertNotEqual(changed['defender'], vanilla['defender'])
            self.assertNotEqual(changed['attacker'], vanilla['attacker'])

    def test_the_synthetic_seed_changes_the_keys_of_synthetic_datasets_only(self):
        def synthetic(*argv):
            settings = build_parser().parse_args(['--dataset', 'synthetic', '--defender_model', 'tabular_mlp',
                                                  '--attacker_model', 'tabular_mlp', *argv])
            return generate_configs_from_settings(settings).defender.hash
        self.assertNotEqual(synthetic('--synthetic_seed', '1'), synthetic())
        self.assertEqual(synthetic('--synthetic_seed', '0'), synthetic())
        self.assertEqual(keys('--synthetic_seed', '1'), keys())


class AttackerKeyTests(unittest.TestCase):
    def test_the_attacker_key_does_not_depend_on_the_defense(self):
        lira = keys('--attacker_mode', 'lira')['attacker']
        for argv in (('--defender_mode', 'dp'), ('--defender_mode', 'ldl'), ('--defender_lr', '0.1'),
                     ('--defender_model', 'vgg11'), ('--defender_epochs', '3')):
            with self.subTest(argv=argv):
                self.assertEqual(keys('--attacker_mode', 'lira', *argv)['attacker'], lira)
        # Except where it must: the defender's share sets the attacker's pool, and the target's architecture OSLO's
        # surrogates.
        self.assertNotEqual(keys('--attacker_mode', 'lira', '--defender_data_split_perc', '0.4')['attacker'], lira)
        self.assertNotEqual(keys('--attacker_mode', 'oslo', '--defender_model', 'vgg11')['attacker'],
                            keys('--attacker_mode', 'oslo')['attacker'])

    def test_attacks_training_on_the_targets_answers_key_the_target_and_the_defense(self):
        # Quantile's regressor learns the target's scores, DH's and Transfer's shadow models its labels.
        for attack in ('quantile', 'dh', 'transfer_loss'):
            base = keys('--attacker_mode', attack)['attacker']
            for argv in (('--defender_mode', 'dp'), ('--defender_lr', '0.1'), ('--defender_model', 'vgg11'),
                         # Defenses acting only at inference change the answers, not the trained model.
                         ('--defender_mode', 'memguard'), ('--defender_mode', 'ldl'),
                         ('--defender_mode', 'ldl', '--defender_ldl_n_queries', '5')):
                with self.subTest(attack=attack, argv=argv):
                    self.assertNotEqual(keys('--attacker_mode', attack, *argv)['attacker'], base)
            # The options of a defense the run does not use change nothing.
            with self.subTest(attack=attack, argv='other defense'):
                self.assertEqual(keys('--attacker_mode', attack, '--defender_dp_noise_multiplier', '3')['attacker'],
                                 base)

    def test_the_options_of_other_attacks_do_not_change_the_key(self):
        lira = keys('--attacker_mode', 'lira')['attacker']
        for argv in (('--attacker_boundary_qeba_reduction_factor', '8'), ('--attacker_yoqo_alpha', '3'),
                     ('--attacker_neural_model_epochs', '3')):
            with self.subTest(argv=argv):
                self.assertEqual(keys('--attacker_mode', 'lira', *argv)['attacker'], lira)
        self.assertNotEqual(keys('--attacker_mode', 'online_yoqo', '--attacker_yoqo_alpha', '3')['attacker'],
                            keys('--attacker_mode', 'online_yoqo')['attacker'])


class QuietLogger:
    """Swallows TrainManager's messages."""
    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def train(folder, epochs, retrain=False, reuse_only=False):
    """Train a linear model for the given epochs in folder; return the epochs run and the trained weights."""
    configs = TrainConfigs(optimizer_config=OptimizerConfigs(name='sgd', lr=0.1),
                           scheduler_config=SchedulerConfigs(name='const', epochs=epochs), batch_size=8,
                           device='cpu', seed=0, retrain=retrain, reuse_only=reuse_only,
                           ckpts_folder=Path(folder) / 'ckpts', resume_ckpts_folder=Path(folder) / 'resume')
    generator = torch.Generator().manual_seed(0)
    data = [IndexedDataset(TensorDataset(torch.randn(16, 4, generator=generator), torch.randint(0, 3, (16,),
                                                                                              generator=generator)))
            for _ in range(2)]
    model = torch.nn.Linear(4, 3)
    model.name = 'linear'
    manager = TrainManager(train_configs=configs, name='model', logger=QuietLogger())
    manager.initialize_train(dataset=MultiDatasets(data, ids=['train', 'val']), model=model, configs=configs)
    with patch.object(TrainManager, 'train_executions', autospec=True,
                      side_effect=TrainManager.train_executions) as executions:
        last = manager.train(return_best_model=False, return_last_model=True)
    return executions.call_count, [p.detach().clone() for p in last.parameters()]


class ReuseTests(unittest.TestCase):
    def test_a_finished_training_is_reused(self):
        with tempfile.TemporaryDirectory() as folder:
            epochs, weights = train(folder, epochs=2)
            self.assertEqual(epochs, 2)
            epochs, reused = train(folder, epochs=2)
            self.assertEqual(epochs, 0)
            for p, q in zip(weights, reused):
                self.assertTrue(torch.equal(p, q))

    def test_retrain_trains_a_finished_training_again(self):
        with tempfile.TemporaryDirectory() as folder:
            train(folder, epochs=2)
            self.assertEqual(train(folder, epochs=2, retrain=True)[0], 2)

    def test_an_interrupted_training_continues_unless_retrained(self):
        # A training of one epoch out of three, as if it had stopped there.
        with tempfile.TemporaryDirectory() as folder:
            train(folder, epochs=1)
            self.assertEqual(train(folder, epochs=3)[0], 2)
        with tempfile.TemporaryDirectory() as folder:
            train(folder, epochs=1)
            self.assertEqual(train(folder, epochs=3, retrain=True)[0], 3)

    def test_reuse_only_loads_a_finished_training_and_refuses_anything_else(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                train(folder, epochs=2, reuse_only=True)
            train(folder, epochs=1)
            with self.assertRaises(FileNotFoundError):
                train(folder, epochs=2, reuse_only=True)
            train(folder, epochs=2)
            self.assertEqual(train(folder, epochs=2, reuse_only=True)[0], 0)


class AttackOnlyTests(unittest.TestCase):
    def test_attack_defender_refuses_to_retrain_the_defender(self):
        for retrain in ('defender', 'all'):
            with self.subTest(retrain=retrain), patch.object(sys, 'argv', ['attack_defender.py', '--retrain', retrain]):
                with self.assertRaises(SystemExit):
                    run.main(attack_only=True)


class TimingTests(unittest.TestCase):
    def test_a_stage_counts_reused_trainings_as_trained_from_scratch(self):
        # A stage of 3 s that reused a training of 100 s and trained another for 2 s.
        with patch.object(TrainManager, 'training_seconds', 10.0 + 102.0), \
                patch.object(TrainManager, 'spent_seconds', 5.0 + 2.0):
            self.assertAlmostEqual(run.from_scratch_seconds(3.0, training_before=10.0, spent_before=5.0), 103.0)

    def test_a_reused_training_adds_its_whole_time_and_spends_none(self):
        with tempfile.TemporaryDirectory() as folder:
            training, spent = TrainManager.training_seconds, TrainManager.spent_seconds
            train(folder, epochs=2)
            first = TrainManager.training_seconds - training
            training, spent = TrainManager.training_seconds, TrainManager.spent_seconds
            train(folder, epochs=2)
            self.assertAlmostEqual(TrainManager.training_seconds - training, first, delta=0.05)
            self.assertLess(TrainManager.spent_seconds - spent, 0.05)


if __name__ == '__main__':
    unittest.main()
