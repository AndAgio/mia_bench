import json
import os
import resource
import sys
import time
from dataclasses import asdict
from pathlib import PosixPath
import torch
from torch.utils.data import DataLoader
from src.utils.settings import gather_settings, setup_configs_and_folder_from_settings
from src.utils.configs import (get_hash_from_settings, generate_configs_from_settings, run_key_settings, run_key,
                               comparison_settings)
from src.utils.variables import SHARED_CODE_VERSION
# from mia.defenses.vanilla import Victim
from src.mia.defenses import get_defender_class
from src.mia.attacks import get_attacker_class
from src.trainer.train_manager import TrainManager
from src.utils.locks import FileLock
from src.utils.devices import resolve_device


def evaluate_model_performance(model, dataset, device, batch_size: int) -> dict:
    """Evaluate accuracy/loss for the final, possibly post-hoc defended, model."""
    device = resolve_device(device)
    model = model.to(device)
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    with torch.no_grad():
        for inputs, targets, _, _ in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            outputs = model(inputs.to(device))
            if isinstance(outputs, (tuple, list)):
                outputs = outputs[0]
            predictions = torch.argmax(outputs, dim=1).cpu()
            correct += int((predictions == targets).sum().item())
            total += int(targets.numel())
            outputs_cpu = outputs.detach().cpu()
            if (torch.all(outputs_cpu >= 0)
                    and torch.allclose(outputs_cpu.sum(dim=1), torch.ones(outputs_cpu.shape[0]),
                                       atol=1e-4, rtol=1e-4)):
                probabilities = outputs_cpu.clamp_min(1e-12)
                loss_sum += float(-torch.log(probabilities[torch.arange(len(targets)), targets]).sum())
            else:
                loss_sum += float(torch.nn.functional.cross_entropy(
                    outputs_cpu, targets, reduction='sum'))
    return {
        'accuracy': correct / total if total else 0.0,
        'loss': loss_sum / total if total else 0.0,
        'n_samples': total,
    }


class TargetQueryCounter:
    """Counts the samples sent to the target model through forward or feature, inside a with block."""

    def __init__(self, model: torch.nn.Module):
        """Prepare to count the queries to the model."""
        self.model = model
        self.count = 0
        # Calls in progress: a call made inside another one, e.g. a forward calling feature, is not a new query.
        self.depth = 0
        self.hooks = []

    def __enter__(self):
        """Hook forward, and wrap feature if the model has one: NeuralMIA's feat mode queries it directly."""
        self.hooks = [self.model.register_forward_pre_hook(lambda _module, inputs: self.start_call(inputs)),
                      self.model.register_forward_hook(lambda _module, _inputs, _outputs: self.end_call(),
                                                       always_call=True)]
        if hasattr(self.model, 'feature'):
            feature = self.model.feature

            def counted_feature(inputs, *args, **kwargs):
                self.start_call((inputs,))
                try:
                    return feature(inputs, *args, **kwargs)
                finally:
                    self.end_call()
            # The instance attribute shadows the class's method until __exit__ deletes it.
            self.model.feature = counted_feature
        return self

    def __exit__(self, *exc_info):
        """Remove the hooks and the wrapper."""
        for hook in self.hooks:
            hook.remove()
        if 'feature' in vars(self.model):
            del self.model.feature

    def start_call(self, inputs):
        """Count the batch of a call, unless the call is made inside another one."""
        if self.depth == 0:
            if inputs and hasattr(inputs[0], 'shape') and len(inputs[0].shape) > 0:
                self.count += int(inputs[0].shape[0])
            else:
                self.count += 1
        self.depth += 1

    def end_call(self):
        """Mark the end of a call."""
        self.depth -= 1


def check_pairing(settings, defender, attacker_class, attacker_configs):
    """Note in the log when the attack reads internal features that the defense leaves undefended.

    The pairing still runs: its result is the undefended model's features' leakage, which readers may want to know.
    """
    if defender.inference_only and attacker_class.reads_features(attacker_configs):
        defender.logger.print_it(f"Pairing [NOTE]: attack '{settings.attacker_mode}' reads the model's internal features, "
                                 f"which defense '{settings.defender_mode}' does not defend: it acts only at inference. "
                                 "The result measures the undefended model's features.")


def process_peak_memory_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024 * 1024 if sys.platform == 'darwin' else 1024
    return float(peak / divisor)


def aggregation_train_configuration(config) -> dict:
    """Keep result-affecting training settings while excluding seed/path/runtime state."""
    raw = asdict(config)
    for field in ('seed', 'device', 'retrain', 'reuse_only',
                  'ckpts_folder', 'resume_ckpts_folder'):
        raw.pop(field, None)

    def normalize(value):
        if isinstance(value, dict):
            return {key: normalize(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [normalize(item) for item in value]
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return getattr(value, '__name__', str(value))
    return normalize(raw)


def from_scratch_seconds(wall_seconds: float, training_before: float, spent_before: float) -> float:
    """Return a stage's time as if it had trained its models from scratch.

    The stage took wall_seconds; TrainManager's accumulators held training_before and spent_before when it started.
    A reused or continued training adds its whole time, the epochs of earlier runs included, in place of the time
    this process spent on it.
    """
    training = TrainManager.training_seconds - training_before
    spent = TrainManager.spent_seconds - spent_before
    return wall_seconds - spent + training


def main(attack_only: bool = False):
    """Train (or reuse) the defender, defend it, attack it and write the results.

    With attack_only, as attack_defender.py runs it, the defender's trained model must exist already: the run raises
    rather than train it.
    """
    settings = gather_settings()
    if attack_only and settings.retrain in ('defender', 'all'):
        raise SystemExit(f'--retrain {settings.retrain} trains the defender again, which attack_defender.py never '
                         f'does: use run.py, or --retrain attacker.')
    experiment_configs, exp_out_folder = setup_configs_and_folder_from_settings(settings)
    if attack_only:
        experiment_configs.defender.train.reuse_only = True
    # One run of an experiment at a time: another would write the same logs and results.
    lock = FileLock(os.path.join(exp_out_folder, 'experiment.lock'))
    if not lock.try_acquire():
        raise SystemExit(f'Another run ({lock.holder()}) is running this experiment, in {exp_out_folder}: this one '
                         f'stops. Its results will be there when it ends.')
    try:
        run_experiment(settings, experiment_configs, exp_out_folder)
    finally:
        lock.release()


def run_experiment(settings, experiment_configs, exp_out_folder):
    """Train or reuse the defender, defend it, attack it, and write the results to the experiment's folder."""
    # What a result must share with another for summarize_results.py --aggregate to average them: all but the seed.
    comparison = comparison_settings(run_key_settings(settings, experiment_configs)['experiment'])
    defender_class = get_defender_class(settings.defender_mode)
    defender = defender_class(defender_configs=experiment_configs.defender)
    attacker_class = get_attacker_class(settings.attacker_mode)
    check_pairing(settings, defender, attacker_class, experiment_configs.attacker)
    # Times count every model as trained from scratch, so that a reused training does not make a run look fast.
    defender_train_start = time.perf_counter()
    training_before, spent_before = TrainManager.training_seconds, TrainManager.spent_seconds
    trained_defender_model, defender_stats = defender.train_model(train_configs=experiment_configs.defender.train, return_stats=True)
    defender_training_seconds = from_scratch_seconds(time.perf_counter() - defender_train_start,
                                                     training_before, spent_before)
    defense_start = time.perf_counter()
    defender.defend_model(device=experiment_configs.defender.train.device)
    defense_application_seconds = time.perf_counter() - defense_start
    defender_model = defender.get_defended_model()
    # defender_model, defender_stats = defender.optimize(train_configs=experiment_configs.defender.train, return_stats=True)

    # victim = Victim(victim_configs=experiment_configs.victim)
    # victim_model, victim_stats = victim.train_model(train_configs=experiment_configs.victim.train, return_stats=True)

    attacker = attacker_class(defender_model=defender_model,
                            attacker_configs=experiment_configs.attacker)
    attack_optimization_start = time.perf_counter()
    training_before, spent_before = TrainManager.training_seconds, TrainManager.spent_seconds
    # The queries an attack sends while it prepares, e.g. Transfer and DH labelling their data with the target, or
    # Quantile learning from the target's scores. They are sent again in every run, even with reused models.
    with TargetQueryCounter(defender_model) as setup_query_counter:
        attacker.optimize(train_config=experiment_configs.attacker.train)
    attack_optimization_seconds = from_scratch_seconds(time.perf_counter() - attack_optimization_start,
                                                       training_before, spent_before)

    # Compute class/correctness slices outside the query counter: this is evaluation,
    # not part of the attack's target-model query budget.
    attacker.prepare_audit_analysis(device=experiment_configs.attacker.train.device)
    attack_evaluation_start = time.perf_counter()
    # Scored only when a decision rule calibrates a threshold, and first: OSLO calibrates its attack, not only a
    # threshold, before it queries the auditing samples. Its queries are counted apart.
    with TargetQueryCounter(defender_model) as calibration_query_counter:
        attacker.score_calibration(device=experiment_configs.attacker.train.device)
    with TargetQueryCounter(defender_model) as query_counter:
        attacker.score_auditing(device=experiment_configs.attacker.train.device)
    # The last stage: the decision rules turn the scores into decisions, without querying the target.
    attacker.evaluate()
    attack_evaluation_seconds = time.perf_counter() - attack_evaluation_start
    # The queries an attack sends only to draw its ROC (OSLO's at the tau no rule decides with) are counted apart.
    target_query_count = query_counter.count - attacker.curve_queries

    best_auc_params, best_auc = attacker.get_best_result('auc', mode='max')
    # TODO: Refactor stats tracking to make it easier to get victim training stats.
    # Issue URL: https://github.com/AndAgio/mia_bench/issues/20
    # assignees: AndAgio
    best_epoch, best_acc = defender_stats.get_best()
    print(f"Defender stats: best {defender_stats.stage_to_track_best} accuracy = {best_acc}")
    print('Best AUC was obtained for parameters: {} and was {}'.format(best_auc_params, best_auc))
    train_performance = evaluate_model_performance(
        model=defender_model,
        dataset=defender.get_dataset().get('train'),
        device=experiment_configs.defender.train.device,
        batch_size=experiment_configs.defender.train.batch_size,
    )
    test_performance = evaluate_model_performance(
        model=defender_model,
        dataset=defender.get_dataset().get('test'),
        device=experiment_configs.defender.train.device,
        batch_size=experiment_configs.defender.train.batch_size,
    )
    n_audit_samples = len(attacker.audit_manager.get_all_ids())
    shadow_manager = getattr(attacker, 'shadow_manager', None)
    shadow_model_count = (shadow_manager.get_n_models()
                          if shadow_manager is not None
                          and getattr(shadow_manager, 'shadow_models', None) is not None else 0)
    shadow_samples_per_dataset = (
        int(shadow_manager.shadow_data.n_samples_per_dataset)
        if shadow_manager is not None and getattr(shadow_manager, 'shadow_data', None) is not None
        else None
    )
    attack_configs = experiment_configs.attacker.attack
    configured_queries = getattr(attack_configs, 'n_queries', None)
    if configured_queries is None and hasattr(attack_configs, 'boundary'):
        configured_queries = attack_configs.boundary.n_queries
    if getattr(attack_configs, 'strategy', None) == 'robust':
        reference_population_size = int(attack_configs.random_pop_size)
    elif getattr(attack_configs, 'strategy', None) == 'attack_p':
        reference_population_size = shadow_samples_per_dataset
    else:
        reference_population_size = None
    device = resolve_device(experiment_configs.attacker.train.device)
    cuda_peak_memory_mb = (float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
                           if device.type == 'cuda' else None)
    # (epsilon, delta) of defenses with a formal guarantee (DP-SGD), None for the others.
    privacy_budget = defender.get_privacy_budget() or {}
    attacker.add_run_metrics(
        attacker_mode=settings.attacker_mode,
        defender_mode=settings.defender_mode,
        defender_model_name=experiment_configs.defender.model.model_name,
        attacker_model_name=experiment_configs.attacker.model.model_name,
        defense_version=defender_class.version,
        attack_version=attacker_class.version,
        shared_code_version=SHARED_CODE_VERSION,
        synthetic_seed=comparison['defender']['data'].get('synthetic', {}).get('seed'),
        comparison_key=run_key(comparison),
        comparison_settings=comparison,
        attacker_configuration=asdict(experiment_configs.attacker.attack),
        defense_configuration=asdict(experiment_configs.defender.defense),
        privacy_epsilon=privacy_budget.get('epsilon'),
        privacy_delta=privacy_budget.get('delta'),
        defender_training_configuration=aggregation_train_configuration(
            experiment_configs.defender.train),
        attacker_training_configuration=aggregation_train_configuration(
            experiment_configs.attacker.train),
        dataset_name=experiment_configs.defender.dataset.base.name,
        defender_split=float(experiment_configs.defender.dataset.base.def_split),
        attacker_split=float(experiment_configs.defender.dataset.base.att_split),
        audit_in_percentage=float(experiment_configs.attacker.dataset.auditing.in_perc),
        configured_audit_samples=int(experiment_configs.attacker.dataset.auditing.n_auditing_samples),
        configured_shadow_datasets=int(experiment_configs.attacker.dataset.shadow.n_shadow_datasets),
        # The number held out: a share of the attacker's data (--n_calibration_samples below 1) becomes one.
        configured_calibration_samples=(len(attacker.calibration_manager.get_ids())
                                        if getattr(attacker, 'calibration_manager', None) is not None
                                        else int(experiment_configs.attacker.evaluation.n_calibration_samples)),
        seed=int(experiment_configs.defender.dataset.base.seed),
        model_accuracy=float(test_performance['accuracy']),
        model_accuracy_split='test',
        model_train_accuracy=float(train_performance['accuracy']),
        model_test_accuracy=float(test_performance['accuracy']),
        model_train_loss=float(train_performance['loss']),
        model_test_loss=float(test_performance['loss']),
        accuracy_generalization_gap=float(train_performance['accuracy'] - test_performance['accuracy']),
        loss_generalization_gap=float(test_performance['loss'] - train_performance['loss']),
        training_best_metric=float(best_acc),
        training_best_metric_name=defender_stats.metric_to_track_best,
        training_best_stage=defender_stats.stage_to_track_best,
        training_best_epoch=int(best_epoch),
        defender_training_seconds=float(defender_training_seconds),
        defense_application_seconds=float(defense_application_seconds),
        attack_optimization_seconds=float(attack_optimization_seconds),
        attack_evaluation_seconds=float(attack_evaluation_seconds),
        target_model_queries_total=int(target_query_count),
        target_model_queries_calibration=int(calibration_query_counter.count),
        target_model_queries_setup=int(setup_query_counter.count),
        target_model_queries_curve=int(attacker.curve_queries),
        target_model_queries_mean_per_audit_sample=float(target_query_count / n_audit_samples),
        audit_samples_per_evaluation_second=float(n_audit_samples / attack_evaluation_seconds),
        configured_max_queries_per_sample=(int(configured_queries)
                                           if configured_queries is not None else None),
        shadow_model_count=int(shadow_model_count),
        shadow_samples_per_dataset=shadow_samples_per_dataset,
        reference_population_size=reference_population_size,
        process_peak_memory_mb=process_peak_memory_mb(),
        cuda_peak_memory_mb=cuda_peak_memory_mb,
    )
    # print(attacker.summarize_results())

    exp_results_folder = exp_out_folder/'results'
    os.makedirs(exp_results_folder, exist_ok=True)
    attacker.save_results_to_json(os.path.join(exp_results_folder, 'results.json'))
    print(f"Results written to {exp_results_folder} (summary.csv, summary.json, membership_predictions.jsonl, results.json)")


if __name__ == '__main__':
    main()
