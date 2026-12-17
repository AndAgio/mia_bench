from typing import List, NamedTuple, Optional, Sequence, Tuple, Union
import pathlib
import torch
import numpy as np
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from src.data import get_defender_datas, get_attacker_datas
from src.mia.helpers.auditing_data_manager import AuditingDatasetManager
from src.mia.helpers.calibration_data_manager import CalibrationDatasetManager
from src.mia.helpers.decision_rules import decide
from src.mia.helpers.results_manager import ResultManager
from src.utils.configs import AttackerConfigs
from src.utils.log import Loggable, get_logger_from_configs
from src.utils.variables import (RELIABLE_TPR_FALSE_POSITIVES, RESULT_RANGE_PERCENTILES, RESULT_RANGE_RESAMPLES,
                                 RESULT_RANGE_SEED)

# The false-positive rates at which each result records the attack's TPR.
FPR_LEVELS = (0.001, 0.01, 0.1)


class MembershipScores(NamedTuple):
    """An attack's scores on a dataset, larger for likelier members, with its own decisions if it has a rule."""
    scores: np.ndarray
    decisions: Optional[np.ndarray] = None
    # The attack setting the scores come from, e.g. RobustMIA's alpha; None for attacks with a single setting.
    params: Optional[dict] = None


class OperatingPoints(NamedTuple):
    """The decisions, 0 or 1, of several runs of an attack that differ only in one setting, such as OSLO's tau: one
    row per run, one column per auditing sample. Each run is one point of the attack's ROC."""
    decisions: np.ndarray
    # The setting of each run, recorded as the point's threshold.
    settings: Sequence[float]


def operating_point_roc(labels: np.ndarray,
                        points: OperatingPoints) -> Tuple[np.ndarray, np.ndarray, List[Optional[float]]]:
    """Return the ROC that joins the runs' points with straight lines, as roc_curve does: the false- and true-positive
    rates in increasing order, and each point's setting.

    The curve starts at (0, 0) and ends at (1, 1), whose settings are None. A run with a higher false-positive rate
    and no higher true-positive rate than another is never worth choosing, so its point is left out. Any point on a
    line between two runs' points is reached by choosing one of the two runs at random for each sample.
    """
    labels = np.asarray(labels).astype(bool)
    decisions = np.asarray(points.decisions).astype(bool)
    candidates = [(float(row[~labels].mean()), float(row[labels].mean()), float(setting))
                  for row, setting in zip(decisions, points.settings)]
    # Lowest false-positive rate first, and the highest true-positive rate first among equal ones.
    kept = [(0.0, 0.0, None)]
    for fpr, tpr, setting in sorted(candidates, key=lambda point: (point[0], -point[1])):
        if tpr > kept[-1][1] and fpr < 1.0:
            kept.append((fpr, tpr, setting))
    kept.append((1.0, 1.0, None))
    fpr, tpr, settings = zip(*kept)
    return np.asarray(fpr), np.asarray(tpr), list(settings)


def lowest_fpr(labels: np.ndarray, scores: np.ndarray,
               points: Optional[OperatingPoints] = None) -> Optional[float]:
    """Return the lowest false-positive rate at which the attack flags any sample: that of the samples tied at the
    highest score or, with runs, that of the run flagging the fewest non-members among the runs that flag a sample.

    None when there are no non-members, or when no run flags a sample. Below this rate, the attack's ROC is the line
    from (0, 0) to its first point, reached only by flagging the samples of that point at random, so the TPR there is
    recorded as unreachable (tpr_at_fpr).
    """
    labels = np.asarray(labels).astype(bool)
    if labels.all():
        return None
    if points is None:
        scores = np.asarray(scores)
        return float(np.mean(scores[~labels] >= np.max(scores)))
    decisions = np.asarray(points.decisions).astype(bool)
    flagging = decisions[decisions.any(axis=1)]
    return float(flagging[:, ~labels].mean(axis=1).min()) if len(flagging) else None


def tpr_at_fpr(fpr: np.ndarray, tpr: np.ndarray, level: float, lowest: Optional[float]) -> Optional[float]:
    """Return the highest true-positive rate on the ROC at a false-positive rate of at most the level, or None when
    the attack's lowest false-positive rate is above the level, as for YOQO's decisions (lowest_fpr)."""
    if lowest is not None and lowest > level * (1 + 1e-9):
        return None
    return float(np.max(tpr[fpr <= level])) if np.any(fpr <= level) else 0.0


def reliable_tpr(n_non_members: int, level: float) -> bool:
    """Return whether a false-positive rate allows enough false positives among the non-members for the TPR there to
    be read as more than a rough indication (RELIABLE_TPR_FALSE_POSITIVES)."""
    return n_non_members * level >= RELIABLE_TPR_FALSE_POSITIVES * (1 - 1e-9)


def metric_ranges(labels: np.ndarray, scores: np.ndarray, decisions: np.ndarray,
                  points: Optional[OperatingPoints] = None) -> dict:
    """Return the 90% range of the AUC, of the TPR at each false-positive rate and of the decisions' recall and
    specificity, keyed like the results with _low and _high, e.g. auc_low and auc_high.

    Each resample draws as many members as were audited from the audited members, and as many non-members from the
    audited non-members, with repeats (a stratified bootstrap), and recomputes the metrics from the same scores or
    runs. The range covers the luck of which samples were audited, not the attacker's training or its calibration
    samples. A resample whose lowest false-positive rate is above a level counts a TPR of 0 there. The ranges are None
    without both members and non-members.
    """
    labels = np.asarray(labels).astype(bool)
    names = ['auc', *(f'tpr_at_fpr_{level}' for level in FPR_LEVELS), 'recall', 'specificity']
    members, non_members = np.flatnonzero(labels), np.flatnonzero(~labels)
    if not len(members) or not len(non_members):
        return {f'{name}_{side}': None for name in names for side in ('low', 'high')}
    scores, decisions = np.asarray(scores), np.asarray(decisions)
    runs = None if points is None else np.asarray(points.decisions)
    rng = np.random.default_rng(RESULT_RANGE_SEED)
    drawn_members = members[rng.integers(len(members), size=(RESULT_RANGE_RESAMPLES, len(members)))]
    drawn_non_members = non_members[rng.integers(len(non_members), size=(RESULT_RANGE_RESAMPLES, len(non_members)))]
    drawn_labels = np.r_[np.ones(len(members), dtype=bool), np.zeros(len(non_members), dtype=bool)]
    values = {name: [] for name in names}
    for resample_members, resample_non_members in zip(drawn_members, drawn_non_members):
        drawn = np.r_[resample_members, resample_non_members]
        if points is None:
            fpr, tpr, _ = roc_curve(drawn_labels, scores[drawn], drop_intermediate=False)
        else:
            fpr, tpr, _ = operating_point_roc(drawn_labels, OperatingPoints(runs[:, drawn], points.settings))
        values['auc'].append(auc(fpr, tpr))
        for level in FPR_LEVELS:
            values[f'tpr_at_fpr_{level}'].append(tpr_at_fpr(fpr, tpr, level, None))
        values['recall'].append(decisions[resample_members].mean())
        values['specificity'].append(1 - decisions[resample_non_members].mean())
    low, high = RESULT_RANGE_PERCENTILES
    return {f'{name}_{side}': float(np.percentile(values[name], percentile))
            for name in names for side, percentile in (('low', low), ('high', high))}


# TODO: Let each attack adapt its queries to the defender's training augmentations, to test how far it gains from them.
# Issue URL: https://github.com/AndAgio/mia_bench/issues/54
# For example, LiRA's authors also query the mirror of each image and average the test over both queries, which helps
# when the target trained with flips. Related to issue #48, shadow models trained with augmentation.
class BaseMIA(Loggable):
    """Base class of the attacks: samples the auditing set, attacks the defended model and records the results."""
    requires_auxiliary_data = True
    # Whether score() returns decisions of the attack's own; the attack decision rule calibrates the others.
    has_own_decisions = True
    # Whether each score is the attack's decision, 0 or 1. No threshold on such scores reaches a set false-positive
    # rate, so the calibrated rule keeps the attack's decisions, and needs no calibration samples for it.
    binary_scores = False
    version = 1
    """Version of the attack's code, part of its run keys. Raise it in the attack's class when a change alters the
    models it trains or the scores it computes, so that no run reuses a model from before the change."""
    trains_on_target_answers = False
    """Whether the models the attack trains learn from the target's answers, its labels or its scores. They then fit
    one target and one defense, so the attacker's run key includes the target's and the defense's settings."""

    @staticmethod
    def reads_features(attacker_configs: AttackerConfigs) -> bool:
        """Return whether the attack reads the target model's internal features, not only its outputs."""
        return False

    def __init__(self, defender_model: torch.nn.Module, attacker_configs: AttackerConfigs):
        """Load the defender's data, and the attacker's when the attack needs it, then sample the auditing set."""
        logger = get_logger_from_configs(attacker_configs.log)
        super().__init__(logger=logger)
        self.logger.print_it('Setting up and MIA attacker. First thing to do is sampling the auditing dataset...')
        self.defender_model = defender_model

        self.base_dataset_configs = attacker_configs.dataset.base
        self.audit_configs = attacker_configs.dataset.auditing
        self.shadow_configs = attacker_configs.dataset.shadow
        self.model_configs = attacker_configs.model
        self.attack_configs = attacker_configs.attack
        self.evaluation_configs = attacker_configs.evaluation
        self.attacker_hash = attacker_configs.hash
        # The attacker's folder, where the shadow datasets are stored for the runs with the same run key.
        self.attacker_folder = attacker_configs.folder
        self.seed = self.base_dataset_configs.seed

        self.defender_datasets = get_defender_datas(dataset=self.base_dataset_configs.name,
                                datasets_folder=self.base_dataset_configs.data_folder,
                                def_split=self.base_dataset_configs.def_split,
                                att_split=self.base_dataset_configs.att_split,
                                seed=self.seed,
                                logger=self.logger,
                                generation_seed=self.base_dataset_configs.generation_seed)
        self.attacker_data_distribution = None
        if self.requires_auxiliary_data or self.needs_calibration():
            self.attacker_data_distribution = get_attacker_datas(dataset=self.base_dataset_configs.name,
                                                            datasets_folder=self.base_dataset_configs.data_folder,
                                                            def_split=self.base_dataset_configs.def_split,
                                                            att_split=self.base_dataset_configs.att_split,
                                                            seed=self.seed,
                                                            logger=self.logger,
                                                            generation_seed=self.base_dataset_configs.generation_seed)
        self.audit_manager = AuditingDatasetManager(defender_datasets=self.defender_datasets,
                                                    configs=self.audit_configs,
                                                    logger=logger)
        # Held out whenever the attacker's data is loaded, so that the shadow datasets do not depend on the rule.
        self.calibration_manager = None
        if self.attacker_data_distribution is not None and self.evaluation_configs.n_calibration_samples > 0:
            self.calibration_manager = CalibrationDatasetManager(
                attacker_datasets=self.attacker_data_distribution,
                n_samples=self.evaluation_configs.n_calibration_samples,
                seed=self.evaluation_configs.seed,
                logger=logger)
        if self.needs_calibration() and self.calibration_manager is None:
            raise ValueError(f'The decision rules {self.evaluation_configs.decision_rules} calibrate this attack\'s '
                             f'threshold, which needs --n_calibration_samples above 0.')
        self.audit_scores = None
        self.calibration_scores = None
        # Target queries sent while scoring the auditing samples only to draw the attack's ROC, not to decide: OSLO's
        # and YOQO's queries at the tau, alpha or gamma their decision rules do not use. run.py counts them apart from
        # the decisions' queries.
        self.curve_queries = 0
        self.results_manager = ResultManager()

        # self.defender_dataset = defender_dataset
        # self.seed = attacker_configs.audit.seed
        # self.audit_manager = AuditingDatasetManager(original_datasets=defender_dataset,
        #                                             configs=attacker_configs.audit,
        #                                             logger=logger)
        # self.results_manager = ResultManager()
        # self.audit_configs=attacker_configs.audit
        # self.shadow_configs=attacker_configs.shadow

    def optimize(self):
        """Prepare the attack, e.g. train shadow models or calibrate a threshold. Implemented by each attack."""
        raise NotImplementedError('MIA should implement the method to optimize it!')
    
    def score(self, dataset, device: Union[torch.device, str] = 'cpu') -> List[MembershipScores]:
        """Score each sample of the dataset, in its order. Implemented by each attack, without membership labels.

        The dataset is the auditing set or the calibration set. Attacks with several settings return one entry each.
        """
        raise NotImplementedError('MIA should implement the method to score samples!')

    def needs_calibration(self) -> bool:
        """Return whether a decision rule calibrates a threshold on the calibration samples."""
        rules = self.evaluation_configs.decision_rules
        return (('calibrated' in rules and not self.binary_scores)
                or ('attack' in rules and not self.has_own_decisions))

    def measure_effectiveness(self, device: Union[torch.device, str] = 'cpu'):
        """Score the calibration samples if a decision rule needs them, then the auditing samples, and evaluate.

        The calibration samples come first, as in run.py: OSLO sets its attack on them before the auditing samples.
        """
        self.score_calibration(device=device)
        self.score_auditing(device=device)
        return self.evaluate()

    def score_auditing(self, device: Union[torch.device, str] = 'cpu'):
        """Score the auditing samples."""
        self.audit_scores = self.score(self.audit_manager.get(labels='original'), device=device)

    def score_calibration(self, device: Union[torch.device, str] = 'cpu'):
        """Score the calibration samples when a decision rule needs them: they query the target model too."""
        if self.needs_calibration():
            self.logger.print_it(f'Scoring the {len(self.calibration_manager.get())} calibration samples...')
            self.calibration_scores = self.score(self.calibration_manager.get(), device=device)

    def evaluate(self):
        """Make the decisions under each decision rule and record the results: the experiment's last stage."""
        assert self.audit_scores is not None, 'Score the auditing samples before evaluating them.'
        labels = self.audit_manager.get_membership_labels()
        fpr = self.evaluation_configs.calibration_fpr
        results = []
        for rule in self.evaluation_configs.decision_rules:
            for index, output in enumerate(self.audit_scores):
                calibration = None
                if self.calibration_scores is not None:
                    assert self.calibration_scores[index].params == output.params
                    calibration = self.calibration_scores[index].scores
                # Scores of 0 or 1 are the attack's decisions, which the calibrated rule then keeps.
                applied = 'attack' if rule == 'calibrated' and self.binary_scores else rule
                decisions, source, threshold = decide(applied, output.scores, output.decisions, calibration, fpr,
                                                      labels)
                params = {**(output.params or {}), 'decision_rule': rule}
                metrics = self.compute_stats(output.scores, decisions=decisions, params=params,
                                             decision_source=source, decision_threshold=threshold)
                if source == 'calibrated':
                    self.results_manager.set_result(params, 'calibration_fpr', float(fpr))
                results.append(metrics)
        return results

    def compute_stats(self, scores: np.array, decisions: np.array = None, params: dict = None,
                      decision_source: str = 'attack', decision_threshold: float = None,
                      operating_points: Optional[OperatingPoints] = None):
        """Compute aggregate and per-sample MIA results.

        ``scores`` must be ordered like the auditing dataset and larger scores must
        indicate stronger membership evidence. ``decisions`` come from the decision rule,
        whose name and threshold (None for the attack's own decisions) are recorded.
        ``operating_points``, the decisions of several runs of the attack, give the ROC instead of the scores, and so
        the AUC, the TPR at fixed FPRs and the membership advantage, overall and per group (operating_point_roc).
        A TPR at an FPR below the attack's lowest one is None (lowest_fpr), and the main metrics get a 90% range
        (metric_ranges).
        """
        if decisions is None:
            raise ValueError('compute_stats needs membership decisions: evaluate() makes them with the decision rule.')
        params = {} if params is None else params
        audit_data = self.audit_manager.get(labels='mia')
        self.reset_logger()
        audit_labels = np.asarray([int(label) for _, label, _, _ in audit_data], dtype=np.int64)
        audit_ids = [int(sample_id) for _, _, sample_id, _ in audit_data]
        scores = np.asarray(scores).reshape(-1)
        assert scores.shape == audit_labels.shape, f"Unexpected shape for scores: {scores.shape}, expected {audit_labels.shape}"
        assert len(audit_ids) == len(scores)

        if not hasattr(self, 'audit_class_labels') or not hasattr(self, 'audit_model_correctness'):
            self.prepare_audit_analysis()
        class_labels = np.asarray(self.audit_class_labels, dtype=np.int64)
        model_correctness = np.asarray(self.audit_model_correctness, dtype=bool)
        assert class_labels.shape == audit_labels.shape
        assert model_correctness.shape == audit_labels.shape

        def curve(mask: Optional[np.ndarray] = None):
            """Return the ROC of the samples in the mask, or of all of them: from the scores, or from the runs."""
            mask = np.ones(len(audit_labels), dtype=bool) if mask is None else mask
            if operating_points is None:
                # Every threshold: by default, roc_curve drops the points on a straight line between two others, and
                # the TPR at a fixed FPR, the highest among the points within it, could miss a dropped one.
                return roc_curve(audit_labels[mask], scores[mask], drop_intermediate=False)
            runs = OperatingPoints(np.asarray(operating_points.decisions)[:, mask], operating_points.settings)
            return operating_point_roc(audit_labels[mask], runs)

        def floor(mask: Optional[np.ndarray] = None) -> Optional[float]:
            """Return the lowest false-positive rate of the samples in the mask, or of all of them (lowest_fpr)."""
            mask = np.ones(len(audit_labels), dtype=bool) if mask is None else mask
            runs = (None if operating_points is None
                    else OperatingPoints(np.asarray(operating_points.decisions)[:, mask], operating_points.settings))
            return lowest_fpr(audit_labels[mask], scores[mask], runs)

        fpr, tpr, thresholds = curve()
        auc_score = auc(fpr, tpr)
        lowest = floor()
        decisions = np.asarray(decisions).reshape(-1)
        assert decisions.shape == audit_labels.shape, f"Unexpected shape for decisions: {decisions.shape}, expected {audit_labels.shape}"
        if not np.all(np.isin(decisions, [0, 1])):
            raise ValueError('Membership decisions must contain only 0 (non-member) and 1 (member).')
        decisions = decisions.astype(np.int64)

        correct = decisions == audit_labels
        tp_mask = (decisions == 1) & (audit_labels == 1)
        tn_mask = (decisions == 0) & (audit_labels == 0)
        fp_mask = (decisions == 1) & (audit_labels == 0)
        fn_mask = (decisions == 0) & (audit_labels == 1)
        tp, tn, fp, fn = (int(mask.sum()) for mask in (tp_mask, tn_mask, fp_mask, fn_mask))

        def safe_div(numerator, denominator):
            return float(numerator / denominator) if denominator else 0.0

        attack_accuracy = float(correct.mean()) if len(correct) else 0.0
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        specificity = safe_div(tn, tn + fp)
        f1 = safe_div(2 * precision * recall, precision + recall)
        tpr_at = {str(level): tpr_at_fpr(fpr, tpr, level, lowest) for level in FPR_LEVELS}
        # What the attack finds at its strictest, where the TPRs at lower FPRs are unset.
        tpr_at_lowest = None if lowest is None else tpr_at_fpr(fpr, tpr, lowest * (1 + 1e-9), None)
        n_non_members = int((audit_labels == 0).sum())
        reliable = {str(level): reliable_tpr(n_non_members, level) for level in FPR_LEVELS}
        ranges = metric_ranges(audit_labels, scores, decisions, operating_points)
        # No range around a TPR that the attack does not reach.
        ranges.update({f'tpr_at_fpr_{level}_{side}': None for level, value in tpr_at.items() if value is None
                       for side in ('low', 'high')})
        per_sample = [
            {
                'dataset_id': sample_id,
                'membership_label': int(label),
                'membership': 'member' if label else 'non_member',
                'score': float(score),
                'predicted_membership': int(decision),
                'correctly_identified': bool(is_correct),
                'class_label': int(class_label),
                'model_prediction_correct': bool(model_correct),
            }
            for sample_id, label, score, decision, is_correct, class_label, model_correct in
            zip(audit_ids, audit_labels, scores, decisions, correct, class_labels, model_correctness)
        ]

        def group_stats(mask):
            group_labels = audit_labels[mask]
            group_decisions = decisions[mask]
            group_correct = group_decisions == group_labels
            group_tp = int(((group_decisions == 1) & (group_labels == 1)).sum())
            group_tn = int(((group_decisions == 0) & (group_labels == 0)).sum())
            group_fp = int(((group_decisions == 1) & (group_labels == 0)).sum())
            group_fn = int(((group_decisions == 0) & (group_labels == 1)).sum())
            if len(group_labels) == 0:
                return {
                    'n_samples': 0, 'n_members': 0, 'n_non_members': 0,
                    'attack_accuracy': None, 'balanced_accuracy': None,
                    'precision': None, 'recall': None, 'f1': None, 'specificity': None,
                    'true_positives': 0, 'true_negatives': 0,
                    'false_positives': 0, 'false_negatives': 0,
                    'auc': None, 'tpr_at_fpr_0.001': None,
                    'tpr_at_fpr_0.01': None, 'tpr_at_fpr_0.1': None,
                }
            group_recall = safe_div(group_tp, group_tp + group_fn)
            group_specificity = safe_div(group_tn, group_tn + group_fp)
            group_precision = safe_div(group_tp, group_tp + group_fp)
            output = {
                'n_samples': int(mask.sum()),
                'n_members': int(group_labels.sum()),
                'n_non_members': int((group_labels == 0).sum()),
                'attack_accuracy': float(group_correct.mean()) if len(group_correct) else None,
                'balanced_accuracy': float((group_recall + group_specificity) / 2),
                'precision': group_precision,
                'recall': group_recall,
                'f1': safe_div(2 * group_precision * group_recall,
                               group_precision + group_recall),
                'specificity': group_specificity,
                'true_positives': group_tp,
                'true_negatives': group_tn,
                'false_positives': group_fp,
                'false_negatives': group_fn,
            }
            if len(np.unique(group_labels)) == 2:
                group_fpr, group_tpr, _ = curve(mask)
                group_lowest = floor(mask)
                output['auc'] = float(auc(group_fpr, group_tpr))
                for level in FPR_LEVELS:
                    output[f'tpr_at_fpr_{level}'] = tpr_at_fpr(group_fpr, group_tpr, level, group_lowest)
            else:
                output.update({'auc': None, 'tpr_at_fpr_0.001': None,
                               'tpr_at_fpr_0.01': None, 'tpr_at_fpr_0.1': None})
            return output

        per_class = {
            str(class_label): group_stats(class_labels == class_label)
            for class_label in np.unique(class_labels)
        }
        valid_class_auc = [item['auc'] for item in per_class.values() if item['auc'] is not None]
        valid_class_tpr = {
            target: [item[f'tpr_at_fpr_{target}'] for item in per_class.values()
                     if item[f'tpr_at_fpr_{target}'] is not None]
            for target in FPR_LEVELS
        }
        by_model_correctness = {
            'correct': group_stats(model_correctness),
            'incorrect': group_stats(~model_correctness),
        }
        valid_auc_classes = [label for label, item in per_class.items() if item['auc'] is not None]
        worst_auc_class = (max(valid_auc_classes, key=lambda label: per_class[label]['auc'])
                           if valid_auc_classes else None)
        results = {'auc': auc_score,
                'auc_low': ranges['auc_low'],
                'auc_high': ranges['auc_high'],
                'attack_accuracy': attack_accuracy,
                'balanced_accuracy': float((recall + specificity) / 2),
                'precision': precision,
                'recall': recall,
                'recall_low': ranges['recall_low'],
                'recall_high': ranges['recall_high'],
                'f1': f1,
                'specificity': specificity,
                'specificity_low': ranges['specificity_low'],
                'specificity_high': ranges['specificity_high'],
                'membership_advantage': float(np.max(tpr - fpr)),
                'lowest_fpr': lowest,
                'tpr_at_lowest_fpr': tpr_at_lowest,
                'tpr_at_fpr_0.001': tpr_at['0.001'],
                'tpr_at_fpr_0.001_low': ranges['tpr_at_fpr_0.001_low'],
                'tpr_at_fpr_0.001_high': ranges['tpr_at_fpr_0.001_high'],
                'tpr_at_fpr_0.001_reliable': reliable['0.001'],
                'tpr_at_fpr_0.01': tpr_at['0.01'],
                'tpr_at_fpr_0.01_low': ranges['tpr_at_fpr_0.01_low'],
                'tpr_at_fpr_0.01_high': ranges['tpr_at_fpr_0.01_high'],
                'tpr_at_fpr_0.01_reliable': reliable['0.01'],
                'tpr_at_fpr_0.1': tpr_at['0.1'],
                'tpr_at_fpr_0.1_low': ranges['tpr_at_fpr_0.1_low'],
                'tpr_at_fpr_0.1_high': ranges['tpr_at_fpr_0.1_high'],
                'tpr_at_fpr_0.1_reliable': reliable['0.1'],
                'true_positives': tp,
                'true_negatives': tn,
                'false_positives': fp,
                'false_negatives': fn,
                'n_audit_samples': int(len(audit_labels)),
                'n_members': int(audit_labels.sum()),
                'n_non_members': n_non_members,
                'recovered_member_count': tp,
                'decision_source': decision_source,
                'decision_threshold': decision_threshold,
                'correctly_identified_ids': [audit_ids[i] for i in np.flatnonzero(correct)],
                'recovered_member_ids': [audit_ids[i] for i in np.flatnonzero(tp_mask)],
                'correctly_rejected_non_member_ids': [audit_ids[i] for i in np.flatnonzero(tn_mask)],
                'false_positive_ids': [audit_ids[i] for i in np.flatnonzero(fp_mask)],
                'missed_member_ids': [audit_ids[i] for i in np.flatnonzero(fn_mask)],
                'per_sample': per_sample,
                'per_class': per_class,
                'macro_class_auc': float(np.mean(valid_class_auc)) if valid_class_auc else None,
                'worst_class_auc': float(np.max(valid_class_auc)) if valid_class_auc else None,
                'best_class_auc': float(np.min(valid_class_auc)) if valid_class_auc else None,
                'worst_class_auc_label': int(worst_auc_class) if worst_auc_class is not None else None,
                'worst_class_tpr_at_fpr_0.001': max(valid_class_tpr[0.001], default=None),
                'worst_class_tpr_at_fpr_0.01': max(valid_class_tpr[0.01], default=None),
                'worst_class_tpr_at_fpr_0.1': max(valid_class_tpr[0.1], default=None),
                'by_model_correctness': by_model_correctness,
                'tpr': tpr.tolist(),
                'fpr': fpr.tolist(),
                'roc': list(thresholds) if operating_points is not None else thresholds.tolist()}
        self.results_manager.add_results(params=params,
                                        results=results)
        return results

    def prepare_audit_analysis(self, device: Union[torch.device, str] = 'cpu'):
        """Cache original class labels and final-model correctness for each audit sample."""
        if isinstance(device, str):
            device = self.get_device(dev_str=device)
        dataset = self.audit_manager.get(labels='original')
        loader = DataLoader(dataset, batch_size=256, shuffle=False)
        self.defender_model = self.defender_model.to(device)
        self.defender_model.eval()
        class_labels = []
        correctness = []
        with torch.no_grad():
            for inputs, labels, _, _ in loader:
                outputs = self.defender_model(inputs.to(device))
                if isinstance(outputs, (tuple, list)):
                    outputs = outputs[0]
                predictions = torch.argmax(outputs, dim=1).cpu()
                class_labels.extend(int(label) for label in labels)
                correctness.extend(bool(value) for value in predictions == labels)
        self.audit_class_labels = class_labels
        self.audit_model_correctness = correctness

    def add_run_metrics(self, **metrics):
        """Attach run-level metrics (for example model utility) to every result."""
        for params in self.results_manager.list_configs():
            for name, value in metrics.items():
                self.results_manager.set_result(params, name, value)
            result = self.results_manager.get_result(params)
            query_count = result.get('target_model_queries_total', 0)
            recovered_count = result.get('recovered_member_count', 0)
            recovered_per_1000 = (1000.0 * recovered_count / query_count
                                  if query_count else None)
            self.results_manager.set_result(
                params, 'recovered_members_per_1000_target_queries', recovered_per_1000)

    def get_best_result(self, metric_name: str = 'auc', mode: str = 'max', aggregate: str = 'mean'):
        """Return the parameters and results of the best attack configuration for a metric."""
        assert metric_name in ['auc', 'tpr', 'fpr', 'roc']
        assert mode in ['min', 'max']
        best_params, best_result = self.results_manager.get_best(metric_name=metric_name,
                                                            mode=mode,
                                                            aggregate=aggregate)
        return best_params, best_result
    
    def summarize_results(self):
        """Return the results as rows, one per attack configuration."""
        return self.results_manager.to_rows()
    
    def save_results_to_json(self, file: Union[str, pathlib.Path]):
        """Save the results to a JSON file, with the summaries and per-sample predictions next to it."""
        file = pathlib.Path(file)
        self.results_manager.save_json(str(file))
        self.results_manager.save_mia_artifacts(file.parent)

    def get_stats(self, scores: np.array, plot: bool = False):
        """Unused: expects (input, label) pairs, but the auditing set yields 4-tuples."""
        audit_data = self.audit_manager.get(labels='mia')
        audit_labels = [label for _, (_, label) in enumerate(audit_data)]
        fpr, tpr, roc = roc_curve(audit_labels, scores)
        auc_score = auc(fpr, tpr)
        if plot:
            plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % auc_score)
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('Receiver Operating Characteristic')
            plt.legend(loc="lower right")
            plt.savefig(f"ROC_MIA.png")
        return auc_score, tpr, fpr, roc
    
    def compute_auc(self, scores: np.array):
        """Unused: expects (input, label) pairs, but the auditing set yields 4-tuples."""
        audit_data = self.audit_manager.get(labels='mia')
        audit_labels = [label for _, (_, label) in enumerate(audit_data)]
        fpr, tpr, _ = roc_curve(audit_labels, scores)
        auc_score = auc(fpr, tpr)
        return auc_score
    
    def compute_tpr(self, scores: np.array):
        """Unused: expects (input, label) pairs, but the auditing set yields 4-tuples."""
        audit_data = self.audit_manager.get(labels='mia')
        audit_labels = [label for _, (_, label) in enumerate(audit_data)]
        _, tpr, _ = roc_curve(audit_labels, scores)
        return tpr.tolist()
    
    def compute_fpr(self, scores: np.array):
        """Unused: expects (input, label) pairs, but the auditing set yields 4-tuples."""
        audit_data = self.audit_manager.get(labels='mia')
        audit_labels = [label for _, (_, label) in enumerate(audit_data)]
        fpr, _, _ = roc_curve(audit_labels, scores)
        return fpr.tolist()
    
    def compute_roc(self, scores: np.array):
        """Unused: expects (input, label) pairs, but the auditing set yields 4-tuples."""
        audit_data = self.audit_manager.get(labels='mia')
        audit_labels = [label for _, (_, label) in enumerate(audit_data)]
        _, _, roc = roc_curve(audit_labels, scores)
        return roc.tolist()
    
    @staticmethod
    def get_device(dev_str: str = 'cpu'):
        """Map a device string to a torch device: a CUDA index, MPS when CUDA is missing, or CPU."""
        # Set appropriate devices
        if torch.cuda.is_available() and dev_str != 'cpu':
            dev_str = 'cuda:{}'.format(dev_str)
            device = torch.device(dev_str)
        elif torch.backends.mps.is_available() and dev_str != 'cpu':
            dev_str = 'mps'
            device = torch.device(dev_str)
        else:
            device = torch.device('cpu')
        return device
