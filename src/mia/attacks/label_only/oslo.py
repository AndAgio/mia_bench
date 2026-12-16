from functools import lru_cache
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union
import time

import numpy as np
import scipy.stats
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.mia.attacks.base_mia import BaseMIA, MembershipScores, OperatingPoints
from src.mia.attacks.label_only.helpers.pixels import PixelInputModel, pixel_normalization
from src.mia.helpers.shadow_manager import ShadowManager, seeded_train_configs
from src.models import ARCHITECTURES, get_model
from src.utils import convert_to_hms
from src.utils.configs import AttackerConfigs, TrainConfigs
from src.utils.variables import UNIT_RANGE_TABULAR_DATASETS


# Samples whose queries are searched for together. Each sample keeps its own stops, so the queries are those of a
# search one sample at a time.
SEARCH_BATCH_SIZE = 64
# GA-Attack's transfer settings (Liu et al., SaTML 2023; github.com/Equationliu/GA-Attack, main_ens_attack.py), which
# the OSLO paper does not change: input diversity resizes the images by up to 10% and pads them back, with probability
# 0.7; translation invariance smooths the gradient with a 5x5 Gaussian kernel spanning 3 standard deviations; momentum
# keeps all of the past steps' direction; each step moves by 1.25 eps_k / N.
DIVERSITY_PROB = 0.7
DIVERSITY_SCALE = 0.1
KERNEL_SIZE = 5
KERNEL_SIGMAS = 3
MOMENTUM = 1.0
STEP_FACTOR = 1.25
# Random surrogate architectures are drawn, with this label for their random stream, among the library's image
# architectures that build for the dataset's inputs, but ViT, whose pretrained weights the others lack, and the
# target's.
RANDOM_ARCHITECTURE_STREAM = 7
# The thresholds tau of OSLO's ROC, one point each, among which the calibrated and oracle rules choose: steps of 1, 2
# and 5 in tau from 1e-4 to 0.1, the same in 1 - tau from 0.1 to 1e-4, and 0.2 to 0.8 between, through the paper's
# 0.1, 0.01 and 0.001 (Table 7, App. A.5). The higher ones, at which every validation model is fooled sooner, give
# the higher false-positive rates; both ends are covered, for validation models more and less confident than on
# CIFAR-10. One search per sample serves them all. With several shots, the extra shots of a tau are the values just
# above it.
TAU_GRID = (0.9999, 0.9998, 0.9995, 0.999, 0.998, 0.995, 0.99, 0.98, 0.95, 0.9, 0.8, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05,
            0.02, 0.01, 0.005, 0.002, 0.001, 0.0005, 0.0002, 0.0001)
METHODS_WITH_DIVERSITY = ('difgsm', 'tdmifgsm')
METHODS_WITH_KERNEL = ('tifgsm', 'tdmifgsm')
METHODS_WITH_MOMENTUM = ('mifgsm', 'tdmifgsm')


@lru_cache(maxsize=None)
def architecture_fits(name: str, channels: int, im_size: Tuple[int, ...], num_classes: int) -> bool:
    """Return whether the architecture builds for inputs of this shape, and runs on them."""
    try:
        model = get_model(name, im_channels=channels, num_classes=num_classes, im_size=im_size,
                          logger=_Quiet()).eval()
        with torch.no_grad():
            model(torch.zeros(2, channels, *im_size))
        return True
    except Exception:
        return False


class _Quiet:
    """A logger that prints nothing, for the models built only to check that they fit."""
    def print_it(self, *args, **kwargs):
        """Print nothing."""


class Ensemble(torch.nn.Module):
    """Holds surrogate models; its output averages their logits, as GA-Attack's ensembles do, for the source loss."""
    def __init__(self, models: Sequence[torch.nn.Module]):
        """Hold the models."""
        super().__init__()
        self.models = torch.nn.ModuleList(models)

    def forward(self, x: torch.Tensor, transform: Optional[Callable] = None) -> torch.Tensor:
        """Return the mean logits; the transform, if given, is drawn afresh for each model's input."""
        return torch.stack([model(x if transform is None else transform(x)) for model in self.models]).mean(dim=0)


class OsloMIA(BaseMIA):
    """OSLO: a one-shot label-only attack, with a query crafted by a transfer attack on surrogate models.

    Paper: "OSLO: One-Shot Label-Only Membership Inference Attacks" (NeurIPS 2024),
    https://arxiv.org/abs/2405.16978.
    Documentation: docs/attacks/oslo.md.
    For each sample, a transfer attack on source models perturbs the sample within a budget that grows in stages, and
    stops once every validation model's confidence in its label falls below a threshold tau (Alg. 1). The target gets
    that query once: the sample is a member when the target keeps its label. Images are perturbed as pixels in [0, 1],
    tabular features as they are, kept in [0, 1] only on the datasets whose features all lie in it.
    The decision rules set tau, each with its own query: the attack rule uses --attacker_oslo_threshold; the
    calibrated rule the largest tau whose share of calibration samples called members is at most --calibration_fpr,
    as the paper's App. A.4.2 suggests; the oracle rule the tau that best separates the auditing samples.
    With --attacker_oslo_shots above 1, the paper's multi-shot extension (Sec. 5.4), a sample is a member when the
    target keeps its label on the queries at tau and at the next higher taus of TAU_GRID (shot_thresholds).
    The ROC joins the points of the runs at every tau of TAU_GRID, as the paper draws it (Sec. 4.2.1): the auditing
    samples get one query at each, and the queries at the tau no rule decides with are counted apart (curve_queries).
    """
    # Each score is a decision, 0 or 1. Unlike other such attacks, the calibrated rule does not keep the attack's
    # decisions: it sets its own tau on the calibration samples (needs_calibration, evaluate). The ROC comes from the
    # runs at every tau, not from the scores.
    binary_scores = True

    def __init__(self,
                defender_model: torch.nn.Module,
                attacker_configs: AttackerConfigs):
        """Choose the surrogate architectures, sample their shadow dataset, and build them."""
        super().__init__(defender_model=defender_model, attacker_configs=attacker_configs)
        self.logger.print_it("Working with OSLO!")
        assert self.shadow_configs.mode == 'offline', \
            f"OSLO trains its surrogates offline, got mode={self.shadow_configs.mode}."
        assert self.shadow_configs.n_shadow_datasets == 1, \
            f"OSLO trains its surrogates on one shadow dataset, got {self.shadow_configs.n_shadow_datasets}."
        self.normalization = pixel_normalization(self.base_dataset_configs)
        # Pixels, and the features of the tabular datasets that all lie in [0, 1], stay in [0, 1] (to_valid_range).
        self.unit_range = self.is_image or self.base_dataset_configs.name in UNIT_RANGE_TABULAR_DATASETS
        self.input_shape = tuple(self.audit_manager.get(labels='original')[0][0].shape)
        rng = np.random.default_rng([self.seed, RANDOM_ARCHITECTURE_STREAM])
        self.source_architectures = self.resolve_architectures(self.attack_configs.source_models, rng)
        self.validation_architectures = self.resolve_architectures(self.attack_configs.validation_models, rng)
        self.logger.print_it(f'OSLO: source models {", ".join(self.source_architectures)}; validation models '
                             f'{", ".join(self.validation_architectures)}.')
        architectures = self.source_architectures + self.validation_architectures
        self.shadow_manager = ShadowManager(logger=self.logger)
        self.logger.print_it('OSLO: sampling the surrogates\' dataset...')
        self.shadow_manager.sample_shadow_datasets(attacker_data_distribution=self.attacker_data_distribution,
                                                    auditing_dataset=self.audit_manager,
                                                    calibration_dataset=self.calibration_manager,
                                                    shadow_configs=self.shadow_configs,
                                                    cache_folder=self.attacker_folder)
        self.shadow_manager.add_dataset_replicas(index=0, n_replicas=len(architectures))
        self.shadow_manager.build_shadow_models(seed=self.seed, n_models=len(architectures),
                                                model_configs=self.model_configs, architectures=architectures)
        self.source_ensemble, self.validation_ensemble = None, None
        self.calibrated_tau, self.calibration_rates = None, None

    @property
    def is_image(self) -> bool:
        """Return whether the samples are images, perturbed as pixels."""
        return self.normalization is not None

    def to_valid_range(self, x: torch.Tensor) -> torch.Tensor:
        """Return the inputs within their valid range: [0, 1] for pixels and for the tabular features that all lie
        in it (UNIT_RANGE_TABULAR_DATASETS); other features, like the synthetic datasets' Gaussian ones, unbounded."""
        return x.clamp(0, 1) if self.unit_range else x

    def needs_calibration(self) -> bool:
        """Return whether the calibrated rule is among the decision rules: it sets tau on the calibration samples."""
        return 'calibrated' in self.evaluation_configs.decision_rules

    def fits(self, name: str) -> bool:
        """Return whether the architecture builds for the dataset's inputs and classes."""
        if not self.is_image:
            return name == 'tabular_mlp'
        return architecture_fits(name, self.model_configs.im_channels, tuple(self.model_configs.im_size),
                                 self.model_configs.num_classes)

    def resolve_architectures(self, names: List[str], rng: np.random.Generator) -> List[str]:
        """Return the architectures, each 'random' entry drawn; refuse the ones that do not fit the dataset."""
        if not self.is_image:
            return ['tabular_mlp' if name == 'random' else name for name in names]
        unfit = sorted({name for name in names if name != 'random' and not self.fits(name)})
        if unfit:
            raise ValueError(f'OSLO\'s surrogates {unfit} do not build for {self.base_dataset_configs.name}\'s '
                             f'{self.model_configs.im_size} images: choose others with '
                             f'--attacker_oslo_source_models and --attacker_oslo_validation_models.')
        pool = None
        resolved = []
        for name in names:
            if name == 'random':
                if pool is None:
                    pool = [arch for arch in ARCHITECTURES
                            if arch not in ('vit', self.attack_configs.target_architecture) and self.fits(arch)]
                name = str(rng.choice(pool))
            resolved.append(name)
        return resolved

    def optimize(self, train_config: TrainConfigs):
        """Train the surrogates on their dataset, each with its own seed, and group them into the two ensembles."""
        self.logger.print_it('OSLO: training the surrogates. This will take a while...')
        start = time.time()
        for index, model_id in enumerate(self.shadow_manager.get_all_model_indeces()):
            self.shadow_manager.train_single_model(id=model_id,
                                                   train_configs=seeded_train_configs(train_config, index),
                                                   labels_mode='original')
        self.reset_logger()
        h, m, s = convert_to_hms(time.time() - start)
        self.logger.print_it(f'OSLO: done training the surrogates. It took {h}:{m:02d}:{s:02d}...')
        self.build_ensembles()

    def build_ensembles(self):
        """Group the surrogates into the source and the validation ensembles, which take pixels on images."""
        models = [self.shadow_manager.get_model(index=i) for i in self.shadow_manager.get_all_model_indeces()]
        if self.is_image:
            mean, std = self.normalization
            models = [PixelInputModel(model, mean, std) for model in models]
        n_source = len(self.source_architectures)
        self.source_ensemble = Ensemble(models[:n_source]).eval()
        self.validation_ensemble = Ensemble(models[n_source:]).eval()

    def shot_thresholds(self, tau: float) -> List[float]:
        """Return the thresholds of the shots that decide at tau, highest first: tau, after the --attacker_oslo_shots
        - 1 values of TAU_GRID just above it, or as many as there are (Sec. 5.4: the current shot and the previous,
        higher ones). With one shot, tau alone."""
        higher = sorted(t for t in TAU_GRID if t > tau)[:self.attack_configs.shots - 1]
        return sorted(higher, reverse=True) + [tau]

    def shot_decisions(self, answers: Dict[float, np.ndarray], tau: float) -> np.ndarray:
        """Return 1 where the target kept the label on the query of every shot that decides at tau, 0 otherwise."""
        return np.minimum.reduce([answers[t] for t in self.shot_thresholds(tau)])

    def rule_thresholds(self) -> List[float]:
        """Return the thresholds tau the decision rules query the auditing samples at, one query each: each rule's
        tau and, with several shots, the higher ones that decide with it."""
        rules = self.evaluation_configs.decision_rules
        thresholds = set()
        if 'attack' in rules:
            thresholds.update(self.shot_thresholds(self.attack_configs.threshold))
        if 'calibrated' in rules:
            if self.calibrated_tau is None:
                raise RuntimeError("OSLO sets the calibrated rule's tau on the calibration samples: "
                                   'score them first.')
            thresholds.update(self.shot_thresholds(self.calibrated_tau))
        if 'oracle' in rules:
            thresholds.update(TAU_GRID)
        return sorted(thresholds, reverse=True)

    def queried_thresholds(self) -> List[float]:
        """Return the thresholds tau the auditing samples are queried at: every tau of TAU_GRID, for the ROC, and
        the rules' own."""
        return sorted(set(TAU_GRID) | set(self.rule_thresholds()), reverse=True)

    def score_calibration(self, device: Union[torch.device, str] = 'cpu'):
        """Set the calibrated rule's tau: the largest of TAU_GRID whose share of calibration samples called members
        is at most --calibration_fpr, or the smallest if none is (the paper's App. A.4.2). With several shots, a
        sample is called a member as in the auditing.

        Each calibration sample is searched once, and sent to the target once for each tau of the grid.
        """
        if not self.needs_calibration():
            return
        if isinstance(device, str):
            device = self.get_device(dev_str=device)
        dataset = self.calibration_manager.get()
        self.logger.print_it(f'OSLO: setting tau on the {len(dataset)} calibration samples...')
        queries, labels = self.search_queries(dataset, TAU_GRID, device)
        answers = {tau: self.query_target(queries[tau], labels, device) for tau in TAU_GRID}
        self.calibration_rates = {tau: float(self.shot_decisions(answers, tau).mean()) for tau in TAU_GRID}
        fpr = self.evaluation_configs.calibration_fpr
        allowed = [tau for tau in TAU_GRID if self.calibration_rates[tau] <= fpr]
        self.calibrated_tau = max(allowed) if allowed else min(TAU_GRID)
        self.logger.print_it(f'OSLO: tau {self.calibrated_tau:g} calls '
                             f'{self.calibration_rates[self.calibrated_tau]:.1%} of the calibration samples members'
                             + ('' if allowed else f', the fewest of the grid but above --calibration_fpr {fpr:g}')
                             + '.')

    def score(self, dataset, device: Union[torch.device, str] = 'cpu'):
        """Score each sample 1 when the target keeps its label on its query, 0 otherwise, for each tau of the ROC
        and of the rules (queried_thresholds).

        One search per sample serves every tau; each tau costs one target query per sample. The shots of a rule
        combine in evaluate.
        """
        if isinstance(device, str):
            device = self.get_device(dev_str=device)
        self.logger.print_it('OSLO: searching for the queries...')
        start = time.time()
        thresholds = self.queried_thresholds()
        if self.attack_configs.shots > 1:
            self.logger.print_it(f'OSLO: {self.attack_configs.shots} shots; the rules decide with the queries at tau '
                                 + ', '.join(f'{tau:g}' for tau in self.rule_thresholds()) + '.')
        queries, labels = self.search_queries(dataset, thresholds, device)
        outputs = []
        for tau in thresholds:
            scores = self.query_target(queries[tau], labels, device)
            outputs.append(MembershipScores(scores, decisions=scores.copy(), params={'tau': tau}))
        h, m, s = convert_to_hms(time.time() - start)
        self.logger.print_it(f'OSLO: done scoring the samples. It took {h}:{m:02d}:{s:02d}...')
        return outputs

    def evaluate(self):
        """Record each rule's decisions: the answers to the queries at its tau, combined over its shots, as scores of
        0 or 1. The ROC, the same for every rule, joins the points of the runs at each tau of TAU_GRID.

        The oracle rule's tau is the one of TAU_GRID with the largest TPR - FPR on the auditing samples. The queries
        at the tau that no rule decides with, sent only for the ROC, are counted in curve_queries.
        """
        assert self.audit_scores is not None, 'Score the auditing samples before evaluating them.'
        labels = np.asarray(self.audit_manager.get_membership_labels()).astype(bool)
        answers = {output.params['tau']: output.scores for output in self.audit_scores}
        grid = {t: self.shot_decisions(answers, t) for t in TAU_GRID}
        runs = OperatingPoints(np.stack([grid[t] for t in TAU_GRID]), TAU_GRID)
        results, deciding = [], set()
        for rule in self.evaluation_configs.decision_rules:
            if rule == 'attack':
                tau = self.attack_configs.threshold
            elif rule == 'calibrated':
                tau = self.calibrated_tau
            else:
                advantage = {t: grid[t][labels].mean() - grid[t][~labels].mean() for t in TAU_GRID}
                tau = max(TAU_GRID, key=lambda t: advantage[t])
            deciding.update(self.shot_thresholds(tau))
            decisions = self.shot_decisions(answers, tau)
            params = {'decision_rule': rule}
            results.append(self.compute_stats(decisions.astype(np.float64), decisions=decisions, params=params,
                                              decision_source=rule, decision_threshold=tau, operating_points=runs))
            if rule == 'calibrated':
                fpr = float(self.evaluation_configs.calibration_fpr)
                self.results_manager.set_result(params, 'calibration_fpr', fpr)
        self.curve_queries = len(labels) * len(set(answers) - deciding)
        return results

    def to_search_space(self, x: torch.Tensor) -> torch.Tensor:
        """Return the samples as the search perturbs them: pixels in [0, 1] for images, features as they are."""
        if not self.is_image:
            return x
        mean, std = (statistic.to(x.device) for statistic in self.normalization)
        return (x * std + mean).clamp(0, 1)

    def search_queries(self, dataset, thresholds: Sequence[float],
                       device: torch.device) -> Tuple[Dict[float, torch.Tensor], torch.Tensor]:
        """Return each sample's query for each threshold, in the search space, and the samples' labels."""
        self.source_ensemble.to(device)
        self.validation_ensemble.to(device)
        inputs, labels = [], []
        for x, y, _, _ in DataLoader(dataset, batch_size=256, shuffle=False):
            inputs.append(self.to_search_space(x))
            labels.append(y)
        labels = torch.cat(labels)
        return self.search_batch(torch.cat(inputs), labels, thresholds, device), labels

    @staticmethod
    def diversity_draw(height: int, width: int, generator: torch.Generator) -> Tuple[int, int, int, int, bool]:
        """Draw one GA-Attack input diversity: the resized height and width, the padding's top and left, and whether
        it applies (probability DIVERSITY_PROB)."""
        upper = int(height * (1 + DIVERSITY_SCALE))
        size = int(torch.randint(int(height * (1 - DIVERSITY_SCALE)), upper, (1,), generator=generator))
        new_width = max(1, round(size * width / height))
        upper_width = int(width * (1 + DIVERSITY_SCALE))
        top = int(torch.randint(0, max(1, upper - size), (1,), generator=generator))
        left = int(torch.randint(0, max(1, upper_width - new_width), (1,), generator=generator))
        apply = float(torch.rand(1, generator=generator)) <= DIVERSITY_PROB
        return size, new_width, top, left, apply

    @staticmethod
    def apply_diversity(x: torch.Tensor, draw: Tuple[int, int, int, int, bool]) -> torch.Tensor:
        """Resize the images as drawn, pad them at random back to DIVERSITY_SCALE larger, and resize them back."""
        size, new_width, top, left, apply = draw
        if not apply:
            return x
        height, width = x.shape[-2:]
        upper, upper_width = int(height * (1 + DIVERSITY_SCALE)), int(width * (1 + DIVERSITY_SCALE))
        resized = F.interpolate(x, size=(size, new_width), mode='nearest')
        padded = F.pad(resized, (left, max(0, upper_width - new_width - left), top, max(0, upper - size - top)))
        return F.interpolate(padded, size=(height, width), mode='nearest')

    @staticmethod
    def nearest_index(output_size: int, input_size: int) -> torch.Tensor:
        """Return the input position that each output position reads when F.interpolate resizes in 'nearest' mode."""
        if output_size == input_size:
            return torch.arange(output_size)
        if output_size == 2 * input_size:
            return torch.arange(output_size) >> 1
        scale = torch.tensor(input_size / output_size, dtype=torch.float32)
        positions = torch.floor(torch.arange(output_size, dtype=torch.float32) * scale).long()
        return torch.clamp(positions, max=input_size - 1)

    @classmethod
    def diversity_axis(cls, size: int, resized: int, start: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return, along one axis, the input position that each output position of apply_diversity reads, and whether
        it reads one at all rather than the zero padding."""
        padded = cls.nearest_index(size, int(size * (1 + DIVERSITY_SCALE)))
        inside = (padded >= start) & (padded < start + resized)
        source = cls.nearest_index(resized, size)[(padded - start).clamp(0, resized - 1)]
        return torch.where(inside, source, torch.zeros_like(source)), inside

    def diversity_table(self, height: int, width: int, device: torch.device) -> Tuple[torch.Tensor, ...]:
        """Return the input diversity of every stage, step and source model, drawn in that order from the seed, as the
        input rows and columns each output pixel reads and whether it reads one, indexed by
        (stage - 1) * N + step, then by model.

        Each sample takes the draws of its own stage and step, so its query does not depend on the samples searched
        with it. As positions to gather, every sample's draw applies at once, whatever its stage and step.
        """
        generator = torch.Generator().manual_seed(self.seed)
        n_models, positions = len(self.source_ensemble.models), self.attack_configs.K * self.attack_configs.N
        rows = torch.zeros(positions, n_models, height, dtype=torch.long)
        columns = torch.zeros(positions, n_models, width, dtype=torch.long)
        valid_rows = torch.ones(positions, n_models, height, dtype=torch.bool)
        valid_columns = torch.ones(positions, n_models, width, dtype=torch.bool)
        for position in range(positions):
            for m in range(n_models):
                size, new_width, top, left, apply = self.diversity_draw(height, width, generator)
                if apply:
                    rows[position, m], valid_rows[position, m] = self.diversity_axis(height, size, top)
                    columns[position, m], valid_columns[position, m] = self.diversity_axis(width, new_width, left)
                else:
                    rows[position, m], columns[position, m] = torch.arange(height), torch.arange(width)
        return tuple(t.to(device) for t in (rows, columns, valid_rows, valid_columns))

    @staticmethod
    def translation_kernel(channels: int, device: torch.device) -> torch.Tensor:
        """Return GA-Attack's Gaussian smoothing kernel, one per channel, shaped (channels, 1, size, size)."""
        grid = np.linspace(-KERNEL_SIGMAS, KERNEL_SIGMAS, KERNEL_SIZE)
        kernel = np.outer(scipy.stats.norm.pdf(grid), scipy.stats.norm.pdf(grid))
        kernel = torch.tensor(kernel / kernel.sum(), dtype=torch.float32, device=device)
        return kernel.expand(channels, 1, KERNEL_SIZE, KERNEL_SIZE).contiguous()

    def step_direction(self, gradient: torch.Tensor, momentum: torch.Tensor, rows,
                       kernel: Optional[torch.Tensor]) -> torch.Tensor:
        """Return the direction of the step, whose sign moves the perturbation, for the method of the mode.

        With momentum, the rows' momentum is updated in place.
        """
        method = self.attack_configs.ga_mode
        if method in METHODS_WITH_KERNEL:
            gradient = F.conv2d(gradient, kernel.to(gradient.dtype), padding=KERNEL_SIZE // 2,
                                groups=gradient.shape[1])
        if method in METHODS_WITH_MOMENTUM:
            scale = gradient.abs().flatten(1).mean(dim=1).clamp_min(1e-12).view(-1, *[1] * (gradient.dim() - 1))
            momentum[rows] = MOMENTUM * momentum[rows] + gradient / scale
            return momentum[rows]
        return gradient

    def source_logits(self, adversarial: torch.Tensor, stage: torch.Tensor, step: torch.Tensor,
                      table: Optional[Tuple[torch.Tensor, ...]]) -> torch.Tensor:
        """Return the source ensemble's mean logits, each sample's input transformed by its stage's and step's draw."""
        if table is None:
            return self.source_ensemble(adversarial)
        rows, columns, valid_rows, valid_columns = table
        position = (stage - 1) * self.attack_configs.N + step
        batch = torch.arange(len(adversarial), device=adversarial.device)[:, None, None]
        logits = []
        for m, model in enumerate(self.source_ensemble.models):
            r, c = rows[position, m], columns[position, m]
            valid = valid_rows[position, m][:, :, None] & valid_columns[position, m][:, None, :]
            # Indexing puts the channels last: (batch, height, width, channels).
            transformed = adversarial[batch, :, r[:, :, None], c[:, None, :]].permute(0, 3, 1, 2).contiguous()
            logits.append(model(transformed * valid[:, None]))
        return torch.stack(logits).mean(dim=0)

    def validation_confidence(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Return, for each sample, the highest confidence in its label among the validation models, as a column.

        A search stops at tau once this is below tau, that is once every validation model is below it. The paper does
        not say how it combines its validation models, and GA-Attack averages their logits. Requiring each model to be
        fooled brings the paper's tau to the paper's false-positive rates (Table 7), and makes more validation models
        need more perturbation, as in its App. A.3; the logit average stops far earlier (docs/attacks/oslo.md).
        """
        with torch.no_grad():
            return torch.stack([F.softmax(model(x), dim=1).gather(1, labels[:, None])
                                for model in self.validation_ensemble.models]).amax(dim=0)

    def search_batch(self, x: torch.Tensor, y: torch.Tensor, thresholds: Sequence[float],
                     device: Optional[torch.device] = None) -> Dict[float, torch.Tensor]:
        """Return each sample's query for each threshold: Alg. 1 of the paper, with GA-Attack's steps.

        The budget grows over K stages to max_epsilon. Each stage takes N signed steps of the method's direction for
        the source ensemble's loss, within the stage's budget. After each step, a sample's query for a threshold is
        fixed the first time every validation model's confidence in its label is below the threshold, and its
        search ends at the lowest threshold or after the last stage, whose last step gives the queries left. The
        search is the same for every threshold until it stops, so one search serves them all.
        At most SEARCH_BATCH_SIZE samples are searched at once, each at its own stage and step: a sample that ends
        makes room for the next, so that the batch stays full. The queries are the same as one sample at a time.
        """
        configs = self.attack_configs
        device = device or x.device
        ordered = sorted(thresholds, reverse=True)
        taus = torch.tensor(ordered, dtype=x.dtype, device=device)
        out = torch.zeros(len(taus), *x.shape, dtype=x.dtype)
        table = (self.diversity_table(*x.shape[-2:], device) if configs.ga_mode in METHODS_WITH_DIVERSITY
                 else None)
        kernel = self.translation_kernel(x.shape[1], device) if configs.ga_mode in METHODS_WITH_KERNEL else None
        shape = (-1,) + (1,) * (x.dim() - 1)
        # The samples being searched: their indices, inputs, labels, perturbations, momenta, stages (from 1) and
        # steps taken in the stage, and the thresholds they have stopped at.
        index = torch.zeros(0, dtype=torch.long, device=device)
        inputs, labels = x[:0].to(device), y[:0].to(device)
        delta, momentum = torch.zeros_like(inputs), torch.zeros_like(inputs)
        stage, step = torch.zeros(0, dtype=torch.long, device=device), torch.zeros(0, dtype=torch.long, device=device)
        stopped = torch.zeros(0, len(taus), dtype=torch.bool, device=device)
        waiting, finished, start = 0, 0, time.time()
        while True:
            room = min(SEARCH_BATCH_SIZE - len(index), len(x) - waiting)
            if room > 0:
                new = torch.arange(waiting, waiting + room, device=device)
                index = torch.cat([index, new])
                inputs = torch.cat([inputs, x[waiting:waiting + room].to(device)])
                labels = torch.cat([labels, y[waiting:waiting + room].to(device)])
                delta = torch.cat([delta, torch.zeros_like(inputs[-room:])])
                momentum = torch.cat([momentum, torch.zeros_like(inputs[-room:])])
                stage = torch.cat([stage, torch.ones(room, dtype=torch.long, device=device)])
                step = torch.cat([step, torch.zeros(room, dtype=torch.long, device=device)])
                stopped = torch.cat([stopped, torch.zeros(room, len(taus), dtype=torch.bool, device=device)])
                waiting += room
            if len(index) == 0:
                break
            budget = (stage.to(x.dtype) * configs.max_epsilon / configs.K).view(shape)
            # As in GA-Attack, the momentum restarts at each stage.
            momentum = torch.where((step == 0).view(shape), torch.zeros_like(momentum), momentum)
            perturbation = delta.clone().requires_grad_(True)
            logits = self.source_logits(self.to_valid_range(inputs + perturbation), stage, step, table)
            gradient, = torch.autograd.grad(F.cross_entropy(logits, labels, reduction='sum'), perturbation)
            direction = self.step_direction(gradient, momentum, slice(None), kernel)
            delta = (perturbation.detach() + STEP_FACTOR * budget / configs.N * direction.sign())
            delta = torch.maximum(torch.minimum(delta, budget), -budget)
            adversarial = self.to_valid_range(inputs + delta)
            confidence = self.validation_confidence(adversarial, labels)
            newly = ~stopped & (confidence < taus[None, :])
            if newly.any():
                rows, columns = newly.nonzero(as_tuple=True)
                out[columns.cpu(), index[rows].cpu()] = adversarial[rows].detach().cpu()
                stopped |= newly
            step += 1
            stage += (step == configs.N).long()
            step[step == configs.N] = 0
            done = stopped[:, -1] | (stage > configs.K)
            if done.any():
                rows = done.nonzero().squeeze(1)
                left = ~stopped[rows]
                if left.any():
                    sample, column = left.nonzero(as_tuple=True)
                    out[column.cpu(), index[rows[sample]].cpu()] = adversarial[rows[sample]].detach().cpu()
                keep = ~done
                index, inputs, labels = index[keep], inputs[keep], labels[keep]
                delta, momentum, stage, step, stopped = (delta[keep], momentum[keep], stage[keep], step[keep],
                                                         stopped[keep])
                finished += len(rows)
                h, m, s = convert_to_hms(time.time() - start)
                self.logger.print_it_same_line(f'OSLO: searched {finished} of {len(x)} samples '
                                               f'[{h:02d}:{m:02d}:{s:02d}]...', console_only=True)
        self.logger.set_logger_newline(console_only=True)
        return {tau: out[i] for i, tau in enumerate(ordered)}

    @torch.no_grad()
    def query_target(self, queries: torch.Tensor, labels: torch.Tensor, device: torch.device) -> np.ndarray:
        """Send each query to the target once, and return 1 where it predicts the sample's label, 0 otherwise."""
        target = self.defender_model.to(device).eval()
        if self.is_image:
            mean, std = self.normalization
            target = PixelInputModel(target, mean, std).to(device).eval()
        kept = []
        for query, label in DataLoader(TensorDataset(queries, labels), batch_size=SEARCH_BATCH_SIZE, shuffle=False):
            kept.append((target(query.to(device)).argmax(dim=1).cpu() == label).numpy())
        return np.concatenate(kept).astype(np.int64)
