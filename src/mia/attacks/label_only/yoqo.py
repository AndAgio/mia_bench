from typing import Dict, List, Optional, Sequence, Tuple, Union
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from src.mia.attacks.base_mia import BaseMIA, MembershipScores, OperatingPoints
from src.mia.helpers.shadow_manager import ShadowManager
from src.utils.configs import AttackerConfigs, TrainConfigs
from src.utils import convert_to_hms


# Samples whose queries are searched for together. Each sample keeps its own loss, stop and models, so the queries are
# those of a search one sample at a time.
SEARCH_BATCH_SIZE = 128
# The authors' code scales the loss of each in/out pair by CODE_ONLINE_SCALE / (1 + alpha) online, and the loss of each
# out-model, distance included, by CODE_OFFLINE_SCALE / (1 + gamma) offline (shadow_training/yoqo_atk.py). The scales
# are 1 at the paper's alpha and gamma, and the paper's experiments on alpha and gamma (Fig. 6) used them.
CODE_ONLINE_SCALE = 3.0
CODE_OFFLINE_SCALE = 6.0
# The values of the paper's knob, alpha online and gamma offline, at which the auditing samples are searched for and
# queried: one point of YOQO's ROC each, among which the calibrated and oracle rules choose. They include the paper's
# 2 and 5. In a test on CIFAR-10 with a ResNet18 target, alpha moved the false-positive rate from 63% (0.1) down to
# 48% (64), where it stopped falling up to 1e6: 10,000 stands for that limit, in which only the out-models count.
# Gamma moved it from 43% (0, its lowest) up to 73% (100), the rate of the unperturbed sample. Each value is a search.
KNOB_GRID = {'online': ('alpha', (0.1, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 10000.0)),
             'offline': ('gamma', (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0))}


class Yoqo(BaseMIA):
    """YOQO: a label-only attack that queries the target once per sample, with a query crafted on shadow models.

    Paper: "You Only Query Once: An Efficient Label-Only Membership Inference Attack" (ICLR 2024),
    https://tianweiz07.github.io/Papers/24-iclr-1.pdf.
    Documentation: docs/attacks/yoqo.md.
    For each sample, gradient descent from the sample finds a query that the shadow models without the sample label
    otherwise (online, the ones with it keep its label; offline, the query stays close to it). A sample is a member when
    the target keeps its label on the query: the score is the decision, 0 or 1.
    The search runs at each value of the paper's knob in KNOB_GRID, alpha online and gamma offline, each with its own
    query, and the ROC joins the points of these runs, as the paper's Fig. 6 varies them. The decision rules choose the
    value: the attack rule uses --attacker_yoqo_alpha or --attacker_yoqo_gamma; the calibrated rule the value of the
    grid that calls the most calibration samples members within --calibration_fpr, or the fewest if none is within;
    the oracle rule the value that best separates the auditing samples. The queries at the values no rule decides with
    are counted apart (curve_queries).
    """
    # Each score is a decision, 0 or 1. As OSLO's, the calibrated rule does not keep the attack's decisions: it sets
    # its own value of the knob on the calibration samples (needs_calibration, score_calibration). The ROC comes from
    # the runs at every value, not from the scores.
    binary_scores = True

    def __init__(self,
                defender_model: torch.nn.Module,
                attacker_configs: AttackerConfigs):
        """Sample the shadow datasets and build one shadow model per dataset."""
        super().__init__(defender_model=defender_model, attacker_configs=attacker_configs)
        assert self.shadow_configs.mode == self.attack_configs.mode, \
            "YOQO's shadow datasets and attack must have the same mode, online or offline."
        self.mode = self.attack_configs.mode
        self.logger.print_it(f"Working with YOQO in {self.mode.upper()} mode!")
        self.shadow_manager = ShadowManager(logger=self.logger)
        self.logger.print_it('YOQO attacker: sampling of shadow datasets...')
        self.shadow_manager.sample_shadow_datasets(attacker_data_distribution=self.attacker_data_distribution,
                                                    auditing_dataset=self.audit_manager,
                                                    calibration_dataset=self.calibration_manager,
                                                    shadow_configs=self.shadow_configs,
                                                    cache_folder=self.attacker_folder)
        self.logger.print_it('YOQO attacker: definition of shadow models...')
        self.shadow_manager.build_shadow_models(seed=self.seed, n_models=self.shadow_configs.n_shadow_datasets,
                                                model_configs=self.model_configs)
        self.calibrated_value, self.calibration_rates = None, None

    @property
    def knob(self) -> str:
        """Return the name of the paper's knob in this mode: alpha online, gamma offline."""
        return KNOB_GRID[self.mode][0]

    @property
    def knob_grid(self) -> Tuple[float, ...]:
        """Return the values of the knob that draw the ROC (KNOB_GRID)."""
        return KNOB_GRID[self.mode][1]

    @property
    def attack_value(self) -> float:
        """Return the attack rule's value of the knob: --attacker_yoqo_alpha or --attacker_yoqo_gamma."""
        return float(getattr(self.attack_configs, self.knob))

    def needs_calibration(self) -> bool:
        """Return whether the calibrated rule is among the decision rules: it sets the knob on the calibration
        samples."""
        return 'calibrated' in self.evaluation_configs.decision_rules

    def queried_values(self) -> List[float]:
        """Return the values of the knob the auditing samples are queried at: the grid's, for the ROC, and the attack
        rule's; the calibrated and oracle rules choose among the grid's."""
        return sorted(set(self.knob_grid) | {self.attack_value})

    def optimize(self, train_config: TrainConfigs):
        """Train the shadow models, each on its own shadow dataset with the true labels."""
        self.logger.print_it('YOQO attacker: training all shadow models. This will take a while...')
        start = time.time()
        self.shadow_manager.train_all(train_configs=train_config, labels_mode='original')
        self.reset_logger()
        h, m, s = convert_to_hms(time.time() - start)
        self.logger.print_it(f'YOQO attacker: done training the shadow models. It took {h}:{m:02d}:{s:02d}...')

    def answers(self, dataset, values: Sequence[float], device: torch.device) -> Dict[float, np.ndarray]:
        """Return, for each value of the knob, 1 where the target keeps the sample's label on its query at that
        value, 0 otherwise: one search and one target query per sample and value."""
        mask = self.in_models_mask(dataset.get_indices(mode='original'))
        answers = {}
        for value in values:
            self.logger.print_it(f'YOQO attacker: searching for the queries at {self.knob} {value:g}...')
            queries, labels = self.search_queries(dataset, mask, device, value)
            answers[value] = self.query_target(queries, labels, device)
        return answers

    def score_calibration(self, device: Union[torch.device, str] = 'cpu'):
        """Set the calibrated rule's value of the knob: the one of the grid that calls the most calibration samples
        members while calling at most --calibration_fpr of them, or the one that calls the fewest if none does.

        Each calibration sample is searched for and sent to the target once for each value of the grid.
        """
        if not self.needs_calibration():
            return
        if isinstance(device, str):
            device = self.get_device(dev_str=device)
        dataset = self.calibration_manager.get()
        self.logger.print_it(f'YOQO attacker: setting {self.knob} on the {len(dataset)} calibration samples...')
        answers = self.answers(dataset, self.knob_grid, device)
        self.calibration_rates = {value: float(answers[value].mean()) for value in self.knob_grid}
        fpr = self.evaluation_configs.calibration_fpr
        allowed = [value for value in self.knob_grid if self.calibration_rates[value] <= fpr]
        if allowed:
            self.calibrated_value = max(allowed, key=lambda value: self.calibration_rates[value])
        else:
            self.calibrated_value = min(self.knob_grid, key=lambda value: self.calibration_rates[value])
        self.logger.print_it(f'YOQO attacker: {self.knob} {self.calibrated_value:g} calls '
                             f'{self.calibration_rates[self.calibrated_value]:.1%} of the calibration samples members'
                             + ('' if allowed else f', the fewest of the grid but above --calibration_fpr {fpr:g}')
                             + '.')

    def score(self, dataset, device: Union[torch.device, str] = 'cpu'):
        """Score each sample 1 when the target keeps its label on the sample's query, 0 otherwise, for each value of
        the knob in queried_values: one search and one query per sample and value."""
        if isinstance(device, str):
            device = self.get_device(dev_str=device)
        start = time.time()
        answers = self.answers(dataset, self.queried_values(), device)
        h, m, s = convert_to_hms(time.time() - start)
        self.logger.print_it(f'YOQO attacker: done scoring the samples. It took {h}:{m:02d}:{s:02d}...')
        return [MembershipScores(scores, decisions=scores.copy(), params={self.knob: value})
                for value, scores in answers.items()]

    def evaluate(self):
        """Record each rule's decisions, the answers to the queries at its value of the knob, as scores of 0 or 1. The
        ROC, the same for every rule, joins the points of the runs at each value of the grid.

        The oracle rule's value is the one of the grid with the largest TPR - FPR on the auditing samples. The queries
        at the values that no rule decides with, sent only for the ROC, are counted in curve_queries.
        """
        assert self.audit_scores is not None, 'Score the auditing samples before evaluating them.'
        labels = np.asarray(self.audit_manager.get_membership_labels()).astype(bool)
        answers = {output.params[self.knob]: output.scores for output in self.audit_scores}
        runs = OperatingPoints(np.stack([answers[value] for value in self.knob_grid]), self.knob_grid)
        results, deciding = [], set()
        for rule in self.evaluation_configs.decision_rules:
            if rule == 'attack':
                value = self.attack_value
            elif rule == 'calibrated':
                if self.calibrated_value is None:
                    raise RuntimeError(f"YOQO sets the calibrated rule's {self.knob} on the calibration samples: "
                                       'score them first.')
                value = self.calibrated_value
            else:
                advantage = {v: answers[v][labels].mean() - answers[v][~labels].mean() for v in self.knob_grid}
                value = max(self.knob_grid, key=lambda v: advantage[v])
            deciding.add(value)
            decisions = answers[value]
            params = {'decision_rule': rule}
            results.append(self.compute_stats(decisions.astype(np.float64), decisions=decisions, params=params,
                                              decision_source=rule, decision_threshold=value, operating_points=runs))
            if rule == 'calibrated':
                self.results_manager.set_result(params, 'calibration_fpr',
                                                float(self.evaluation_configs.calibration_fpr))
        self.curve_queries = len(labels) * len(set(answers) - deciding)
        return results

    def model_ids(self) -> List[int]:
        """Return the shadow models' ids, in the order of the masks' columns."""
        assert self.shadow_manager.get_n_models() == self.shadow_manager.get_n_datasets(), \
            'YOQO trains one shadow model per shadow dataset.'
        return list(self.shadow_manager.get_all_model_indeces())

    def in_models_mask(self, indices: List[int]) -> np.ndarray:
        """Return whether each shadow model trained on each sample: the in-models online, none offline."""
        ids = self.model_ids()
        mask = np.zeros((len(indices), len(ids)), dtype=bool)
        for row, index in enumerate(indices):
            inside = set(self.shadow_manager.find_all_in_dataset_indices_for_sample_id(id=index))
            mask[row] = [model_id in inside for model_id in ids]
        return mask

    def search_queries(self, dataset, in_mask: np.ndarray, device: torch.device,
                       value: Optional[float] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return each sample's query, searched for in batches of samples at this value of the knob (by default the
        attack rule's), and the sample's label."""
        models = [self.shadow_manager.get_model(model_id).to(device).eval() for model_id in self.model_ids()]
        loader = DataLoader(dataset, batch_size=SEARCH_BATCH_SIZE, shuffle=False)
        queries, labels, done, start = [], [], 0, time.time()
        for x, y, _, _ in loader:
            h, m, s = convert_to_hms(time.time() - start)
            self.logger.print_it_same_line(f'YOQO attacker: searching for the queries of samples {done + 1}-'
                                           f'{done + len(x)} of {len(dataset)} [{h:02d}:{m:02d}:{s:02d}]...',
                                           console_only=True)
            inside = torch.as_tensor(in_mask[done:done + len(x)], device=device)
            queries.append(self.search_batch(models, x.to(device), y.to(device), inside, value).cpu())
            labels.append(y)
            done += len(x)
        self.logger.set_logger_newline(console_only=True)
        return torch.cat(queries), torch.cat(labels)

    @staticmethod
    @torch.no_grad()
    def target_labels(models: List[torch.nn.Module], x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Return, for each sample and model, the model's top label other than the sample's (l'_i, Sec. 3.2)."""
        top2 = torch.stack([model(x) for model in models], dim=1).topk(2, dim=2).indices
        return torch.where(top2[..., 0] == y[:, None], top2[..., 1], top2[..., 0])

    def search_batch(self, models: List[torch.nn.Module], x0: torch.Tensor, y: torch.Tensor,
                     inside: torch.Tensor, value: Optional[float] = None) -> torch.Tensor:
        """Return each sample's query: gradient descent from the sample on the paper's Eq. 4 (online) or Eq. 5, with
        this value of alpha (online) or gamma (offline), by default --attacker_yoqo_alpha or --attacker_yoqo_gamma.

        Online, the in-models should keep the sample's label and the out-models predict their l'_i; offline, the
        out-models predict l'_i while the query stays close to the sample. The losses are scaled as in the authors'
        code, the distance counted with each out-model. Each step follows the gradient at the current query. A sample's
        search stops once its loss, divided by its number of in/out pairs or out-models, is at most the threshold, or
        after the most iterations.
        """
        configs = self.attack_configs
        alpha = configs.alpha if value is None else value
        gamma = configs.gamma if value is None else value
        targets = self.target_labels(models, x0, y)
        outside = ~inside
        n_pairs = outside.sum(dim=1).clamp(min=1)
        x = x0.clone()
        active = torch.ones(len(x), dtype=torch.bool, device=x.device)
        for _ in range(configs.adv_opt_max_iter):
            rows = active.nonzero().squeeze(1)
            query = x[rows].requires_grad_(True)
            losses = torch.zeros(len(rows), dtype=query.dtype, device=x.device)
            gradient = torch.zeros_like(query)
            # One backward pass per model, so that only one model's graph is held at a time.
            for column, model in enumerate(models):
                logits = model(query)
                out_loss = F.cross_entropy(logits, targets[rows, column], reduction='none')
                if self.mode == 'online':
                    in_loss = F.cross_entropy(logits, y[rows], reduction='none')
                    term = (inside[rows, column] * in_loss + alpha * outside[rows, column] * out_loss) \
                        * CODE_ONLINE_SCALE / (1 + alpha)
                else:
                    distance = ((query - x0[rows]) ** 2).flatten(1).mean(dim=1)
                    term = outside[rows, column] * (gamma * distance + out_loss) \
                        * CODE_OFFLINE_SCALE / (1 + gamma)
                gradient += torch.autograd.grad(term.sum(), query)[0]
                losses += term.detach()
            x[rows] = query.detach() - configs.adv_opt_lr * gradient
            # As in the authors' code, the step is taken before the stop: the query is one step past the threshold.
            active[rows] = losses / n_pairs[rows] > configs.adv_opt_loss_threshold
            if not active.any():
                break
        return x

    @torch.no_grad()
    def query_target(self, queries: torch.Tensor, labels: torch.Tensor, device: torch.device) -> np.ndarray:
        """Send each query to the target once, and return 1 where it predicts the sample's label, 0 otherwise."""
        target = self.defender_model.to(device).eval()
        kept = []
        for query, label in DataLoader(TensorDataset(queries, labels), batch_size=SEARCH_BATCH_SIZE, shuffle=False):
            kept.append((target(query.to(device)).argmax(dim=1).cpu() == label).numpy())
        return np.concatenate(kept).astype(np.int64)
