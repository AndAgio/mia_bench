import copy
import pathlib
import hashlib
import json
from dataclasses import asdict
# from dataclasses import dataclass, field
from src.utils.variables import (DEFAULT_MODELS_FOLDER, DEFAULT_RESUME_CKPTS_FOLDER, DEFAULT_LOG_FOLDER,
                                 DEFAULT_DATASETS_FOLDER, HAMP_PAPER_PARAMETERS, HAMP_FALLBACK_DATASET,
                                 LDL_CODE_N_QUERIES, LDL_PAPER_FLIP_PROBS, PURIFIER_PAPER_REFORMER,
                                 PURIFIER_FALLBACK_DATASET, MIST_PAPER_PARAMETERS, MIST_FALLBACK_DATASET,
                                 RELAXLOSS_CODE_PARAMETERS, RELAXLOSS_IMAGE_FALLBACK_DATASET,
                                 RELAXLOSS_NONIMAGE_FALLBACK_DATASET, WEIGHTED_SMOOTHING_PAPER_PLAIN_EPOCHS,
                                 MMD_PAPER_LAMBDAS, MMD_IMAGE_FALLBACK_DATASET, MMD_NONIMAGE_FALLBACK_DATASET,
                                 ADV_REG_PAPER_LAMBDAS, ADV_REG_IMAGE_FALLBACK_DATASET,
                                 ADV_REG_NONIMAGE_FALLBACK_DATASET, ADV_REG_CODE_ATTACKER_LR, ADV_REG_CODE_PENALTY,
                                 DATA_AUGMENTATION_FEATURE_MASK_PROB, DP_PAPER_DELTA, BOUNDARY_N_QUERIES, QEBA_REDUCTION_FACTOR,
                                 BINARY_FEATURE_DATASETS, NOISE_ROBUSTNESS_IMAGE_SIGMAS,
                                 NOISE_ROBUSTNESS_CODE_FLIPPED_FEATURES, NOISE_ROBUSTNESS_TABULAR_SIGMAS,
                                 NOISE_ROBUSTNESS_THRESHOLD_SAMPLES,
                                 YOQO_PAPER_STOP_LOSS, YOQO_PAPER_N_PAIRS, YOQO_PAPER_MAX_ITERATIONS,
                                 OSLO_PAPER_SOURCE_MODELS, OSLO_PAPER_VALIDATION_ARCHITECTURES,
                                 OSLO_PAPER_VALIDATION_COPIES, OSLO_FALLBACK_DATASET, OSLO_PAPER_REPLACEMENT,
                                 OSLO_PAPER_MAX_EPSILON, OSLO_PAPER_STAGES, OSLO_PAPER_THRESHOLD, OSLO_GA_STEPS,
                                 TABULAR_DATASETS, SYNTHETIC_DATASETS, SYNTHETIC_TRAIN_SHARE, SHARED_CODE_VERSION,
                                 PERCENTAGE_OF_DATA_TO_USE_FOR_TRAINING_SPLIT,
                                 PERCENTAGE_OF_DATA_TO_USE_FOR_VALIDATION_SPLIT,
                                 PERCENTAGE_OF_DATA_TO_USE_FOR_TEST_SPLIT,
                                 PERCENTAGE_OF_DATA_TO_USE_FOR_SHADOW_DATASETS, SAM_VARIANT_DEFAULTS)
from dataclasses import field
from pydantic.dataclasses import dataclass
from pydantic import ConfigDict, Field, ValidationError, TypeAdapter
from typing import Optional, Tuple, Union, Callable, List, Dict, Any, Annotated, Literal

import torch

Loss = Union[str, Callable[..., Any], torch.nn.Module]


@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class OptimizerConfigs:
    """The optimizer of a training: its name, learning rate, weight decay and momentum; extra holds the settings of
    the SAM-like optimizers."""
    name: str = 'sgd'
    lr: float = 0.01
    weight_decay: float = 5e-4
    momentum: float = 0.9
    nesterov: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class SchedulerConfigs:
    """The learning rate schedule of a training: its name, its number of epochs, and its own settings in extra."""
    name: str = 'cosine'
    epochs: int = 100
    extra: Dict[str, Any] = field(default_factory=dict)
    
def build_scheduler_configs_from_settings(settings: Any, mode: str = 'defender') -> SchedulerConfigs:
    """Return the learning rate schedule of the defender's or the attacker's trainings, with the settings that its
    name uses."""
    assert mode in ['defender', 'attacker'], f"Mode '{mode}' not available to build LR scheduler configurations!"
    name = settings.defender_lr_sched if mode == 'defender' else settings.attacker_lr_sched
    total_epochs = settings.defender_epochs if mode == 'defender' else settings.attacker_epochs
    extra = {}
    if name == 'warmup_step':
        extra['step_size'] = settings.defender_lr_step_size  if mode == 'defender' else settings.attacker_lr_step_size
        extra['step_gamma'] = settings.defender_lr_step_gamma if mode == 'defender' else settings.attacker_lr_step_gamma
        extra['warmup_multiplier'] = settings.defender_lr_warmup_multiplier if mode == 'defender' else settings.attacker_lr_warmup_multiplier
        extra['warmup_epochs'] = settings.defender_lr_warmup_epochs if mode == 'defender' else settings.attacker_lr_warmup_epochs
    elif name == 'warmup_exp':
        extra['exp_gamma'] = settings.defender_lr_exp_gamma if mode == 'defender' else settings.attacker_lr_exp_gamma
        extra['warmup_multiplier'] = settings.defender_lr_warmup_multiplier if mode == 'defender' else settings.attacker_lr_warmup_multiplier
        extra['warmup_epochs'] = settings.defender_lr_warmup_epochs if mode == 'defender' else settings.attacker_lr_warmup_epochs
    elif name == 'warmup_cosine':
        extra['cycle_step'] = settings.defender_lr_cycle_step if mode == 'defender' else settings.attacker_lr_cycle_step
        extra['cycle_gamma'] = settings.defender_lr_cycle_gamma if mode == 'defender' else settings.attacker_lr_cycle_gamma
        extra['cosine_min'] = settings.defender_lr_cosine_min if mode == 'defender' else settings.attacker_lr_cosine_min
        extra['warmup_multiplier'] = settings.defender_lr_warmup_multiplier if mode == 'defender' else settings.attacker_lr_warmup_multiplier
        extra['warmup_epochs'] = settings.defender_lr_warmup_epochs if mode == 'defender' else settings.attacker_lr_warmup_epochs
    elif name == 'step':
        extra['step_size'] = settings.defender_lr_step_size  if mode == 'defender' else settings.attacker_lr_step_size
        extra['step_gamma'] = settings.defender_lr_step_gamma if mode == 'defender' else settings.attacker_lr_step_gamma
    elif name == 'multistep':
        extra['step_milestones'] = settings.defender_lr_step_milestones  if mode == 'defender' else settings.attacker_lr_step_milestones
        extra['step_gamma'] = settings.defender_lr_step_gamma if mode == 'defender' else settings.attacker_lr_step_gamma
    elif name == 'exp':
        extra['exp_gamma'] = settings.defender_lr_exp_gamma if mode == 'defender' else settings.attacker_lr_exp_gamma
    elif name == 'cosine':
        extra['cosine_min'] = settings.defender_lr_cosine_min if mode == 'defender' else settings.attacker_lr_cosine_min
    elif name == 'const':
        pass
    else:
        raise ValueError(f"Learning rate scheduler '{name}' not available!")
    return SchedulerConfigs(name=name,
                            epochs=total_epochs,
                            extra=extra)


@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class TrainConfigs:
    """How one side trains its models: optimizer, schedule, batch size, loss, device and seed, and the folders of its
    checkpoints."""
    # Mandatory arguments (accept either dict or OptimizerConfigs/SchedulerConfigs)
    optimizer_config: Union[OptimizerConfigs, Dict[str, Any]]
    scheduler_config: Union[SchedulerConfigs, Dict[str, Any]]
    # Optional arguments with default values
    batch_size: Optional[int] = 256
    loss: Optional[Loss] = 'crossentropy'
    metrics: Optional[Tuple[Union[str, Callable[..., Any]], ...]] = ('multi_class_accuracy',)
    metric_to_track: Optional[str] = 'multi_class_accuracy'
    lr_sched: Optional[str] = 'const'
    device: Optional[str] = 'cpu'
    seed: Optional[int] = 12345
    # Maximum norm of the gradients, clipped before each optimizer step; unset, no clipping.
    grad_clip: Optional[float] = None
    # Train from scratch even when the checkpoint folder holds a training, and overwrite it. Unset, a finished training
    # is reused and an interrupted one continued.
    retrain: Optional[bool] = False
    # Only load a finished training, and raise if there is none: attack_defender.py's target.
    reuse_only: Optional[bool] = False
    ckpts_folder: Optional[pathlib.Path] = DEFAULT_MODELS_FOLDER
    resume_ckpts_folder: Optional[pathlib.Path] = DEFAULT_RESUME_CKPTS_FOLDER

    def __post_init__(self):
        """Turn dicts into the optimizer's and the schedule's configs, and the metrics into a tuple."""
        # normalize nested optimizer/scheduler configs
        if isinstance(self.optimizer_config, dict):
            self.optimizer_config = OptimizerConfigs(**self.optimizer_config)
        if isinstance(self.scheduler_config, dict):
            self.scheduler_config = SchedulerConfigs(**self.scheduler_config)

        # normalize metrics to a tuple
        if self.metrics is None:
            self.metrics = tuple()
        elif isinstance(self.metrics, (str, Callable)):
            self.metrics = (self.metrics,)
        elif isinstance(self.metrics, list):
            self.metrics = tuple(self.metrics)

        # metric_to_track must be one of metrics (if provided); otherwise keep as-is
        if self.metric_to_track is None and len(self.metrics) > 0:
            self.metric_to_track = self.metrics[0] if isinstance(self.metrics[0], str) else None

        # loss: allow str, callable, or nn.Module instance — nothing to coerce here
        # but keep a convenience hook: if the user passed a class (not instance) instantiate it without args
        try:
            from inspect import isclass
        except Exception:
            isclass = lambda x: False

        if isclass(self.loss) and not isinstance(self.loss, str):
            try:
                self.loss = self.loss()
            except Exception:
                # if instantiation fails, leave as provided
                pass


@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class ModelConfigs:
    """The architecture of one side's models, with the input channels (the features, for a tabular dataset), the
    number of classes and the image size."""
    # Mandatory arguments
    model_name: str
    im_channels: int
    num_classes: int
    im_size: Optional[Tuple[int, ...]]  # None for tabular datasets


@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class LogConfigs:
    """The name, folder and kind of one side's log: 'smart' writes to a file and the console, 'dumb' only prints."""
    # Mandatory arguments
    name: str
    # Optional arguments with default values
    log_folder: pathlib.Path = DEFAULT_LOG_FOLDER
    log_mode: str = 'smart'


@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class DatasetConfigs:
    """The dataset, its folder and properties, the seed of the split, and the shares of the defender and the
    attacker."""
    # Mandatory arguments
    name: str
    # Optional arguments with default values
    data_folder: pathlib.Path = DEFAULT_DATASETS_FOLDER
    im_size: Optional[Tuple[int, ...]] = None
    im_channels: Optional[int] = None
    num_classes: Optional[int] = None
    info: Optional[dict] = None
    seed: int = 12345
    # The seed that generates a synthetic dataset (see SYNTHETIC_DATASETS); None for the others, or 0.
    generation_seed: Optional[int] = None
    # Percentages of the dataset to use for the defender and attacker after merging
    def_split: float = 0.5
    att_split: float = 0.5

    def __post_init__(self):
        """Fill the image size, channels and number of classes that were not given, from the dataset's name."""
        if self.im_size is None:
            self.im_size = get_im_size_from_name(self.name)
        if self.im_channels is None:
            self.im_channels = get_im_channels_from_name(self.name)
        if self.num_classes is None:
            self.num_classes = get_num_classes_from_name(self.name)
        if self.info is None:
            self.info = get_dataset_info_from_name(self.name)

def get_dataset_info_from_name(dataset: str):
    """Return the input channels, image size and number of classes of a dataset."""
    info = {'im_channels': get_im_channels_from_name(dataset=dataset),
            'im_size': get_im_size_from_name(dataset=dataset),
            'num_classes': get_num_classes_from_name(dataset=dataset),}
    return info

def get_im_size_from_name(dataset: str):
    """Return a dataset's image size, None for a tabular dataset."""
    if dataset == 'cifar10':
        im_size = (32,32)
    elif dataset == 'cifar100':
        im_size = (32,32)
    elif dataset == 'svhn':
        im_size = (32, 32)
    elif dataset == 'fmnist':
        im_size = (28, 28)
    elif dataset == 'cinic10':
        im_size = (32, 32)
    elif dataset == 'gtsrb':
        im_size = (32, 32)
    elif dataset == 'imagenet':
        im_size = (224, 224)
    elif dataset == 'tinyimagenet':
        im_size = (64, 64)
    elif dataset in TABULAR_DATASETS:
        im_size = None  # For tabular datasets, the size is determined by the data itself
    else:
        raise ValueError('Dataset "{}" is not available!'.format(dataset))
    return im_size

def get_im_channels_from_name(dataset: str):
    """Return a dataset's image channels, or a tabular dataset's number of features."""
    if dataset == 'cifar10':
        im_channels = 3
    elif dataset == 'cifar100':
        im_channels = 3
    elif dataset == 'svhn':
        im_channels = 3
    elif dataset == 'fmnist':
        im_channels = 1
    elif dataset == 'cinic10':
        im_channels = 3
    elif dataset == 'imagenet':
        im_channels = 3
    elif dataset == 'tinyimagenet':
        im_channels = 3
    elif dataset == 'gtsrb':
        im_channels = 3
    elif dataset == 'news':
        im_channels = 134410
    elif dataset == 'purchase':
        im_channels = 600
    elif dataset == 'texas':
        im_channels = 6169
    elif dataset in SYNTHETIC_DATASETS:
        im_channels = SYNTHETIC_DATASETS[dataset]['sample_dimension']
    else:
        raise ValueError('Dataset "{}" is not available!'.format(dataset))
    return im_channels

def get_num_classes_from_name(dataset: str):
    """Return a dataset's number of classes."""
    if dataset == 'cifar10':
        num_classes = 10
    elif dataset == 'cifar100':
        num_classes = 100
    elif dataset == 'svhn':
        num_classes = 10
    elif dataset == 'fmnist':
        num_classes = 10
    elif dataset == 'cinic10':
        num_classes = 10
    elif dataset == 'imagenet':
        num_classes = 1000
    elif dataset == 'tinyimagenet':
        num_classes = 200
    elif dataset == 'gtsrb':
        num_classes = 43
    elif dataset == 'news':
        num_classes = 20
    elif dataset == 'purchase':
        num_classes = 100
    elif dataset == 'texas':
        num_classes = 100
    elif dataset == 'synthetic':
        num_classes = 2
    elif dataset == 'subclass_synthetic':
        num_classes = SYNTHETIC_DATASETS[dataset]['n_classes']
    else:
        raise ValueError('Dataset "{}" is not available!'.format(dataset))
    return num_classes


@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class AuditingDataConfigs:
    """The auditing samples: how many, the share of members, and the seed that draws them."""
    # Mandatory arguments
    n_auditing_samples: int
    # Optional arguments with default values
    in_perc: Optional[float] = 0.5
    seed: Optional[int] = 12345


@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class ShadowDataConfigs:
    """The shadow datasets: how many, online or offline, and the seed that draws them."""
    # Mandatory arguments
    n_shadow_datasets: int
    mode: str
    # Optional arguments with default values
    seed: Optional[int] = 12345


@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class EvaluationConfigs:
    """The last stage: how the attack's scores become membership decisions, and the samples that calibrate them."""
    decision_rules: List[str] = field(default_factory=lambda: ['calibrated'])
    calibration_fpr: float = 0.01
    # A number of samples, or a share of the attacker's data when strictly between 0 and 1.
    n_calibration_samples: Union[int, float] = 1000
    seed: int = 12345


@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class FullDataConfigs:
    """One side's data: the dataset, the auditing samples and the shadow datasets."""
    base: DatasetConfigs
    auditing: AuditingDataConfigs
    shadow: ShadowDataConfigs


@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class RobustMiaConfigs:
    """RobustMIA's settings (docs/attacks/robust.md)."""
    strategy: Literal["robust"] = "robust"
    mode: str = 'offline'
    # The paper's a (App. B.2.2), the slope of the offline approximation of the IN models; not a false-positive rate.
    # Unset, the paper's value for the dataset, or else tuned on the attacker's shadow models.
    a: Optional[Union[float, list[float]]] = None
    gamma: float = 2
    random_pop_size: int = 1000


@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class LiraMiaConfigs:
    """LiRA's settings (docs/attacks/lira.md): online or offline."""
    strategy: Literal["lira"] = "lira"
    mode: str = 'online'


@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class QuantileMiaConfigs:
    """The quantile regression attack's settings (docs/attacks/quantile.md)."""
    strategy: Literal["quantile"] = "quantile"
    mode: str = 'offline'
    n_quantile: int = 100
    low_quantile: float = 0.01
    high_quantile: float = 0.99 
    use_logscale: bool = False
    use_gaussian: bool = True
    quantile_alpha: float = 0.05
    val_split: Optional[float] = None


@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class NeuralMiaConfigs:
    """The neural attack's settings (docs/attacks/neural.md): its input and its attack model."""
    strategy: Literal["neural"] = "neural"
    mode: str = 'offline'
    neural_input_mode: str = 'logit'
    model_layers: list[int] = field(default_factory=lambda: [64, 32])
    model_epochs: int = 10
    model_lr: float = 0.01

@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class AttackRMiaConfigs:
    """Attack-R's settings (docs/attacks/attack_r_p.md)."""
    strategy: Literal["attack_r"] = "attack_r"
    mode: str = 'offline'
    r_alpha: float = 0.05
    r_score_type: str = 'loss'  # options: loss, confidence, entropy


@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class AttackPMiaConfigs:
    """Attack-P's settings (docs/attacks/attack_r_p.md)."""
    strategy: Literal["attack_p"] = "attack_p"
    mode: str = 'offline'
    p_alpha: float = 0.05
    p_score_type: str = 'loss'  # options: loss, confidence, entropy


@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class QebaConfigs:
    """How the QEBA searches of the boundary attacks reduce the space they search in."""
    reduction_mode: str = 'spatial'  # only for qeba variants
    reduction_factor: int = QEBA_REDUCTION_FACTOR  # only for qeba variants

@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class BoundaryMiaConfigs:
    """The search of the boundary attacks: the queries per sample, the search method and the norm of the distance."""
    n_queries: int = 1000
    mode: str = 'hsj' # hsj, hopskipjump, hopskip, hop, qeba, qeba-spatial, qeba-dct, qeba-pca (SBA), qeba-custom
    norm: Literal["l2", "linf"] = "l2"
    qeba: Optional[QebaConfigs] = None

@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class SupervisedBoundaryAttackConfig:
    """The supervised boundary attack's settings (docs/attacks/sba.md)."""
    strategy: Literal["sba"] = "sba"
    mode: str = 'offline'
    boundary: BoundaryMiaConfigs = field(default_factory=BoundaryMiaConfigs)

@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class UnsupervisedBoundaryAttackConfig:
    """The unsupervised boundary attack's settings (docs/attacks/uba.md)."""
    strategy: Literal["uba"] = "uba"
    mode: str = 'offline'
    boundary: BoundaryMiaConfigs = field(default_factory=BoundaryMiaConfigs)
    quantile: float = Field(default=0.5, ge=0, le=1)
    n_calibration_samples: int = Field(default=100, gt=0)

@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class NoiseRobustnessAttackConfig:
    """The noise robustness attack's settings (docs/attacks/noise_robustness.md)."""
    strategy: Literal["noise_robustness"] = "noise_robustness"
    mode: str = 'offline'
    n_queries: int = 5000
    # Gaussian noise, of std sigma, or bit flips, with probability sigma.
    noise: Literal["gaussian", "bit_flip"] = "gaussian"
    sigmas: Union[float, list[float]] = field(default_factory=lambda: list(NOISE_ROBUSTNESS_IMAGE_SIGMAS))
    # Members and non-members of the shadow model, each, on which the noise level and the threshold are chosen.
    threshold_samples_per_side: int = Field(default=NOISE_ROBUSTNESS_THRESHOLD_SAMPLES, gt=0)

@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class TransferAttackConfig:
    """The transfer attack's settings (docs/attacks/transfer.md)."""
    strategy: Literal["transfer"] = "transfer"
    mode: str = 'offline'
    feature_mode: str = 'loss' # options: loss, max_confidence, entropy

@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class OsloAttackConfig:
    """OSLO's surrogates and its search for each sample's query (docs/attacks/oslo.md); the defaults are the paper's."""
    strategy: Literal["oslo"] = "oslo"
    mode: str = 'offline'
    # Architectures of the source models, whose gradients craft the query, and of the validation models, whose
    # confidence stops the search; an entry 'random' draws an architecture.
    source_models: List[str] = field(default_factory=lambda: list(OSLO_PAPER_SOURCE_MODELS))
    validation_models: List[str] = field(default_factory=lambda: [
        architecture for architecture in OSLO_PAPER_VALIDATION_ARCHITECTURES
        for _ in range(OSLO_PAPER_VALIDATION_COPIES[OSLO_FALLBACK_DATASET])])
    # Stages of the budget (K), steps per stage (N), and the largest perturbation, as a share of the pixel range.
    K: int = Field(default=OSLO_PAPER_STAGES, ge=1)
    N: int = Field(default=OSLO_GA_STEPS, ge=1)
    max_epsilon: float = Field(default=OSLO_PAPER_MAX_EPSILON, ge=0)
    # The transfer method of each step: 'ifgsm', 'difgsm', 'mifgsm', 'tifgsm' or 'tdmifgsm'.
    ga_mode: str = 'difgsm'
    # The validation models' confidence in the true label below which the search stops (tau).
    threshold: float = Field(default=OSLO_PAPER_THRESHOLD, ge=0, le=1)
    # Queries per sample, the paper's multi-shot extension (Sec. 5.4): those at tau and at the next higher taus of the
    # list the rules choose among; the sample is a member when the target keeps its label on all. 1 is OSLO.
    shots: int = Field(default=1, ge=1)
    # The target's architecture, which random surrogate architectures leave out, as the paper's surrogates do.
    target_architecture: Optional[str] = None

@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class DHAttackConfig:
    """DHAttack's settings (docs/attacks/dh.md)."""
    strategy: Literal["dh"] = "dh"
    mode: str = 'offline'
    n_models: int = 32 # number of shadow models, all trained on the one shadow dataset (--n_shadows)
    n_queries: int = 30 # steps toward the fixed input, the most queries per sample and model (K)
    fixed_input_mode: str = 'white' # options: 'white', 'black', 'random'

@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class YoqoAttackConfig:
    """YOQO's search for the query sample (docs/attacks/yoqo.md); the defaults are the paper's online attack."""
    strategy: Literal["yoqo"] = "yoqo"
    mode: str = 'online'
    # Most iterations of the gradient descent that searches for the query.
    adv_opt_max_iter: int = YOQO_PAPER_MAX_ITERATIONS['online']
    # Its step size, in the dataset's normalized input space: the authors' code's.
    adv_opt_lr: float = 0.01
    # The search stops once its loss per in/out pair (online) or out-model (offline) is at most this.
    adv_opt_loss_threshold: float = YOQO_PAPER_STOP_LOSS['online'] / YOQO_PAPER_N_PAIRS
    # Weight of the out-models' loss online (the paper's Eq. 4), and of the distance to the sample offline (Eq. 5).
    alpha: float = Field(default=2, ge=0)
    gamma: float = Field(default=5, ge=0)

AttackConfigs = Annotated[
    Union[RobustMiaConfigs, LiraMiaConfigs, QuantileMiaConfigs, NeuralMiaConfigs, AttackRMiaConfigs, AttackPMiaConfigs,
        SupervisedBoundaryAttackConfig, UnsupervisedBoundaryAttackConfig, NoiseRobustnessAttackConfig, TransferAttackConfig,
        OsloAttackConfig, DHAttackConfig, YoqoAttackConfig],
    Field(discriminator="strategy")
]


@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class NoDefenseConfigs:
    """No-op defense."""
    strategy: Literal["none"] = "none"

@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class DPDefenseConfigs:
    """DP-SGD's settings (docs/defenses/dp.md)."""
    strategy: Literal["dp"] = "dp"
    noise_multiplier: float = 1.0
    max_grad_norm: float = 1.0
    clip_per_layer: bool = False
    grad_sample_mode: Literal['ghost', 'hooks', 'functorch'] = 'ghost'
    delta: float = DP_PAPER_DELTA
    # When set, Opacus picks the noise multiplier that reaches this epsilon at delta after all epochs.
    target_epsilon: Optional[float] = None

@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class MemGuardDefenseConfigs:
    """MemGuard's settings (docs/defenses/memguard.md)."""
    strategy: Literal["mem_guard"] = "mem_guard"
    budget: float = 0.1
    shadow_attacker_model_layers: list[int] = field(default_factory=lambda: [256, 128, 64])
    shadow_attacker_model_epochs: int = 400
    shadow_attacker_model_lr: float = 0.001
    randomness_quantization: float = 1e-3

@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class RelaxLossDefenseConfigs:
    """RelaxLoss's settings (docs/defenses/relax_loss.md)."""
    strategy: Literal["relax_loss"] = "relax_loss"
    # The official CIFAR-10 values. generate_configs_from_settings sets the dataset's (RELAXLOSS_CODE_PARAMETERS).
    relax_alpha: float = 1.0
    relax_upper: float = 1.0
    flatten_incorrect_only: bool = True

@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class AdvRegDefenseConfigs:
    """Adversarial regularization's settings (docs/defenses/adv_reg.md)."""
    strategy: Literal["adv_reg"] = "adv_reg"
    # Hidden sizes of a plain MLP attacker. None selects the paper's attack model (Fig. 3).
    shadow_attacker_model_layers: Optional[list[int]] = None
    # The paper's CIFAR-100 value. generate_configs_from_settings sets the dataset's (ADV_REG_PAPER_LAMBDAS).
    adv_lambda: float = 6.0
    shadow_attacker_k: int = 1
    attacker_lr: float = ADV_REG_CODE_ATTACKER_LR
    penalty: Literal['linear', 'log'] = ADV_REG_CODE_PENALTY

@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class MixupDefenseConfigs:
    """Mixup's settings (docs/defenses/mixup.md)."""
    strategy: Literal["mixup"] = "mixup"
    alpha: float = 1.0

@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class HampDefenseConfigs:
    """HAMP's settings (docs/defenses/hamp.md)."""
    strategy: Literal["hamp"] = "hamp"
    mode: str = 'full'  # options: 'train_only', 'test_only', 'full'
    # The paper's CIFAR-10 values. generate_configs_from_settings sets the dataset's (HAMP_PAPER_PARAMETERS).
    gamma: float = 0.95
    alpha: float = 0.001

    def __post_init__(self):
        """Reject a gamma outside [0, 1] and a negative alpha."""
        # The paper takes gamma in [0, 1] (Eq. 4): above 1 no soft label reaches the entropy threshold. A negative alpha
        # would reward confident predictions.
        if not 0 <= self.gamma <= 1:
            raise ValueError(f"Hamp requires 0 <= gamma <= 1, got gamma={self.gamma}")
        if self.alpha < 0:
            raise ValueError(f"Hamp requires alpha >= 0, got alpha={self.alpha}")

@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class SelenaDefenseConfigs:
    """SELENA's settings (docs/defenses/selena.md)."""
    strategy: Literal["selena"] = "selena"
    K: int = 25
    L: int = 10

    def __post_init__(self):
        """Reject an L outside 1 <= L < K."""
        # Every sample needs at least one teacher that never saw it (L >= 1) and one model trained on it (L < K).
        if not 1 <= self.L < self.K:
            raise ValueError(f"Selena requires 1 <= L < K, got K={self.K} and L={self.L}")

@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class MistDefenseConfigs:
    """MIST's settings (docs/defenses/mist.md)."""
    strategy: Literal["mist"] = "mist"
    # The paper's CIFAR-10 values (Table 7 and Section 4.1.2). generate_configs_from_settings sets the dataset's
    # (MIST_PAPER_PARAMETERS).
    num_submodels: int = 2
    split_method: str = 'random'  # options: 'random', 'stratified'
    submodel_epochs: int = 1
    lmbd: float = 3.5
    mix_up: bool = False
    alpha_mixup: float = 0.0

    def __post_init__(self):
        """Reject fewer than two sub-models."""
        # The alignment phase compares each sub-model with the average of the others, so there must be another one.
        if self.num_submodels < 2:
            raise ValueError(f"Mist requires num_submodels >= 2, got num_submodels={self.num_submodels}")

@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class WeightedSmoothingDefenseConfigs:
    """Weighted smoothing's settings (docs/defenses/weighted_smoothing.md)."""
    strategy: Literal["weighted_smoothing"] = "weighted_smoothing"
    sigma_noise: float = 0.1
    # The paper's value on image datasets. generate_configs_from_settings sets the dataset's
    # (WEIGHTED_SMOOTHING_PAPER_PLAIN_EPOCHS).
    plain_epochs: int = 2

@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class PurifierDefenseConfigs:
    """Purifier's settings (docs/defenses/purifier.md)."""
    strategy: Literal["purifier"] = "purifier"
    # The paper's CIFAR-10 values. generate_configs_from_settings sets the dataset's (PURIFIER_PAPER_REFORMER).
    reformer_latent_dim: int = 2
    reformer_hidden_dim: int = 32
    reformer_epochs: int = 100
    reformer_lr: float = 0.01
    reformer_batch_size: int = 256
    reformer_lambda: float = 0.1
    reformer_noise_sigma: float = 1.0
    noise_quantization: float = 1e-3
    swap_threshold: float = 0.01

@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class MmdDefenseConfigs:
    """MMD's settings (docs/defenses/mmd.md)."""
    strategy: Literal["mmd"] = "mmd"
    # The paper's CIFAR-10 value. generate_configs_from_settings sets the dataset's (MMD_PAPER_LAMBDAS).
    lmbd: float = 0.5
    use_mixup: bool = False
    mixup_alpha: float = 1.0

@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class LdlDefenseConfigs:
    """LDL's settings (docs/defenses/ldl.md)."""
    strategy: Literal["ldl"] = "ldl"
    # The values for Gaussian noise. generate_configs_from_settings sets the dataset's (LDL_CODE_N_QUERIES,
    # LDL_PAPER_FLIP_PROBS).
    n_queries: int = 200
    noise_type: Literal["normal", "bernoulli"] = "normal" # bernoulli flips binary features (purchase, texas)
    noise_scale: float = 0.02 # std of the Gaussian noise, in pixel units for images
    flip_prob: float = 0.0166 # probability of flipping each feature with Bernoulli noise

@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class DataAugmentationDefenseConfigs:
    """Data augmentation's settings (docs/defenses/data_augmentation.md)."""
    strategy: Literal["data_augmentation"] = "data_augmentation"
    horizontal_flip: float = 0.5
    rotation: float = 10
    erase_prob: float = 0.5
    # Pixels of padding before cropping back to the image size at a random position. None: no crops.
    crop_padding: Optional[int] = None
    # Tabular datasets, where the image transforms above do not apply. None: no flips, no noise.
    feature_mask_prob: float = DATA_AUGMENTATION_FEATURE_MASK_PROB
    feature_flip_prob: Optional[float] = None  # binary features (purchase, texas)
    feature_noise_std: Optional[float] = None


# One-of: only the selected strategy's fields are validated/available
DefenseConfigs = Annotated[
    Union[NoDefenseConfigs, DPDefenseConfigs, MemGuardDefenseConfigs, RelaxLossDefenseConfigs, 
        AdvRegDefenseConfigs, MixupDefenseConfigs, HampDefenseConfigs, SelenaDefenseConfigs, 
        MistDefenseConfigs, WeightedSmoothingDefenseConfigs, PurifierDefenseConfigs, MmdDefenseConfigs,
        LdlDefenseConfigs,
        DataAugmentationDefenseConfigs],
    Field(discriminator="strategy")
]


@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class DefenderConfigs:
    """Everything the defender needs: its run key, log, data, model, training and defense, and its folder."""
    hash: str
    log: LogConfigs
    dataset: FullDataConfigs
    model: ModelConfigs
    train: TrainConfigs
    defense: DefenseConfigs
    # The defender's folder, named by its run key: its settings and its trained models.
    folder: Optional[pathlib.Path] = None


@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class AttackerConfigs:
    """Everything the attacker needs: its run key, log and data, the architecture and training of its models, the
    attack, the decision rules, and its folder."""
    hash: str
    log: LogConfigs
    dataset: FullDataConfigs
    model: ModelConfigs
    train: TrainConfigs
    attack: AttackConfigs
    evaluation: EvaluationConfigs = field(default_factory=EvaluationConfigs)
    # The attacker's folder, named by its run key: its settings, its trained models and its shadow datasets. Unset,
    # the shadow datasets are drawn again rather than stored.
    folder: Optional[pathlib.Path] = None


@dataclass(config=ConfigDict(validate_assignment=True, arbitrary_types_allowed=True))
class ExperimentConfigs:
    """An experiment's configs: the defender's and the attacker's, and the experiment's run key."""
    hash: str
    defender: DefenderConfigs
    attacker: AttackerConfigs


# Settings of the SAM-like optimizers, without the defender_/attacker_ prefix of their command line options. They are
# passed to the optimizers through OptimizerConfigs.extra, None when not set.
SAM_SETTINGS = ['sam_rho', 'asam_eta', 'esam_beta', 'esam_gamma', 'wsam_gamma', 'looksam_k', 'looksam_alpha',
                'friendlysam_sigma', 'friendlysam_lambda']

# Modes of the attacks on which --n_shadows has no effect.
SBA_MODES = ['sba', 'sba_hopskipjump', 'sba_hsj', 'sba_hopskip', 'sba_hop',
             'sba_qeba', 'sba_qeba-spatial', 'sba_qeba-dct', 'sba_qeba-pca', 'sba_qeba-custom']
# UBA has no QEBA-PCA mode: QEBA builds that subspace from the gradients of a model the attacker owns, and UBA's
# attacker has neither a model nor data.
UBA_MODES = ['uba', 'uba_hopskipjump', 'uba_hsj', 'uba_hopskip', 'uba_hop',
             'uba_qeba', 'uba_qeba-spatial', 'uba_qeba-dct', 'uba_qeba-custom']
PMIA_MODES = ['pmia_loss', 'pmia_confidence', 'pmia_entropy']
NOISE_ROBUSTNESS_MODES = ['noise_robust', 'noise_robustness', 'noise_rob', 'nr']
TRANSFER_MODES = ['transfer_loss', 'transfer_confidence', 'transfer_entropy']
OSLO_MODES = ['oslo', 'oslo_ifgsm', 'oslo_difgsm', 'oslo_mifgsm', 'oslo_tifgsm', 'oslo_tdmifgsm']
# OSLO's transfer methods that transform images, which tabular data does not allow.
OSLO_IMAGE_ONLY_METHODS = ['difgsm', 'tifgsm', 'tdmifgsm']
DH_MODES = ['dh', 'dh_white', 'dh_black', 'dh_random', 'dh-attack', 'dh-attack_white', 'dh-attack_black',
            'dh-attack_random']
# These attacks always train one shadow model, whatever --n_shadows; UBA trains none.
ONE_SHADOW_MODEL_MODES = ['quantile'] + PMIA_MODES + SBA_MODES + NOISE_ROBUSTNESS_MODES + TRANSFER_MODES + OSLO_MODES
# --n_shadows is left out of these attacks' run keys, so that it cannot tell apart two runs of the same attack.
N_SHADOWS_UNUSED_MODES = ONE_SHADOW_MODEL_MODES + UBA_MODES


def oslo_architectures(settings: Any, tabular: bool) -> Tuple[List[str], List[str]]:
    """Return OSLO's source and validation architectures: the given lists, or unset, the paper's for the dataset.

    The paper's lists leave out the target's architecture: like the paper, which validates on ResNet18 in place of
    DenseNet121 against a DenseNet121 target, the library puts OSLO_PAPER_REPLACEMENT in its place. On tabular data,
    every surrogate is a tabular MLP, as many as the paper's CIFAR-10 lists hold. Entries 'random' are drawn by the
    attack.
    """
    copies = OSLO_PAPER_VALIDATION_COPIES.get(settings.dataset, OSLO_PAPER_VALIDATION_COPIES[OSLO_FALLBACK_DATASET])
    paper_source = list(OSLO_PAPER_SOURCE_MODELS)
    paper_validation = [architecture for architecture in OSLO_PAPER_VALIDATION_ARCHITECTURES for _ in range(copies)]
    if tabular:
        paper_source = ['tabular_mlp'] * len(paper_source)
        paper_validation = ['tabular_mlp'] * len(paper_validation)
    else:
        replace = lambda names: [OSLO_PAPER_REPLACEMENT if name == settings.defender_model else name for name in names]
        paper_source, paper_validation = replace(paper_source), replace(paper_validation)
    source = settings.attacker_oslo_source_models or paper_source
    validation = settings.attacker_oslo_validation_models or paper_validation
    if tabular:
        given = [name for name in source + validation if name not in ('tabular_mlp', 'random')]
        if given:
            raise ValueError(f'OSLO\'s surrogates on {settings.dataset} must be tabular models, got {given}.')
    return list(source), list(validation)


# Training settings that never change what a run trains: where it runs, whether to reuse, and where it writes. lr_sched
# is unused: the schedule is scheduler_config's.
UNKEYED_TRAIN_SETTINGS = ('device', 'retrain', 'reuse_only', 'ckpts_folder', 'resume_ckpts_folder',
                          'lr_sched')


def data_key_settings(base: DatasetConfigs, attacker: bool) -> Dict[str, Any]:
    """Return what decides one side's samples, for its run key: the dataset, the seed and the defender's share with its
    split into train, validation and test, the attacker's share for the attacker, and a synthetic dataset's generation
    settings."""
    data = {'dataset': base.name,
            'seed': base.seed,
            'defender_share': base.def_split,
            'defender_split_shares': {'train': PERCENTAGE_OF_DATA_TO_USE_FOR_TRAINING_SPLIT,
                                      'validation': PERCENTAGE_OF_DATA_TO_USE_FOR_VALIDATION_SPLIT,
                                      'test': PERCENTAGE_OF_DATA_TO_USE_FOR_TEST_SPLIT}}
    # The defender's sets do not depend on the attacker's share; the attacker's pool does.
    if attacker:
        data['attacker_share'] = base.att_split
    if base.name in SYNTHETIC_DATASETS:
        data['synthetic'] = {'settings': SYNTHETIC_DATASETS[base.name],
                             'train_share': SYNTHETIC_TRAIN_SHARE,
                             'seed': base.generation_seed or 0}
    return data


def train_key_settings(train: TrainConfigs) -> Dict[str, Any]:
    """Return the training settings of one side, for its run key: all of them but UNKEYED_TRAIN_SETTINGS. The settings
    of the SAM-like optimizers enter only with such an optimizer, with SAM_VARIANT_DEFAULTS, which fills the unset
    ones."""
    settings = asdict(train)
    for name in UNKEYED_TRAIN_SETTINGS:
        settings.pop(name)
    optimizer = settings['optimizer_config']
    if optimizer['name'] in ('sgd', 'adam', 'adamw'):
        optimizer['extra'] = {}
    else:
        optimizer['extra'] = {**optimizer['extra'], 'defaults': SAM_VARIANT_DEFAULTS}
    return settings


def run_key_settings(settings: Any, configs: 'ExperimentConfigs') -> Dict[str, Dict[str, Any]]:
    """Return the settings that each run key hashes, by side: 'defender', 'attacker' and 'experiment'.

    They are the resolved settings that decide what the side trains or computes, unset paper values included, with the
    version of each method and SHARED_CODE_VERSION. Folders, the device and the options of methods the run does not
    use are left out (docs/guide/reuse.md).
    """
    # Imported here: the defenses and the attacks import this module.
    from src.mia.defenses import get_defender_class
    from src.mia.attacks import get_attacker_class
    defender_class = get_defender_class(settings.defender_mode)
    attacker_class = get_attacker_class(settings.attacker_mode)
    defender, attacker = configs.defender, configs.attacker
    defender_settings = {'shared_code_version': SHARED_CODE_VERSION,
                         'data': data_key_settings(defender.dataset.base, attacker=False),
                         'model': asdict(defender.model),
                         'train': train_key_settings(defender.train),
                         'defense': defender_class.trained_model_key_settings(defender.defense)}
    shadows = {'mode': attacker.dataset.shadow.mode, 'share': PERCENTAGE_OF_DATA_TO_USE_FOR_SHADOW_DATASETS}
    if settings.attacker_mode not in N_SHADOWS_UNUSED_MODES:
        shadows['datasets'] = attacker.dataset.shadow.n_shadow_datasets
    attacker_settings = {'shared_code_version': SHARED_CODE_VERSION,
                         'data': data_key_settings(attacker.dataset.base, attacker=True),
                         'auditing': {'samples': attacker.dataset.auditing.n_auditing_samples,
                                      'member_share': attacker.dataset.auditing.in_perc},
                         # Held out of the shadow datasets.
                         'calibration_samples': attacker.evaluation.n_calibration_samples,
                         'shadows': shadows,
                         'model': asdict(attacker.model),
                         'train': train_key_settings(attacker.train),
                         'attack': {'attack': attacker.attack.strategy,
                                    'version': attacker_class.version,
                                    'settings': asdict(attacker.attack)}}
    # Models that learn from the target's answers fit one target and one defense (Quantile, DH, Transfer). A copy:
    # comparison_settings removes the seeds from each.
    if attacker_class.trains_on_target_answers:
        attacker_settings['target'] = {'defender': copy.deepcopy(defender_settings),
                                       'defense': defender_class.defense_key_settings(defender.defense)}
    # The decision rules act on the attack's scores, so they change only the experiment's results.
    experiment_settings = {'defender': defender_settings,
                           'defense': defender_class.defense_key_settings(defender.defense),
                           'attacker': attacker_settings,
                           'evaluation': {'decision_rules': attacker.evaluation.decision_rules,
                                          'calibration_fpr': attacker.evaluation.calibration_fpr}}
    return {'defender': defender_settings, 'attacker': attacker_settings, 'experiment': experiment_settings}


def run_key(key_settings: Dict[str, Any]) -> str:
    """Return a run key: the MD5 hash of the key settings, as JSON with sorted keys."""
    return hashlib.md5(json.dumps(key_settings, sort_keys=True).encode()).hexdigest()


def comparison_settings(experiment_key_settings: Dict[str, Any]) -> Dict[str, Any]:
    """Return the experiment's key settings without the run's seed (--seed, in each side's data and training).

    Two results whose comparison settings match come from runs that differ only in their seed:
    summarize_results.py --aggregate averages them. A synthetic dataset's seed (--synthetic_seed) stays: it changes
    the dataset.
    """
    settings = copy.deepcopy(experiment_key_settings)
    sides = [settings['defender'], settings['attacker']]
    # The attacks whose models learn from the target's answers key the target with them (run_key_settings).
    if 'target' in settings['attacker']:
        sides.append(settings['attacker']['target']['defender'])
    for side in sides:
        del side['data']['seed']
        del side['train']['seed']
    return settings


def get_hash_from_settings(settings: Any, mode: str = 'attacker') -> str:
    """Return the run key of one side, 'defender', 'attacker' or 'experiment', of the run that the settings describe."""
    assert mode in ['attacker', 'defender', 'experiment'], \
        f"Mode '{mode}' not recognized! Choose between 'attacker', 'defender' or 'experiment'."
    configs = generate_configs_from_settings(settings)
    return {'defender': configs.defender.hash, 'attacker': configs.attacker.hash, 'experiment': configs.hash}[mode]


def generate_configs_from_settings(settings: Any) -> ExperimentConfigs:
    """Build the configs of the defender and the attacker from the settings, with their run keys and folders."""
    defender_dataset_configs = DatasetConfigs(name=settings.dataset,
                                            data_folder=settings.datasets_folder,
                                            generation_seed=getattr(settings, 'synthetic_seed', None),
                                            seed=settings.seed,
                                            def_split=settings.defender_data_split_perc,
                                            att_split=settings.attacker_data_split_perc)
    attacker_auditing_configs = AuditingDataConfigs(n_auditing_samples=settings.n_auditing_samples,
                                                in_perc=settings.audit_in_perc,
                                                seed=settings.seed)
    attacker_shadow_configs = ShadowDataConfigs(n_shadow_datasets=settings.n_shadows,
                                                mode='online',
                                                seed=settings.seed)
    full_data_configs = FullDataConfigs(base=defender_dataset_configs,
                                        auditing=attacker_auditing_configs,
                                        shadow=attacker_shadow_configs)

    if settings.dataset in TABULAR_DATASETS:
        assert settings.defender_model in ['tabular_mlp'], f"Dataset '{settings.dataset}' only supports tabular models! Please change the defender model or the dataset."
        assert settings.attacker_model in ['tabular_mlp'], f"Dataset '{settings.dataset}' only supports tabular models! Please change the attacker model or the dataset."
    defender_model_configs = ModelConfigs(model_name=settings.defender_model,
                                        im_channels=defender_dataset_configs.im_channels,
                                        num_classes=defender_dataset_configs.num_classes,
                                        im_size=defender_dataset_configs.im_size)
    defender_optimizer_configs = OptimizerConfigs(name=settings.defender_optimizer,
                                                lr=settings.defender_lr,
                                                weight_decay=settings.defender_weight_decay,
                                                momentum=settings.defender_momentum,
                                                nesterov=settings.defender_nesterov,
                                                extra={name: getattr(settings, f'defender_{name}') for name in SAM_SETTINGS},)
    defender_scheduler_configs = build_scheduler_configs_from_settings(settings, mode='defender')
    defender_train_configs = TrainConfigs(optimizer_config=defender_optimizer_configs,
                                        scheduler_config=defender_scheduler_configs,
                                        # dp_config=defender_dp_config,
                                        batch_size=settings.defender_batch_size,
                                        device=settings.device,
                                        seed=settings.seed,
                                        retrain=settings.retrain in ('defender', 'all'))
    defender_log_configs = LogConfigs(name='defender',
                                    log_mode='smart')

    if settings.defender_mode in ['no', 'none', 'vanilla']:
        defender_defense_configs = NoDefenseConfigs()
    elif settings.defender_mode in ['dp', 'differential_privacy', 'differential-privacy']:
        delta = settings.defender_dp_delta
        if delta is None:
            delta = DP_PAPER_DELTA
        defender_defense_configs = DPDefenseConfigs(noise_multiplier=settings.defender_dp_noise_multiplier,
                                                    max_grad_norm=settings.defender_dp_max_grad_norm,
                                                    clip_per_layer=settings.defender_dp_clip_per_layer,
                                                    grad_sample_mode=settings.defender_dp_grad_sample_mode,
                                                    delta=delta,
                                                    target_epsilon=settings.defender_dp_epsilon)
    elif settings.defender_mode in ['mem_guard', 'memguard', 'mem-guard']:
        defender_defense_configs = MemGuardDefenseConfigs(shadow_attacker_model_layers=settings.defender_mem_guard_shadow_model_layers,
                                                        shadow_attacker_model_epochs=settings.defender_mem_guard_shadow_model_epochs,
                                                        shadow_attacker_model_lr=settings.defender_mem_guard_shadow_model_lr,
                                                        budget=settings.defender_mem_guard_budget,
                                                        randomness_quantization=settings.defender_mem_guard_randomness_quantization)
    elif settings.defender_mode in ['relax_loss', 'relaxloss', 'relax-loss']:
        # Unset options follow the per-modality choices of the paper (App. B.3) and of the official configs.
        is_image_dataset = settings.dataset not in TABULAR_DATASETS
        fallback = RELAXLOSS_IMAGE_FALLBACK_DATASET if is_image_dataset else RELAXLOSS_NONIMAGE_FALLBACK_DATASET
        official = RELAXLOSS_CODE_PARAMETERS.get(settings.dataset, RELAXLOSS_CODE_PARAMETERS[fallback])
        relax_alpha = settings.defender_relax_loss_alpha
        if relax_alpha is None:
            relax_alpha = official['relax_alpha']
        relax_upper = settings.defender_relax_loss_upper
        if relax_upper is None:
            relax_upper = official['relax_upper']
        relax_flatten = settings.defender_relax_loss_flatten
        if relax_flatten is None:
            relax_flatten = 'incorrect' if is_image_dataset else 'all'
        defender_defense_configs = RelaxLossDefenseConfigs(relax_alpha=relax_alpha,
                                                            relax_upper=relax_upper,
                                                            flatten_incorrect_only=relax_flatten == 'incorrect')
    elif settings.defender_mode in ['adv_reg', 'advreg', 'adv-reg']:
        # Unset lambda takes the paper's value for the dataset (Table 3), and unset attacker lr the authors' code's.
        adv_lambda = settings.defender_adv_reg_lambda
        if adv_lambda is None:
            is_image_dataset = settings.dataset not in TABULAR_DATASETS
            fallback = ADV_REG_IMAGE_FALLBACK_DATASET if is_image_dataset else ADV_REG_NONIMAGE_FALLBACK_DATASET
            adv_lambda = ADV_REG_PAPER_LAMBDAS.get(settings.dataset, ADV_REG_PAPER_LAMBDAS[fallback])
        attacker_lr = settings.defender_adv_reg_attacker_lr
        if attacker_lr is None:
            attacker_lr = ADV_REG_CODE_ATTACKER_LR
        # Unset penalty is the authors' code's (ADV_REG_CODE_PENALTY).
        penalty = settings.defender_adv_reg_penalty
        if penalty is None:
            penalty = ADV_REG_CODE_PENALTY
        defender_defense_configs = AdvRegDefenseConfigs(shadow_attacker_model_layers=settings.defender_adv_reg_shadow_attacker_model_layers,
                                                        adv_lambda=adv_lambda,
                                                        shadow_attacker_k=settings.defender_adv_reg_shadow_attacker_k,
                                                        attacker_lr=attacker_lr,
                                                        penalty=penalty)
    elif settings.defender_mode in ['mixup']:
        defender_defense_configs = MixupDefenseConfigs(alpha=settings.defender_mixup_alpha)
    elif settings.defender_mode in ['hamp_train', 'hamp_test', 'hamp_full', 'hamp']:
        if settings.defender_mode == 'hamp_train':
            hamp_mode = 'train_only'
        elif settings.defender_mode == 'hamp_test':
            hamp_mode = 'test_only'
        elif settings.defender_mode in ['hamp_full', 'hamp']:
            hamp_mode = 'full'
        else:
            raise ValueError('Hamp defense mode "{}" not recognized!'.format(settings.defender_mode))
        # Unset values follow the paper (Table III), which picks them per dataset.
        paper_gamma, paper_alpha = HAMP_PAPER_PARAMETERS.get(settings.dataset, HAMP_PAPER_PARAMETERS[HAMP_FALLBACK_DATASET])
        defender_defense_configs = HampDefenseConfigs(mode=hamp_mode,
                                                    gamma=paper_gamma if settings.defender_hamp_gamma is None else settings.defender_hamp_gamma,
                                                    alpha=paper_alpha if settings.defender_hamp_alpha is None else settings.defender_hamp_alpha)
    elif settings.defender_mode in ['selena']:
        defender_defense_configs = SelenaDefenseConfigs(K=settings.defender_selena_K,
                                                        L=settings.defender_selena_L)
    elif settings.defender_mode in ['mist', 'mist_mixup', 'mist-mixup']:
        mixup = settings.defender_mode in ['mist_mixup', 'mist-mixup']
        # Unset values follow the paper (Table 7), which picks them per dataset.
        paper_mist = MIST_PAPER_PARAMETERS.get(settings.dataset, MIST_PAPER_PARAMETERS[MIST_FALLBACK_DATASET])
        num_submodels = settings.defender_mist_num_submodels
        if num_submodels is None:
            num_submodels = paper_mist['num_submodels']
        lmbd = settings.defender_mist_lambda
        if lmbd is None:
            lmbd = paper_mist['lmbd']
        defender_defense_configs = MistDefenseConfigs(num_submodels=num_submodels,
                                                    split_method=settings.defender_mist_split_method,
                                                    submodel_epochs=settings.defender_mist_submodel_epochs,
                                                    lmbd=lmbd,
                                                    mix_up=mixup,
                                                    alpha_mixup=settings.defender_mixup_alpha if mixup else 0.0)
    elif settings.defender_mode in ['weighted_smoothing', 'weighted-smoothing', 'weighted_smooth', 'weighted-smooth', 'weightedsmoothing', 'weightedsmooth', 'ws']:
        # Unset plain epochs take the paper's value for image or non-image datasets (Sec. 5.4).
        plain_epochs = settings.defender_weighted_smoothing_plain_epochs
        if plain_epochs is None:
            is_image_dataset = settings.dataset not in TABULAR_DATASETS
            plain_epochs = WEIGHTED_SMOOTHING_PAPER_PLAIN_EPOCHS['image' if is_image_dataset else 'non_image']
        defender_defense_configs = WeightedSmoothingDefenseConfigs(sigma_noise=settings.defender_weighted_smoothing_sigma_noise,
                                                                plain_epochs=plain_epochs)
    elif settings.defender_mode in ['purifier']:
        # Unset reformer settings take the paper's values for the dataset (appendix), or CIFAR-10's.
        paper_reformer = PURIFIER_PAPER_REFORMER.get(settings.dataset,
                                                     PURIFIER_PAPER_REFORMER[PURIFIER_FALLBACK_DATASET])
        reformer = {}
        for name, paper_value in paper_reformer.items():
            value = getattr(settings, f'defender_purifier_{name}')
            reformer[name] = paper_value if value is None else value
        defender_defense_configs = PurifierDefenseConfigs(reformer_latent_dim=reformer['reformer_latent_dim'],
                                                        reformer_hidden_dim=reformer['reformer_hidden_dim'],
                                                        reformer_epochs=reformer['reformer_epochs'],
                                                        reformer_lr=reformer['reformer_lr'],
                                                        reformer_batch_size=settings.defender_purifier_reformer_batch_size,
                                                        reformer_lambda=settings.defender_purifier_reformer_lambda,
                                                        reformer_noise_sigma=settings.defender_purifier_reformer_noise_sigma,
                                                        noise_quantization=settings.defender_purifier_noise_quantization,
                                                        swap_threshold=settings.defender_purifier_swap_threshold)
    elif settings.defender_mode in ['mmd', 'mmd_mixup', 'mmd-mixup']:
        # Unset lambda takes the paper's value for the dataset (Table 5).
        mmd_lambda = settings.defender_mmd_lambda
        if mmd_lambda is None:
            is_image_dataset = settings.dataset not in TABULAR_DATASETS
            fallback = MMD_IMAGE_FALLBACK_DATASET if is_image_dataset else MMD_NONIMAGE_FALLBACK_DATASET
            mmd_lambda = MMD_PAPER_LAMBDAS.get(settings.dataset, MMD_PAPER_LAMBDAS[fallback])
        defender_defense_configs = MmdDefenseConfigs(lmbd=mmd_lambda,
                                                    use_mixup=True if settings.defender_mode in ['mmd_mixup', 'mmd-mixup'] else False,
                                                    # Unused without mixup, so that it does not change the run key.
                                                    mixup_alpha=(settings.defender_mixup_alpha
                                                                 if settings.defender_mode in ['mmd_mixup', 'mmd-mixup']
                                                                 else 0.0))
    elif settings.defender_mode in ['ldl']:
        # Bit-flip noise only suits binary features; every other dataset, news (TF-IDF) included, gets Gaussian noise.
        noise_type = "bernoulli" if settings.dataset in ["purchase", "texas"] else "normal"
        # Unset numbers of copies follow the authors' code, and unset flip probabilities the paper (Table 1). The flip
        # probability only matters for bit flips.
        ldl_n_queries = settings.defender_ldl_n_queries
        if ldl_n_queries is None:
            ldl_n_queries = LDL_CODE_N_QUERIES[noise_type]
        ldl_flip_prob = settings.defender_ldl_flip_prob
        if ldl_flip_prob is None:
            ldl_flip_prob = LDL_PAPER_FLIP_PROBS.get(settings.dataset, LDL_PAPER_FLIP_PROBS['purchase'])
        defender_defense_configs = LdlDefenseConfigs(n_queries=ldl_n_queries,
                                                    noise_type=noise_type,
                                                    noise_scale=settings.defender_ldl_noise_scale,
                                                    flip_prob=ldl_flip_prob)
    elif settings.defender_mode in ['data_augmentation', 'augmentation', 'data-augmentation', 'aug', 'dataaug', 'data_aug', 'augment']:
        # The feature options apply to tabular datasets, and bit flips to binary features only.
        tabular = get_im_size_from_name(settings.dataset) is None
        binary_features = settings.dataset in ["purchase", "texas"]
        for option, allowed in [('defender_augment_feature_mask_prob', tabular),
                                ('defender_augment_feature_flip_prob', binary_features),
                                ('defender_augment_feature_noise_std', tabular)]:
            if getattr(settings, option) is not None and not allowed:
                raise ValueError(f"--{option} does not apply to the {settings.dataset} dataset")
        feature_mask_prob = settings.defender_augment_feature_mask_prob
        if feature_mask_prob is None:
            feature_mask_prob = DATA_AUGMENTATION_FEATURE_MASK_PROB
        defender_defense_configs = DataAugmentationDefenseConfigs(horizontal_flip=settings.defender_augment_horizontal_flip_prob,
                                                                rotation=settings.defender_augment_rotation,
                                                                erase_prob=settings.defender_augment_erase_prob,
                                                                crop_padding=settings.defender_augment_crop_padding,
                                                                feature_mask_prob=feature_mask_prob,
                                                                feature_flip_prob=settings.defender_augment_feature_flip_prob,
                                                                feature_noise_std=settings.defender_augment_feature_noise_std)
    else:
        raise ValueError('Defense mode "{}" not recognized!'.format(settings.defender_mode))
    defender_configs = DefenderConfigs(hash='',
                                    dataset=full_data_configs,
                                    log=defender_log_configs,
                                    model=defender_model_configs,
                                    train=defender_train_configs,
                                    defense=defender_defense_configs)

    # attacker_dp_config = DPConfigs(use_dp=settings.att_use_dp,
    #                             noise_multiplier=settings.att_dp_noise_multiplier,
    #                             max_grad_norm=settings.att_dp_max_grad_norm,
    #                             clip_per_layer=settings.att_dp_clip_per_layer,
    #                             grad_sample_mode=settings.att_dp_grad_sample_mode)
    attacker_log_configs = LogConfigs(name='attacker',
                                    log_mode='smart')
    attacker_model_configs = ModelConfigs(model_name=settings.attacker_model,
                                            im_channels=defender_dataset_configs.im_channels,
                                            num_classes=defender_dataset_configs.num_classes,
                                            im_size=defender_dataset_configs.im_size)
    attacker_optimizer_configs = OptimizerConfigs(name=settings.attacker_optimizer,
                                                    lr=settings.attacker_lr,
                                                    weight_decay=settings.attacker_weight_decay,
                                                    momentum=settings.attacker_momentum,
                                                    nesterov=settings.attacker_nesterov,
                                                    extra={name: getattr(settings, f'attacker_{name}') for name in SAM_SETTINGS},)
    attacker_scheduler_configs = build_scheduler_configs_from_settings(settings, mode='attacker')
    attacker_train_configs = TrainConfigs(optimizer_config=attacker_optimizer_configs,
                                            scheduler_config=attacker_scheduler_configs,
                                            # dp_config=attacker_dp_config,
                                            batch_size=settings.attacker_batch_size,
                                            loss=settings.attacker_loss,
                                            metrics=settings.perf_metrics,
                                            metric_to_track=settings.perf_metric_to_track,
                                            device=settings.device,
                                            seed=settings.seed,
                                            retrain=settings.retrain in ('attacker', 'all'))
    

    if settings.attacker_mode in ['online_robust', 'offline_robust', 'on_robust', 'off_robust']:
        robust_mode = 'online' if settings.attacker_mode in ['online_robust', 'on_robust'] else 'offline'
        attack_configs = RobustMiaConfigs(mode=robust_mode,
                                        a=settings.attacker_robust_a,
                                        gamma=settings.attacker_robust_gamma,
                                        random_pop_size=settings.attacker_robust_rand_pop_size)
        attacker_shadow_configs.mode = robust_mode
    elif settings.attacker_mode in ['lira', 'online_lira', 'offline_lira']:
        # lira is the online attack, its only mode before offline_lira.
        lira_mode = 'offline' if settings.attacker_mode == 'offline_lira' else 'online'
        attack_configs = LiraMiaConfigs(mode=lira_mode)
        attacker_shadow_configs.mode = lira_mode
    elif settings.attacker_mode == 'quantile':
        # Unset, the loss picks the epoch: the regression model is the one with the lowest validation loss. No other
        # metric is logged: after training, the attack logs its false-positive rate on the validation split instead.
        attacker_train_configs.metric_to_track = None
        attacker_train_configs.metrics = []
        attack_configs = QuantileMiaConfigs(mode='offline',
                                            n_quantile=settings.attacker_quantile_n,
                                            low_quantile=settings.attacker_quantile_low,
                                            high_quantile=settings.attacker_quantile_high,
                                            use_logscale=settings.attacker_quantile_use_logscale,
                                            use_gaussian=settings.attacker_quantile_use_gaussian,
                                            quantile_alpha=settings.attacker_quantile_alpha,
                                            val_split=settings.attacker_quantile_val_split)
        attacker_shadow_configs.mode = 'offline'
    elif settings.attacker_mode in ['neural_feat', 'neural_prob', 'neural_logit',
                                    'online_neural_feat', 'online_neural_prob', 'online_neural_logit']:
        # neural_* is the paper's attack, with shadow datasets disjoint from the audited samples; online_neural_* puts
        # each audited sample in half of them, as online LiRA does.
        neural_mode = 'online' if settings.attacker_mode.startswith('online_') else 'offline'
        neural_input_mode = settings.attacker_mode.split('_')[-1]
        attack_configs = NeuralMiaConfigs(mode=neural_mode,
                                        neural_input_mode=neural_input_mode,
                                        model_layers=settings.attacker_neural_model_layers,
                                        model_epochs=settings.attacker_neural_model_epochs,
                                        model_lr=settings.attacker_neural_model_lr)
        attacker_shadow_configs.mode = neural_mode
    elif settings.attacker_mode in ['rmia_loss', 'rmia_confidence', 'rmia_entropy']:
        score_type = settings.attacker_mode.split('_')[-1]
        attack_configs = AttackRMiaConfigs(mode='offline',
                                        r_alpha=settings.attacker_rmia_alpha,
                                        r_score_type=score_type)
        attacker_shadow_configs.mode = 'offline'
    elif settings.attacker_mode in PMIA_MODES:
        score_type = settings.attacker_mode.split('_')[-1]
        attack_configs = AttackPMiaConfigs(mode='offline',
                                        p_alpha=settings.attacker_pmia_alpha,
                                        p_score_type=score_type)
        attacker_shadow_configs.mode = 'offline'
    elif settings.attacker_mode in SBA_MODES:
        if settings.attacker_mode in ['sba', 'sba_hopskipjump', 'sba_hsj', 'sba_hopskip', 'sba_hop']:
            bound_mode = 'hop_skip_jump'
        elif settings.attacker_mode in ['sba_qeba', 'sba_qeba-spatial', 'sba_qeba-dct', 'sba_qeba-pca', 'sba_qeba-custom']:
            bound_mode = 'qeba'
            qeba_reduction_mode = settings.attacker_mode.split('-')[-1] if '-' in settings.attacker_mode else 'spatial'
            factor = settings.attacker_boundary_qeba_reduction_factor
            qeba_configs = QebaConfigs(reduction_mode=qeba_reduction_mode,
                                        reduction_factor=(QEBA_REDUCTION_FACTOR if factor is None else factor))
        else:
            raise ValueError('Supervised Boundary Attack mode "{}" not recognized!'.format(settings.attacker_mode))
        n_queries = settings.attacker_boundary_n_queries
        boundary_configs = BoundaryMiaConfigs(n_queries=BOUNDARY_N_QUERIES if n_queries is None else n_queries,
                                            mode=bound_mode,
                                            norm=settings.attacker_boundary_norm,
                                            qeba=qeba_configs if bound_mode == 'qeba' else None)
        attack_configs = SupervisedBoundaryAttackConfig(boundary=boundary_configs,
                                                        mode='offline')
        attacker_shadow_configs.mode = 'offline'
    elif settings.attacker_mode in UBA_MODES:
        if settings.attacker_mode in ['uba', 'uba_hopskipjump', 'uba_hsj', 'uba_hopskip', 'uba_hop']:
            bound_mode = 'hop_skip_jump'
        elif settings.attacker_mode in ['uba_qeba', 'uba_qeba-spatial', 'uba_qeba-dct', 'uba_qeba-custom']:
            bound_mode = 'qeba'
            qeba_reduction_mode = settings.attacker_mode.split('-')[-1] if '-' in settings.attacker_mode else 'spatial'
            factor = settings.attacker_boundary_qeba_reduction_factor
            qeba_configs = QebaConfigs(reduction_mode=qeba_reduction_mode,
                                        reduction_factor=(QEBA_REDUCTION_FACTOR if factor is None else factor))
        else:
            raise ValueError('Unsupervised Boundary Attack mode "{}" not recognized!'.format(settings.attacker_mode))
        n_queries = settings.attacker_boundary_n_queries
        boundary_configs = BoundaryMiaConfigs(n_queries=BOUNDARY_N_QUERIES if n_queries is None else n_queries,
                                        mode=bound_mode,
                                        norm=settings.attacker_boundary_norm,
                                        qeba=qeba_configs if bound_mode == 'qeba' else None)
        attack_configs = UnsupervisedBoundaryAttackConfig(boundary=boundary_configs,
                                                        mode='offline',
                                                        quantile=settings.attacker_boundary_quantile,
                                                        n_calibration_samples=settings.attacker_boundary_calibration_samples)
        attacker_shadow_configs.mode = 'offline'
    
    elif settings.attacker_mode in NOISE_ROBUSTNESS_MODES:
        # Binary features are flipped, as in the paper (Sec. 3.4); every other dataset gets Gaussian noise.
        noise = "bit_flip" if settings.dataset in BINARY_FEATURE_DATASETS else "gaussian"
        sigmas = settings.attacker_noise_robust_sigmas
        if sigmas is None:
            if noise == "bit_flip":
                n_features = get_im_channels_from_name(settings.dataset)
                sigmas = [flipped / n_features for flipped in NOISE_ROBUSTNESS_CODE_FLIPPED_FEATURES]
            elif get_im_size_from_name(settings.dataset) is not None:
                sigmas = list(NOISE_ROBUSTNESS_IMAGE_SIGMAS)
            else:
                sigmas = list(NOISE_ROBUSTNESS_TABULAR_SIGMAS)
        if noise == "bit_flip" and not all(0 <= sigma <= 1 for sigma in sigmas):
            raise ValueError(f"--attacker_noise_robust_sigmas are flip probabilities on {settings.dataset}, so they "
                             f"must lie in [0, 1], got {sigmas}")
        attack_configs = NoiseRobustnessAttackConfig(
            n_queries=settings.attacker_noise_robust_n_queries, noise=noise, sigmas=sigmas,
            threshold_samples_per_side=settings.attacker_noise_robust_threshold_samples)
        attacker_shadow_configs.mode = 'offline'
    elif settings.attacker_mode in TRANSFER_MODES:
        feature_mode = settings.attacker_mode.split('_')[-1]
        if feature_mode == 'confidence':
            feature_mode = 'max_confidence'
        attack_configs = TransferAttackConfig(feature_mode=feature_mode)
        attacker_shadow_configs.mode = 'offline'
    elif settings.attacker_mode in OSLO_MODES:
        tabular = get_im_size_from_name(settings.dataset) is None
        # Plain `oslo` takes input diversity on images, and plain iterative FGSM on tabular data.
        ga_mode = settings.attacker_mode.split('_')[-1] if '_' in settings.attacker_mode else (
            'ifgsm' if tabular else 'difgsm')
        if tabular and ga_mode in OSLO_IMAGE_ONLY_METHODS:
            raise ValueError(f"OSLO's {ga_mode} transforms images, so it cannot run on {settings.dataset}: choose "
                             f"oslo_ifgsm or oslo_mifgsm.")
        source_models, validation_models = oslo_architectures(settings, tabular)
        attack_configs = OsloAttackConfig(source_models=source_models,
                                        validation_models=validation_models,
                                        K=settings.attacker_oslo_K,
                                        N=settings.attacker_oslo_N,
                                        max_epsilon=settings.attacker_oslo_max_epsilon,
                                        ga_mode=ga_mode,
                                        threshold=settings.attacker_oslo_threshold,
                                        shots=settings.attacker_oslo_shots,
                                        target_architecture=settings.defender_model)
        attacker_shadow_configs.mode = 'offline'
    elif settings.attacker_mode in DH_MODES:
        fixed_input_mode = settings.attacker_mode.split('_')[-1] if '_' in settings.attacker_mode else 'white'
        attack_configs = DHAttackConfig(n_models=settings.n_shadows,
                                        n_queries=settings.attacker_dh_n_queries,
                                        fixed_input_mode=fixed_input_mode)
        attacker_shadow_configs.mode = 'offline'
        # The --n_shadows shadow models all train on one shadow dataset.
        attacker_shadow_configs.n_shadow_datasets = 1
    elif settings.attacker_mode in ['online_yoqo', 'offline_yoqo', 'on_yoqo', 'off_yoqo', 'yoqo']:
        yoqo_mode = 'online' if settings.attacker_mode in ['online_yoqo', 'on_yoqo'] else 'offline'
        # Unset, the search stops as in the paper for the mode, its loss taken per pair or out-model.
        max_iter = settings.attacker_yoqo_adv_opt_max_iter
        threshold = settings.attacker_yoqo_adv_opt_loss_threshold
        attack_configs = YoqoAttackConfig(
            mode=yoqo_mode,
            adv_opt_max_iter=YOQO_PAPER_MAX_ITERATIONS[yoqo_mode] if max_iter is None else max_iter,
            adv_opt_lr=settings.attacker_yoqo_adv_opt_lr,
            adv_opt_loss_threshold=(YOQO_PAPER_STOP_LOSS[yoqo_mode] / YOQO_PAPER_N_PAIRS if threshold is None
                                    else threshold),
            alpha=settings.attacker_yoqo_alpha,
            gamma=settings.attacker_yoqo_gamma)
        attacker_shadow_configs.mode = yoqo_mode
    else:
        raise ValueError('Attack mode "{}" not recognized!'.format(settings.attacker_mode))
    if settings.attacker_mode in ONE_SHADOW_MODEL_MODES:
        attacker_shadow_configs.n_shadow_datasets = 1
    attacker_configs = AttackerConfigs(hash='',
                                        log=attacker_log_configs,
                                        dataset=full_data_configs,
                                        model=attacker_model_configs,
                                        train=attacker_train_configs,
                                        attack=attack_configs,
                                        evaluation=EvaluationConfigs(
                                            decision_rules=settings.decision_rule,
                                            calibration_fpr=settings.calibration_fpr,
                                            n_calibration_samples=settings.n_calibration_samples,
                                            seed=settings.seed))
    
    experiment_configs = ExperimentConfigs(hash='',
                                            defender=defender_configs,
                                            attacker=attacker_configs)
    # Each side's folder is named by its run key, a hash of what it trains or computes (run_key_settings).
    keys = {side: run_key(key_settings)
            for side, key_settings in run_key_settings(settings, experiment_configs).items()}
    experiment_configs.hash = keys['experiment']
    for side, configs in (('defender', defender_configs), ('attacker', attacker_configs)):
        configs.hash = keys[side]
        configs.folder = settings.out_folder/f'{side}s'/keys[side]
        configs.train.ckpts_folder = configs.folder/'ckpts'
        configs.train.resume_ckpts_folder = configs.folder/'resume_ckpts'
        configs.log.log_folder = settings.out_folder/'experiments'/keys['experiment']/'logs'
    return experiment_configs
