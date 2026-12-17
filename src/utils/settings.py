import argparse
import json
import os
import pathlib
from src.utils.configs import generate_configs_from_settings, run_key_settings
from src.utils.locks import replace_atomically
from src.utils.training_defaults import apply_training_defaults
from .variables import QUANTILE_DEFAULT_VAL_SPLIT, QUANTILE_TAIL_HIGH, QUANTILE_TAIL_LEVELS, QUANTILE_TAIL_LOW
from .variables import BOUNDARY_N_QUERIES, QEBA_REDUCTION_FACTOR, NOISE_ROBUSTNESS_THRESHOLD_SAMPLES
from .variables import YOQO_PAPER_MAX_ITERATIONS, YOQO_PAPER_N_PAIRS, YOQO_PAPER_STOP_LOSS
from .variables import (OSLO_PAPER_SOURCE_MODELS, OSLO_PAPER_VALIDATION_ARCHITECTURES, OSLO_PAPER_VALIDATION_COPIES,
                        OSLO_PAPER_REPLACEMENT, OSLO_PAPER_MAX_EPSILON, OSLO_PAPER_STAGES, OSLO_PAPER_THRESHOLD,
                        OSLO_GA_STEPS)
from .variables import SAM_VARIANT_DEFAULTS, DP_SAT_PAPER_RHO
from .variables import DECISION_RULES, DEFAULT_DATASETS_FOLDER, DEFAULT_OUT_FOLDER
from .variables import DEFAULT_IMAGE_MODEL, DEFAULT_TABULAR_MODEL, TABULAR_DATASETS


# Ends the help of the training options whose default depends on the dataset.
UNSET_TRAINING_DEFAULT = "; unset, the dataset's default (src/utils/training_defaults.py)"


def sam_setting_help(name: str) -> str:
    """Return the help of a setting of the SAM-like optimizers, the same for the defender and the attacker, with the
    default that an unset setting takes from SAM_VARIANT_DEFAULTS."""
    defaults = SAM_VARIANT_DEFAULTS
    helps = {
        'sam_rho': ('SAM, ESAM, WSAM, LookSAM, F-SAM and their adaptive versions: radius of the weight '
                    f"perturbation. Unset: {defaults['sam_rho']:g}, or {defaults['adaptive_sam_rho']:g} for the "
                    'adaptive versions'),
        'asam_eta': ('Adaptive versions (ASAM): eta in the normalization abs(w) + eta of the weights, for stability. '
                     f"Unset: {defaults['asam_eta']:g}"),
        'esam_beta': ('ESAM: probability that each parameter tensor is perturbed, in stochastic weight '
                      f"perturbation; 1 switches it off. Unset: {defaults['esam_beta']:g}"),
        'esam_gamma': ('ESAM: share of the batch used for the update, the samples whose loss the perturbation '
                       f"increases the most; 1 switches the selection off. Unset: {defaults['esam_gamma']:g}"),
        'wsam_gamma': ('WSAM: weight of the sharpness term, added to the loss gamma / (1 - gamma) times. '
                       f"Unset: {defaults['wsam_gamma']:g}"),
        'looksam_k': f"LookSAM: number of steps between two SAM steps. Unset: {defaults['looksam_k']}",
        'looksam_alpha': ('LookSAM: norm of the reused sharpness component relative to the gradient norm. '
                          f"Unset: {defaults['looksam_alpha']:g}"),
        'friendlysam_sigma': ('F-SAM: how much of the moving average of the gradients is removed from the '
                              f"perturbation direction. Unset: {defaults['friendlysam_sigma']:g}"),
        'friendlysam_lambda': ('F-SAM: decay of the moving average of the gradients. '
                               f"Unset: {defaults['friendlysam_lambda']:g}"),
    }
    return helps[name]


# Ends the help of --defender_model and --attacker_model.
UNSET_MODEL_DEFAULT = (f". Unset: {DEFAULT_TABULAR_MODEL} on the tabular datasets ({', '.join(TABULAR_DATASETS)}), "
                       f"{DEFAULT_IMAGE_MODEL} on the others")


def apply_model_defaults(settings):
    """Give an unset --defender_model or --attacker_model the default of the dataset's kind: DEFAULT_TABULAR_MODEL on
    the tabular datasets, DEFAULT_IMAGE_MODEL on the image datasets."""
    default = DEFAULT_TABULAR_MODEL if settings.dataset in TABULAR_DATASETS else DEFAULT_IMAGE_MODEL
    for option in ('defender_model', 'attacker_model'):
        if getattr(settings, option, None) is None:
            setattr(settings, option, default)
    return settings


class SettingsParser(argparse.ArgumentParser):
        """The benchmark's argument parser: after parsing, unset models and training options take their dataset's
        defaults."""
        def parse_known_args(self, args=None, namespace=None):
                """Parse the arguments, then fill the unset models and training options (see apply_model_defaults
                and src/utils/training_defaults.py)."""
                namespace, extras = super().parse_known_args(args, namespace)
                apply_model_defaults(namespace)
                apply_training_defaults(namespace)
                return namespace, extras


def count_or_share(value: str):
    """Parse a whole number of samples, or a share of the attacker's data strictly between 0 and 1."""
    number = float(value)
    if 0 < number < 1:
        return number
    if number >= 0 and number.is_integer():
        return int(number)
    raise argparse.ArgumentTypeError(f'expected a whole number of samples or a share between 0 and 1, got {value}')


def gather_settings():
        """Return the settings given on the command line."""
        return build_parser().parse_args()


def build_parser() -> argparse.ArgumentParser:
        """Return the parser of the command-line options of run.py, train_defender.py and attack_defender.py."""
        # Training settings
        parser = SettingsParser(description='MIA Benchmarking code')
        
        # Dataset parameters
        parser.add_argument("--dataset", type=str, default="cifar100",
                                help="Dataset of the experiment, split between the defender and the attacker",
                                choices=["cifar10", "cifar100", "svhn", "fmnist", "cinic10", "imagenet", "tinyimagenet", "gtsrb",
                                        "purchase", "texas", "news", "synthetic", "subclass_synthetic"],)
        # parser.add_argument("--val_split", type=float, default=0.2,
        #                         help="percentage of training data to use for validation during defender model training",)
        parser.add_argument("--defender_data_split_perc", type=float, default=0.5,
                                help="Share of the whole dataset given to the defender, which splits it into its training, validation and test sets (see PERCENTAGE_OF_DATA_TO_USE_FOR_*_SPLIT in src/utils/variables.py). With --attacker_data_split_perc, at most 1 in total: any rest is left unused, with a warning",)
        parser.add_argument("--attacker_data_split_perc", type=float, default=0.5,
                                help="Share of the whole dataset given to the attacker, for its shadow datasets. With --defender_data_split_perc, at most 1 in total: any rest is left unused, with a warning",)
        parser.add_argument('--n_auditing_samples', type=int, default=2000,
                                help="Number of samples whose membership the attack infers: members from the "
                                     "target's training set and non-members from the defender's test set")
        parser.add_argument('--audit_in_perc', type=float, default=0.5,
                                help="Share of the auditing samples that are members, between 0 and 1")
        parser.add_argument('--n_calibration_samples', type=count_or_share, default=1000,
                                help="Samples held out of the attacker's share as known non-members of the "
                                     "target, to calibrate decision thresholds: a number, or a share of the "
                                     "attacker's data between 0 and 1 (e.g. 0.2), for an attacker with little data. "
                                     "Like the auditing samples, they are in no shadow dataset offline and in "
                                     "exactly half of them online. 0 holds none out, which leaves only the oracle "
                                     "rule and the attack rule of attacks with a rule of their own")
        parser.add_argument('--decision_rule', type=str, nargs='+', default=['calibrated'], choices=DECISION_RULES,
                                help="How the attack's scores become membership decisions, which set accuracy, "
                                     "precision, recall, F1 and the per-sample predictions (AUC and TPR at fixed "
                                     "FPR do not depend on it). calibrated: the threshold that a share "
                                     "--calibration_fpr of the calibration samples exceed, the same rule for every "
                                     "attack (YOQO, whose scores are its decisions, keeps them). attack: the "
                                     "attack's own rule, as in its paper, or calibrated for "
                                     "attacks without one (LiRA, RMIA, and DHAttack on tabular data). "
                                     "oracle: the threshold maximizing TPR - FPR on the auditing labels, the "
                                     "strongest attacker a defender may face. Several rules give one result each, "
                                     "from the same scores")
        parser.add_argument('--calibration_fpr', type=float, default=0.01,
                                help='False-positive rate that the calibrated decision rule allows on the calibration samples')
        parser.add_argument('--seed', type=int, default=12345,
                                help="Random seed of the data split, of the auditing, calibration and shadow samples, "
                                     "and of the defender's and the attacker's training")
        parser.add_argument('--synthetic_seed', type=int, default=None,
                                help="Seed that generates a synthetic dataset (--dataset synthetic or "
                                     "subclass_synthetic) with its settings in SYNTHETIC_DATASETS, in "
                                     "src/utils/variables.py: each seed gives a dataset of its own. Unset: 0")


        # Model parameters
        parser.add_argument("--defender_model", default=None,
                                help="Architecture of the target model" + UNSET_MODEL_DEFAULT,
                                choices=["resnet18", "resnet34", "resnet50", "resnet101", "resnet152",
                                        'wideresnet_16_8', 'wideresnet_28_2', 'wideresnet_28_10', 'wideresnet_50_2', 'wideresnet_101_2',
                                        "inception_v3",
                                        "densenet121", "resnext50", "shufflenet_v2", "preact_resnet18",
                                        "efficientnet_b0", "regnety_400mf", "convnext_tiny", "mobilenet_v2",
                                        "vgg11", "vgg13", "vgg16", "vgg19", 
                                        "mobile_small", "mobile_large", 
                                        "vit",
                                        "tabular_mlp",],)
        # parser.add_argument("--visualize_model", action="store_true", default=False,
        #                     help="whether to visualize the plot of the NN or not (for debugging)",)

        # Training parameters 
        parser.add_argument('--defender_optimizer', type=str, required=False, default=None,
                                help="Optimizer: sgd, adam, adamw or a SAM-like one" + UNSET_TRAINING_DEFAULT)
        parser.add_argument('--defender_epochs', type=int, default=None,
                                help="Max number of epochs to train" + UNSET_TRAINING_DEFAULT)
        parser.add_argument('--defender_batch_size', type=int, required=False, default=None,
                                help="Batch size for training" + UNSET_TRAINING_DEFAULT)
        parser.add_argument('--defender_loss', type=str, required=False, default='crossentropy',
                                help='loss to be used for training', choices=['crossentropy'])
        parser.add_argument('--perf_metrics', type=str, nargs="+", required=False, default=['accuracy'],
                                help='performance metrics to be used for training', choices=['accuracy', 'mse', 'mae', 'rmse'])
        parser.add_argument('--perf_metric_to_track', type=str, required=False, default='accuracy',
                                help='performance metric to track best model while training', choices=['accuracy', 'mse', 'mae', 'rmse'])
        parser.add_argument('--defender_lr', type=float, required=False, default=None,
                                help="Learning rate" + UNSET_TRAINING_DEFAULT)
        parser.add_argument('--defender_lr_sched', type=str, required=False, default=None,
                                help="Learning rate scheduler" + UNSET_TRAINING_DEFAULT,
                                choices=['const', 'step', 'multistep', 'exp', 'cosine', 'warmup_step', 'warmup_exp',
                                         'warmup_cosine'])
        parser.add_argument('--defender_lr_step_size', type=int, required=False, default=50,
                                help='Epochs between two decays of the step and warmup_step schedulers')
        parser.add_argument('--defender_lr_step_gamma', type=float, required=False, default=0.1,
                                help='Factor of each decay of the step, multistep and warmup_step schedulers')
        parser.add_argument('--defender_lr_warmup_multiplier', type=float, required=False, default=1,
                                help=('Multiple of the learning rate that the warmup_step, warmup_exp and '
                                     'warmup_cosine schedulers warm up to, at least 1. With 1, warmup_step and '
                                     'warmup_exp warm up from 0'))
        parser.add_argument('--defender_lr_warmup_epochs', type=int, required=False, default=10,
                                help=('Epochs of warmup of the warmup_step, warmup_exp and warmup_cosine '
                                     'schedulers, at the start of each cycle for warmup_cosine'))
        parser.add_argument('--defender_lr_exp_gamma', type=float, required=False, default=0.98,
                                help=('Factor by which the exp and warmup_exp schedulers multiply the learning rate '
                                     'at each epoch'))
        parser.add_argument('--defender_lr_cycle_step', type=int, required=False, default=40,
                                help='Epochs of each cycle of the warmup_cosine scheduler, warmup included')
        parser.add_argument('--defender_lr_cycle_gamma', type=float, required=False, default=1,
                                help=('Factor by which the warmup_cosine scheduler multiplies its peak learning '
                                     'rate at each restart'))
        parser.add_argument('--defender_lr_cosine_min', type=float, required=False, default=0.0001,
                                help=('Learning rate that the cosine and warmup_cosine schedulers anneal to, and '
                                     'that warmup_cosine warms up from'))
        parser.add_argument('--defender_lr_step_milestones', nargs="+", type=int, default=[60, 120],
                                help='Epochs at which the multistep scheduler decays the learning rate')

        parser.add_argument('--defender_weight_decay', type=float, required=False, default=None,
                                help="Weight decay, of every optimizer but adam" + UNSET_TRAINING_DEFAULT)
        parser.add_argument('--defender_momentum', type=float, required=False, default=None,
                                help="Momentum of SGD-like optimizers" + UNSET_TRAINING_DEFAULT)
        parser.add_argument('--defender_nesterov', action="store_true", default=False,
                                help="Nesterov momentum, for sgd and the SAM-like optimizers' base SGD")
        # Settings of the SAM-like optimizers: unset (None) means the default in SAM_VARIANT_DEFAULTS, so that
        # setting a new option does not change the hashes of existing runs. The defaults are starting points,
        # mostly from the papers' CIFAR experiments, to tune per dataset, model and defense: see
        # docs/guide/optimizers.md.
        parser.add_argument('--defender_sam_rho', type=float, default=None,
                                help=(sam_setting_help('sam_rho')
                                     + f', or {DP_SAT_PAPER_RHO:g} for SAM with the dp defense (DP-SAT)'))
        parser.add_argument('--defender_asam_eta', type=float, default=None,
                                help=sam_setting_help('asam_eta'))
        parser.add_argument('--defender_esam_beta', type=float, default=None,
                                help=sam_setting_help('esam_beta'))
        parser.add_argument('--defender_esam_gamma', type=float, default=None,
                                help=sam_setting_help('esam_gamma'))
        parser.add_argument('--defender_wsam_gamma', type=float, default=None,
                                help=sam_setting_help('wsam_gamma'))
        parser.add_argument('--defender_looksam_k', type=int, default=None,
                                help=sam_setting_help('looksam_k'))
        parser.add_argument('--defender_looksam_alpha', type=float, default=None,
                                help=sam_setting_help('looksam_alpha'))
        parser.add_argument('--defender_friendlysam_sigma', type=float, default=None,
                                help=sam_setting_help('friendlysam_sigma'))
        parser.add_argument('--defender_friendlysam_lambda', type=float, default=None,
                                help=sam_setting_help('friendlysam_lambda'))
        
        # Shared MIA parameters
        parser.add_argument("--defender_mode", default="none",
                                choices=['none', 'no', 'vanilla',
                                        "dp", "differential_privacy", "differential-privacy", 
                                        'mem_guard', 'memguard', 'mem-guard',
                                        'relax_loss', 'relaxloss', 'relax-loss',
                                        'adv_reg', 'advreg', 'adv-reg',
                                        'mixup',
                                        'hamp', 'hamp_train', 'hamp_test', 'hamp_full',
                                        'selena',
                                        'mist', 'mist_mixup', 'mist-mixup',
                                        'weighted_smoothing', 'weighted-smoothing', 'weighted_smooth', 'weighted-smooth', 'weightedsmoothing', 'weightedsmooth', 'ws',
                                        'purifier',
                                        'mmd', 'mmd_mixup', 'mmd-mixup',
                                        'ldl',
                                        'data_augmentation', 'augmentation', 'data-augmentation', 'aug', 'dataaug',
                                        'data_aug', 'augment'],
                                help='The defense; none, no and vanilla train without one. The other names of '
                                     'a defense are spellings of the same mode')
        # Differential Privacy parameters for defender model
        # parser.add_argument("--defender_use_dp", action="store_true", default=False,
        #                         help="enable Differential Privacy for defender model training",)
        parser.add_argument('--defender_dp_noise_multiplier', type=float, default=1.0,
                                help='Ratio of the standard deviation of the Gaussian noise to the clipping bound in DP-SGD. Ignored when --defender_dp_epsilon is set')
        parser.add_argument('--defender_dp_max_grad_norm', type=float, default=1.0,
                                help='Clipping bound on the norm of each per-sample gradient in DP-SGD')
        parser.add_argument("--defender_dp_clip_per_layer", action="store_true", default=False,
                                help="Clip the per-sample gradient of each layer separately in DP-SGD, with bounds whose combined norm is the clipping bound",)
        parser.add_argument("--defender_dp_grad_sample_mode", type=str, default="ghost", choices=["ghost", "hooks", "functorch"],
                                help="How Opacus computes per-sample gradients in DP-SGD: ghost clipping, hooks or functorch")
        parser.add_argument('--defender_dp_delta', type=float, default=None,
                                help='Delta at which DP-SGD reports its epsilon, and reaches --defender_dp_epsilon. Unset: see DP_PAPER_DELTA in src/utils/variables.py')
        parser.add_argument('--defender_dp_epsilon', type=float, default=None,
                                help='Epsilon that DP-SGD reaches after all epochs: Opacus picks the noise multiplier, instead of --defender_dp_noise_multiplier. Unset: use the noise multiplier')
        # MemGuard parameters for defender model
        parser.add_argument('--defender_mem_guard_budget', type=float, default=0.1,
                                help='Budget parameter for MemGuard defense')
        parser.add_argument('--defender_mem_guard_shadow_model_layers', type=int, nargs="+", default=[256, 128, 64],
                                help='Hidden layer sizes of the defense classifier, the membership classifier '
                                     'MemGuard trains')
        parser.add_argument('--defender_mem_guard_shadow_model_epochs', type=int, default=400,
                                help='Epochs to train the defense classifier of MemGuard')
        parser.add_argument('--defender_mem_guard_shadow_model_lr', type=float, default=0.001,
                                help='Learning rate of the defense classifier of MemGuard')
        parser.add_argument('--defender_mem_guard_randomness_quantization', type=float, default=1e-3,
                                help='Query quantization width in model-input units for MemGuard one-time randomness')
        # Relax Loss parameters for defender model
        parser.add_argument('--defender_relax_loss_alpha', type=float, default=None,
                                help='Target loss alpha of Relax Loss defense, above 0. Unset: the official value for the dataset, see RELAXLOSS_CODE_PARAMETERS in src/utils/variables.py')
        parser.add_argument('--defender_relax_loss_upper', type=float, default=None,
                                help='Upper bound on the ground-truth confidence during posterior flattening in Relax Loss defense, in (0, 1]. Unset: the official value for the dataset, see RELAXLOSS_CODE_PARAMETERS in src/utils/variables.py')
        parser.add_argument('--defender_relax_loss_flatten', type=str, default=None, choices=['incorrect', 'all'],
                                help='Samples to apply posterior flattening to in Relax Loss defense. Unset: incorrect for image datasets, all for purchase, news and texas, as in the paper')
        # Adversarial Regularization parameters for defender model
        parser.add_argument('--defender_adv_reg_lambda', type=float, default=None,
                                help='Weight of the penalty on the attack model\'s membership probability of members in the classifier loss of Adversarial Regularization defense. Unset: the paper\'s value for the dataset (Table 3), see ADV_REG_PAPER_LAMBDAS in src/utils/variables.py')
        parser.add_argument('--defender_adv_reg_shadow_attacker_model_layers', type=int, nargs="+", default=None,
                                help='Hidden layer sizes of a plain MLP attack model in Adversarial Regularization defense. Unset: the paper\'s attack model (Fig. 3)')
        parser.add_argument('--defender_adv_reg_shadow_attacker_k', type=int, default=1,
                                help='Number of attack model steps per classifier step in Adversarial Regularization defense')
        parser.add_argument('--defender_adv_reg_attacker_lr', type=float, default=None,
                                help='Learning rate of the Adam optimizer of the attack model in Adversarial Regularization defense. Unset: the authors\' code\'s value, see ADV_REG_CODE_ATTACKER_LR in src/utils/variables.py')
        parser.add_argument('--defender_adv_reg_penalty', type=str, default=None, choices=['linear', 'log'],
                                help='Penalty on the attack model\'s membership probability h of members in the classifier loss of Adversarial Regularization defense: lambda times h, as in the authors\' code, or lambda times log h, as in the paper. Unset: see ADV_REG_CODE_PENALTY in src/utils/variables.py')
        # Mixup paremeters for defender model
        parser.add_argument('--defender_mixup_alpha', type=float, default=1.0,
                                help='Alpha of the Beta(alpha, alpha) distribution of the mixing weight in Mixup defense, and in the mixup of mist_mixup and mmd_mixup')
        # HAMP parameters for defender model
        parser.add_argument('--defender_hamp_gamma', type=float, default=None,
                                help='Entropy threshold gamma of HAMP, in [0, 1]. Unset: the paper\'s value for the dataset (Table III), see HAMP_PAPER_PARAMETERS in src/utils/variables.py')
        parser.add_argument('--defender_hamp_alpha', type=float, default=None,
                                help='Strength alpha of HAMP\'s entropy regularizer. Unset: the paper\'s value for the dataset (Table III), see HAMP_PAPER_PARAMETERS in src/utils/variables.py')
        # Selena parameters for defender model
        parser.add_argument('--defender_selena_K', type=int, default=25,
                                help='Number of models K for Selena defense')
        parser.add_argument('--defender_selena_L', type=int, default=10,
                                help='Number of exclusions L per sample for Selena defense')
        # MIST parameters for defender model
        parser.add_argument('--defender_mist_num_submodels', type=int, default=None,
                                help='Number of submodels to train for MIST defense, at least 2. Unset: the paper\'s value for the dataset (Table 7), see MIST_PAPER_PARAMETERS in src/utils/variables.py')
        parser.add_argument('--defender_mist_split_method', type=str, default='random',
                                help='Data split method for MIST defense', choices=['random', 'stratified'])
        parser.add_argument('--defender_mist_submodel_epochs', type=int, default=1,
                                help='Number of passes over its subset per epoch for each submodel, in each of the two phases of MIST defense, as in the paper')
        parser.add_argument('--defender_mist_lambda', type=float, default=None,
                                help='Weight of the cross-difference loss for MIST defense. Unset: the paper\'s value for the dataset (Table 7), see MIST_PAPER_PARAMETERS in src/utils/variables.py')
        # Weighted Smoothing parameters for defender model
        parser.add_argument('--defender_weighted_smoothing_sigma_noise', type=float, default=0.1,
                                help='Standard deviation of the Gaussian noise added to the predictions in Weighted Smoothing defense, before scaling by the weight of each sample')
        parser.add_argument('--defender_weighted_smoothing_plain_epochs', type=int, default=None,
                                help='Number of epochs of normal training before the smoothing starts in Weighted Smoothing defense. Unset: the paper\'s value for image or non-image datasets (Sec. 5.4), see WEIGHTED_SMOOTHING_PAPER_PLAIN_EPOCHS in src/utils/variables.py')
        # Purifier parameters for defender model
        parser.add_argument('--defender_purifier_reformer_latent_dim', type=int, default=None,
                                help='Latent dimension for the reformer model in Purifier defense. Unset: the paper\'s value for the dataset (appendix), see PURIFIER_PAPER_REFORMER in src/utils/variables.py')
        parser.add_argument('--defender_purifier_reformer_hidden_dim', type=int, default=None,
                                help='Width h of the first hidden layer of the reformer in Purifier defense; the next ones are 2h and 4h. Unset: the paper\'s value for the dataset (appendix), see PURIFIER_PAPER_REFORMER in src/utils/variables.py')
        parser.add_argument('--defender_purifier_reformer_epochs', type=int, default=None,
                                help='Number of epochs to train the reformer model in Purifier defense. Unset: the paper\'s value for the dataset (appendix), see PURIFIER_PAPER_REFORMER in src/utils/variables.py')
        parser.add_argument('--defender_purifier_reformer_lr', type=float, default=None,
                                help='Learning rate to train the reformer model in Purifier defense. Unset: the paper\'s value for the dataset (appendix), see PURIFIER_PAPER_REFORMER in src/utils/variables.py')
        parser.add_argument('--defender_purifier_reformer_batch_size', type=int, default=256,
                                help='Batch size to train the reformer model in Purifier defense')
        parser.add_argument('--defender_purifier_reformer_lambda', type=float, default=0.1,
                                help='Lambda parameter to weight the reformer loss in Purifier defense')
        parser.add_argument('--defender_purifier_reformer_noise_sigma', type=float, default=1.0,
                                help='Std of the Gaussian noise added to the batch-normalised latent of the reformer in Purifier defense')
        parser.add_argument('--defender_purifier_noise_quantization', type=float, default=1e-3,
                                help='Quantization width (model-input units) of the query hash that seeds the reformer noise in Purifier defense, so repeated queries get the same output')
        parser.add_argument('--defender_purifier_swap_threshold', type=float, default=0.01,
                                help='Maximum L2 distance between log-confidence vectors for a query to match a swap-set member in the Purifier defense')
        # MMD parameters for defender model
        parser.add_argument('--defender_mmd_lambda', type=float, default=None,
                                help='Weight of the MMD loss in the MMD defense; 0 turns it off. Unset: the paper\'s value for the dataset (Table 5), see MMD_PAPER_LAMBDAS in src/utils/variables.py')
        # LDL parameters for defender model
        parser.add_argument('--defender_ldl_n_queries', type=int, default=None,
                                help='Number of noisy copies of each query that the LDL defense layer averages. Unset: the authors\' value for the dataset\'s noise, see LDL_CODE_N_QUERIES in src/utils/variables.py')
        parser.add_argument('--defender_ldl_noise_scale', type=float, default=0.02,
                                help='Standard deviation of the Gaussian noise in the LDL defense layer, in pixel units for images, as in the authors\' code')
        parser.add_argument('--defender_ldl_flip_prob', type=float, default=None,
                                help='Probability of flipping each binary feature in the LDL defense layer, used for purchase and texas. Unset: the paper\'s value for the dataset (Table 1), see LDL_PAPER_FLIP_PROBS in src/utils/variables.py')
        # Data Augmentation parameters for defender model
        parser.add_argument('--defender_augment_horizontal_flip_prob', type=float, default=0.5,
                                help='Probability of flipping each training image horizontally in Data Augmentation defense')
        parser.add_argument('--defender_augment_rotation', type=float, default=10,
                                help='Largest angle, in degrees, of the random rotation of each training image in Data Augmentation defense, 0 for none')
        parser.add_argument('--defender_augment_erase_prob', type=float, default=0.5,
                                help='Probability of erasing a random rectangle of each training image in Data Augmentation defense')
        parser.add_argument('--defender_augment_crop_padding', type=int, default=None,
                                help='Pixels of padding around each training image before cropping it back to its size at a random position, in Data Augmentation defense. Unset: no crops')
        parser.add_argument('--defender_augment_feature_mask_prob', type=float, default=None,
                                help='Probability of zeroing each feature of a training sample of a tabular dataset (Purchase, Texas, News) in Data Augmentation defense. Unset: see DATA_AUGMENTATION_FEATURE_MASK_PROB in src/utils/variables.py')
        parser.add_argument('--defender_augment_feature_flip_prob', type=float, default=None,
                                help='Probability of flipping each binary feature of a training sample, on Purchase and Texas, in Data Augmentation defense. Unset: no flips')
        parser.add_argument('--defender_augment_feature_noise_std', type=float, default=None,
                                help='Standard deviation of the Gaussian noise added to each feature of a training sample of a tabular dataset, meant for the continuous features of News, in Data Augmentation defense. Unset: no noise')


        # Hardware related settings
        parser.add_argument("--device", default='0',
                                help="Where to train and query: the index of a CUDA GPU (1 for the second), or cpu. "
                                     "Without CUDA, a GPU index means Apple Silicon's GPU (MPS) when there is one, "
                                     "else the CPU")
        
        # Folders parameters
        parser.add_argument('--datasets_folder', type=pathlib.Path, default=DEFAULT_DATASETS_FOLDER,
                                help='Folder of the datasets, each in a folder of its own, downloaded there '
                                     'on first use')
        parser.add_argument('--out_folder', type=pathlib.Path, default=DEFAULT_OUT_FOLDER,
                                help="Folder of the runs' outputs: the defenders' and the attackers' trained models, "
                                     "and each experiment's results and logs, each in a folder named by its run key, "
                                     "where later runs with the same settings find them")

        parser.add_argument("--retrain", choices=['defender', 'attacker', 'all'], default=None,
                                help="Train from scratch the defender's models, the attacker's, or all, even when "
                                     "a run with the same settings trained them already, and overwrite them. Unset: "
                                     "finished trainings are reused, and interrupted ones continue from their last "
                                     "epoch")
        
        

        # Shared MIA parameters
        parser.add_argument("--attacker_mode", default="quantile",
                                choices=['online_robust', 'offline_robust', 'on_robust', 'off_robust',
                                         "lira", 'online_lira', 'offline_lira', "quantile",
                                        "neural_feat", "neural_prob", "neural_logit",
                                        "online_neural_feat", "online_neural_prob", "online_neural_logit",
                                        'rmia_loss', 'rmia_confidence', 'rmia_entropy', 
                                        'pmia_loss', 'pmia_confidence', 'pmia_entropy',
                                        'sba', 'sba_hopskipjump', 'sba_hsj', 'sba_hopskip', 'sba_hop', 'sba_qeba', 'sba_qeba-spatial', 'sba_qeba-dct', 'sba_qeba-pca', 'sba_qeba-custom',
                                        'uba', 'uba_hopskipjump', 'uba_hsj', 'uba_hopskip', 'uba_hop', 'uba_qeba', 'uba_qeba-spatial', 'uba_qeba-dct', 'uba_qeba-custom',
                                        'noise_robust', 'noise_robustness', 'noise_rob', 'nr',
                                        'transfer_loss', 'transfer_confidence', 'transfer_entropy',
                                        'oslo', 'oslo_ifgsm', 'oslo_difgsm', 'oslo_mifgsm', 'oslo_tifgsm',
                                        'oslo_tdmifgsm',
                                        'dh', 'dh_white', 'dh_black', 'dh_random', 'dh-attack', 'dh-attack_white', 'dh-attack_black', 'dh-attack_random',
                                        'online_yoqo', 'offline_yoqo', 'on_yoqo', 'off_yoqo', 'yoqo',
                                        ])
        parser.add_argument('--n_shadows', type=int, default=32,
                                help='Number of shadow models of the attacks that train several: LiRA, RMIA, '
                                     'Attack-R, the neural attack and YOQO, each on its own shadow dataset, and '
                                     'DHAttack, all on the same one')
        # RMIA parameters (RobustMIA)
        parser.add_argument('--attacker_robust_rand_pop_size', type=int, default=1000,
                                help="Number of population samples z, drawn from the attacker's data, that RMIA "
                                     "compares each sample with")
        # The former name stays as an alias, so that existing scripts keep working.
        parser.add_argument('--attacker_robust_a', '--attacker_robust_alphas', dest='attacker_robust_a',
                                nargs="+", type=float, default=None,
                                help="Offline RMIA's a (the paper's App. B.2.2), between 0 and 1: a model trained "
                                     "on a sample is approximated as Pr_IN(x) = a Pr_OUT(x) + 1 - a. Several values "
                                     "score once each; online mode does not use it. Unset, the dataset's default "
                                     "(DEFAULT_A in src/mia/attacks/black_box/robust.py); offline runs on a dataset "
                                     "without one need a value. Formerly --attacker_robust_alphas")
        parser.add_argument('--attacker_robust_gamma', type=float, default=2,
                                help="RMIA's gamma: x dominates a population sample z when x's likelihood ratio is "
                                     "more than gamma times z's (the paper uses 2, App. B.4)")
        # Quantile MIA parameters
        parser.add_argument('--attacker_quantile_n', type=int, default=100,
                                help=f'Number of pinball levels from --attacker_quantile_low to '
                                     f'--attacker_quantile_high; {QUANTILE_TAIL_LEVELS} levels from '
                                     f'{QUANTILE_TAIL_LOW} to {QUANTILE_TAIL_HIGH} and the level 1 - alpha are always '
                                     f'added')
        parser.add_argument('--attacker_quantile_low', type=float, default=0.01,
                                help='Lowest pinball level')
        parser.add_argument('--attacker_quantile_high', type=float, default=0.99,
                                help='Highest pinball level; below 1 with --attacker_quantile_use_logscale')
        parser.add_argument('--attacker_quantile_alpha', type=float, default=0.05,
                                help='False-positive rate the Quantile attack decides at; the pinball head adds the '
                                     'level 1 - alpha to its grid')
        parser.add_argument("--attacker_quantile_use_logscale", action="store_true", default=False,
                                help="Space the pinball levels on a log scale, crowded near 1 as in the authors' "
                                     "grid (needs --attacker_quantile_high below 1)",)
        parser.add_argument("--attacker_quantile_use_gaussian", action=argparse.BooleanOptionalAction, default=True,
                                help="Use the Gaussian head, which predicts a mean and a scale per sample, as the "
                                     "paper does on CIFAR; --no-attacker_quantile_use_gaussian uses the pinball head, "
                                     "one output per level of the grid",)
        parser.add_argument('--attacker_quantile_val_split', type=float, default=None,
                                help="Share of the attacker's data held out to choose the epoch of the Quantile "
                                     f"regression model, the one with the lowest validation loss (default: "
                                     f"{QUANTILE_DEFAULT_VAL_SPLIT})")
        # Neural MIA parameters
        parser.add_argument('--attacker_neural_model_layers', type=int, nargs="+", default=[64, 32],
                                help='Hidden layer sizes of the neural attack\'s attack models, one per class')
        parser.add_argument('--attacker_neural_model_epochs', type=int, default=20,
                                help='Number of epochs to train each of the neural attack\'s attack models')
        parser.add_argument('--attacker_neural_model_lr', type=float, default=0.01,
                                help='Learning rate of Adam, which trains each of the neural attack\'s attack models')
        # Attack-R MIA parameters
        parser.add_argument('--attacker_rmia_alpha', type=float, default=0.05,
                                help="False-positive rate alpha of Attack-R's own decisions: a sample is a member when the smallest alpha at which it is one is at most alpha. It does not change the scores")
        # Attack-P MIA parameters
        parser.add_argument('--attacker_pmia_alpha', type=float, default=0.05,
                                help="False-positive rate alpha of Attack-P's own decisions: a sample is a member when the smallest alpha at which it is one is at most alpha. It does not change the scores")
        # Boundary MIA parameters
        parser.add_argument('--attacker_boundary_n_queries', type=int, default=None,
                                help=f'Query budget of HopSkipJump or QEBA for each sample, in the boundary attacks. '
                                     f'Unset: {BOUNDARY_N_QUERIES}')
        parser.add_argument('--attacker_boundary_norm', type=str, default='l2',
                                help='Norm of the distance to the decision boundary in the boundary attacks: l2, the '
                                     'paper\'s, or linf')
        parser.add_argument('--attacker_boundary_qeba_reduction_factor', type=int, default=None,
                                help=f'Reduction factor of QEBA in the sba_qeba and uba_qeba modes: its random '
                                     f'directions come from a subspace with about 1/factor^2 of the input dimensions. '
                                     f'Unset: {QEBA_REDUCTION_FACTOR}, the authors\' code\'s')
        parser.add_argument('--attacker_boundary_quantile', type=float, default=0.5,
                                help='Quantile of the random inputs\' boundary distances that UBA takes as its '
                                     'threshold. The paper\'s top t percentile is the quantile 1 - t/100')
        parser.add_argument('--attacker_boundary_calibration_samples', type=int, default=100,
                                help='Random inputs on which UBA sets its threshold: images of uniform random pixels, '
                                     'or random records on tabular data')
        # Noise Robustness MIA parameters
        parser.add_argument('--attacker_noise_robust_n_queries', type=int, default=5000,
                                help='Noisy copies of each sample in the noise robustness attack, each one query')
        parser.add_argument('--attacker_noise_robust_threshold_samples', type=int,
                                default=NOISE_ROBUSTNESS_THRESHOLD_SAMPLES,
                                help='Members and non-members of the shadow model, each, on which the noise '
                                     'robustness attack chooses its noise level and threshold. More can raise the '
                                     'AUC; each costs --attacker_noise_robust_n_queries queries to the shadow model '
                                     'for every noise level')
        parser.add_argument('--attacker_noise_robust_sigmas', type=float, nargs="+", default=None,
                                help='Noise levels the noise robustness attack tries on its shadow model: standard '
                                     'deviations of Gaussian noise, in pixels for images, or flip probabilities on '
                                     'purchase and texas. Unset: chosen by the type of data')
        # OSLO MIA parameters
        parser.add_argument('--attacker_oslo_source_models', type=str, nargs='+', default=None,
                                help="Architectures of OSLO's source models, whose gradients craft each query, one "
                                     "entry per model; 'random' draws one among the architectures that fit the data, "
                                     "other than the target's. Unset, the paper's: "
                                     + ', '.join(OSLO_PAPER_SOURCE_MODELS) + ' (tabular MLPs on tabular data)')
        parser.add_argument('--attacker_oslo_validation_models', type=str, nargs='+', default=None,
                                help="Architectures of OSLO's validation models, whose confidence stops the search for "
                                     "each query, one entry per model; 'random' as for the source models. Unset, the "
                                     "paper's: " + ', '.join(OSLO_PAPER_VALIDATION_ARCHITECTURES) + ', '
                                     + str(OSLO_PAPER_VALIDATION_COPIES['cifar10']) + ' of each on CIFAR-10, '
                                     + str(OSLO_PAPER_VALIDATION_COPIES['cifar100']) + ' on CIFAR-100, '
                                     + str(OSLO_PAPER_VALIDATION_COPIES['svhn']) + ' on SVHN, as on CIFAR-10 '
                                     'elsewhere, with ' + OSLO_PAPER_REPLACEMENT + " in place of the target's "
                                     'architecture (tabular MLPs on tabular data)')
        parser.add_argument('--attacker_oslo_K', type=int, default=OSLO_PAPER_STAGES,
                                help="Stages of OSLO's perturbation budget, each allowing a larger perturbation (K)")
        parser.add_argument('--attacker_oslo_N', type=int, default=OSLO_GA_STEPS,
                                help='Steps of each stage (N). The paper does not give them: the default is '
                                     'GA-Attack\'s, the framework OSLO adapts')
        parser.add_argument('--attacker_oslo_max_epsilon', type=float, default=OSLO_PAPER_MAX_EPSILON,
                                help='Largest perturbation of each pixel, reached at the last stage, as a share of '
                                     'the pixel range (the paper\'s 80/255); of each feature on tabular data')
        parser.add_argument('--attacker_oslo_threshold', type=float, default=OSLO_PAPER_THRESHOLD,
                                help="Confidence of the validation models in the sample's label below which the "
                                     'search for its query stops (tau)')
        parser.add_argument('--attacker_oslo_shots', type=int, default=1,
                                help="Queries per sample, the paper's multi-shot extension: the query at tau and "
                                     'those at the next higher taus of the list that the calibrated and oracle rules '
                                     'choose among. A sample is a member when the target keeps its label on all of '
                                     'them. 1 is OSLO, one query')
        # DHAttack MIA parameters
        parser.add_argument('--attacker_dh_n_queries', type=int, default=30,
                                help='Number of steps K from each sample toward the fixed input in DHAttack: the '
                                     'most queries per sample and model')
        # YOQO MIA parameters
        parser.add_argument('--attacker_yoqo_alpha', type=float, default=2,
                                help='Weight of the out-models\' loss in the online search for the query (alpha in '
                                     'the paper\'s Eq. 4, which uses 2), for the attack decision rule; the ROC and '
                                     'the other rules use the values of KNOB_GRID in yoqo.py')
        parser.add_argument('--attacker_yoqo_gamma', type=float, default=5,
                                help='Weight of the distance to the sample in the offline search for the query (gamma '
                                     'in the paper\'s Eq. 5, which uses 5), for the attack decision rule; the ROC and '
                                     'the other rules use the values of KNOB_GRID in yoqo.py')
        parser.add_argument('--attacker_yoqo_adv_opt_max_iter', type=int, default=None,
                                help=f'Most iterations of the search for the query. Unset, the paper\'s: '
                                     f'{YOQO_PAPER_MAX_ITERATIONS["online"]} online and '
                                     f'{YOQO_PAPER_MAX_ITERATIONS["offline"]} offline')
        parser.add_argument('--attacker_yoqo_adv_opt_lr', type=float, default=0.01,
                                help='Step size of the gradient descent that searches for the query, in the '
                                     'dataset\'s normalized inputs. The paper does not give it; this is the authors\' '
                                     'code\'s')
        parser.add_argument('--attacker_yoqo_adv_opt_loss_threshold', type=float, default=None,
                                help=f'Loss per in/out pair (online) or per out-model (offline) at or below which the '
                                     f'search for the query stops. Unset, the paper\'s '
                                     f'{YOQO_PAPER_STOP_LOSS["online"]:g} online and '
                                     f'{YOQO_PAPER_STOP_LOSS["offline"]:g} offline over its {YOQO_PAPER_N_PAIRS} '
                                     f'pairs or out-models: '
                                     f'{YOQO_PAPER_STOP_LOSS["online"] / YOQO_PAPER_N_PAIRS:g} and '
                                     f'{YOQO_PAPER_STOP_LOSS["offline"] / YOQO_PAPER_N_PAIRS:g}')

        # Attacker training parameters
        parser.add_argument("--attacker_model", default=None,
                                help="Architecture of the models the attacker trains, such as its shadow models"
                                     + UNSET_MODEL_DEFAULT,
                                choices=["resnet18", "resnet34", "resnet50", "resnet101", "resnet152",
                                        'wideresnet_16_8', 'wideresnet_28_2', 'wideresnet_28_10', 'wideresnet_50_2', 'wideresnet_101_2',
                                        "inception_v3",
                                        "densenet121", "resnext50", "shufflenet_v2", "preact_resnet18",
                                        "efficientnet_b0", "regnety_400mf", "convnext_tiny", "mobilenet_v2",
                                        "vgg11", "vgg13", "vgg16", "vgg19", 
                                        "mobile_small", "mobile_large", 
                                        "vit",
                                        "tabular_mlp",])
        parser.add_argument('--attacker_optimizer', type=str, required=False, default=None,
                                help="Optimizer: sgd, adam, adamw or a SAM-like one" + UNSET_TRAINING_DEFAULT)
        parser.add_argument('--attacker_epochs', type=int, default=None,
                                help="Max number of epochs to train" + UNSET_TRAINING_DEFAULT)
        parser.add_argument('--attacker_batch_size', type=int, required=False, default=None,
                                help="Batch size for training" + UNSET_TRAINING_DEFAULT)
        parser.add_argument('--attacker_loss', type=str, required=False, default='crossentropy',
                                help='loss to be used for training', choices=['crossentropy'])
        parser.add_argument('--attacker_lr', type=float, required=False, default=None,
                                help="Learning rate" + UNSET_TRAINING_DEFAULT)
        parser.add_argument('--attacker_lr_sched', type=str, required=False, default=None,
                                help="Learning rate scheduler" + UNSET_TRAINING_DEFAULT,
                                choices=['const', 'step', 'multistep', 'exp', 'cosine', 'warmup_step', 'warmup_exp',
                                         'warmup_cosine'])
        parser.add_argument('--attacker_lr_step_size', type=int, required=False, default=50,
                                help='Epochs between two decays of the step and warmup_step schedulers')
        parser.add_argument('--attacker_lr_step_gamma', type=float, required=False, default=0.1,
                                help='Factor of each decay of the step, multistep and warmup_step schedulers')
        parser.add_argument('--attacker_lr_warmup_multiplier', type=float, required=False, default=1,
                                help=('Multiple of the learning rate that the warmup_step, warmup_exp and '
                                     'warmup_cosine schedulers warm up to, at least 1. With 1, warmup_step and '
                                     'warmup_exp warm up from 0'))
        parser.add_argument('--attacker_lr_warmup_epochs', type=int, required=False, default=10,
                                help=('Epochs of warmup of the warmup_step, warmup_exp and warmup_cosine '
                                     'schedulers, at the start of each cycle for warmup_cosine'))
        parser.add_argument('--attacker_lr_exp_gamma', type=float, required=False, default=0.98,
                                help=('Factor by which the exp and warmup_exp schedulers multiply the learning rate '
                                     'at each epoch'))
        parser.add_argument('--attacker_lr_cycle_step', type=int, required=False, default=40,
                                help='Epochs of each cycle of the warmup_cosine scheduler, warmup included')
        parser.add_argument('--attacker_lr_cycle_gamma', type=float, required=False, default=1,
                                help=('Factor by which the warmup_cosine scheduler multiplies its peak learning '
                                     'rate at each restart'))
        parser.add_argument('--attacker_lr_cosine_min', type=float, required=False, default=0.0001,
                                help=('Learning rate that the cosine and warmup_cosine schedulers anneal to, and '
                                     'that warmup_cosine warms up from'))
        parser.add_argument('--attacker_lr_step_milestones', nargs="+", type=int, default=[60, 120],
                                help='Epochs at which the multistep scheduler decays the learning rate')

        parser.add_argument('--attacker_weight_decay', type=float, required=False, default=None,
                                help="Weight decay, of every optimizer but adam" + UNSET_TRAINING_DEFAULT)
        parser.add_argument('--attacker_momentum', type=float, required=False, default=None,
                                help="Momentum of SGD-like optimizers" + UNSET_TRAINING_DEFAULT)
        parser.add_argument('--attacker_nesterov', action="store_true", default=False,
                                help="Nesterov momentum, for sgd and the SAM-like optimizers' base SGD")
        # Settings of the SAM-like optimizers: unset (None) means the default in SAM_VARIANT_DEFAULTS, so that
        # setting a new option does not change the hashes of existing runs.
        parser.add_argument('--attacker_sam_rho', type=float, default=None,
                                help=sam_setting_help('sam_rho'))
        parser.add_argument('--attacker_asam_eta', type=float, default=None,
                                help=sam_setting_help('asam_eta'))
        parser.add_argument('--attacker_esam_beta', type=float, default=None,
                                help=sam_setting_help('esam_beta'))
        parser.add_argument('--attacker_esam_gamma', type=float, default=None,
                                help=sam_setting_help('esam_gamma'))
        parser.add_argument('--attacker_wsam_gamma', type=float, default=None,
                                help=sam_setting_help('wsam_gamma'))
        parser.add_argument('--attacker_looksam_k', type=int, default=None,
                                help=sam_setting_help('looksam_k'))
        parser.add_argument('--attacker_looksam_alpha', type=float, default=None,
                                help=sam_setting_help('looksam_alpha'))
        parser.add_argument('--attacker_friendlysam_sigma', type=float, default=None,
                                help=sam_setting_help('friendlysam_sigma'))
        parser.add_argument('--attacker_friendlysam_lambda', type=float, default=None,
                                help=sam_setting_help('friendlysam_lambda'))
        # Differential Privacy parameters for attacker model
        # parser.add_argument("--att_use_dp", action="store_true", default=False,
        #                         help="enable Differential Privacy for attacker model training",)
        # parser.add_argument('--att_dp_noise_multiplier', type=float, default=1.0,
        #                         help='Noise multiplier for DP-SGD')
        # parser.add_argument('--att_dp_max_grad_norm', type=float, default=1.0,
        #                         help='Max grad norm for DP-SGD')
        # parser.add_argument("--att_dp_clip_per_layer", action="store_true", default=False,
        #                         help="whether to use per layer clipping in DP-SGD",)
        # parser.add_argument("--att_dp_grad_sample_mode", type=str, default="ghost")


        return parser


def setup_configs_and_folder_from_settings(settings, sides=('defender', 'attacker', 'experiment')):
        """Build the configs from the settings and, for each side, create its folder and write in it the settings that
        its run key hashes. Return the configs and the experiment's folder."""
        experiment_configs = generate_configs_from_settings(settings)
        keys = {'defender': experiment_configs.defender.hash, 'attacker': experiment_configs.attacker.hash,
                'experiment': experiment_configs.hash}
        key_settings = run_key_settings(settings, experiment_configs)
        for side in sides:
                print(f"{side.capitalize()} hash: {keys[side]}")
                out_folder = settings.out_folder / f"{side}s" / keys[side]
                os.makedirs(out_folder, exist_ok=True)
                settings_file = out_folder/'settings.json'
                text = json.dumps(key_settings[side], indent=4)
                # Jobs with the same key that run at once write the same file: each replaces it whole.
                replace_atomically(str(settings_file), lambda path: pathlib.Path(path).write_text(text))
                print(f"{side.capitalize()} settings saved to {settings_file}")
        experiment_out_folder = settings.out_folder / "experiments" / keys['experiment']
        return experiment_configs, experiment_out_folder
