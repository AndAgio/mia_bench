import sys
import pathlib



this_file_path = pathlib.Path(__file__).resolve()
PATH_REPO = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.append(str(PATH_REPO))
DEFAULT_LOG_FOLDER = PATH_REPO.joinpath('logs')
DEFAULT_MODELS_FOLDER = PATH_REPO.joinpath('ckpts')
DEFAULT_RESUME_CKPTS_FOLDER = PATH_REPO.joinpath('resume_ckpts')
DEFAULT_DATASETS_FOLDER = PATH_REPO.joinpath('datas')
DEFAULT_OUT_FOLDER = PATH_REPO.joinpath('outs')


# Version of the code that every run shares: the data splits, the training loop, the architectures. Every run key
# includes it, so raising it after a change that alters what runs train makes every run train again rather than reuse
# models from before the change. Each defense and attack has a version of its own (its class's version attribute).
SHARED_CODE_VERSION = 1

PERCENTAGE_OF_DATA_TO_USE_FOR_SHADOW_DATASETS = 0.6
PERCENTAGE_OF_DATA_TO_USE_FOR_TRAINING_SPLIT = 0.6
PERCENTAGE_OF_DATA_TO_USE_FOR_VALIDATION_SPLIT = 0.15
PERCENTAGE_OF_DATA_TO_USE_FOR_TEST_SPLIT = 0.25

# How membership decisions are made from an attack's scores (see src/mia/helpers/decision_rules.py).
DECISION_RULES = ('attack', 'calibrated', 'oracle')

# The 90% range of a result's AUC, TPRs, recall and specificity (metric_ranges in src/mia/attacks/base_mia.py): the
# auditing samples are resampled this many times with this seed, and the range runs between these two percentiles.
# The seed is fixed so that attacks audited on the same samples are resampled the same way.
RESULT_RANGE_RESAMPLES = 1000
RESULT_RANGE_SEED = 0
RESULT_RANGE_PERCENTILES = (5, 95)
# A TPR at a fixed false-positive rate counts as reliable when that rate allows at least this many false positives
# among the audited non-members (docs/guide/results.md, "How many samples the low-FPR metrics need").
RELIABLE_TPR_FALSE_POSITIVES = 10

# Fraction of the defender val split that AdvReg uses as its reference set D' (the rest selects the best checkpoint).
ADV_REG_REFERENCE_FRACTION_OF_VAL_SPLIT = 0.5
# Fraction of the defender val split that MMD uses as its reference non-members (the rest selects the best checkpoint).
MMD_REFERENCE_FRACTION_OF_VAL_SPLIT = 0.5

# HAMP's (gamma, alpha) per dataset: the entropy threshold of the soft labels and the strength of the entropy
# regularizer, from Table III of the paper (arXiv 2307.01610, Appendix A). The authors' train-all.sh scripts use the same
# values for CIFAR-10 and Purchase100. The paper also evaluates Location30 (0.5, 0.001), which the benchmark does not
# have. Unset --defender_hamp_gamma/--defender_hamp_alpha take the dataset's values, and datasets the paper does not
# evaluate take CIFAR-10's.
HAMP_PAPER_PARAMETERS = {'cifar10': (0.95, 0.001),
                         'cifar100': (0.5, 0.005),
                         'purchase': (0.8, 0.01),
                         'texas': (0.6, 0.01)}
HAMP_FALLBACK_DATASET = 'cifar10'

# MemGuard's Phase I settings, from the paper (arXiv 1909.10594, Eq. 20 and Sec. 5.1) and the authors' code
# (defense_framework.py): the weights c1 and c2 of the membership and label losses, the first and largest weight c3 of
# the distortion loss, the gradient steps for each c3, and the step size beta. Only the code bounds c3.
MEMGUARD_PAPER_SETTINGS = {'c1': 1.0, 'c2': 10.0, 'c3_init': 0.1, 'c3_max': 1e5, 'max_iter': 300, 'step_size': 0.1}

# LDL's number of noisy copies per query, by noise type, from the authors' code (classifier.py): 200 with Gaussian
# noise (images), 100 with bit flips (Purchase, Texas). Unset --defender_ldl_n_queries takes the value of the dataset's
# noise.
LDL_CODE_N_QUERIES = {'normal': 200, 'bernoulli': 100}
# LDL's probability of flipping each feature of the binary datasets, from Table 1 of the paper (arXiv 2212.01688),
# which picks it by the number of features. Unset --defender_ldl_flip_prob takes the dataset's value.
LDL_PAPER_FLIP_PROBS = {'purchase': 0.0166, 'texas': 0.00016}

# Purifier's reformer settings per dataset, from the paper's appendix (arXiv 2212.00612): the width h of the first
# hidden layer, the latent size, and the training epochs and learning rate. The appendix gives 0.0005 "for
# Facescrub530 and CIFAR10" right after 0.01 for CIFAR10, which we read as CIFAR100. Unset
# --defender_purifier_reformer_* options take the dataset's values, and datasets the paper does not evaluate take
# CIFAR-10's.
PURIFIER_PAPER_REFORMER = {
    'cifar10': {'reformer_hidden_dim': 32, 'reformer_latent_dim': 2, 'reformer_epochs': 100, 'reformer_lr': 0.01},
    'cifar100': {'reformer_hidden_dim': 512, 'reformer_latent_dim': 100, 'reformer_epochs': 300,
                 'reformer_lr': 0.0005},
    'purchase': {'reformer_hidden_dim': 128, 'reformer_latent_dim': 20, 'reformer_epochs': 150,
                 'reformer_lr': 0.0001},
    'texas': {'reformer_hidden_dim': 128, 'reformer_latent_dim': 20, 'reformer_epochs': 100, 'reformer_lr': 0.0001},
}
PURIFIER_FALLBACK_DATASET = 'cifar10'

# MIST's number of sub-models C and weight lambda of the cross-difference loss per dataset, from Table 7 of the paper
# (arXiv 2311.00919), with the ResNet-18 rows for CIFAR: the benchmark has no AlexNet or DenseNet, whose rows differ.
# Unset --defender_mist_num_submodels/--defender_mist_lambda take the dataset's values, and datasets the paper does not
# evaluate take CIFAR-10's.
MIST_PAPER_PARAMETERS = {'cifar10': {'num_submodels': 2, 'lmbd': 3.5},
                         'cifar100': {'num_submodels': 2, 'lmbd': 13.0},
                         'purchase': {'num_submodels': 4, 'lmbd': 40.0},
                         'texas': {'num_submodels': 4, 'lmbd': 25.0}}
MIST_FALLBACK_DATASET = 'cifar10'

# RelaxLoss's target loss alpha and bound on the ground-truth score during posterior flattening, per dataset, from the
# official configs (github.com/DingfanChen/RelaxLoss, source/*/defense/configs): the paper gives no alpha, and bounds
# the score on non-image data only (App. B.3). CIFAR takes the ResNet-20 values for every model; the configs also have
# VGG11-bn ones. Unset --defender_relax_loss_alpha/--defender_relax_loss_upper take the dataset's values, other image
# datasets CIFAR-10's, and other non-image datasets Purchase's.
RELAXLOSS_CODE_PARAMETERS = {'cifar10': {'relax_alpha': 1.0, 'relax_upper': 1.0},
                             'cifar100': {'relax_alpha': 3.0, 'relax_upper': 1.0},
                             'purchase': {'relax_alpha': 0.8, 'relax_upper': 0.3},
                             'texas': {'relax_alpha': 2.5, 'relax_upper': 0.1}}
RELAXLOSS_IMAGE_FALLBACK_DATASET = 'cifar10'
RELAXLOSS_NONIMAGE_FALLBACK_DATASET = 'purchase'

# Weighted smoothing's epochs of normal training before the smoothing starts, from Sec. 5.4 of the paper
# (doi.org/10.1145/3627106.3627189): 2 on image datasets, 1 on tabular ones. Unset
# --defender_weighted_smoothing_plain_epochs takes the value for the dataset's kind; News counts as non-image.
WEIGHTED_SMOOTHING_PAPER_PLAIN_EPOCHS = {'image': 2, 'non_image': 1}

# AdvReg's adversarial regularization factor lambda per dataset, from Table 3 of the paper (arXiv 1807.05852). The
# authors' code (github.com/SPIN-UMass/ML-Privacy-Regulization) agrees on Purchase only, and uses other penalties. Unset
# --defender_adv_reg_lambda takes the dataset's value, other image datasets CIFAR-100's, and other non-image datasets
# Purchase's.
ADV_REG_PAPER_LAMBDAS = {'purchase': 3.0, 'texas': 2.0, 'cifar100': 6.0}
ADV_REG_IMAGE_FALLBACK_DATASET = 'cifar100'
ADV_REG_NONIMAGE_FALLBACK_DATASET = 'purchase'

# MMD's loss weight lambda per dataset, from Table 5 of the paper (arXiv 2002.12062): the largest weight whose test
# accuracy stays within 1% of the undefended model's. On CIFAR, the ResNet-20 values, the paper's model closest to
# ResNet-18. Unset --defender_mmd_lambda takes the dataset's value, other image datasets CIFAR-10's, and other non-image
# datasets Purchase's.
MMD_PAPER_LAMBDAS = {'cifar10': 0.5, 'cifar100': 4.0, 'purchase': 0.1, 'texas': 1.0}
MMD_IMAGE_FALLBACK_DATASET = 'cifar10'
MMD_NONIMAGE_FALLBACK_DATASET = 'purchase'
# An epoch adds the MMD pass only when the training accuracy exceeds the reference accuracy by this much, as in the
# authors' code (github.com/colaalex111/MMD-mixup-Defense), which finds MMD in every epoch unstable.
MMD_CODE_MIN_ACCURACY_GAP = 0.03
# AdvReg's learning rate of the attack model's Adam optimizer, from the authors' Purchase code. The paper's 0.001
# (Sec. 5.3) lets the attack model die, and the code's CIFAR value 0.00001 is too slow (docs/defenses/adv_reg.md).
# Unset --defender_adv_reg_attacker_lr takes it on every dataset.
ADV_REG_CODE_ATTACKER_LR = 0.0001
# AdvReg's penalty on the attack model's membership probability h of members in the classifier loss: 'linear' is the
# authors' Purchase and Texas code, lambda·mean(h), and 'log' the paper's lambda·log h (Algorithm 1), which has no lower
# bound and collapses the classifier (docs/defenses/adv_reg.md). Unset --defender_adv_reg_penalty takes it.
ADV_REG_CODE_PENALTY = 'linear'

# Data augmentation's probability of zeroing each feature of the training samples of tabular datasets, where the image
# transforms do not apply: our choice, from a check on Purchase (docs/defenses/data_augmentation.md). Unset
# --defender_augment_feature_mask_prob takes it.
DATA_AUGMENTATION_FEATURE_MASK_PROB = 0.2

# DP-SGD's delta, at which the privacy budget epsilon is reported and targeted: the value of every experiment of Abadi
# et al. (arXiv 1607.00133, Sec. 5). Unset --defender_dp_delta takes it.
DP_PAPER_DELTA = 1e-5

# The defaults of the SAM-like optimizers' settings left unset on the command line (SAM_SETTINGS in configs.py), by
# setting: sam_rho for the plain variants and adaptive_sam_rho for the adaptive ones, both read by --*_sam_rho. They
# are starting points to tune per dataset, model and defense; docs/guide/optimizers.md gives the source of each.
SAM_VARIANT_DEFAULTS = {'sam_rho': 0.05, 'adaptive_sam_rho': 0.5, 'asam_eta': 0.01, 'esam_beta': 0.6,
                        'esam_gamma': 0.5, 'wsam_gamma': 0.9, 'looksam_k': 5, 'looksam_alpha': 0.3,
                        'friendlysam_sigma': 1.0, 'friendlysam_lambda': 0.9}

# DP-SAT's radius of the weight perturbation, which the dp defense uses with --defender_optimizer sam: the value of
# Park et al. without tuning, for all their models but one (arXiv 2306.05651, Appendix G.2, Table 10). Their tuned
# values range from 0.01 to 0.1 (Table 5). Unset --defender_sam_rho takes it.
DP_SAT_PAPER_RHO = 0.03

# Quantile regression attack (src/mia/attacks/black_box/quantile.py, docs/attacks/quantile.md).
# Share of the attacker's data held out to choose the regression model's epoch when --attacker_quantile_val_split is
# unset.
QUANTILE_DEFAULT_VAL_SPLIT = 0.2
# Levels always added to the pinball grid: log-spaced from 0.9 to 0.9999, where small alphas decide. The loss averages
# over the levels, so a grid crowded near 1 fits that tail better: on CIFAR-10 at alpha = 0.01, 100 even levels let
# 4.8% of non-members through, and these 50 extra levels brought it to 1.8%, as the authors' 41-level grid did.
QUANTILE_TAIL_LEVELS, QUANTILE_TAIL_LOW, QUANTILE_TAIL_HIGH = 50, 0.9, 0.9999
# After training, a warning when the share of validation samples (non-members) above their threshold is this
# unlikely under a false-positive rate of alpha (one-sided binomial test).
QUANTILE_VALIDATION_WARNING_P_VALUE = 0.01
# The authors' training recipe for the regression model, used instead of the --attacker_* training settings, which
# stay for the shadow models of the other attacks: the defaults of quantile-mia's train_mia.py (AdamW, learning rate
# 1e-4, weight decay 1e-4, gradient clipping 1.0, no scheduler, 30 epochs), with batch 64, the effective batch the
# paper's tuning consistently chose (App. D). Under the attacker's SGD settings, the Gaussian head learned nothing.
QUANTILE_PAPER_OPTIMIZER = dict(name='adamw', lr=1e-4, weight_decay=1e-4)
QUANTILE_PAPER_EPOCHS = 30
QUANTILE_PAPER_BATCH_SIZE = 64
QUANTILE_PAPER_GRAD_CLIP = 1.0
# Query budget of HopSkipJump or QEBA for each sample, when --attacker_boundary_n_queries is unset: SBA's paper uses
# 2,500 (Choquette-Choo et al., App. B.1). UBA's paper uses 15,000 for HopSkipJump and 7,000 for QEBA (Li and Zhang,
# Sec. 4.3), but finds its AUC stable from 2,500 on (Fig. 9).
BOUNDARY_N_QUERIES = 2500
# QEBA's reduction factor when --attacker_boundary_qeba_reduction_factor is unset: the UBA authors' code, whose subspace
# keeps 768 of CIFAR-10's 3,072 dimensions, as QEBA's own code does on CIFAR-10.
QEBA_REDUCTION_FACTOR = 2
# Datasets whose features are binary: noise robustness flips them instead of adding Gaussian noise.
BINARY_FEATURE_DATASETS = ['purchase', 'texas']
# Tabular datasets whose features all lie in [0, 1] (binary on purchase and texas, TF-IDF weights on news): OSLO keeps
# its queries in that range, as it keeps pixels. The synthetic datasets' Gaussian features have no bounds.
UNIT_RANGE_TABULAR_DATASETS = ['purchase', 'texas', 'news']
# Datasets whose samples are feature vectors rather than images: they take the tabular MLP.
TABULAR_DATASETS = ['purchase', 'texas', 'news', 'synthetic', 'subclass_synthetic']
# The architecture of the target and of the attacker's models when --defender_model or --attacker_model is unset.
DEFAULT_TABULAR_MODEL = 'tabular_mlp'
DEFAULT_IMAGE_MODEL = 'resnet18'

# The synthetic datasets (src/data/synthetic.py and src/data/subclass_synthetic.py), generated rather than downloaded,
# and their settings. --synthetic_seed picks the seed that generates them: each seed gives a dataset of its own. The
# settings and the seed together identify the data in the runs' hashes, so that changing a value here trains new
# models rather than reusing those of the old data. 20,000 samples give the defender and the attacker 10,000 each.
SYNTHETIC_DATASETS = {
    'synthetic': {'n_samples': 20000, 'sample_dimension': 100, 'n_patches': 2, 'noise': 1.0, 'signal_mu': 1.0,
                  'label_flip_p': 0.1},
    'subclass_synthetic': {'n_samples': 20000, 'sample_dimension': 50, 'n_classes': 2, 'signal_noise': 0.5,
                           'n_subclasses': 2, 'subclasses_p': 0.1, 'subclasses_noises': 0.5,
                           'subclasses_distances': 0.2},
}
# The share of a synthetic dataset's samples in its training set, the rest forming its test set; the benchmark merges
# them and splits them again between defender and attacker.
SYNTHETIC_TRAIN_SHARE = 0.8

# Noise levels the noise robustness attack tries on its shadow model when --attacker_noise_robust_sigmas is unset.
# Images: Gaussian standard deviations in pixels, spanning the authors' code's 0.02 to 0.1 (Choquette-Choo et al.).
# Binary features (purchase, texas): flip probabilities of 1/d, 2/d, 3/d, 5/d and 10/d for d features, as in the
# authors' code. Other tabular features: Gaussian standard deviations around the best one for News's TF-IDF features in
# a test.
NOISE_ROBUSTNESS_IMAGE_SIGMAS = [0.02, 0.03, 0.05, 0.07, 0.1]
NOISE_ROBUSTNESS_CODE_FLIPPED_FEATURES = [1, 2, 3, 5, 10]
NOISE_ROBUSTNESS_TABULAR_SIGMAS = [0.002, 0.005, 0.01, 0.02]
# Shadow samples of each kind, members and non-members of the shadow model, on which the noise robustness attack
# chooses its noise level and threshold, when --attacker_noise_robust_threshold_samples is unset. The authors' code
# uses 2,500 of each. For the supervised boundary attack, 500 of each chose as good a threshold in a test on
# CIFAR-10 (docs/attacks/sba.md); here each sample costs n_queries queries per noise level. Unlike that attack's
# threshold, these samples also choose the noise level, which sets the scores: if the AUC is lower than expected, try
# more.
NOISE_ROBUSTNESS_THRESHOLD_SAMPLES = 500

# YOQO (src/mia/attacks/label_only/yoqo.py, docs/attacks/yoqo.md): the paper's settings (Sec. 4, Implementations). The
# search for the query stops once its loss is at most 4 online and 8 offline, summed over the paper's 16 in/out pairs
# or out-models, or after 30 and 35 iterations. The library divides the loss by the number of pairs or out-models, so
# an unset --attacker_yoqo_adv_opt_loss_threshold is 4 / 16 online and 8 / 16 offline, whatever --n_shadows.
YOQO_PAPER_STOP_LOSS = {'online': 4.0, 'offline': 8.0}
YOQO_PAPER_N_PAIRS = 16
YOQO_PAPER_MAX_ITERATIONS = {'online': 30, 'offline': 35}

# OSLO (src/mia/attacks/label_only/oslo.py, docs/attacks/oslo.md), arXiv 2405.16978. The paper's surrogates (App.
# A.1.3, Table 5): one source model of each of three architectures, and validation models of three others, three of
# each on CIFAR-10, five on CIFAR-100 and one on SVHN; other datasets take CIFAR-10's. No surrogate has the target's
# architecture: with a DenseNet121 target, the paper validates on ResNet18 in place of DenseNet121.
OSLO_PAPER_SOURCE_MODELS = ['inception_v3', 'resnext50', 'preact_resnet18']
OSLO_PAPER_VALIDATION_ARCHITECTURES = ['densenet121', 'vgg13', 'shufflenet_v2']
OSLO_PAPER_VALIDATION_COPIES = {'cifar10': 3, 'cifar100': 5, 'svhn': 1}
OSLO_FALLBACK_DATASET = 'cifar10'
OSLO_PAPER_REPLACEMENT = 'resnet18'
# The paper's budget (App. A.1.3): perturbations up to 80/255 of the pixel range, grown by 1/255 over 80 stages, and
# the validation models' confidence threshold tau of its main results (Table 7, App. A.2).
OSLO_PAPER_MAX_EPSILON = 80 / 255
OSLO_PAPER_STAGES = 80
OSLO_PAPER_THRESHOLD = 0.01
# Steps per stage: the paper does not give them, and its code is not public. 10 is the default of GA-Attack (Liu et
# al., SaTML 2023), the framework OSLO adapts, whose step size, 1.25 eps_k / steps, the attack also uses.
OSLO_GA_STEPS = 10
