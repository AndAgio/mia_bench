"""Sphinx configuration of the mia_bench documentation.

Build it from the repository root with:
    pip install -r docs/requirements.txt
    sphinx-build -W --keep-going -b html docs docs/_build/html
"""
import ast
import pathlib
import shutil
import sys

DOCS = pathlib.Path(__file__).resolve().parent
REPO = DOCS.parent
# The command-line reference and the generated tables import the package, which needs its runtime dependencies.
sys.path.insert(0, str(REPO))

project = 'mia_bench'
author = 'the mia_bench contributors'
copyright = '2026, the mia_bench contributors'

# napoleon renders the Args:, Returns: and Note: sections that some docstrings use.
extensions = ['myst_parser', 'autoapi.extension', 'sphinxarg.ext', 'sphinx.ext.napoleon']
napoleon_numpy_docstring = False
myst_heading_anchors = 3
# Pages write code values in their prose as {{name}}, from myst_substitutions below; tables go to _generated/.
myst_enable_extensions = ['substitution']
exclude_patterns = ['_build', '_generated']

html_theme = 'furo'
html_title = 'mia_bench'

# The API reference is read from the source without importing it. API_SECTIONS below lists the classes to show, so no
# page is generated per module, and members without a docstring are left out.
autoapi_dirs = [str(REPO / 'src')]
# Several folders of src have no __init__.py and are imported as namespace packages.
autoapi_python_use_implicit_namespaces = True
autoapi_generate_api_docs = False
autoapi_options = ['members', 'show-inheritance']
# Static analysis cannot follow some re-exports (e.g. torch's optimizers through src.optimizers); they are not errors.
suppress_warnings = ['autoapi.python_import_resolution']

# autoapi gives a class without a docstring the docstring of its closest ancestor, e.g. torch.nn.Module's, which
# describes a different class. Show only the class's own docstring. The check fails the build if autoapi renames the
# function, instead of silently falling back again.
import autoapi._astroid_utils
assert hasattr(autoapi._astroid_utils, 'get_class_docstring'), 'autoapi changed: update the docstring patch in conf.py'
autoapi._astroid_utils.get_class_docstring = lambda node: node.doc_node.value if node.doc_node else ''

# For the same reason, a method that overrides an ancestor's keeps its own docstring, even if it is empty.
import autoapi._parser
assert hasattr(autoapi._parser.Parser, '_resolve_inheritance'), 'autoapi changed: update the docstring patches'
_resolve_inheritance = autoapi._parser.Parser._resolve_inheritance


def resolve_inheritance_keeping_own_docstrings(self, *mro_data):
    # Called with the class alone first, which lets overloads share a docstring, then with its ancestors.
    if len(mro_data) == 1:
        return _resolve_inheritance(self, *mro_data)
    own_docstrings = [(child, child['doc']) for child in mro_data[0]['children']]
    children = list(_resolve_inheritance(self, *mro_data))
    for child, docstring in own_docstrings:
        child['doc'] = docstring
    return children


autoapi._parser.Parser._resolve_inheritance = resolve_inheritance_keeping_own_docstrings


def skip_undocumented_members(app, what, name, obj, skip, options):
    # Members without a docstring, such as instance attributes, are left out of the listed classes. The directives of
    # the API pages go through autodoc, which would count the docstring of autoapi's wrapper object as the member's.
    docstring = getattr(obj, 'docstring', None)
    return skip or docstring == ''


def note_class_source(app, docname, source):
    # autoapi does not record the module behind a class page, so the page would keep the docstrings of the build that
    # first read it.
    if docname in API_SOURCES:
        app.env.note_dependency(API_SOURCES[docname], docname=docname)


def setup(app):
    app.connect('autodoc-skip-member', skip_undocumented_members)
    app.connect('source-read', note_class_source)


# ---- Tables generated from the code, so that the pages cannot drift from it ----
DATASET_NAMES = {'cifar10': 'CIFAR-10', 'cifar100': 'CIFAR-100', 'cinic10': 'CINIC-10', 'svhn': 'SVHN',
                 'fmnist': 'Fashion-MNIST', 'gtsrb': 'GTSRB', 'tinyimagenet': 'Tiny ImageNet', 'imagenet': 'ImageNet',
                 'purchase': 'Purchase', 'texas': 'Texas', 'news': 'News', 'synthetic': 'Synthetic',
                 'subclass_synthetic': 'Subclass synthetic'}


def write_if_changed(path: pathlib.Path, text: str):
    # An unchanged file keeps its timestamp, so Sphinx does not reread the pages that use it and sphinx-autobuild does
    # not start another build.
    if not path.exists() or path.read_text() != text:
        path.write_text(text)


def write_generated(name: str, text: str):
    # Pages include these files with {include}; they are rebuilt on every build and not committed.
    folder = DOCS / '_generated'
    folder.mkdir(exist_ok=True)
    write_if_changed(folder / name, text)


def hamp_parameters():
    from src.utils.variables import HAMP_PAPER_PARAMETERS, HAMP_FALLBACK_DATASET
    rows = [f'| {DATASET_NAMES.get(dataset, dataset)} | {gamma} | {alpha} |' for dataset, (gamma, alpha) in HAMP_PAPER_PARAMETERS.items()]
    fallback = DATASET_NAMES.get(HAMP_FALLBACK_DATASET, HAMP_FALLBACK_DATASET)
    return '\n'.join(['| Dataset | gamma | alpha |', '|---|---|---|', *rows, '',
                      f'Other datasets use the {fallback} values.', ''])


write_generated('hamp_parameters.md', hamp_parameters())


def ldl_parameters():
    from src.utils.variables import LDL_CODE_N_QUERIES, LDL_PAPER_FLIP_PROBS
    rows = [f'| {DATASET_NAMES.get(dataset, dataset)} | bit flips | {LDL_CODE_N_QUERIES["bernoulli"]} | {flip_prob} |'
            for dataset, flip_prob in LDL_PAPER_FLIP_PROBS.items()]
    return '\n'.join(['| Dataset | Noise | Copies per query | Flip probability |', '|---|---|---|---|', *rows,
                      f'| Other datasets | Gaussian | {LDL_CODE_N_QUERIES["normal"]} | |', ''])


write_generated('ldl_parameters.md', ldl_parameters())


def purifier_parameters():
    from src.utils.variables import PURIFIER_PAPER_REFORMER, PURIFIER_FALLBACK_DATASET
    names = ['reformer_hidden_dim', 'reformer_latent_dim', 'reformer_epochs', 'reformer_lr']
    rows = ['| ' + ' | '.join([DATASET_NAMES.get(dataset, dataset), *[str(values[name]) for name in names]]) + ' |'
            for dataset, values in PURIFIER_PAPER_REFORMER.items()]
    fallback = DATASET_NAMES.get(PURIFIER_FALLBACK_DATASET, PURIFIER_FALLBACK_DATASET)
    return '\n'.join(['| Dataset | h | Latent size | Epochs | Learning rate |', '|---|---|---|---|---|', *rows, '',
                      f'Other datasets use the {fallback} values.', ''])


write_generated('purifier_parameters.md', purifier_parameters())


def mist_parameters():
    from src.utils.variables import MIST_PAPER_PARAMETERS, MIST_FALLBACK_DATASET
    rows = [f'| {DATASET_NAMES.get(dataset, dataset)} | {values["num_submodels"]} | {values["lmbd"]} |'
            for dataset, values in MIST_PAPER_PARAMETERS.items()]
    fallback = DATASET_NAMES.get(MIST_FALLBACK_DATASET, MIST_FALLBACK_DATASET)
    return '\n'.join(['| Dataset | Sub-models C | λ |', '|---|---|---|', *rows, '',
                      f'Other datasets use the {fallback} values.', ''])


write_generated('mist_parameters.md', mist_parameters())


def relax_loss_parameters():
    from src.utils.variables import (RELAXLOSS_CODE_PARAMETERS, RELAXLOSS_IMAGE_FALLBACK_DATASET,
                                     RELAXLOSS_NONIMAGE_FALLBACK_DATASET)
    rows = [f'| {DATASET_NAMES.get(dataset, dataset)} | {values["relax_alpha"]} | {values["relax_upper"]} |'
            for dataset, values in RELAXLOSS_CODE_PARAMETERS.items()]
    image = DATASET_NAMES.get(RELAXLOSS_IMAGE_FALLBACK_DATASET, RELAXLOSS_IMAGE_FALLBACK_DATASET)
    nonimage = DATASET_NAMES.get(RELAXLOSS_NONIMAGE_FALLBACK_DATASET, RELAXLOSS_NONIMAGE_FALLBACK_DATASET)
    return '\n'.join(['| Dataset | α | Bound on the true-class score |', '|---|---|---|', *rows, '',
                      f'Other image datasets use the {image} values, and other non-image datasets the {nonimage} '
                      'values.', ''])


write_generated('relax_loss_parameters.md', relax_loss_parameters())


def weighted_smoothing_parameters():
    from src.utils.variables import WEIGHTED_SMOOTHING_PAPER_PLAIN_EPOCHS
    kinds = {'image': 'Image', 'non_image': 'Non-image'}
    rows = [f'| {kinds[kind]} | {epochs} |' for kind, epochs in WEIGHTED_SMOOTHING_PAPER_PLAIN_EPOCHS.items()]
    return '\n'.join(['| Datasets | Plain epochs |', '|---|---|', *rows, ''])


write_generated('weighted_smoothing_parameters.md', weighted_smoothing_parameters())


def mmd_parameters():
    from src.utils.variables import MMD_PAPER_LAMBDAS, MMD_IMAGE_FALLBACK_DATASET, MMD_NONIMAGE_FALLBACK_DATASET
    rows = [f'| {DATASET_NAMES.get(dataset, dataset)} | {lmbd:g} |' for dataset, lmbd in MMD_PAPER_LAMBDAS.items()]
    image = DATASET_NAMES.get(MMD_IMAGE_FALLBACK_DATASET, MMD_IMAGE_FALLBACK_DATASET)
    nonimage = DATASET_NAMES.get(MMD_NONIMAGE_FALLBACK_DATASET, MMD_NONIMAGE_FALLBACK_DATASET)
    return '\n'.join(['| Dataset | λ |', '|---|---|', *rows, '',
                      f'Other image datasets use the {image} value, and other non-image datasets the {nonimage} value.',
                      ''])


write_generated('mmd_parameters.md', mmd_parameters())


def robust_parameters():
    # DEFAULT_A stays next to the attack, so it is read from the source rather than imported with the attack's
    # dependencies.
    tree = ast.parse((REPO / 'src/mia/attacks/black_box/robust.py').read_text())
    default_a = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                     and any(getattr(target, 'id', None) == 'DEFAULT_A' for target in node.targets))
    rows = [f'| {DATASET_NAMES.get(dataset, dataset)} | {a:g} |' for dataset, a in default_a.items()]
    return '\n'.join(['| Dataset | a |', '|---|---|', *rows, ''])


write_generated('robust_parameters.md', robust_parameters())


def datasets_table():
    """Return the table of the datasets that --dataset accepts, with their inputs and classes."""
    from src.utils.configs import get_dataset_info_from_name
    from src.utils.settings import build_parser
    choices = next(action.choices for action in build_parser()._actions if action.dest == 'dataset')
    rows = []
    for name in choices:
        info = get_dataset_info_from_name(name)
        size = info['im_size']
        inputs = 'Features' if size is None else f"{info['im_channels']}×{size[0]}×{size[1]} images"
        rows.append(f"| {DATASET_NAMES[name]} | `{name}` | {inputs} | {info['num_classes']} |")
    return '\n'.join(['| Dataset | `--dataset` | Inputs | Classes |', '|---|---|---|---|', *rows, ''])


write_generated('datasets.md', datasets_table())


def synthetic_settings_table():
    """Return the table of the synthetic datasets' settings, from SYNTHETIC_DATASETS."""
    from src.utils.variables import SYNTHETIC_DATASETS
    names = list(SYNTHETIC_DATASETS)
    settings = list(dict.fromkeys(setting for values in SYNTHETIC_DATASETS.values() for setting in values))
    format_value = lambda value: f'{value:,}' if isinstance(value, int) and value >= 1000 else f'{value:g}'
    rows = [f"| `{setting}` | " + ' | '.join(format_value(SYNTHETIC_DATASETS[name][setting])
                                             if setting in SYNTHETIC_DATASETS[name] else '' for name in names) + ' |'
            for setting in settings]
    header = '| Setting | ' + ' | '.join(f'`{name}`' for name in names) + ' |'
    return '\n'.join([header, '|---' * (len(names) + 1) + '|', *rows, ''])


write_generated('synthetic_settings.md', synthetic_settings_table())

# The architectures of --defender_model and --attacker_model: the network each name builds, and its paper.
ARCHITECTURE_NAMES = {
    'resnet': ('ResNet-{}', 'He et al., CVPR 2016'),
    'wideresnet': ('WideResNet-{}', 'Zagoruyko and Komodakis, BMVC 2016'),
    'vgg': ('VGG-{}', 'Simonyan and Zisserman, ICLR 2015'),
    'mobile_small': ('MobileNetV3, small', 'Howard et al., ICCV 2019'),
    'mobile_large': ('MobileNetV3, large', 'Howard et al., ICCV 2019'),
    'inception_v3': ('InceptionV3', 'Szegedy et al., CVPR 2016'),
    'densenet121': ('DenseNet-121', 'Huang et al., CVPR 2017'),
    'resnext50': ('ResNeXt-50 32x4d', 'Xie et al., CVPR 2017'),
    'shufflenet_v2': ('ShuffleNetV2 1.0x', 'Ma et al., ECCV 2018'),
    'preact_resnet18': ('PreActResNet-18', 'He et al., ECCV 2016'),
    'efficientnet_b0': ('EfficientNet-B0', 'Tan and Le, ICML 2019'),
    'regnety_400mf': ('RegNetY-400MF', 'Radosavovic et al., CVPR 2020'),
    'convnext_tiny': ('ConvNeXt-Tiny', 'Liu et al., CVPR 2022'),
    'mobilenet_v2': ('MobileNetV2', 'Sandler et al., CVPR 2018'),
    'vit': ('ViT-B/16 with ImageNet weights', 'Dosovitskiy et al., ICLR 2021'),
}
# The CIFAR WideResNets take 224x224 images with ImageNet first layers that no paper defines.
CIFAR_WIDERESNETS = ['wideresnet_16_8', 'wideresnet_28_2', 'wideresnet_28_10']


def source_literal(path, name):
    """Return a literal assigned at the top of a module, read from its source: the docs need no torchvision."""
    node = next(node for node in ast.parse((REPO / path).read_text()).body if isinstance(node, ast.Assign)
                and any(getattr(target, 'id', None) == name for target in node.targets))
    return ast.literal_eval(node.value)


def architectures_table():
    """Return the table of the image architectures, from ARCHITECTURES, with the network, its paper and its inputs."""
    small = source_literal('src/models/stems.py', 'SMALL_IMAGE_SIZE')
    rows = []
    for name in source_literal('src/models/__init__.py', 'ARCHITECTURES'):
        family = next(key for key in ARCHITECTURE_NAMES if name == key or name.startswith(key))
        label, paper = ARCHITECTURE_NAMES[family]
        if family != name:
            label = label.format('-'.join(name[len(family):].strip('_').split('_')))
        inputs = f'Up to {small} pixels a side, and 224×224'
        if name in CIFAR_WIDERESNETS:
            inputs += ' (with ImageNet first layers, see below)'
        rows.append(f'| `{name}` | {label} ({paper}) | {inputs} |')
    return '\n'.join(['| `--defender_model` | Network | Images |', '|---|---|---|', *rows, ''])


write_generated('architectures.md', architectures_table())


def tabular_mlp_layers():
    """Return the hidden layers of the tabular MLP as prose: the widths get_model passes, and the dropout's default."""
    call = next(node for node in ast.walk(ast.parse((REPO / 'src/models/__init__.py').read_text()))
                if isinstance(node, ast.Call) and getattr(node.func, 'id', None) == 'TabularMLP')
    hidden_dims = next(keyword.value for keyword in call.keywords if keyword.arg == 'hidden_dims')
    widths = [f'{width:,}' for width in ast.literal_eval(hidden_dims)]
    dropout = keyword_default('src/models/tabular_mlp.py', '__init__', 'dropout_rate')
    return f"{', '.join(widths[:-1])} and {widths[-1]} units, with dropout {dropout:g}"


def keyword_default(path, function, argument):
    """Return the default of a function's keyword argument, read from its module's source."""
    node = next(node for node in ast.walk(ast.parse((REPO / path).read_text()))
                if isinstance(node, ast.FunctionDef) and node.name == function)
    names = [arg.arg for arg in node.args.args]
    defaults = dict(zip(names[len(names) - len(node.args.defaults):], node.args.defaults))
    return ast.literal_eval(defaults[argument])


def dict_keys(path, name):
    """Return the keys of a dict assigned at the top of a module, read from its source; its values may be any code."""
    node = next(node for node in ast.parse((REPO / path).read_text()).body if isinstance(node, ast.Assign)
                and any(getattr(target, 'id', None) == name for target in node.targets))
    return [ast.literal_eval(key) for key in node.value.keys]

from src.utils.variables import (MMD_CODE_MIN_ACCURACY_GAP, MMD_REFERENCE_FRACTION_OF_VAL_SPLIT,  # noqa: E402
                                 PERCENTAGE_OF_DATA_TO_USE_FOR_SHADOW_DATASETS, BOUNDARY_N_QUERIES,
                                 NOISE_ROBUSTNESS_IMAGE_SIGMAS, NOISE_ROBUSTNESS_CODE_FLIPPED_FEATURES,
                                 NOISE_ROBUSTNESS_TABULAR_SIGMAS, YOQO_PAPER_STOP_LOSS, YOQO_PAPER_N_PAIRS,
                                 YOQO_PAPER_MAX_ITERATIONS, OSLO_PAPER_STAGES, OSLO_PAPER_THRESHOLD, OSLO_GA_STEPS,
                                 OSLO_PAPER_VALIDATION_COPIES, OSLO_PAPER_REPLACEMENT,
                                 PERCENTAGE_OF_DATA_TO_USE_FOR_TRAINING_SPLIT,
                                 PERCENTAGE_OF_DATA_TO_USE_FOR_VALIDATION_SPLIT,
                                 PERCENTAGE_OF_DATA_TO_USE_FOR_TEST_SPLIT,
                                 SAM_VARIANT_DEFAULTS, DP_SAT_PAPER_RHO, SYNTHETIC_TRAIN_SHARE)


def module_constant(path, name):
    """Return a constant assigned at the top of a module, read from its source to avoid importing its dependencies."""
    tree = ast.parse((REPO / path).read_text())
    return next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                and any(getattr(target, 'id', None) == name for target in node.targets))


SBA_THRESHOLD_SAMPLES = module_constant('src/mia/attacks/label_only/supervised_boundary.py',
                                        'THRESHOLD_SAMPLES_PER_SIDE')
NR_THRESHOLD_SAMPLES = module_constant('src/mia/attacks/label_only/noise_robustness.py', 'THRESHOLD_SAMPLES_PER_SIDE')
SBA_QEBA_PCA_GRADIENTS = module_constant('src/mia/attacks/label_only/supervised_boundary.py', 'QEBA_PCA_GRADIENTS')
DH_SYNTHETIC_SAMPLES = module_constant('src/mia/attacks/label_only/dh_attack.py', 'N_SYNTHETIC_SAMPLES')
DH_SYNTHETIC_PERCENTILE = module_constant('src/mia/attacks/label_only/dh_attack.py', 'SYNTHETIC_PERCENTILE')
YOQO_CODE_ONLINE_SCALE = module_constant('src/mia/attacks/label_only/yoqo.py', 'CODE_ONLINE_SCALE')
OSLO_TAU_GRID = module_constant('src/mia/attacks/label_only/oslo.py', 'TAU_GRID')
OSLO_DIVERSITY_PROB = module_constant('src/mia/attacks/label_only/oslo.py', 'DIVERSITY_PROB')
OSLO_DIVERSITY_SCALE = module_constant('src/mia/attacks/label_only/oslo.py', 'DIVERSITY_SCALE')
OSLO_KERNEL_SIZE = module_constant('src/mia/attacks/label_only/oslo.py', 'KERNEL_SIZE')
OSLO_STEP_FACTOR = module_constant('src/mia/attacks/label_only/oslo.py', 'STEP_FACTOR')
YOQO_CODE_OFFLINE_SCALE = module_constant('src/mia/attacks/label_only/yoqo.py', 'CODE_OFFLINE_SCALE')


def cli_default(dest):
    """Return the default of a command-line option."""
    from src.utils.settings import build_parser
    return next(action.default for action in build_parser()._actions if action.dest == dest)


def listed_names(archives):
    """Return the file names of an archive table ({part: (file name, md5)}) as prose, in inline code."""
    names = [f'`{file_name}`' for file_name, _ in archives.values()]
    return f"{', '.join(names[:-1])} and {names[-1]}"


def listed(values, last='and'):
    """Return numbers as prose, e.g. '1, 2 and 3'."""
    words = [f'{value:g}' for value in values]
    return f"{', '.join(words[:-1])} {last} {words[-1]}" if len(words) > 1 else words[0]


myst_substitutions = {'mmd_min_accuracy_gap': f'{MMD_CODE_MIN_ACCURACY_GAP * 100:g} percentage points',
                      'mmd_reference_share': f'{MMD_REFERENCE_FRACTION_OF_VAL_SPLIT:.0%}',
                      'shadow_dataset_share': f'{PERCENTAGE_OF_DATA_TO_USE_FOR_SHADOW_DATASETS:.0%}',
                      'boundary_n_queries': f'{BOUNDARY_N_QUERIES:,}',
                      'sba_qeba_pca_gradients': f'{SBA_QEBA_PCA_GRADIENTS:,}',
                      'uba_calibration_samples': f"{cli_default('attacker_boundary_calibration_samples'):,}",
                      'uba_quantile': f"{cli_default('attacker_boundary_quantile'):g}",
                      'sba_threshold_samples': f"{SBA_THRESHOLD_SAMPLES:,}",
                      'nr_threshold_samples': f"{NR_THRESHOLD_SAMPLES:,}",
                      'nr_image_sigmas': listed(NOISE_ROBUSTNESS_IMAGE_SIGMAS),
                      'nr_flipped_features': listed(NOISE_ROBUSTNESS_CODE_FLIPPED_FEATURES, last='or'),
                      'nr_tabular_sigmas': listed(NOISE_ROBUSTNESS_TABULAR_SIGMAS),
                      'dh_synthetic_samples': f'{DH_SYNTHETIC_SAMPLES:,}',
                      'dh_synthetic_percentile': f'{DH_SYNTHETIC_PERCENTILE:g}',
                      'dh_n_queries': f"{cli_default('attacker_dh_n_queries'):,}",
                      'n_shadows': f"{cli_default('n_shadows'):,}",
                      'n_calibration_samples': f"{cli_default('n_calibration_samples'):,}",
                      'calibration_fpr': f"{cli_default('calibration_fpr'):.0%}",
                      'yoqo_online_threshold': f"{YOQO_PAPER_STOP_LOSS['online'] / YOQO_PAPER_N_PAIRS:g}",
                      'yoqo_offline_threshold': f"{YOQO_PAPER_STOP_LOSS['offline'] / YOQO_PAPER_N_PAIRS:g}",
                      'yoqo_paper_online_loss': f"{YOQO_PAPER_STOP_LOSS['online']:g}",
                      'yoqo_paper_offline_loss': f"{YOQO_PAPER_STOP_LOSS['offline']:g}",
                      'yoqo_paper_pairs': f'{YOQO_PAPER_N_PAIRS}',
                      'yoqo_online_max_iter': f"{YOQO_PAPER_MAX_ITERATIONS['online']}",
                      'yoqo_offline_max_iter': f"{YOQO_PAPER_MAX_ITERATIONS['offline']}",
                      'yoqo_lr': f"{cli_default('attacker_yoqo_adv_opt_lr'):g}",
                      'yoqo_online_scale': f'{YOQO_CODE_ONLINE_SCALE:g}',
                      'oslo_stages': f'{OSLO_PAPER_STAGES}',
                      'oslo_steps': f'{OSLO_GA_STEPS}',
                      'oslo_threshold': f'{OSLO_PAPER_THRESHOLD:g}',
                      'oslo_copies_cifar10': f"{OSLO_PAPER_VALIDATION_COPIES['cifar10']}",
                      'oslo_copies_cifar100': f"{OSLO_PAPER_VALIDATION_COPIES['cifar100']}",
                      'oslo_copies_svhn': f"{OSLO_PAPER_VALIDATION_COPIES['svhn']}",
                      'oslo_replacement': OSLO_PAPER_REPLACEMENT,
                      'oslo_tau_grid': listed(OSLO_TAU_GRID),
                      'oslo_tau_count': f'{len(OSLO_TAU_GRID)}',
                      'oslo_diversity_prob': f'{OSLO_DIVERSITY_PROB:g}',
                      'oslo_diversity_scale': f'{OSLO_DIVERSITY_SCALE:.0%}',
                      'oslo_kernel_size': f'{OSLO_KERNEL_SIZE}',
                      'oslo_step_factor': f'{OSLO_STEP_FACTOR:g}',
                      'yoqo_offline_scale': f'{YOQO_CODE_OFFLINE_SCALE:g}',
                      'yoqo_alpha': f"{cli_default('attacker_yoqo_alpha'):g}",
                      'yoqo_gamma': f"{cli_default('attacker_yoqo_gamma'):g}",
                      'defender_data_share': f"{cli_default('defender_data_split_perc'):.0%}",
                      'attacker_data_share': f"{cli_default('attacker_data_split_perc'):.0%}",
                      'defender_train_share': f'{PERCENTAGE_OF_DATA_TO_USE_FOR_TRAINING_SPLIT:.0%}',
                      'defender_val_share': f'{PERCENTAGE_OF_DATA_TO_USE_FOR_VALIDATION_SPLIT:.0%}',
                      'defender_test_share': f'{PERCENTAGE_OF_DATA_TO_USE_FOR_TEST_SPLIT:.0%}',
                      'n_auditing_samples': f"{cli_default('n_auditing_samples'):,}",
                      'audit_in_share': f"{cli_default('audit_in_perc'):.0%}",
                      'dp_sat_rho': f'{DP_SAT_PAPER_RHO:g}',
                      'synthetic_train_share': f'{SYNTHETIC_TRAIN_SHARE:.0%}',
                      'tabular_mlp_layers': tabular_mlp_layers(),
                      'small_image_size': f"{module_constant('src/models/stems.py', 'SMALL_IMAGE_SIZE')}",
                      'default_dataset': DATASET_NAMES[cli_default('dataset')],
                      # Inline code, which a substitution cannot enter.
                      'datasets_folder': f"`{cli_default('datasets_folder').name}/`",
                      'download_names': ', '.join(f'`{name}`'
                                                  for name in dict_keys('src/data/__main__.py', 'DOWNLOADS')),
                      'news_max_features': f"{keyword_default('src/data/news.py', '__init__', 'max_features'):,}",
                      'imagenet_archives': listed_names(module_constant('src/data/imagenet.py', 'ARCHIVE_META')),
                      # The default of each setting of the SAM-like optimizers, e.g. sam_default_esam_beta.
                      **{f'sam_default_{name}': f'{value:g}' for name, value in SAM_VARIANT_DEFAULTS.items()}}


def adv_reg_parameters():
    from src.utils.variables import (ADV_REG_PAPER_LAMBDAS, ADV_REG_IMAGE_FALLBACK_DATASET,
                                     ADV_REG_NONIMAGE_FALLBACK_DATASET, ADV_REG_CODE_ATTACKER_LR)
    rows = [f'| {DATASET_NAMES.get(dataset, dataset)} | {lmbd:g} |' for dataset, lmbd in ADV_REG_PAPER_LAMBDAS.items()]
    image = DATASET_NAMES.get(ADV_REG_IMAGE_FALLBACK_DATASET, ADV_REG_IMAGE_FALLBACK_DATASET)
    nonimage = DATASET_NAMES.get(ADV_REG_NONIMAGE_FALLBACK_DATASET, ADV_REG_NONIMAGE_FALLBACK_DATASET)
    return '\n'.join(['| Dataset | λ |', '|---|---|', *rows, '',
                      f'Other image datasets use the {image} value, and other non-image datasets the {nonimage} value. '
                      f'The attack model\'s learning rate is {ADV_REG_CODE_ATTACKER_LR:g} on every dataset.', ''])


write_generated('adv_reg_parameters.md', adv_reg_parameters())


def data_augmentation_parameters():
    from src.utils.variables import DATA_AUGMENTATION_FEATURE_MASK_PROB
    return f'When left unset, the probability of masking each feature is {DATA_AUGMENTATION_FEATURE_MASK_PROB:g}.\n'


write_generated('data_augmentation_parameters.md', data_augmentation_parameters())


def dp_parameters():
    from src.utils.variables import DP_PAPER_DELTA, DP_SAT_PAPER_RHO
    return (f'When left unset, δ is {DP_PAPER_DELTA:g}, and DP-SAT\'s ρ is {DP_SAT_PAPER_RHO:g}, the paper\'s value '
            f'without tuning.\n')


write_generated('dp_parameters.md', dp_parameters())


def format_default(value) -> str:
    # Defaults as they are typed on the command line.
    if value is None:
        return 'unset'
    if isinstance(value, bool):
        return 'on' if value else 'off'
    if isinstance(value, float):
        # Keep the decimal point of whole numbers, so that 1.0 does not read as an integer option.
        text = f'{value:g}'
        return text if any(char in text for char in '.en') else f'{text}.0'
    if isinstance(value, (list, tuple)):
        return ' '.join(format_default(item) for item in value)
    if isinstance(value, pathlib.Path) and value.is_relative_to(REPO):
        # A folder of the repository, relative to it: the absolute path would be the machine's that builds the docs.
        return f'{value.relative_to(REPO).as_posix()}/'
    return str(value)


def memguard_parameters():
    from src.utils.variables import MEMGUARD_PAPER_SETTINGS
    meanings = {'c1': 'weight of the membership loss', 'c2': 'weight of the label loss',
                'c3_init': 'first weight of the distortion loss', 'c3_max': 'largest weight of the distortion loss',
                'max_iter': 'gradient steps for each weight of the distortion loss',
                'step_size': 'step size β of the normalized gradient steps'}
    assert set(meanings) == set(MEMGUARD_PAPER_SETTINGS), 'describe every MemGuard setting in memguard_parameters'
    rows = [f'| `{name}` | {format_default(value)} | {meanings[name]} |'
            for name, value in MEMGUARD_PAPER_SETTINGS.items()]
    return '\n'.join(['| Setting | Value | Meaning |', '|---|---|---|', *rows, ''])


write_generated('memguard_parameters.md', memguard_parameters())


def training_defaults():
    from src.utils.training_defaults import TRAINING_DEFAULTS, TRAINING_OPTIONS
    headers = {'optimizer': 'Optimizer', 'lr': 'Learning rate', 'lr_sched': 'Schedule', 'weight_decay': 'Weight decay',
               'momentum': 'Momentum', 'epochs': 'Epochs', 'batch_size': 'Batch size'}
    assert set(headers) == set(TRAINING_OPTIONS), 'name every training option in training_defaults'

    def cell(defaults, option):
        if option == 'momentum' and defaults['optimizer'] in ('adam', 'adamw'):
            return 'not used'
        return format_default(defaults[option])
    rows = [f'| {DATASET_NAMES.get(dataset, dataset)} | '
            + ' | '.join(cell(defaults, option) for option in TRAINING_OPTIONS) + ' |'
            for dataset, defaults in TRAINING_DEFAULTS.items()]
    return '\n'.join(['| Dataset | ' + ' | '.join(headers[option] for option in TRAINING_OPTIONS) + ' |',
                      '|---' * (len(TRAINING_OPTIONS) + 1) + '|', *rows, ''])


write_generated('training_defaults.md', training_defaults())


def quantile_parameters():
    from src.utils import variables
    optimizer = variables.QUANTILE_PAPER_OPTIMIZER
    return (f"The pinball head always adds {variables.QUANTILE_TAIL_LEVELS} levels, log-spaced from "
            f"{format_default(variables.QUANTILE_TAIL_LOW)} to {format_default(variables.QUANTILE_TAIL_HIGH)}, and the "
            f"level 1 − α.\n\nThe regression model trains with the authors' recipe: AdamW with a learning rate of "
            f"{format_default(optimizer['lr'])} and a weight decay of {format_default(optimizer['weight_decay'])}, "
            f"gradients clipped at a norm of {format_default(variables.QUANTILE_PAPER_GRAD_CLIP)}, batches of "
            f"{variables.QUANTILE_PAPER_BATCH_SIZE} and a constant learning rate, for "
            f"{variables.QUANTILE_PAPER_EPOCHS} epochs. It keeps the epoch with the lowest loss on a held-out share of the attacker's data, "
            f"{format_default(variables.QUANTILE_DEFAULT_VAL_SPLIT)} when `--attacker_quantile_val_split` is unset. "
            f"After training, a warning follows when the share of held-out samples above their threshold is "
            f"significantly above α (one-sided binomial test, p < "
            f"{format_default(variables.QUANTILE_VALIDATION_WARNING_P_VALUE)}).\n")


write_generated('quantile_parameters.md', quantile_parameters())


def option_matches(dest: str, prefix: str) -> bool:
    # A prefix ending with '$' is a whole option name: 'resume$' takes --resume but not --resume_ckpts_folder.
    return dest == prefix[:-1] if prefix.endswith('$') else dest.startswith(prefix)


def option_table(prefixes: list) -> str:
    from src.utils.settings import build_parser
    actions = [action for action in build_parser()._actions
               if action.option_strings and any(option_matches(action.dest, prefix) for prefix in prefixes)]
    for prefix in prefixes:
        assert any(option_matches(action.dest, prefix) for action in actions), f'no option name matches {prefix}'
    rows = []
    for action in actions:
        assert action.help, f'{action.option_strings[0]} has no help string'
        # A "|" would end the table cell.
        assert '|' not in action.help, f'the help string of {action.option_strings[0]} contains "|"'
        description = action.help % vars(action) if '%(' in action.help else action.help
        if action.choices:
            description += ' (one of ' + ', '.join(f'`{choice}`' for choice in action.choices) + ')'
        rows.append(f'| `{action.option_strings[0]}` | `{format_default(action.default)}` | {description} |')
    return '\n'.join(['| Option | Default | Description |', '|---|---|---|', *rows, ''])


# The command-line options listed in the Parameters section of each method's page: the page's name and the prefixes
# of the options' names.
METHOD_OPTIONS = {'hamp': ['defender_hamp_'], 'ldl': ['defender_ldl_'], 'purifier': ['defender_purifier_'],
                  'memguard': ['defender_mem_guard_'], 'mist': ['defender_mist_', 'defender_mixup_alpha'],
                  'selena': ['defender_selena_'],
                  'relax_loss': ['defender_relax_loss_'], 'weighted_smoothing': ['defender_weighted_smoothing_'],
                  'adv_reg': ['defender_adv_reg_'], 'mixup': ['defender_mixup_alpha'],
                  'data_augmentation': ['defender_augment_'], 'dp': ['defender_dp_'],
                  'mmd': ['defender_mmd_', 'defender_mixup_alpha'],
                  'robust': ['attacker_robust_'], 'attack_r_p': ['attacker_rmia_', 'attacker_pmia_'],
                  'lira': ['n_shadows'], 'neural': ['attacker_neural_'],
                  'sba': ['attacker_boundary_n_queries', 'attacker_boundary_norm',
                          'attacker_boundary_qeba_reduction_factor'],
                  'uba': ['attacker_boundary_'],
                  'quantile': ['attacker_quantile_'], 'noise_robustness': ['attacker_noise_robust_'],
                  'dh': ['n_shadows', 'attacker_dh_'],
                  'decision_rules': ['decision_rule', 'calibration_fpr', 'n_calibration_samples'],
                  'yoqo': ['n_shadows', 'attacker_yoqo_'],
                  'oslo': ['attacker_oslo_'],
                  # The defender's options only: each has an --attacker_ twin, for the models the attacker trains.
                  'optimizers': ['defender_optimizer', 'defender_lr', 'defender_weight_decay', 'defender_momentum',
                                 'defender_nesterov', 'defender_sam_rho', 'defender_asam_eta', 'defender_esam_',
                                 'defender_wsam_', 'defender_looksam_', 'defender_friendlysam_'],
                  'datasets': ['dataset', 'synthetic_seed'],
                  'experiment': ['defender_data_split_perc', 'attacker_data_split_perc', 'n_auditing_samples',
                                 'audit_in_perc', 'n_calibration_samples', 'n_shadows', 'seed'],
                  'reuse': ['out_folder$', 'retrain$', 'seed$']}

for name, prefixes in METHOD_OPTIONS.items():
    write_generated(f'options_{name}.md', option_table(prefixes))


# ---- API reference: one page per class, generated into reference/api/<section>/ and not committed ----
# The classes of each section, in the order of its table. Each section has its page, reference/api/<section>.md.
# Helper classes, such as HampLoss, are left out.
API_SECTIONS = {
    'extending': [
        'src.mia.defenses.base.BaseDefender',
        'src.mia.defenses.base.DefendedModel',
        'src.mia.attacks.base_mia.BaseMIA',
        'src.trainer.train_manager.TrainManager',
        'src.optimizers.utils.BaseOptimizerStateMixin',
        'src.data.helpers.IndexedDataset',
        'src.data.helpers.SubsampledDataset',
    ],
    'defenses': [
        'src.mia.defenses.vanilla.VanillaDefender',
        'src.mia.defenses.training.differential_privacy.DifferentialPrivacyDefender',
        'src.mia.defenses.training.mixup.MixupDefender',
        'src.mia.defenses.training.data_augmentation.DataAugmentationDefender',
        'src.mia.defenses.training.adversarial_regularization.AdvRegDefender',
        'src.mia.defenses.training.relax_loss.RelaxLossDefender',
        'src.mia.defenses.training.selena.SelenaDefender',
        'src.mia.defenses.training.mist.MistDefender',
        'src.mia.defenses.training.weighted_smoothing.WeightedSmoothingDefender',
        'src.mia.defenses.training.mmd.MmdDefender',
        'src.mia.defenses.post_hoc.mem_guard.MemGuardDefender',
        'src.mia.defenses.post_hoc.ldl.LdlDefender',
        'src.mia.defenses.post_hoc.purifier.PurifierDefender',
        'src.mia.defenses.hybrid.hamp.HampDefender',
    ],
    'attacks': [
        'src.mia.attacks.black_box.lira.LiRA',
        'src.mia.attacks.black_box.robust.RobustMIA',
        'src.mia.attacks.black_box.attack_p.AttackPMIA',
        'src.mia.attacks.black_box.attack_r.AttackRMIA',
        'src.mia.attacks.black_box.quantile.QuantileMIA',
        'src.mia.attacks.black_box.neural.NeuralMIA',
        'src.mia.attacks.label_only.noise_robustness.NoiseRobustnessMIA',
        'src.mia.attacks.label_only.supervised_boundary.SupervisedBoundaryMIA',
        'src.mia.attacks.label_only.unsupervised_boundary.UnsupervisedBoundaryMIA',
        'src.mia.attacks.label_only.transfer.TransferMIA',
        'src.mia.attacks.label_only.oslo.OsloMIA',
        'src.mia.attacks.label_only.dh_attack.DHAttack',
        'src.mia.attacks.label_only.yoqo.Yoqo',
    ],
    'optimizers': [
        'src.optimizers.sam.SAM',
        'src.optimizers.esam.ESAM',
        'src.optimizers.wsam.WSAM',
        'src.optimizers.look_sam.LookSAM',
        'src.optimizers.friendly_sam.FriendlySAM',
        'src.optimizers.schedulers.warmup.GradualWarmupScheduler',
        'src.optimizers.schedulers.cosine_annealing.CosineAnnealingWarmupRestarts',
    ],
    'datasets': [
        'src.data.purchase.Purchase',
        'src.data.texas.Texas',
        'src.data.news.News',
        'src.data.cinic.Cinic10',
        'src.data.gtsrb.GTSRB',
        'src.data.tinyimagenet.TinyImageNet',
        'src.data.imagenet.ImageNet',
        'src.data.imagenet1k.ImageNet1K',
        'src.data.synthetic.Synthetic',
        'src.data.subclass_synthetic.SubclassSynthetic',
        'src.data.helpers.MergedDataset',
        'src.data.helpers.ConstantLabelDataset',
        'src.data.helpers.TargetOverrideDataset',
        'src.data.helpers.AugmentWrappedDataset',
        'src.data.helpers.MultiDatasets',
        'src.data.helpers.DatasetSplitter',
    ],
    'models': [
        'src.models.resnet.ResNet',
        'src.models.wideresnet.WideResNet_32x32',
        'src.models.wideresnet.WideResNetBottleneck',
        'src.models.vgg.VGG_32x32',
        'src.models.vgg.VGG_224x224',
        'src.models.mobilenetv3.MobileNetV3_32x32',
        'src.models.mobilenetv3.MobileNetV3_224x224',
        'src.models.inceptionv3.InceptionV3_32x32',
        'src.models.inceptionv3.InceptionV3_224x224',
        'src.models.densenet.DenseNet121',
        'src.models.resnext.ResNeXt50',
        'src.models.shufflenetv2.ShuffleNetV2',
        'src.models.preact_resnet.PreActResNet18',
        'src.models.efficientnet.EfficientNetB0',
        'src.models.regnet.RegNetY400MF',
        'src.models.convnext.ConvNeXtTiny',
        'src.models.mobilenetv2.MobileNetV2',
        'src.models.vit.model.ViT',
        'src.models.tabular_mlp.TabularMLP',
    ],
    'training': [
        'src.trainer.checkpoints.CheckpointManager',
        'src.trainer.stats_tracker.TrainStats',
        'src.trainer.stats_tracker.EpochStats',
    ],
    'experiment': [
        'src.mia.helpers.auditing_data_manager.AuditingDatasetManager',
        'src.mia.helpers.calibration_data_manager.CalibrationDatasetManager',
        'src.mia.helpers.shadow_manager.ShadowManager',
        'src.mia.helpers.shadow_data_manager.ShadowDatasetsManager',
        'src.mia.helpers.shadow_models_manager.ShadowModelsManager',
        'src.mia.helpers.results_manager.ResultManager',
    ],
}


def class_source(path: str) -> pathlib.Path:
    # The file of the class's module.
    source = REPO / (path.rsplit('.', 1)[0].replace('.', '/') + '.py')
    assert source.exists(), f'{path}: no module {source}'
    return source


def class_summary(path: str) -> str:
    # The first paragraph of the class's docstring, read from the source like the rest of the API reference.
    name = path.rsplit('.', 1)[1]
    source = class_source(path)
    node = next((node for node in ast.parse(source.read_text()).body
                 if isinstance(node, ast.ClassDef) and node.name == name), None)
    assert node, f'{path}: no class {name} in {source}'
    docstring = ast.get_docstring(node)
    assert docstring, f'{path} has no docstring'
    summary = ' '.join(docstring.split('\n\n')[0].split())
    # A "|" would end the table cell.
    assert '|' not in summary, f'the summary of {path} contains "|"'
    return summary


# The module file of each class page, by page name.
API_SOURCES = {}


def api_pages():
    root = DOCS / 'reference' / 'api'
    # The folders are generated, so a removed section or class leaves no page behind outside every toctree.
    for folder in root.iterdir():
        if folder.is_dir() and folder.name not in API_SECTIONS:
            shutil.rmtree(folder)
    for section, paths in API_SECTIONS.items():
        names = [path.rsplit('.', 1)[1] for path in paths]
        assert len(set(names)) == len(names), f'two classes of the {section} section have the same name'
        pages = {f'{name}.md': '\n'.join(['% Generated from API_SECTIONS by docs/conf.py: edits here are lost.', '',
                                         f'# {name}', '', '```{eval-rst}', f'.. autoapiclass:: {path}',
                                         '   :members:', '   :show-inheritance:', '```', ''])
                 for name, path in zip(names, paths)}
        API_SOURCES.update({f'reference/api/{section}/{name}': class_source(path) for name, path in zip(names, paths)})
        folder = root / section
        folder.mkdir(exist_ok=True)
        for page in folder.iterdir():
            if page.name not in pages:
                page.unlink()
        for page, text in pages.items():
            write_if_changed(folder / page, text)
        rows = [f'| {{py:class}}`~{path}` | {class_summary(path)} |' for path in paths]
        toctree = ['```{toctree}', ':hidden:', '', *[f'{section}/{name}' for name in names], '```']
        write_generated(f'api_{section}.md', '\n'.join(['| Class | Summary |', '|---|---|', *rows, '', *toctree, '']))


api_pages()


# The folder options default to absolute paths of the machine that builds the docs. The command-line page, which
# sphinx-argparse builds from build_parser during the build, shows them relative to the repository instead.
import src.utils.settings as settings_module  # noqa: E402
for name in dir(settings_module):
    value = getattr(settings_module, name)
    if name.startswith('DEFAULT_') and isinstance(value, pathlib.Path) and value.is_relative_to(REPO):
        setattr(settings_module, name, value.relative_to(REPO))
