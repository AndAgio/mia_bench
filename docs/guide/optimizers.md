# Optimizers and schedules

`--defender_optimizer` sets the optimizer of the target model, and `--attacker_optimizer` that of the models the
attacker trains, such as its shadow models. Left unset, each takes its dataset's default (see
[Training defaults](../reference/training.md)). Besides `sgd`, `adam` and `adamw`, five sharpness-aware variants of
SGD are available:

| Optimizer | Method |
|---|---|
| `sam` | SAM ([Foret et al., ICLR 2021](https://arxiv.org/abs/2010.01412)) |
| `esam` | ESAM ([Du et al., ICLR 2022](https://arxiv.org/abs/2110.03141)) |
| `wsam` | WSAM ([Yue et al., KDD 2023](https://arxiv.org/abs/2305.15817)) |
| `looksam` | LookSAM ([Liu et al., CVPR 2022](https://arxiv.org/abs/2203.02714)) |
| `friendlysam` | F-SAM ([Li et al., CVPR 2024](https://arxiv.org/abs/2403.12350)) |

Each also has an `adaptive_` version, e.g. `adaptive_esam`, with the scale-invariant perturbation of ASAM
([Kwon et al., ICML 2021](https://arxiv.org/abs/2102.11600)); `adaptive_sam` is ASAM itself. They all update the
weights with SGD, with the learning rate, momentum, Nesterov and weight decay options. `adam` ignores the weight decay,
which `adamw` applies.

## Settings of the sharpness-aware optimizers

Each setting is an option with a `--defender_` and an `--attacker_` version, set separately, e.g.
`--defender_sam_rho 0.1 --attacker_sam_rho 0.05`. Left unset, it takes the default below, from
`SAM_VARIANT_DEFAULTS` in `src/utils/variables.py`.

| Setting | Applies to | Default | Source of the default |
|---|---|---|---|
| `sam_rho` | the plain variants | {{sam_default_sam_rho}} | SAM, CIFAR-10 (0.1 for CIFAR-100) |
| `sam_rho` | the `adaptive_` variants | {{sam_default_adaptive_sam_rho}} | ASAM, CIFAR-10 (1.0 for CIFAR-100) |
| `sam_rho` | `sam` with the [DP-SGD](../defenses/dp.md) defense (DP-SAT) | {{dp_sat_rho}} | DP-SAT, without tuning (0.01 to 0.1 tuned) |
| `asam_eta` | the `adaptive_` variants | {{sam_default_asam_eta}} | ASAM |
| `esam_beta` | `esam` | {{sam_default_esam_beta}} | ESAM, ResNet-18 (0.5 for WideResNet-28-10); 1 turns stochastic weight perturbation off |
| `esam_gamma` | `esam` | {{sam_default_esam_gamma}} | ESAM, ResNet-18 and WideResNet-28-10; 1 turns data selection off |
| `wsam_gamma` | `wsam` | {{sam_default_wsam_gamma}} | WSAM's official code; the paper tunes it per model (0.88 for ResNet-18 on CIFAR-10) |
| `looksam_k` | `looksam` | {{sam_default_looksam_k}} | LookSAM |
| `looksam_alpha` | `looksam` | {{sam_default_looksam_alpha}} | Our CIFAR-10 test, below; the paper's 0.7 was tuned for ViTs with ρ = 1 |
| `friendlysam_sigma` | `friendlysam` | {{sam_default_friendlysam_sigma}} | F-SAM |
| `friendlysam_lambda` | `friendlysam` | {{sam_default_friendlysam_lambda}} | F-SAM's official code; the paper's best is 0.6 for ResNet-18 and 0.9 for WideResNet-28-10 |

**These defaults are starting points, not tuned values.** They come from the papers' CIFAR experiments, mostly with
ResNets, or from our own short test where noted. No paper covers the tabular datasets or the defenses of this
benchmark, several of which change the training loss. These settings change how much a model overfits, which is what
membership inference exploits, so they can change the privacy results on their own: a setting under which the model
barely learns looks like a strong defense. If the sharpness-aware optimizers matter to your results:

- tune their settings for your dataset, model and defense, with the same tuning budget for every optimizer you
  compare;
- check that the model reaches its accuracy plateau before reading the privacy metrics, and report the test accuracy
  and the settings with them.

Two cases we observed, with a ResNet-18 on 5,000 CIFAR-10 training images and one seed:

- ESAM's data selection trains each step on the share of the batch whose loss rises most under the perturbation. It
  learned much more slowly than without it (`esam_gamma` 1): 38% against 73% train accuracy after 12 epochs. After 50
  epochs, it still reached a lower test accuracy, 53% against 60%, with a larger train-test gap. Pass
  `--defender_esam_gamma 1` to turn it off.
- LookSAM with the paper's `looksam_alpha` of 0.7 barely trained, with 35% to 40% train accuracy after 12 epochs,
  while 0.3 behaved closest to SAM.

ESAM's stochastic weight perturbation (`esam_beta` below 1) leaves some parameters out of a backward pass, which has
not been tested with training on several GPUs (`--distributed`): pass `--defender_esam_beta 1` there.

## Learning rate schedules

`--defender_lr_sched` and `--attacker_lr_sched` set how the learning rate changes from epoch to epoch. Left unset,
each takes its dataset's default (see [Training defaults](../reference/training.md)).

| Schedule | Learning rate | Its options (`--defender_lr_...`) |
|---|---|---|
| `const` | Constant | |
| `step` | Multiplied by a factor every few epochs | `step_size`, `step_gamma` |
| `multistep` | Multiplied by a factor at given epochs | `step_milestones`, `step_gamma` |
| `exp` | Multiplied by a factor at every epoch | `exp_gamma` |
| `cosine` | Annealed along a cosine, down to a minimum at the last epoch | `cosine_min` |
| `warmup_step` | Raised linearly for some epochs, then as `step` | `warmup_epochs`, `warmup_multiplier`, `step_size`, `step_gamma` |
| `warmup_exp` | Raised linearly for some epochs, then as `exp` | `warmup_epochs`, `warmup_multiplier`, `exp_gamma` |
| `warmup_cosine` | In cycles: raised linearly from the minimum, then annealed along a cosine back to it, the peak multiplied by `cycle_gamma` at each restart | `cycle_step`, `cycle_gamma`, `warmup_epochs`, `warmup_multiplier`, `cosine_min` |

## Parameters

The defender's options; each has an `--attacker_` version for the models the attacker trains.

```{include} ../_generated/options_optimizers.md
```
