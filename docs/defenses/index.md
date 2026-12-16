# Defenses

Choose a defense with `--defender_mode`. Every defense has its own page.

Defenses that change training train on the defender's training split and keep the model of the epoch with the best
validation score (`--perf_metric_to_track`). The audited non-members are drawn from the defender's test split, which
no defense trains or tunes on.

Every defense can be paired with every attack, including attacks outside the defense's threat model. LDL,
MemGuard, Purifier and `hamp_test` act only at inference, so the trained model's internal features are not defended.
`neural_feat` reads those features: against these defenses, it measures what the undefended model leaks to an
attacker who can read them. The run log notes these pairings.

| Defense | `--defender_mode` | Paper |
|---|---|---|
| No defense | `none`, also `vanilla` or `no` | |
| [Differential privacy](dp.md) | `dp` | [paper](https://arxiv.org/abs/1607.00133) |
| [Mixup](mixup.md) | `mixup` | [paper](https://arxiv.org/abs/1710.09412) |
| [Data augmentation](data_augmentation.md) | `data_augmentation` | |
| [Adversarial regularization](adv_reg.md) | `adv_reg` | [paper](https://arxiv.org/abs/1807.05852) |
| [RelaxLoss](relax_loss.md) | `relax_loss` | [paper](https://arxiv.org/abs/2207.05801) |
| [SELENA](selena.md) | `selena` | [paper](https://arxiv.org/abs/2110.08324) |
| [MIST](mist.md) | `mist`, `mist_mixup` | [paper](https://arxiv.org/abs/2311.00919) |
| [Weighted smoothing](weighted_smoothing.md) | `weighted_smoothing` | [paper](https://doi.org/10.1145/3627106.3627189) |
| [MMD](mmd.md) | `mmd`, `mmd_mixup` | [paper](https://arxiv.org/abs/2002.12062) |
| [MemGuard](memguard.md) | `mem_guard` | [paper](https://arxiv.org/abs/1909.10594) |
| [LDL](ldl.md) | `ldl` | [paper](https://arxiv.org/abs/2212.01688) |
| [Purifier](purifier.md) | `purifier` | [paper](https://arxiv.org/abs/2212.00612) |
| [HAMP](hamp.md) | `hamp` (or `hamp_full`), `hamp_train`, `hamp_test` | [paper](https://arxiv.org/abs/2307.01610) |

Most modes also take other spellings, with hyphens or without underscores, such as `relax-loss` or `relaxloss`;
[Command-line options](../reference/cli.md) lists them all.

```{toctree}
:hidden:

dp
mixup
data_augmentation
adv_reg
relax_loss
selena
mist
weighted_smoothing
mmd
memguard
ldl
purifier
hamp
```
