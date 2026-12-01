# OSLO

OSLO ([Peng et al., NeurIPS 2024](https://arxiv.org/abs/2405.16978)) is label-only, and sends the target a single
query per sample. The authors have not released their code. OSLO builds on the transfer attack of
[Liu et al., SaTML 2023](https://arxiv.org/abs/2201.01102), whose [code](https://github.com/Equationliu/GA-Attack) the
library follows for the steps that the paper does not describe.

A model needs a larger change to an input to stop predicting its label if it trained on that input. OSLO crafts, for
each sample, an adversarial example on models of its own, the surrogates, that should just fool models that did not
train on the sample, and sends it to the target once. If the target still predicts the sample's label, the sample is
called a member. The score is that decision, 0 or 1.

The search follows the paper's Alg. 1. The perturbation's budget grows over `--attacker_oslo_K` stages
({{oslo_stages}}) up to `--attacker_oslo_max_epsilon` (80/255 of the pixel range), as in the paper (App. A.1.3). Each
stage takes `--attacker_oslo_N` ({{oslo_steps}}) signed steps of {{oslo_step_factor}} times the stage's budget divided
by the number of steps, against the loss of the source models. After each step, the validation models check the
example: the search stops as soon as each of them has a confidence in the sample's label below
`--attacker_oslo_threshold`, τ. The paper gives neither the number of steps per stage nor their size: both are
GA-Attack's. Nor does it say how it combines the validation models. GA-Attack averages their logits, but requiring
every model to be fooled brings the paper's τ to the paper's false-positive rates (see the test below), and makes more
validation models need more perturbation, as the paper finds (App. A.3). Images are perturbed as pixels, kept within
[0, 1], and each model normalizes them.

The mode sets the direction of each step, from the transfer methods the paper tries (Sec. 5.1, Fig. 6), which it finds
to work about equally well:

| Mode | Direction of each step |
|---|---|
| `oslo` | `oslo_difgsm` on images, `oslo_ifgsm` on tabular data |
| `oslo_ifgsm` | The gradient's sign: iterative FGSM |
| `oslo_difgsm` | The gradient through a random input diversity: with probability {{oslo_diversity_prob}}, the image is resized by up to {{oslo_diversity_scale}} and padded back to size at random |
| `oslo_mifgsm` | The gradient, normalized and summed over the stage's steps: momentum |
| `oslo_tifgsm` | The gradient smoothed by a {{oslo_kernel_size}}x{{oslo_kernel_size}} Gaussian, for translation invariance |
| `oslo_tdmifgsm` | All three, GA-Attack's default |

The input diversity and the smoothing transform images, so `oslo_difgsm`, `oslo_tifgsm` and `oslo_tdmifgsm` stop with
an error on tabular data.

The surrogates are the paper's unless `--attacker_oslo_source_models` and `--attacker_oslo_validation_models` list
others (App. A.1.3, Table 5). The source models, whose gradients craft the example, are an InceptionV3, a ResNeXt50 and
a PreActResNet18. The validation models are DenseNet121s, VGG13s and ShuffleNetV2s, {{oslo_copies_cifar10}} of each
on CIFAR-10, {{oslo_copies_cifar100}} on CIFAR-100, {{oslo_copies_svhn}} on SVHN, and as many as on CIFAR-10 on other
datasets. As in the paper, none of them has the target's architecture: a {{oslo_replacement}} takes its place. An entry
`random` in the lists draws an architecture from the attacker's seed, among those that fit the dataset's images, other
than the target's. On tabular data, every surrogate is a tabular MLP. The surrogates train on one shadow dataset of
{{shadow_dataset_share}} of the attacker's data, each with its own seed, with the attacker's training options (see
[Training defaults](../reference/training.md)); the paper trains them for 100 epochs with Adam (App. A.1.2).

τ trades members found for false positives: a lower τ adds more perturbation, so that fewer samples, and fewer
non-members, keep their label. Each decision rule takes its own τ, and sends each audited sample one query at it:

- `--decision_rule attack`: `--attacker_oslo_threshold`, {{oslo_threshold}} as in the paper's main experiments
  (Table 7).
- `--decision_rule calibrated`, the default: the largest τ of {{oslo_tau_grid}} that calls at most a share
  `--calibration_fpr` of the calibration samples members, or the smallest if none does. The paper suggests setting τ
  this way, on a few known non-members (App. A.4.2). Each calibration sample is searched once, and sent once for each
  of the {{oslo_tau_count}} values; these queries are counted apart.
- `--decision_rule oracle`: the τ of the same list with the largest TPR − FPR on the audited samples, which therefore
  get one query for each of its values.

The search does not depend on τ until it stops, so one search per sample serves every rule. Since each rule's scores
are its decisions, the AUC is the balanced accuracy at its τ, and TPR at a false-positive rate is 0 unless that rule's
own rate is that low. The paper draws its ROC curves by repeating the attack at many τ (Sec. 4.2.1); to compare with
its TPR at 1% FPR, run with `--calibration_fpr 0.01`.

In a test in the paper's CIFAR-10 setting, the target was a ResNet18 trained with Adam for 100 epochs on 25,000 images,
without augmentation (79.5% test accuracy, against the paper's 82.6%). The paper's twelve surrogates trained on the
other 25,000, also without augmentation, for 30 epochs rather than the paper's 100; 500 members and 500 non-members
were audited. At τ = 0.1, OSLO called 10.6% of the members and 2.0% of the non-members members, and at τ = 0.01, 4.8%
and 0.8%, against 13.1% and 3.0%, and 7.8% and 0.9%, in the paper (Table 7). Averaging the validation models' logits
instead, as GA-Attack does, stopped the search much earlier: at τ = 0.01, it called 46.4% of the members and 17.2% of
the non-members members. It traced about the same curve, but reached a 4% false-positive rate only at τ = 0.0001, with
21.2% of the members, where requiring every model to be fooled found 19.6% at τ = 0.5. Without validation models, a
fixed budget of 8/255 left the label of 30.9% of the members and 20.3% of the non-members, against 20.1% and 13% in
the paper (Table 3). A target trained with random crops and flips (89.4% test accuracy) leaked less: at τ = 0.1, OSLO
called 4.0% of its members and 2.6% of its non-members members. In the library, neither the target nor the surrogates
train with augmentation, unless the target uses the [data augmentation](../defenses/data_augmentation.md) defense.

The target answers one query per sample and rule. The cost is mostly the surrogates' training: the paper's twelve
CIFAR-10 surrogates are large, and on a laptop GPU an InceptionV3 took about 4 minutes per epoch of 25,000 CIFAR-10
images. The search then takes up to `--attacker_oslo_K` times `--attacker_oslo_N` steps per sample, each a pass forward
and back through the source models and forward through the validation models. Most samples stop early, and the
search keeps its batch of samples full while any are left, so that the samples that stop late do not hold up the
others. In the test above, searching 1,000 samples down to τ = 0.01 took about 100 minutes on a laptop GPU; the
calibrated and oracle rules search down to the smallest τ of their list.

## Usage

```bash
python run.py --attacker_mode oslo --dataset cifar10 --defender_mode none
```

The decisions come from the calibrated rule by default, as for every attack, here by setting τ on the calibration
samples. For the paper's τ, add `--decision_rule attack` (see [Decision rules](decision_rules.md)). The attack is
{py:class}`~src.mia.attacks.label_only.oslo.OsloMIA`.

## Parameters

```{include} ../_generated/options_oslo.md
```
