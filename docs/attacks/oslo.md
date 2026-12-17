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
[0, 1], and each model normalizes them. Tabular features are perturbed as they are, and kept within [0, 1] only on
the datasets whose features all lie in it ({{oslo_unit_range_datasets}}).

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
non-members, keep their label. Each decision rule takes its own τ, and decides with each audited sample's query at it:

- `--decision_rule attack`: `--attacker_oslo_threshold`, {{oslo_threshold}} as in the paper's main experiments
  (Table 7).
- `--decision_rule calibrated`, the default: the largest τ of {{oslo_tau_grid}} that calls at most a share
  `--calibration_fpr` of the calibration samples members, or the smallest if none does. The paper suggests setting τ
  this way, on a few known non-members (App. A.4.2). Each calibration sample is searched once, and sent once for each
  of the {{oslo_tau_count}} values; these queries are counted apart.
- `--decision_rule oracle`: the τ of the same list with the largest TPR − FPR on the audited samples.

`--attacker_oslo_shots` turns on the paper's multi-shot extension (Sec. 5.4), which sends each sample more than one
query: the one at τ and those at the next higher values of the list above. A sample is a member only when the target
keeps its label on all of them. With 3 shots at τ = 0.01, for example, the target gets the queries at 0.05, 0.02 and
0.01; a τ with fewer values above it in the list takes fewer shots. Each shot adds one query per sample, not another
search. The calibrated and oracle rules call members the same way when they choose τ. The paper found that more shots
barely change the result, since the query at the lowest τ decides almost alone (Fig. 7). The default, 1, is OSLO.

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

The target answers one query per sample and τ. The cost is mostly the surrogates' training: the
paper's twelve CIFAR-10 surrogates are large, and on a laptop GPU an InceptionV3 took about 4 minutes per epoch of
25,000 CIFAR-10 images. The search then takes up to `--attacker_oslo_K` times `--attacker_oslo_N` steps per sample,
each a pass forward and back through the source models and forward through the validation models. Most samples stop
early, and the search keeps its batch of samples full while any are left, so that the samples that stop late do not
hold up the others. Every run searches down to the smallest τ of the list. In the paper's setting above, searching
1,000 samples down to τ = 0.01 took about 100 minutes on a laptop GPU, and down to τ = 1e-12, in the test of the ROC
below, about 4 hours.

## ROC and AUC

OSLO's scores are its decisions, 0 or 1, so a threshold on them gives only one point of an ROC. As the paper draws its
ROC curves, by repeating the attack at many τ (Sec. 4.2.1), each τ of the list above is a run of OSLO with its own
decisions, and its false- and true-positive rates are one point. The ROC joins the points with straight lines, from
(0, 0) to (1, 1): any point on a line between two runs is reached by choosing one of the two at random for each
sample. A run with a higher false-positive rate and no more members found than another is left out. The AUC, TPR at
1% FPR and the other curve metrics come from this ROC, and are the same under every rule, so they compare with those
of attacks with graded scores. The paper reports no AUC; this one is the library's. Below the false-positive rate of
the run that flags the fewest non-members, `lowest_fpr`, the TPR is unset (see
[Results](../guide/results.md#tprs-that-an-attack-does-not-reach)): in the test below, every τ called at least 0.2%
of the non-members members, so the TPR at 0.1% FPR is unset.

The list has {{oslo_tau_count}} values, from {{oslo_tau_min}} to {{oslo_tau_max}}: steps of 1, 2 and 5 in τ near 0
and in 1 − τ near 1, so that both ends of the curve have points. Where they matter depends on how confident the
validation models are. In a test on CIFAR-10, with a ResNet18 target and 1,000 members and 1,000 non-members audited,
τ = 0.9 called 24% of the non-members members and τ = 0.999 52%, while the target labels 74% of them correctly with
no perturbation at all, about the most any τ can reach: the false-positive rates from 24% to 74%, half of the curve's
width, lie above τ = 0.9. Validation models that are less sure of their labels, as with many classes, move the curve
to smaller τ.

The search does not depend on τ until it stops, so one search per sample serves every τ, and each τ costs one query
per sample. The queries at the τ the rules decide with are counted in `target_model_queries_total`, the others, sent
only for the ROC, in `target_model_queries_curve`.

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
