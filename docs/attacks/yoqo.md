# YOQO

YOQO ([Wu et al., ICLR 2024](https://tianweiz07.github.io/Papers/24-iclr-1.pdf)) is label-only, and sends the target a
single query per sample. The authors' code is [here](https://github.com/WU-YU-TONG/YOQO).

A sample that a model trains on pushes the model's decision boundary away from it. Around the sample, some inputs then
get the sample's label only from models that trained on it: the paper's improvement area. YOQO searches for a query in
this area on shadow models, and sends it to the target once. The sample is called a member when the target gives the
query the sample's label. The score is that decision, 0 or 1.

The search is gradient descent from the sample, on shadow models trained on the attacker's data with the true labels.
Each shadow model that did not train on the sample, an out-model, should give the query its own most likely label
other than the sample's. The mode sets what else the search asks for:

- `online_yoqo`: the shadow models that trained on the sample, the in-models, should keep the sample's label (the
  paper's Eq. 4). `--attacker_yoqo_alpha` weighs the out-models' part, {{yoqo_alpha}} as in the paper.
- `offline_yoqo`: no shadow model trains on the sample, and the query stays close to it instead (Eq. 5).
  `--attacker_yoqo_gamma` weighs the mean squared distance to the sample, {{yoqo_gamma}} as in the paper.

The losses are scaled as in the authors' code, which the paper's experiments ran: each in/out pair's loss by
{{yoqo_online_scale}}/(1 + α), and each out-model's loss, with the distance counted once per out-model, by
{{yoqo_offline_scale}}/(1 + γ). At the paper's α and γ both scales are 1, and the losses are Eq. 4 and Eq. 5 but for
the distance, which Eq. 5 counts once. Away from them, α and γ also rescale the shadow models' part, which is how they
move the attack's decisions in the paper's Fig. 6. Under Eq. 5 as written, the distance, averaged over the input's
values, is too small to matter: in the test below, every γ from 0 to 5 gave the same decisions.

The search stops once its loss, divided by the number of in/out pairs (online) or of out-models (offline), is at most
`--attacker_yoqo_adv_opt_loss_threshold`, or after `--attacker_yoqo_adv_opt_max_iter` steps. Unset, both are the
paper's: {{yoqo_online_threshold}} and {{yoqo_online_max_iter}} steps online, {{yoqo_offline_threshold}} and
{{yoqo_offline_max_iter}} steps offline. The paper gives its thresholds, {{yoqo_paper_online_loss}} and
{{yoqo_paper_offline_loss}}, for the loss summed over its {{yoqo_paper_pairs}} pairs or out-models; dividing by their
number keeps the stop the same whatever `--n_shadows`. The step size, `--attacker_yoqo_adv_opt_lr` ({{yoqo_lr}}), is the
authors' code's, since the paper does not give it.

The attack trains `--n_shadows` shadow models ({{n_shadows}} unless set), each on its own shadow dataset of
{{shadow_dataset_share}} of the attacker's data, with the attacker's training options (see
[Training defaults](../reference/training.md)). Online, every audited and calibration sample is in exactly half of
the shadow datasets, so by default each sample has 16 in-models and 16 out-models: the paper's 16 pairs. The paper
pairs them more strictly: for each sample, it trains 16 in-models, each on an out-model's data plus the sample, which
would take 16 models per audited sample. The shadow models here serve every sample, as LiRA's do, and the online
attack still reached the paper's accuracy in the test below. Offline, no shadow dataset holds an audited sample, so
every shadow model is an out-model; the paper's offline attack uses 16, with `--n_shadows 16`.

In a test in the paper's main setting, the authors' CNN7 trained with their recipe on 2,500 CIFAR-10 images (100%
training and 65% test accuracy), with 32 shadow models trained on 2,500 other images plus their half of the audited
samples, and 250 members and 250 non-members audited, the online attack reached 81.2% accuracy and the offline
attack 77.8%. The paper reports 81.65% and 79.19% (Table 2). Calling every correctly classified image a member gave
66.0% (the paper's 67.85%). Both attacks called about a third of the non-members members. With 32 out-models, the
default, instead of the paper's 16, the offline attack reached 80.2%, and called 27% of the non-members members.

## ROC and AUC

YOQO's scores are its decisions, 0 or 1, so a threshold on them gives a single point of an ROC. The paper varies its
knob, α online and γ offline, to trade members found against non-members called members (Fig. 6). The library does
the same: it runs the search at each of {{yoqo_grid_size}} values, α = {{yoqo_alpha_grid}} online and
γ = {{yoqo_gamma_grid}} offline, and each value is a run with its own decisions, one point of the ROC. As for
[OSLO](oslo.md)'s τ, the ROC joins the points with straight lines from (0, 0) to (1, 1), leaving out the runs that
another beats, and the AUC, the TPR at a fixed FPR and the other curve metrics come from it, the same under every
rule. The paper reports accuracy only; this AUC is the library's.

The knob does not reach low false-positive rates. In a test on CIFAR-10, with a ResNet18 target trained with the
library's defaults and 1,000 members and 1,000 non-members audited:

- Online, α moved the false-positive rate from 63% (α = 0.1) down to 48% (α = 64). No larger α went lower, up to
  1,000,000: there the in-models no longer count, the limit that the grid's 10,000 stands for.
- Offline, γ moved it from 43% (γ = 0, its lowest) up to 73% (γ = 100). A larger γ keeps the query at the sample,
  which the target labels correctly for 73.5% of the non-members.
- The TPRs at 0.1%, 1% and 10% FPR were all unset (see
  [Results](../guide/results.md#tprs-that-an-attack-does-not-reach)). At its lowest false-positive rate,
  `tpr_at_lowest_fpr`, YOQO found 96% of the members at 48% online and 92% at 43% offline.
- The curve's AUC was 0.748 online and 0.762 offline, against 0.726 and 0.706 for the single point at the paper's α
  and γ. On the same samples, at 43% FPR, the loss attack found every member and online [LiRA](lira.md) 99.8%.

The paper says that YOQO cannot adjust its true- and false-positive rates (Sec. 4), and OSLO's paper that it is
ineffective at low false-positive rates (App. A.6). On the smaller target of the test above, the knob went lower,
to 27% (α = 32) online and 23% (γ = 0) offline.

The decision rules choose the value, each with its own query:

- the attack rule, `--attacker_yoqo_alpha` or `--attacker_yoqo_gamma`: the paper's {{yoqo_alpha}} and {{yoqo_gamma}}
  unless set, queried too when not in the grid;
- the calibrated rule, the value of the grid that calls the most calibration samples members while calling at most
  `--calibration_fpr` of them, or the fewest if none does, as OSLO sets τ;
- the oracle rule, the value of the grid with the best TPR − FPR on the auditing samples.

The target answers one query per sample and value. The queries at the values the rules decide with count in
`target_model_queries_total`, the others, sent only for the ROC, in `target_model_queries_curve`. The calibrated rule
searches the calibration samples at every value of the grid too, counted in `target_model_queries_calibration`.

The cost is the shadow models' training, then the searches: each step runs every shadow model forward and backward
on the queries, and each value of the knob is a search of its own, so the ROC multiplies the search's time by about
{{yoqo_grid_size}}. In the test above, the online search for 500 queries at one value took about 100 seconds on a
laptop GPU; in the ResNet18 test, about 16 minutes for 2,000 queries.

## Usage

```bash
python run.py --attacker_mode online_yoqo --dataset cifar10 --defender_mode none
```

Each decision rule decides at its own value of α or γ (above, and [Decision rules](decision_rules.md)); the attack
rule's are the paper's. The attack is {py:class}`~src.mia.attacks.label_only.yoqo.Yoqo`.

## Parameters

`--n_shadows` is the number of shadow models, shared with the other attacks that train several. The shadow models'
architecture and training come from the attacker's options, and `--attacker_data_split_perc` sets how much data the
attacker has.

```{include} ../_generated/options_yoqo.md
```
