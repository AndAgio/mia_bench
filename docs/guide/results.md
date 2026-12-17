# Results and logs

Each run writes its results and logs to its experiment's folder, `outs/experiments/<experiment key>/` (see
[Reusing trained models](reuse.md) for the keys):

```text
outs/experiments/<experiment key>/
├── settings.json                     the settings that the key hashes
├── results/
│   ├── results.json                  every metric of every result
│   ├── summary.json                  the metrics that are single values
│   ├── summary.csv                   the same, as a table
│   └── membership_predictions.jsonl  one line per auditing sample
└── logs/
    ├── defender/
    │   ├── defender.log
    │   └── vanilla_defender training.log   the training of a model that the run reused
    └── attacker/
        ├── attacker.log
        └── attacker shadow 0/
            ├── attacker shadow 0.log
            └── shadow_0 training.log
```

A later run of the same experiment replaces the results and adds to the logs.

## Results

A run gives one result per decision rule (`--decision_rule`, see [Decision rules](../attacks/decision_rules.md)),
and for RMIA one per value of its `a` too. Each result has `params`, which say which one it is, e.g.
`{"decision_rule": "calibrated"}`, and its metrics.

- `results.json` lists the results, each with its `params`, all its `metrics` (below) and `meta`, the time it was
  written.
- `summary.json` has one row per result: its `params` and the metrics that are single values, with the lists
  `correctly_identified_ids` and `recovered_member_ids`. `summary.csv` has the same rows without the lists, one
  column per metric, for a spreadsheet or pandas.
- `membership_predictions.jsonl` has one line per auditing sample and result: the sample's original index
  (`dataset_id`, see [Samples keep their original index](experiment.md#samples-keep-their-original-index)), its
  membership, the attack's score, the decision, whether the decision is right, its class, and whether the target
  classifies it correctly. One line, shown here over several:

```json
{"params": {"decision_rule": "calibrated"}, "dataset_id": 19942, "membership_label": 1, "membership": "member",
 "score": 0.93, "predicted_membership": 1, "correctly_identified": true, "class_label": 11,
 "model_prediction_correct": true}
```

To read them in Python:

```python
import pandas as pd

summary = pd.read_csv('outs/experiments/<experiment key>/results/summary.csv')
predictions = pd.read_json('outs/experiments/<experiment key>/results/membership_predictions.jsonl', lines=True)
```

## Metrics

AUC, TPR at a fixed FPR and the membership advantage come from the scores alone. The decision metrics depend on the
decision rule.

```{include} ../_generated/result_metrics.md
```

### How many samples the low-FPR metrics need

A TPR at a low FPR rests on the few non-members with the highest scores. With the default {{n_auditing_samples}}
auditing samples, {{default_non_members}} of them non-members, each non-member above a threshold adds
{{default_fpr_step}} to the false-positive rate: the TPR at 1% FPR allows {{default_fp_at_1}} false positives, and the
TPR at 0.1% FPR only {{default_fp_at_01}}. A few non-members more or less above a threshold, by the luck of the draw,
then move that TPR a lot.

As a rule of thumb, trust a TPR at a false-positive rate when that rate allows at least {{reliable_false_positives}}
false positives among the audited non-members, that is with at least {{reliable_false_positives}} / FPR non-members:
{{reliable_non_members_at_1}} for 1% FPR, {{reliable_non_members_at_01}} for 0.1%. Each result says whether its TPRs
meet it, in `tpr_at_fpr_0.01_reliable` and the like, and `summarize_results.py` marks the others "rough". The
defaults meet it at 1% FPR and not at 0.1%, so read the TPR at 0.1% FPR as a rough indication.

More auditing samples (`--n_auditing_samples`) make the low-FPR metrics more reliable, within three limits:

- The non-members come from the defender's test set, {{defender_test_share}} of the defender's share of the dataset
  ({{defender_data_share}} by default): for CIFAR-10's 60,000 images, {{cifar10_non_member_pool}} non-members, and
  fewer for smaller datasets. A run that asks for more stops with an error.
- Each auditing sample costs the attack's queries, so the label-only attacks that query the target many times per
  sample take longer in proportion.
- The online attacks put each auditing sample in half of their shadow datasets, so that a large auditing set takes up
  a large part of them on a small dataset.

The calibrated decision rule has the same limit on its calibration samples (see
[Decision rules](../attacks/decision_rules.md#how-close-the-calibrated-rule-gets-to-its-false-positive-rate)).

### 90% ranges

The AUC, the TPR at each false-positive rate, the recall and the specificity of a result come with a 90% range, such
as `auc_low` to `auc_high`: how far another draw of as many auditing samples could have moved them. For example, in a
test of [OSLO](../attacks/oslo.md) on CIFAR-10 with a ResNet18 target and 1,000 members and 1,000 non-members
audited, the TPR at 1% FPR was 0.14, with a range from 0.12 to 0.23.

The ranges come from the scores the run already has, so nothing is trained or queried again. The library draws, with
repeats, as many members as were audited from the audited members and as many non-members from the audited
non-members, {{range_resamples}} times (a stratified bootstrap). It recomputes each metric on each draw and keeps the
values between the {{range_low_percentile}} and the {{range_high_percentile}} percentiles. On 2,000 auditing samples
this takes under a second per result. The draws use a fixed seed, so attacks audited on the same samples (the same
`--seed`) are resampled alike.

The ranges cover only the luck of which samples were audited. They leave out the randomness of the attacker's
training, such as its shadow models, and, for the recall and the specificity of the calibrated rule, the luck of the
calibration samples. Running several seeds and aggregating them (below) covers all of it.

A rough TPR has a rough range too. In a test with simulated scores whose true AUC and TPRs were known, over 300 draws
of 1,000 members and 1,000 non-members, the 90% ranges held the true AUC and the true TPR at 1% FPR about 90% of the
time, as they should, but the true TPR at 0.1% FPR only 70-76% of the time. The TPR at 0.1% FPR itself came out too
high on average, 0.18 for a true 0.14. Resampling cannot draw non-members that score higher than the audited ones.

### TPRs that an attack does not reach

`lowest_fpr` is the lowest false-positive rate at which the attack flags any sample: that of the samples with the
highest score. With graded scores, one sample has the highest score, so this rate is 0 or that of one non-member,
unless several samples tie at the top.
An attack whose scores are 0 or 1 flags either the samples it calls members or all of them, so its lowest
false-positive rate is that of its decisions. OSLO's and [YOQO](../attacks/yoqo.md)'s is that of their run that flags
the fewest non-members: in the test above, 3 of the 1,000 non-members for OSLO; for YOQO, often far above 1%.

A TPR at a lower false-positive rate is unset (null in `results.json`), and so is its range, rather than 0: the
attack cannot be set to flag fewer non-members. `tpr_at_lowest_fpr` says what it finds at its strictest instead: in
the test above, OSLO found 10.4% of the members at a `lowest_fpr` of 0.3%. `summarize_results.py` prints an unset TPR
as "unreachable", with these two, and `--aggregate` averages each TPR over the runs that reach it.

The ROC curve still joins (0, 0) to the attack's first point with a straight line, and the AUC counts the area under
it. A point on that line is reached by flagging each sample of the first point at random, with some probability,
which no attacker after confident claims would do. To plot an attack's ROC, draw that segment dashed, and use log
axes, as the [LiRA](../attacks/lira.md) paper does, to see the false-positive rates below 1%. On log axes, the dashed
segment runs parallel to the diagonal of random guessing.

## Printing and aggregating results

`summarize_results.py` prints the main metrics of each result of an experiment, from its `results` folder or its
`results.json`:

```bash
python summarize_results.py outs/experiments/<experiment key>/results
```

With `--ids`, it also prints the original indices of one group of auditing samples: {{id_choices}}. For example,
`--ids members` lists the members that the attack found.

To report a mean with a confidence interval, run the same experiment with several seeds (`--seed`, which changes the
data split, the samples and the trainings), then aggregate the results below a folder:

```bash
python summarize_results.py outs/experiments --aggregate
```

`--aggregate` finds every `results.json` below the folder and groups the results that differ only in their seed. Each
result records the settings of its experiment's run key without the seed, `comparison_settings`, and their hash,
`comparison_key`: results with the same key, decision rule and attack parameter (OSLO reports one result for each
of its thresholds) form a group, so that runs that differ in anything else, such as a learning rate or the version of
a method, are never averaged together. It writes
`aggregate_summary.json` and `aggregate_summary.csv` to the folder (or to `--output-dir`). For each group it gives the
number of runs, their seeds, and for each of {{aggregated_metrics}} the mean, the sample standard deviation and a
two-sided 95% Student-t confidence interval, cut to [0, 1] for rates and accuracies. A group of one run has a
standard deviation of 0.

A group is named by its dataset; its attack and its defense, each with the version of its code and the model it
uses; the version of the shared code; and its decision rule. Two groups with the same name also list the settings in
which they differ, here the target's learning rate:

```{include} ../_generated/aggregate_example.md
```

Results of older runs, which did not record their comparison settings, are grouped by the settings they recorded,
and the summary says how many there are.

## Logs

`defender.log` follows the target's training and its defense, `attacker.log` the attack, and each model that the
attacker trains, such as a shadow model, has a log of its own. The console shows the same messages.

Each training also keeps a log of its own next to its checkpoints, `training.log` (see
[Where a run writes](reuse.md#where-a-run-writes)), to which a training continued after an interruption adds its
epochs. A run that reuses a trained model copies that log into its own logs, as `<model> training.log`, so that an
experiment's folder holds the training of every model it used.

An error that stops a run goes, with its traceback, to the console and to the log of the side that was running,
`defender.log` or `attacker.log`. An error while the attacker trains one of its models also goes to that model's log
and its `training.log`, and `attacker.log` names the model: "attacker shadow 7 stopped by RuntimeError; its log: ...".

## Being told when a run ends

A run can take hours. [Apprise](https://github.com/caronc/apprise) sends a message when it ends, to Telegram, email,
Slack, ntfy or about a hundred other services, with no change to mia_bench:

```bash
pip install apprise
python run.py --dataset cifar10 --defender_mode vanilla --attacker_mode lira; apprise -b "run.py ended: exit $?"
```

`$?` is the exit code of `run.py`: 0 when it finished, another value when it failed. Apprise reads where to send the
message from `~/.config/apprise.conf`, one address per line, such as `tgram://<bot token>/<chat id>` for a Telegram
bot or `mailto://<user>:<password>@gmail.com` for an email, so that the addresses stay out of the commands. On a
cluster, Slurm can email instead: `#SBATCH --mail-type=END,FAIL` and `#SBATCH --mail-user=<address>`.
