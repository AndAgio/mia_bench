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
and for RobustMIA one per value of its `a` too. Each result has `params`, which say which one it is, e.g.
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
decision rule. With the default {{n_auditing_samples}} auditing samples, {{default_non_members}} of them non-members,
the false-positive rate moves in steps of {{default_fpr_step}}, so the TPR at 0.1% FPR counts only the thresholds
with no false positive at all; more auditing samples (`--n_auditing_samples`) make the low-FPR metrics finer.

```{include} ../_generated/result_metrics.md
```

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
