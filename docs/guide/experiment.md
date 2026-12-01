# How an experiment runs

`run.py` runs one experiment: it trains a target model, with or without a defense, runs one attack against it, and
measures how well the attack tells the target's training samples from other samples of the same distribution. This
page describes the data each side gets, and the steps of a run.

## The data split

The dataset, with its training and test sets merged, is split once, class by class, with `--seed`:

- The defender gets a share `--defender_data_split_perc` of it ({{defender_data_share}} by default), cut into its
  training, validation and test sets ({{defender_train_share}}, {{defender_val_share}} and {{defender_test_share}} of
  its share). The target model trains on the training set, and keeps the epoch with the best validation score. The
  test set gives the target's test accuracy and the attack's non-members.
- The attacker gets a share `--attacker_data_split_perc` ({{attacker_data_share}} by default), disjoint from the
  defender's. Its shadow models, its calibration samples and the population samples of some attacks come from it.

Shares that add up to less than 1 leave the rest of the dataset unused, with a warning. The defender's sets depend only
on its share and the seed, so that a change of the attacker's share leaves the target model as it is.

## The auditing samples

The attack is judged on `--n_auditing_samples` samples ({{n_auditing_samples}} by default). A share `--audit_in_perc`
of them ({{audit_in_share}}) are members, drawn from the target's training set, and the rest are non-members, drawn
from the defender's test set. The attack scores them without their membership. They depend only on the defender's
data and the seed, so every attack against the same target audits the same samples.

## The calibration samples

`--n_calibration_samples` of the attacker's samples ({{n_calibration_samples}} by default) are held out as known
non-members of the target, on which the default decision rule sets its threshold (see
[Decision rules](../attacks/decision_rules.md)). They are held out whenever the attack loads the attacker's data,
whichever decision rule runs, so that the shadow datasets do not depend on the rule.

## Shadow models

Most attacks train shadow models: models like the target, trained on the attacker's data, from which the attack learns
how members and non-members score. Each shadow model trains on its own shadow dataset, a random
{{shadow_dataset_share}} of the attacker's samples, calibration samples excluded, with the attacker's training options
(see [Training defaults](../reference/training.md)). Its architecture is `--attacker_model`, unless the attack picks
its own, as [OSLO](../attacks/oslo.md) does. `--n_shadows` ({{n_shadows}} by default) sets their number for the
attacks that train several; each attack's page says how many it trains.

Where the auditing samples go depends on the attack's mode:

- Offline, no auditing sample is in any shadow dataset: no shadow model trained on any of them.
- Online, each auditing sample is in exactly half of the shadow datasets, rounded down, in place of one of the
  attacker's samples: half of the shadow models trained on it, and the other half did not. The attacker trains on the
  samples it audits, as in LiRA's online attack.

The calibration samples go where the auditing samples go, so that they are scored as the auditing non-members are.
The samples that an attack draws outside a shadow dataset, and population samples, are never calibration samples.

The shadow datasets are drawn with the seed, and stored as lists of sample indices in {{shadow_datasets_folder}}
under the attacker's hash: runs with the same attacker settings reuse them.

## Samples keep their original index

Each sample keeps its index in the merged dataset, its original index, through every split and subset. The
per-sample results identify each auditing sample by it, and the shadow datasets are lists of them. Code that adds a
defense or an attack should key per-sample data by original index rather than by position, and take subsets with
`SubsampledDataset`, by original indices or with `SubsampledDataset.from_positions`, rather than with torch's `Subset`,
which loses them.

## The steps of a run

1. The defender trains the target model and, if its defense acts on the trained model, applies it.
2. The attack draws its auditing, calibration and shadow samples, then prepares: it trains its shadow models, or
   whatever else it needs.
3. The attack scores the calibration samples, if a decision rule needs them, then the auditing samples. The queries to
   the target are counted, those of the calibration samples apart.
4. The decision rules turn the scores into membership decisions, and the results are written: the metrics of each
   decision rule and attack setting, and the prediction for each auditing sample.

Each trained model is checkpointed. With `--resume`, training starts from the last checkpoint of a run with the same
settings, so that a model trained before is not trained again; without it, the model is trained from scratch.

## Parameters

```{include} ../_generated/options_experiment.md
```
