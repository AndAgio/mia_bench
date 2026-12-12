# mia_bench

mia_bench is a benchmark for membership inference attacks and defenses, in which any attack can be run against any
defense. To install it and run a first experiment, see the [README](https://github.com/AndAgio/mia_bench#readme).

- [How an experiment runs](guide/experiment.md): the data split, the auditing, calibration and shadow samples, and
  the steps of a run
- [Datasets](guide/datasets.md): the datasets, downloading them, and adding one
- [Models](guide/models.md): the architectures, the image sizes they take, and adding one
- [Optimizers and schedules](guide/optimizers.md): the sharpness-aware optimizers, their settings, and the learning
  rate schedules
- [Reusing trained models](guide/reuse.md): where runs store their models, the run keys, `--retrain`, attacking a
  trained defender, jobs running at the same time, and the version check
- [Results and logs](guide/results.md): the result files, the metrics, and printing and aggregating results with
  `summarize_results.py`
- [Defenses](defenses/index.md)
- [Attacks](attacks/index.md), and the [decision rules](attacks/decision_rules.md) that turn their scores into
  decisions, by default the same for every attack or, with `--decision_rule attack`, as in each attack's paper
- [Command-line options](reference/cli.md)
- [Training defaults](reference/training.md)
- [API reference](reference/api.md)
- [Contributing](contributing.md): adding an option, documenting a method

```{toctree}
:hidden:
:caption: Guide

guide/experiment
guide/datasets
guide/models
guide/optimizers
guide/reuse
guide/results
```

```{toctree}
:hidden:
:caption: Methods

defenses/index
attacks/index
```

```{toctree}
:hidden:
:caption: Reference

reference/cli
reference/training
reference/api
```

```{toctree}
:hidden:
:caption: Contributing

contributing
```
