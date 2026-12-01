# Experiment

The classes that hold an experiment's samples and results: the auditing and calibration samples, the shadow datasets
and models, and the results of each attack setting. An attack gets them from `BaseMIA` (see
[Extending](extending.md)) and, if it trains shadow models, from a `ShadowManager`. See
[How an experiment runs](../../guide/experiment.md).

```{include} ../../_generated/api_experiment.md
```
