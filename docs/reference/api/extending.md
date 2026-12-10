# Extending

A defense subclasses `BaseDefender`, which trains its model with `TrainManager`. If the defense changes how the model
answers queries, `defend_model` returns a `DefendedModel`. An attack subclasses `BaseMIA`. A sharpness-aware optimizer
that wraps a base optimizer, as those of [Optimizers](optimizers.md) do, takes `BaseOptimizerStateMixin` so that
checkpoints keep the base optimizer's state. A dataset that does not track the original indices of its samples
gets them from `IndexedDataset`, and a part of a dataset is taken with `SubsampledDataset` (see
[Datasets](../../guide/datasets.md)). See [Documenting a method](../../contributing.md) for the rest.

```{include} ../../_generated/api_extending.md
```
