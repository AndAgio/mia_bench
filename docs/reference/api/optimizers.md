# Optimizers

The sharpness-aware optimizers and the learning rate schedulers that `TrainManager` builds from the
`--defender_optimizer` and `--defender_lr_sched` options (`--attacker_...` for the attacker's models). `sgd`, `adam`
and `adamw` are PyTorch's. See [Optimizers and schedules](../../guide/optimizers.md).

```{include} ../../_generated/api_optimizers.md
```
