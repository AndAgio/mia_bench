# API reference

The classes to subclass when adding a defense or an attack, the class behind each method, and the classes that hold an
experiment's samples and results.

| Section | Classes |
|---|---|
| [Extending](api/extending.md) | The base classes of defenses and attacks, and the training loop. |
| [Defenses](api/defenses.md) | One class per defense. |
| [Attacks](api/attacks.md) | One class per attack. |
| [Datasets](api/datasets.md) | The datasets, and the wrappers that keep their samples' original indices. |
| [Models](api/models.md) | The architectures. |
| [Optimizers](api/optimizers.md) | The sharpness-aware optimizers and the learning rate schedulers. |
| [Training](api/training.md) | The checkpoints and the statistics of a training. |
| [Experiment](api/experiment.md) | The auditing, calibration and shadow samples, the shadow models, and the results. |

```{toctree}
:hidden:

api/extending
api/defenses
api/attacks
api/datasets
api/models
api/optimizers
api/training
api/experiment
```
