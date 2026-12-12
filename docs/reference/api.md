# API reference

The classes to subclass when adding a defense or an attack, the class behind each method, the classes that hold an
experiment's samples and results, and the settings.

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
| [Settings](api/settings.md) | The configs that the command-line settings become, the loggers, and the file locks. |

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
api/settings
```
