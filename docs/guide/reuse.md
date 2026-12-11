# Reusing trained models

Training takes most of a run's time: the target model, and the attacker's shadow models. A run stores the models it
trains in folders named by a run key, a hash of the settings they depend on. A later run with the same settings finds
them and loads them instead of training them again, whether it is `run.py`, `train_defender.py` or
`attack_defender.py`.

## Where a run writes

`--out_folder` holds three folders, each with one folder per run key:

- `defenders/<key>/`: the target model's checkpoints, `resume_ckpts/<name>/last.pth` (the last epoch) and `best.pth`
  (the epoch kept as the target), with the training's statistics.
- `attackers/<key>/`: the attacker's models (shadow models, surrogates, regression model) in the same layout, and
  the shadow datasets, `shadow_datasets_map.pt`.
- `experiments/<key>/`: the logs and the results.

Each folder has a `settings.json` with the settings that its key hashes. A run prints its keys when it starts:

```text
Defender hash: 309ab87b4c109fb0b4d6df8045b1addd
Attacker hash: 039be254eb2d21bd06ed029bb295c907
Experiment hash: 733d8c4b5bb58fb76ead4eb388ac9531
```

## What a key depends on

| Key | Hashes | Shared, for example, by |
|---|---|---|
| Defender | The dataset, the seed and the defender's share of the data; the defender's model and training options; the defense and its settings, with the paper values that fill the unset ones | `run.py` with any attack, `train_defender.py` and `attack_defender.py`; vanilla and the defenses that act only at inference (LDL, MemGuard, Purifier, HAMP's `hamp_test`), which train the same model; `hamp_train` and `hamp_full` |
| Attacker | The dataset, the seed and both shares of the data; the auditing and calibration samples; the number of shadow datasets and their mode (online or offline); the attacker's model and training options; the attack and its settings | Runs of one attack against any defense |
| Experiment | The settings of the other two keys, the defense's settings, the decision rules and `--calibration_fpr` | Nothing: a run with the same key writes its results there again |

The seed enters every key: runs with `--seed 0` and `--seed 1` train and attack separate models. The attacker's key
leaves out the defense, with two exceptions: the defender's share of the data, which sets the attacker's samples, and,
for OSLO, the target's architecture, which its surrogates leave out.

No key includes the folders (`--out_folder`, `--datasets_folder`), the device or the number of GPUs (the batch size is
the same on any number), `--retrain`, or the options of methods that the run does not use: a vanilla run with
`--defender_dp_noise_multiplier 2` reuses the vanilla model.

Each defense and each attack has a version number in its key, and so does the code that every run shares, so that a
change in the code that alters what runs train makes them train again (see
[Adding or changing a method](#adding-or-changing-a-method)).

## When a model is reused

- A training that reached its last epoch is reused. The log says so: "Found a finished training of vanilla_defender
  (100 epochs) in ...: reusing it."
- A training that stopped earlier, because the run was interrupted, continues from its last epoch.
- `--retrain defender`, `--retrain attacker` or `--retrain all` trains those models again from scratch, and replaces
  the stored ones.

To train a second model and keep the first, change the seed, or the output folder.

The results report the training times as if the run had trained every model: a reused training counts the time it
took when it was trained, so runs that reuse models and runs that train them report comparable times.

For example, these runs train one target, and LiRA's shadow models once:

```bash
python train_defender.py --dataset cifar10 --seed 0                       # trains the target
python run.py --dataset cifar10 --seed 0 --attacker_mode lira             # trains the shadow models
python run.py --dataset cifar10 --seed 0 --attacker_mode lira --defender_mode ldl
python run.py --dataset cifar10 --seed 0 --attacker_mode lira --decision_rule oracle
```

The last two reuse both: LDL acts only at inference, on the same target, and a decision rule only changes the results.

## Attacking a trained defender

`attack_defender.py` runs an attack on a defender trained earlier, by `train_defender.py` or `run.py`, and never
trains the defender: when no finished training matches, it stops with an error. It takes the options of `run.py`, and
the defender's options find the trained model, so pass the ones it was trained with:

```bash
python train_defender.py --dataset cifar10 --seed 0 --defender_mode relax_loss
python attack_defender.py --dataset cifar10 --seed 0 --defender_mode relax_loss --attacker_mode lira
```

The data split needs no option of its own: it is drawn again from the dataset, the seed and the shares, which give
the same split every time. The rest of the run is that of `run.py`: the defense is applied (MemGuard and Purifier fit
their models then), the attacker trains its shadow models or reuses them, and the results go to the experiment's
folder. `--retrain attacker` works as in `run.py`; `--retrain defender` and `--retrain all` are refused.

## What every run computes again

- The attack's queries to the target, its scores and the results.
- The models trained outside the training loop of the library: MemGuard's defense model, Purifier's reformer, and the
  attack model of the neural attacks.
- The shadow models, when an attack's setting changes, even one that only acts on the scores (YOQO's α, the number of
  queries of the boundary attacks): every attack setting enters the attacker's key.

## Adding or changing a method

A new defense or attack needs nothing for its runs to be reused: its settings enter the keys through its configs. Its
class has a version, 1 by default (the `version` attribute of `BaseDefender` and `BaseMIA`), and the code that every
run uses, such as the data split or the training loop, has `SHARED_CODE_VERSION` in `src/utils/variables.py`.

Before committing a change, ask whether a run with the same settings would give other results. If so, raise the
version of the method, or `SHARED_CODE_VERSION`, so that later runs train again in new folders instead of reusing
models of the old code:

- Raise it for a bug fix or a new formula that changes the trained models, the scores or the decisions, a value
  written in the method's code, or a different order of random draws.
- Keep it for renaming, comments and docstrings, logging, and speed-ups that give the same outputs.

A new option needs no version: it enters the key by itself, so the method's runs train again. A paper value that the
configs fill in, such as AdvReg's λ for the dataset, enters the key as a value too, so changing its table is enough.
The folders of the old version stay where they are, and can be deleted.

## Parameters

```{include} ../_generated/options_reuse.md
```
