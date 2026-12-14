# Reusing trained models

Training takes most of a run's time: the target model, and the attacker's shadow models. A run stores the models it
trains in folders named by a run key, a hash of the settings they depend on. A later run with the same settings finds
them and loads them instead of training them again, whether it is `run.py`, `train_defender.py` or
`attack_defender.py`.

## Where a run writes

`--out_folder` holds three folders, each with one folder per run key:

- `defenders/<key>/`: the target model's checkpoints, `resume_ckpts/<name>/last.pth` (the last epoch) and `best.pth`
  (the epoch kept as the target), with the training's statistics, and `training.log`, the log of its training.
- `attackers/<key>/`: the attacker's models (shadow models, surrogates, regression model) in the same layout, and
  the shadow datasets, `shadow_datasets_map.pt`.
- `experiments/<key>/`: the logs and the results.

Each folder has a `settings.json` with the settings that its key hashes, and `.lock` files that keep jobs running at
the same time apart (see [Running jobs at the same time](#running-jobs-at-the-same-time)). A run prints its keys when
it starts:

```text
Defender hash: 309ab87b4c109fb0b4d6df8045b1addd
Attacker hash: 039be254eb2d21bd06ed029bb295c907
Experiment hash: 733d8c4b5bb58fb76ead4eb388ac9531
```

## What a key depends on

| Key | Hashes | Shared, for example, by |
|---|---|---|
| Defender | The dataset, the seed and the defender's share of the data; the defender's model and training options; the defense and its settings, with the paper values that fill the unset ones | `run.py` with any attack, `train_defender.py` and `attack_defender.py`; vanilla and the defenses that act only at inference (LDL, MemGuard, Purifier, HAMP's `hamp_test`), which train the same model; `hamp_train` and `hamp_full` |
| Attacker | The dataset, the seed and both shares of the data; the auditing and calibration samples; the number of shadow datasets and their mode (online or offline); the attacker's model and training options; the attack and its settings; for the attacks that train on the target's answers, the settings of the other two keys | Runs of one attack against any defense, except the attacks that train on the target's answers |
| Experiment | The settings of the other two keys, the defense's settings, the decision rules and `--calibration_fpr` | Nothing: a run with the same key writes its results there again |

The seed enters every key: runs with `--seed 0` and `--seed 1` train and attack separate models. The attacker's key
leaves out the defense, with two exceptions: the defender's share of the data, which sets the attacker's samples, and,
for OSLO, the target's architecture, which its surrogates leave out.

Some attacks train their models on the target's answers, its labels or its scores: {{target_answer_attacks}}. Those
models fit one target and one defense, so the attacker's key of these attacks also holds the settings of the other two
keys. For example, LiRA against vanilla and against MemGuard shares its shadow models, while Quantile regression trains
a regression model for each.

No key includes the folders (`--out_folder`, `--datasets_folder`), the device, `--retrain`, or the options of methods
that the run does not use: a vanilla run with `--defender_dp_noise_multiplier 2` reuses the vanilla model.

Each defense and each attack has a version number in its key, and so does the code that every run shares, so that a
change in the code that alters what runs train makes them train again (see
[Adding or changing a method](#adding-or-changing-a-method)).

## When a model is reused

- A training that reached its last epoch is reused. The log says so: "Found a finished training of vanilla_defender
  (100 epochs) in ...: reusing it.", and the run copies the training's log into its own logs (see
  [Logs](results.md#logs)).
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

## Running jobs at the same time

Jobs that run at the same time can need the same models: ten LiRA jobs against ten defenses share the attacker's key,
and so its shadow models. Each training holds a lock on its folder while it trains, so jobs never write the same
files:

- A job that needs a model that another job is training waits for it, then reuses it. The log says so: "Another run
  (node12, process 4242) is training shadow_0 in ...: waiting for it to finish." The ten LiRA jobs train each shadow
  model once.
- A job that is killed, or reaches its time limit, releases its locks, and the next job that needs its model continues
  the training from its last epoch.
- Two runs of the same experiment, with the same experiment key, do not run at once: the second stops when it starts,
  since it would write the same logs and results.
- Give `--retrain` to one job only: each job that has it trains the model again.

The locks are the operating system's locks on the `.lock` files, which stay in the folders and hold no lock once their
job has ended. On a cluster, jobs on different nodes see each other's locks on NFS and GPFS, and on Lustre when it is
mounted with the `flock` option.

### Several GPUs

A run trains on the device that `--device` names: `--device 0` is the first GPU, `--device 1` the second, and
`--device cpu` the CPU; on a Mac, any value but `cpu` is its GPU (MPS). To use every GPU of a machine, run one job per
GPU, with the same `--out_folder`:

```bash
python run.py --dataset cifar10 --defender_mode dp --attacker_mode lira --seed 0 --device 0 &
python run.py --dataset cifar10 --defender_mode dp --attacker_mode lira --seed 1 --device 1 &
wait
```

Jobs that share models, such as LiRA against two defenses, which share its shadow models, train each shared model
once: one job trains it while the other waits, so only the rest of their work runs side by side.

## What every run computes again

- The attack's queries to the target, its scores and the results.
- The models trained outside the training loop of the library: MemGuard's defense model, Purifier's reformer, and the
  attack model of the neural attacks.
- The shadow models, when an attack's setting changes, even one that only acts on the scores (YOQO's α, the number of
  queries of the boundary attacks): every attack setting enters the attacker's key.

## Adding or changing a method

A new defense or attack needs nothing for its runs to be reused: its settings enter the keys through its configs. Its
class has a version, 1 by default (the `version` attribute of `BaseDefender` and `BaseMIA`), and the code that every
run uses, such as the data split, the training loop or the models, has `SHARED_CODE_VERSION` in
`src/utils/variables.py`.

When you change the code, ask whether the change alters what runs store and later runs reuse: the trained models (the
target, the shadow models, the surrogates) and the shadow datasets. If so, raise the version of the method, or
`SHARED_CODE_VERSION`, so that later runs train again in new folders instead of reusing models of the old code:

- Raise it for a change in how the method trains its models or picks their data: a bug fix, a new formula or loss, a
  value written in its code, a different order of random draws.
- Keep it for changes that leave the stored models as they were: to the scores, the decision rules and the results,
  which every run computes again; renaming, comments, docstrings and logging; speed-ups that train the same models.

A new option needs no version: it enters the key by itself, so the method's runs train again. A paper value that the
configs fill in, such as AdvReg's λ for the dataset, enters the key as a value too, so changing its table is enough.
The folders of the old version stay where they are, and can be deleted.

### The version check

`tests/test_versions.py` makes sure that the question is asked. It keeps a fingerprint of each method's code (its
module and the method modules it imports) and of the shared code in `tests/version_fingerprints.json`, with the
version each was taken at; a fingerprint ignores comments, docstrings and formatting. When the code changes and its
version does not, the check fails, names the methods and the files, and asks to decide:

- The change alters what runs store: raise the version, then run `python tests/test_versions.py --update`.
- It does not: run `python tests/test_versions.py --update`.

Commit `tests/version_fingerprints.json` with the change. The check runs with the tests, on every pull request into
`main`, and before each commit that changes `src/` once the repository's hooks are enabled:

```bash
git config core.hooksPath .githooks   # once per clone
```

Two branches that raise the same version separately write different fingerprints on the same line of the file, so
their merge conflicts there: raise the version once more.

## Parameters

```{include} ../_generated/options_reuse.md
```
