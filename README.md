# mia_bench

mia_bench is a benchmark for membership inference attacks and defenses on neural networks. A membership inference
attack guesses, from a trained model's answers, whether a sample was in the model's training set; a defense tries to
stop it while keeping the model accurate. In mia_bench any attack runs against any defense, under one threat model and
with the same metrics, so that their results can be compared.

- **Attacks** that read the model's scores, such as LiRA, RMIA and the quantile regression attack, and attacks that
  read only its predicted labels, such as the boundary distance, noise robustness and OSLO attacks.
- **Defenses** that change the training, such as DP-SGD, SELENA, RelaxLoss and adversarial regularization, and
  defenses that change only the model's answers, such as MemGuard, Purifier and LDL.
- **Datasets** of images (CIFAR-10, CIFAR-100, SVHN, Tiny ImageNet, ImageNet and others) and of tabular records
  (Purchase, Texas, News), models from a tabular MLP to ResNets and vision transformers, and SGD, Adam and
  sharpness-aware optimizers.
- **Each method follows its paper and its authors' code**, with the paper's settings as defaults. The documentation
  says where an implementation differs, and why.
- **One evaluation for every attack**: the same decision rule turns each attack's scores into decisions, and each run
  records the AUC, the true-positive rate at low false-positive rates, results per class and per sample, the target's
  accuracy, and the attack's cost.
- **Trained models are reused**: a target or shadow model trained once serves every later run with the same
  settings, and jobs running at the same time share it.

The documentation is at [mia-bench.readthedocs.io](https://mia-bench.readthedocs.io).

## Installation

```bash
git clone https://github.com/AndAgio/mia_bench.git
cd mia_bench
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

We test with Python 3.13. Runs use the first CUDA GPU by default (`--device 1` for the second), Apple Silicon's GPU
on a Mac without CUDA, and the CPU otherwise (`--device cpu`). On a Mac, `export PYTORCH_ENABLE_MPS_FALLBACK=1` lets
the few operations that Apple's GPU lacks run on the CPU.

On a cluster with Apptainer and an image that has PyTorch, create the environment once inside the image, reusing its
packages, then run everything with that environment:

```bash
apptainer exec --nv <image>.sif python -m venv --system-site-packages .venv
apptainer exec --nv <image>.sif .venv/bin/python -m pip install -r requirements.txt
apptainer exec --nv <image>.sif .venv/bin/python run.py ...
```

With Slurm, `slurm/run_mia.slurm` submits one run, with the options of `run.py` after it, and `apptainers/` has
definitions of images with the dependencies; each file says how to use it:

```bash
sbatch --account=<account> --partition=<partition> slurm/run_mia.slurm --dataset cifar10 --attacker_mode lira
```

## A first experiment

LiRA against an undefended model on Purchase, a tabular dataset, with short trainings (under ten minutes on a
laptop):

```bash
python -m src.data purchase
python run.py --dataset purchase --defender_mode vanilla --attacker_mode lira --n_shadows 8 \
    --defender_epochs 30 --attacker_epochs 30
```

The first command downloads the dataset into `datas/`; a run also downloads a missing dataset by itself. The run
trains the target model, then LiRA's 8 shadow models, scores the auditing samples (half of them members of the
target's training set), and writes its results to `outs/experiments/<experiment key>/results`, a folder it names
in its last line. To print them:

```bash
python summarize_results.py outs/experiments/<experiment key>/results
```

Running the same command again reuses the trained models and only repeats the attack; a run with other options
reuses the models those options leave unchanged, for example the target when only the attack changes.

Without the options that shorten it, a run trains for 100 epochs and LiRA trains 32 shadow models. On an image
dataset, such as `--dataset cifar10`, that takes a GPU and hours.

## Documentation

- [How an experiment runs](https://mia-bench.readthedocs.io/en/latest/guide/experiment.html): the data split, the
  auditing, calibration and shadow samples, and the steps of a run.
- [Attacks](https://mia-bench.readthedocs.io/en/latest/attacks/index.html) and
  [defenses](https://mia-bench.readthedocs.io/en/latest/defenses/index.html): one page each, with how to run it and
  its options.
- [Decision rules](https://mia-bench.readthedocs.io/en/latest/attacks/decision_rules.html): how scores become
  decisions, the same way for every attack or as in each attack's paper.
- [Reusing trained models](https://mia-bench.readthedocs.io/en/latest/guide/reuse.html): training a target once with
  `train_defender.py` and attacking it many times with `attack_defender.py`, `--retrain`, and running jobs at the same
  time.
- [Results and logs](https://mia-bench.readthedocs.io/en/latest/guide/results.html): the result files, the metrics,
  and the mean and confidence interval over several seeds.
- [Command-line options](https://mia-bench.readthedocs.io/en/latest/reference/cli.html), and the
  [API reference](https://mia-bench.readthedocs.io/en/latest/reference/api.html) for adding a method.

## Repository layout

```text
run.py                train or reuse the target, defend it, attack it, and write the results
train_defender.py     train a target only
attack_defender.py    attack a target trained earlier
summarize_results.py  print results, or aggregate them over seeds
src/data/             datasets and the data split
src/models/           architectures
src/mia/attacks/      attacks
src/mia/defenses/     defenses
src/mia/helpers/      the auditing, calibration and shadow samples, the shadow models, and the results
src/optimizers/       sharpness-aware optimizers and learning rate schedules
src/trainer/          training, checkpoints and reuse
src/utils/            command-line options, configs, run keys and logs
slurm/                Slurm jobs: one run, the downloads, and a generator of jobs for a grid of runs
apptainers/           Apptainer images with the dependencies
docs/                 documentation
tests/                unit tests and the smoke tests
```

## Contributing

Issues and pull requests are welcome. [Contributing](https://mia-bench.readthedocs.io/en/latest/contributing.html)
explains how to run the tests, add an option and document a method.

## License

Apache License 2.0, see [LICENSE](LICENSE).
