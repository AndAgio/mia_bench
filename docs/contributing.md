# Contributing

## Running the tests

Run the tests from the repository root. The unit tests take a minute or two on a CPU:

```bash
python -m unittest discover -s tests -t .
```

They include the version check, which asks for a decision when a method's code changes (see
[The version check](guide/reuse.md#the-version-check)).

`tests/smoke_test_all.py` runs every attack and every defense on a few hundred samples of CIFAR-10 with ResNet-18,
for a few epochs, and goes on after a failure. It checks that each run finishes with well-formed outputs, not that an
attack is strong or a defense good. It needs a GPU, or patience:

```bash
python tests/smoke_test_all.py --device 0
```

- `--preset` sets the size of the cases: `smoke`, the default, runs one small case per attack and defense; `edge`
  runs five cases per method, at the edges of its options; `quick` trains for one epoch; `medium` runs larger cases,
  for ten epochs.
- `--only attack:lira defense:dp` runs some methods only; `--list-components` lists their names.
- `--dry-run` prints the cases and their commands without running them.
- Options after `--` go to every case, e.g. `-- --defender_epochs 2`. `--grid` runs one case for each combination of
  option values, e.g. `--grid defender_optimizer=sgd,sam defender_relax_loss_flatten='*'`, where `'*'` takes every
  choice of the option; `--list-options relax_loss` lists the options whose name contains `relax_loss`.

The attacks share one vanilla target, trained once; each case's models are deleted after it, unless `--keep-work`.
The cases' logs and `report.json` go to a new folder in `--output-dir`, `smoke_test_results/` by default. The script
exits with 1 if a case failed, and with 130 when interrupted, after writing the report of the cases run so far.

A few test files also run as scripts, on real data: `tests/test_transfer_mia.py` (`--direction-only` for its quick
check), `tests/test_oslo_mia.py --smoke` and `tests/test_robust_mia.py`. `tests/test_relax_loss.py` compares
RelaxLoss with the paper on synthetic data, with each optimizer.

## Adding an option

An option goes from the command line to a method in three steps:

1. Add it to `build_parser`, in `src/utils/settings.py`. Name it after its method, `--defender_<method>_<name>` or
   `--attacker_<method>_<name>`, and give it a help string without "|", which would end a cell of the generated
   tables. When the paper picks the value per dataset, leave the default unset.
2. Add a field to the method's configs in `src/utils/configs.py`, e.g. `HampDefenseConfigs`, and set it in
   `generate_configs_from_settings`, which fills an unset option with the paper's value for the dataset.
3. Read it in the method from its configs: `defender_configs.defense` for a defense, `self.attack_configs` for an
   attack.

The new field enters the run keys by itself: the method's runs train again, and no version needs to change (see
[Reusing trained models](guide/reuse.md#adding-or-changing-a-method)). The option appears in the table of the
method's page if its name starts with one of the method's prefixes in `METHOD_OPTIONS` (below).

## Documenting a method

Keep docstrings short: name the paper and point to the method's page. If a line of code makes a choice the paper
doesn't explain, add a comment there.

Each method gets a page in `docs/defenses/` (or `docs/attacks/`) with:

1. a short description, with links to the paper and the authors' code;
2. Usage: an example command;
3. Parameters: what they do and their defaults;
4. Differences from the paper, only if they matter to users of the method: one bullet each, with the reason.

Write for someone who wants to run the method: what it does, what it costs, and how its options change it. If a
value is defined in the code, generate its table in `docs/conf.py` instead of copying it, as `hamp_parameters` does.
The table of the method's command-line options is generated too: add the prefix of their names to `METHOD_OPTIONS`
and include `_generated/options_<method>.md`. Add the method's class to `API_SECTIONS`, which generates its page in
the [API reference](reference/api.md).

A defense that changes how the model answers queries returns a `DefendedModel` from `defend_model` and implements
`defend`. If it leaves training unchanged, it sets `inference_only = True`. An attack that reads the model's internal
features overrides `reads_features`. With both, the run log notes that the result measures the undefended model's
features.

An attack implements `optimize` and `score`. `score` returns `MembershipScores` for the samples it is given, the
auditing or the calibration samples, without their membership labels: larger scores for likelier members, with the
attack's own decisions if it has a rule. An attack without one sets `has_own_decisions = False`, and an attack whose
scores are its decisions, 0 or 1, sets `binary_scores = True`, so that the calibrated rule keeps them. The decision
rule (`--decision_rule`) then sets the decisions and the results.

To build the docs:

```bash
pip install -r docs/requirements.txt
sphinx-build -W --keep-going -b html docs docs/_build/html
```
