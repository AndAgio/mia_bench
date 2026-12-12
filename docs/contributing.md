# Contributing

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
