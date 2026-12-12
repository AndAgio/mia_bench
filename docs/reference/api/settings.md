# Settings

The settings of the command line (`build_parser` in `src/utils/settings.py`) become configs:
`generate_configs_from_settings`, in `src/utils/configs.py`, builds an `ExperimentConfigs` with the defender's and
the attacker's configs, fills the unset options with their paper values, and names each side's folder by its run key
(see [Reusing trained models](../../guide/reuse.md)). Each method's settings are a dataclass of their own, e.g.
`HampDefenseConfigs`, described on the method's page. The loggers write the logs of
[Results and logs](../../guide/results.md); `FileLock` keeps two jobs from training the same model at once.

```{include} ../../_generated/api_settings.md
```
