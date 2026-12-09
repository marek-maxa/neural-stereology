# Configs

Versioned JSON configurations of pipeline runs (datasets, training runs). Every run copies the
config it used, together with the git state, into its output directory (`data/datasets/<name>/`
or `outputs/runs/<name>/`), so each result can be traced back to its exact inputs.

Naming: `<purpose>_<variant>.json`, e.g. `dataset_kappa_v0.json`, `train_kappa_v0_cnn64.json`.

The inherited lamella generator still reads its own `src/lamella/model/config.json`.
