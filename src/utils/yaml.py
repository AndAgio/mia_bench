import os
import pathlib
import yaml


PATH_REPO = pathlib.Path(__file__).parent.parent.parent


def load_secrets_yaml():
    """Return the contents of secrets.yml at the repository root: the cluster's settings, for
    slurm/generate_run_jobs.py."""
    with open(os.path.join(PATH_REPO, "secrets.yml"), "r") as readfile:
        secrets = yaml.safe_load(readfile)
    return secrets
