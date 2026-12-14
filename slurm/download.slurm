#!/bin/sh
# Downloads datasets with python -m src.data, inside an Apptainer image: those named after the script, or all of them.
# Submit it from the repository's root, with your cluster's account and partition before the script:
#
#   sbatch --account=<account> --partition=<partition> slurm/download.slurm cifar10 purchase
#
# APPTAINER_IMAGE, PYTHON and BIND work as in slurm/run_mia.slurm.
#SBATCH --job-name=download-datasets
#SBATCH --time=1-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=50GB
#SBATCH --mail-type=END
#SBATCH --output=slurm-%x-%j.out

srun apptainer exec ${BIND:+--bind "$BIND"} "${APPTAINER_IMAGE:-apptainers/torch/torch_container.sif}" \
    "${PYTHON:-python}" -m src.data "$@"
