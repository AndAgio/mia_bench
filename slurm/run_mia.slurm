#!/bin/sh
# One run of run.py on a GPU, inside an Apptainer image. Submit it from the repository's root, with your cluster's
# account and partition before the script and the options of run.py after it:
#
#   sbatch --account=<account> --partition=<partition> slurm/run_mia.slurm --dataset cifar10 --attacker_mode lira
#
# APPTAINER_IMAGE names the image, apptainers/torch/torch_container.sif unless set (see apptainers/). PYTHON names the
# interpreter in it, python unless set: .venv/bin/python for an environment made as in the README. BIND lists
# folders to make visible in the image besides your home and the repository, such as a project disk with the
# datasets, as Apptainer's --bind takes them:
#
#   APPTAINER_IMAGE=pytorch.sif PYTHON=.venv/bin/python BIND=/project/data sbatch ... slurm/run_mia.slurm ...
#SBATCH --job-name=run-mia
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=50GB
#SBATCH --gres=gpu:1
#SBATCH --mail-type=END
#SBATCH --output=slurm-%x-%j.out

srun apptainer exec --nv ${BIND:+--bind "$BIND"} "${APPTAINER_IMAGE:-apptainers/torch/torch_container.sif}" \
    "${PYTHON:-python}" run.py "$@"
