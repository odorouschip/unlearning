#!/bin/bash
# Generic Slurm job: runs one Python script with the CLI args given after it.
#
#   sbatch -J <name> code/slurm/template.sh code/<script>.py [args...]
#
# Defaults target the free gpu-mig partition: RTX Pro 6000 MIG slice (gres gpu:1g.24gb, 24 GB);
# its QOS (mig-rtxpro6000) caps a job at 4 CPUs, 1 GPU, 68G memory. Override on the command line, e.g.
#   sbatch -J <name> -p gpu --gres=gpu:a6000:1 -c 8 -t 01:00:00 code/slurm/template.sh code/<script>.py ...
# Submit from the repo root ($PROJ). Logs go to logs/<job-name>-<job-id>.out; logs/ must exist.
#SBATCH -A cs6316ml-bas
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
# Put the env's bin/ first on PATH directly. `conda activate` is unreliable here: the job inherits
# the submitting shell's env vars, and `module load miniforge` re-puts base python first.
CONDA_ENV=${CONDA_ENV:-unlearn}
module load miniforge
ENV_PREFIX=$(conda env list | awk -v e="$CONDA_ENV" '$1 == e {print $NF}')
export PATH="$ENV_PREFIX/bin:$PATH" CONDA_PREFIX="$ENV_PREFIX"
if [[ -z "$ENV_PREFIX" || "$(which python)" != "$ENV_PREFIX/bin/python" ]]; then
    echo "ERROR: conda env '$CONDA_ENV' not active (prefix='$ENV_PREFIX', python=$(which python))"
    exit 1
fi
set -eo pipefail

# Large/regenerable files live on scratch; results stay in the repo (PROJECT_ROOT).
export SCRATCH_DIR=${SCRATCH_DIR:-/scratch/$USER/abliteration}
export HF_HOME=${HF_HOME:-$SCRATCH_DIR/hf}
export ARTIFACT_DIR=${ARTIFACT_DIR:-$SCRATCH_DIR/artifacts}
export PROJECT_ROOT=$SLURM_SUBMIT_DIR
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1  # log lines appear in order and in real time (tail -f works)
export TOKENIZERS_PARALLELISM=false

echo "===== job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname), partition $SLURM_JOB_PARTITION, start $(date)"
echo "python : $(which python)"
echo "HF_HOME: $HF_HOME"
echo "commit : $(git -C "$PROJECT_ROOT" log -1 --oneline)"
echo "cmd    : python $*"
nvidia-smi || echo "WARNING: nvidia-smi failed"

start=$(date +%s)
python "$@"
echo "===== done in $(( $(date +%s) - start ))s at $(date)"
