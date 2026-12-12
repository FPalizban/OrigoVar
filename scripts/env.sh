# Sourced by run.sh and the controller job. Conda, environments, caches and temporary files
# all live inside the project folder, so nothing is written to $HOME.
ORIGOVAR_HOME="${ORIGOVAR_HOME:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
P="${ORIGOVAR_PROJECT:-$ORIGOVAR_HOME/work}"          # project folder: environments, caches, results (set ORIGOVAR_PROJECT to change)
export ORIGOVAR_HOME P
export CONDA_PKGS_DIRS="$P/conda_pkgs" CONDA_ENVS_PATH="$P/conda_envs" XDG_CACHE_HOME="$P/.cache"
export MPLCONFIGDIR="$P/.cache/matplotlib" TMPDIR="$P/tmp" PYTHONNOUSERSITE=1 PIP_CACHE_DIR="$P/pip_cache"
export SINGULARITY_CACHEDIR="$P/.cache/singularity" APPTAINER_CACHEDIR="$P/.cache/singularity"
export CONDARC="$P/.condarc_sg"
mkdir -p "$CONDA_PKGS_DIRS" "$CONDA_ENVS_PATH" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$TMPDIR" "$SINGULARITY_CACHEDIR"
[[ -f "$CONDARC" ]] || printf 'pkgs_dirs:\n  - %s\nenvs_dirs:\n  - %s\nchannel_priority: strict\n' "$CONDA_PKGS_DIRS" "$CONDA_ENVS_PATH" > "$CONDARC"
ORIGOVAR_ENV="$P/conda_envs/origovar"
ov_conda() {
  command -v conda >/dev/null 2>&1 || export PATH="$P/miniforge3/bin:$PATH"
  command -v conda >/dev/null 2>&1 || { echo "ERROR: Miniforge not found in $P/miniforge3" >&2; return 1; }
  set +u; source "$(conda info --base)/etc/profile.d/conda.sh"; set -u
}
ov_activate() {
  ov_conda
  [[ -x "$ORIGOVAR_ENV/bin/python" ]] || { echo "ERROR: environment missing - run: bash run.sh setup" >&2; return 1; }
  set +u; conda activate "$ORIGOVAR_ENV"; set -u
}
