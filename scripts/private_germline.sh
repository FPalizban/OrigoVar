#!/usr/bin/env bash
# Germline accuracy by variant rarity (common / rare / private) on the truth genomes.
# Reads finished outputs only; nothing is rebuilt. One small background SLURM job (4 cores, 64 GB, at most 3 h,
# usually well under 1 h). Everything stays in this project folder. The report goes into ONE file:
#     slurm_logs/PRIVATE_GERMLINE_REPORT.txt
# usage (from the OrigoVar folder):  bash scripts/private_germline.sh
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh; ov_activate
mkdir -p slurm_logs
R=slurm_logs/PRIVATE_GERMLINE_REPORT.txt

if [[ "${1:-}" != "--job" ]]; then
  if squeue -u "$USER" -h -n origovar_private | grep -q .; then echo "the job is already queued or running: squeue -u $USER"; exit 0; fi
  python scripts/private_germline.py config/config.yaml --check || { echo; echo "STOPPED before submitting: inputs missing (see above)"; exit 1; }
  j=$(sbatch --parsable -c 4 --mem 64G -t 03:00:00 -J origovar_private -o slurm_logs/private_germline_%j.out --wrap "bash scripts/private_germline.sh --job")
  echo "submitted job $j. When 'squeue -u $USER' no longer shows origovar_private:  cat $R"
  exit 0
fi

{
  echo "PRIVATE GERMLINE REPORT  $(date)  version $(cat VERSION)  job ${SLURM_JOB_ID:-}"
  echo
  ORIGOVAR_PRIV_WORKERS=3 python scripts/private_germline.py config/config.yaml 2> slurm_logs/private_germline_stderr.txt
  rc=$?
  [[ $rc -ne 0 ]] && { echo; echo "!!! ERROR (exit $rc) - last lines:"; tail -25 slurm_logs/private_germline_stderr.txt; }
  echo; echo "FINISHED $(date)"
} > "$R" 2>&1
