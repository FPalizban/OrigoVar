#!/usr/bin/env bash
# OrigoVar: single-sample variant-origin classification - one entry point. Run from this folder.
#   bash run.sh setup        environments (once, ~30 min)
#   bash run.sh resources    GATK gnomAD AF + panel of normals, GIAB difficult regions (once)
#   bash run.sh sheets       find CRAMs, check them, choose held-out spike controls (once, ~10 min)
#   bash run.sh check        pre-flight checks + dry run
#   bash run.sh go           start / restart the analysis + the supervisor (safe to run again; finished steps are kept)
#   bash run.sh status       supervisor report: stage checks, progress, automatic actions
#   bash run.sh stop         stop supervisor, controller and SLURM jobs (finished steps are kept)
#   bash run.sh rebench      recompute only the benchmark, report and figures
#   bash run.sh diag         benchmark diagnostics + new results bundle (one SLURM job)
#   bash run.sh test         synthetic end-to-end test of every analysis step (no patient data)
set -euo pipefail
ORIGOVAR_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$ORIGOVAR_HOME/scripts/env.sh"
cd "$ORIGOVAR_HOME"; mkdir -p slurm_logs resources
CMD="${1:-help}"; shift || true
if [[ ! -f config/config.yaml && "$CMD" != test && "$CMD" != help ]]; then
  echo "First copy config/config.example.yaml to config/config.yaml and set the paths."; exit 1
fi
TOOLS=$(python3 - <<'PY' 2>/dev/null || echo "$P/conda_envs/origovar-tools/bin"
import yaml; print(yaml.safe_load(open("config/config.yaml"))["software"]["tools_bin"])
PY
)

echo "OrigoVar version $(cat VERSION 2>/dev/null)"
case "$CMD" in
setup)
  ov_conda
  MM=conda; command -v mamba >/dev/null 2>&1 && MM=mamba
  [[ -x "$ORIGOVAR_ENV/bin/python" ]] || $MM env create -y -p "$ORIGOVAR_ENV" -f envs/origovar.yaml
  [[ -x "$P/conda_envs/origovar-bamsurgeon/bin/addsnv.py" ]] || $MM env create -y -p "$P/conda_envs/origovar-bamsurgeon" -f envs/bamsurgeon.yaml
  [[ -x "$P/conda_envs/origovar-tools/bin/gatk" ]] || $MM env create -y -p "$P/conda_envs/origovar-tools" -f envs/tools.yaml
  [[ -x "$P/conda_envs/origovar-manta/bin/configManta.py" ]] || $MM env create -y -p "$P/conda_envs/origovar-manta" -f envs/manta.yaml
  ov_activate
  pip install --no-deps SigProfilerAssignment==0.1.9 >/dev/null 2>&1 || echo "note: SigProfilerAssignment not installed (COSMIC fit skipped; spectra still made)"
  python -m origovar.cli selftest
  snakemake --version
  for t in samtools bcftools gatk bwa; do printf "%-9s %s\n" "$t" "$( [[ -x $TOOLS/$t ]] && echo ok || echo MISSING in $TOOLS)"; done
  echo "setup done" ;;
resources)
  get() { [[ -s "$2" ]] && { echo "exists: $2"; return 0; }; wget -q --tries=5 -O "$2.part" "$1" && mv "$2.part" "$2" || { rm -f "$2.part"; echo "FAILED: $1"; return 1; }; }
  B=https://storage.googleapis.com/gatk-best-practices/somatic-hg38
  for f in af-only-gnomad.hg38.vcf.gz af-only-gnomad.hg38.vcf.gz.tbi 1000g_pon.hg38.vcf.gz 1000g_pon.hg38.vcf.gz.tbi; do
    old=""
    if [[ -n "$old" && ! -e resources/$f ]]; then ln -s "$old" "resources/$f"; echo "linked $old"; else get "$B/$f" "resources/$f"; fi
  done
  get https://ftp-trace.ncbi.nlm.nih.gov/ReferenceSamples/giab/release/genome-stratifications/v3.3/GRCh38@all/Union/GRCh38_alldifficultregions.bed.gz resources/GRCh38_alldifficultregions.bed.gz \
   || get https://ftp-trace.ncbi.nlm.nih.gov/ReferenceSamples/giab/release/genome-stratifications/v3.1/GRCh38/Union/GRCh38_alldifficultregions.bed.gz resources/GRCh38_alldifficultregions.bed.gz \
   || echo "difficult regions not downloaded (optional)"
  ls -lh resources ;;
sheets)
  ov_activate
  # .fai and .dict next to each reference FASTA (needed here and by GATK); only made when missing
  for fa in $(python -c "import yaml;c=yaml.safe_load(open('config/config.yaml'));print(c['reference']['fasta'],c['reference'].get('alt_fasta',''),(c.get('seqc2') or {}).get('reference',''))"); do
    [[ -s "$fa" ]] || { echo "WARNING: reference FASTA not found: $fa"; continue; }
    [[ -s "$fa.fai" ]] || { echo "indexing $fa"; "$TOOLS/samtools" faidx "$fa"; }
    [[ -s "${fa%.*}.dict" ]] || { echo "dictionary for $fa"; "$TOOLS/samtools" dict "$fa" -o "${fa%.*}.dict"; }
  done
  W="$P/origovar_results/sheets_work"; mkdir -p "$W/headers"; : > "$W/quickcheck.tsv"
  CASES=$(python -c "import yaml;print(yaml.safe_load(open('config/config.yaml'))['inputs']['case_crams'])")
  CTRLS=$(python -c "import yaml;print(yaml.safe_load(open('config/config.yaml'))['inputs']['control_crams'])")
  for g in case control; do
    pat=$CASES; [[ $g == control ]] && pat=$CTRLS
    for f in $pat; do
      [[ -e "$f" ]] || continue
      sid=$(basename "$f"); sid=${sid%.cram}; sid=${sid%.bam}
      if "$TOOLS/samtools" quickcheck "$f" 2>/dev/null; then ok=ok; else ok=failed_eof; fi
      "$TOOLS/samtools" view -H "$f" > "$W/headers/${g}__${sid}.txt" 2>/dev/null || true
      printf "%s\t%s\t%s\n" "$g" "$f" "$ok" >> "$W/quickcheck.tsv"
    done
  done
  ALT=$(python -c "import yaml;print(yaml.safe_load(open('config/config.yaml'))['reference'].get('alt_fasta',''))")
  if [[ -s "$ALT" && ! -s "$W/alt_ref.dict" ]]; then "$TOOLS/samtools" dict "$ALT" -o "$W/alt_ref.dict"; fi
  python -m origovar.cli sheets --config config/config.yaml --work "$W"
  echo; echo "sheets in config/sheets/ (samples.tsv, truth.tsv). Next: bash run.sh check" ;;
check)
  ov_activate
  python scripts/check_config.py config/config.yaml
  snakemake -s workflow/Snakefile -n --quiet rules ${@} ;;
go)
  # Start / restart the whole analysis in the background on the login node (you can log out), together
  # with the supervisor that checks every stage, restarts after scheduler problems, raises memory/time
  # after OUT_OF_MEMORY/TIMEOUT, and stops the run with a report when a stage is wrong.
  # Finished steps are kept. Follow with: bash run.sh status
  ov_activate
  python scripts/check_config.py config/config.yaml
  mkdir -p slurm_logs
  # a new start by you resets the supervisor's restart counters (resource changes are kept)
  python - <<'PYS'
import json, pathlib
p = pathlib.Path("slurm_logs/supervisor_state.json")
if p.exists():
    s = json.loads(p.read_text()); s.update(restarts=0, fail_counts={}); p.write_text(json.dumps(s, indent=1))
pathlib.Path("slurm_logs/SUPERVISOR_STOPPED.txt").unlink(missing_ok=True)
PYS
  if ps -u "$USER" -o cmd | grep -q "[s]nakemake -s workflow/Snakefile --profile"; then
    echo "the full run is already running"
  else
    [[ -f slurm_logs/origovar_controller.out ]] && mv slurm_logs/origovar_controller.out slurm_logs/origovar_controller.before_$(date +%Y%m%d%H%M).out
    # one-time rebuild of the features after the sample-context fix (v4); later restarts keep them
    OUT=$(python -c "import sys;sys.path.insert(0,'.');from origovar.util import load_config;print(load_config('config/config.yaml')['outdir'])")
    if [[ ! -f "$OUT/.context_v4_started" ]]; then
      echo "rebuilding the features with the corrected sample-context model v4 (one time)"
      export ORIGOVAR_EXTRA="--forcerun features"; touch "$OUT/.context_v4_started"
    fi
    bash "$ORIGOVAR_HOME/run.sh" resume
  fi
  if ps -u "$USER" -o cmd | grep -q "[s]upervisor.py"; then
    echo "supervisor: already running"
  else
    nohup setsid python scripts/supervisor.py > slurm_logs/supervisor.out 2>&1 < /dev/null &
    sleep 3; ps -u "$USER" -o pid,cmd | grep "[s]upervisor.py" >/dev/null && echo "supervisor started (checks every 10 min)"
  fi ;;
rebench)
  # recompute the benchmark (and the report/figures after it) on the finished outputs, e.g. after a
  # change in origovar/benchmark.py; nothing else is rebuilt
  ov_activate
  if ps -u "$USER" -o cmd | grep -q "[s]nakemake -s workflow/Snakefile --profile"; then echo "the run is still going"; exit 0; fi
  rm -f slurm_logs/SUPERVISOR_DONE.txt
  ORIGOVAR_EXTRA="--forcerun benchmark" bash "$ORIGOVAR_HOME/run.sh" resume ;;
diag)
  # benchmark diagnostics (Mutect2 tumor-only + our filter) and a fresh results bundle, as one SLURM job
  bash scripts/final_results.sh ;;
stop)
  # stop everything (supervisor, controller, SLURM jobs); finished steps are kept
  pkill -u "$USER" -f "scripts/supervisor.py" || true
  pkill -u "$USER" -f "snakemake -s workflow/Snakefile --profile" || true
  sleep 20; pkill -9 -u "$USER" -f "snakemake -s workflow/Snakefile --profile" || true
  scancel -u "$USER"; rm -f slurm_logs/supervisor.pid; echo "stopped" ;;
submit|resume)
  # The controller runs on the login node: on some compute nodes SLURM commands cannot reach the
  # scheduler. It is light (submits and watches jobs) and keeps running after you log out.
  ov_activate
  python scripts/check_config.py config/config.yaml
  if ps -u "$USER" -o cmd | grep -q "[s]nakemake -s workflow/Snakefile --profile"; then
    echo "a controller is already running; not starting another one"; exit 0
  fi
  snakemake -s workflow/Snakefile --unlock >/dev/null 2>&1 || true
  nohup setsid bash -c "source scripts/env.sh && ov_activate && snakemake -s workflow/Snakefile --profile profiles/slurm ${ORIGOVAR_EXTRA:-}" \
    >> slurm_logs/origovar_controller.out 2>&1 < /dev/null &
  sleep 5
  ps -u "$USER" -o pid,etime,cmd | grep "[s]nakemake -s workflow" && echo "controller started (log: slurm_logs/origovar_controller.out)" ;;
local)
  ov_activate
  snakemake -s workflow/Snakefile --profile profiles/local ${@} ;;
status)
  if [[ -f slurm_logs/SUPERVISOR_STOPPED.txt ]]; then echo "!!! THE SUPERVISOR STOPPED THE RUN - details in slurm_logs/SUPERVISOR_STOPPED.txt"; echo; cat slurm_logs/SUPERVISOR_STOPPED.txt; echo; fi
  [[ -f slurm_logs/SUPERVISOR_DONE.txt ]] && { echo "=== RUN COMPLETE"; cat slurm_logs/SUPERVISOR_DONE.txt; echo; }
  ps -u "$USER" -o cmd | grep -q "[s]upervisor.py" && echo "supervisor: running" || echo "supervisor: not running"
  [[ -f slurm_logs/supervisor_status.txt ]] && cat slurm_logs/supervisor_status.txt
  echo; echo "== controller log"
  ps -u "$USER" -o cmd | grep -q "[s]nakemake -s workflow/Snakefile --profile" && echo "controller: running" || echo "controller: not running"
  L=slurm_logs/origovar_controller.out
  [[ -f $L ]] && { grep -Eo '[0-9]+ of [0-9]+ steps \([0-9.]+%\) done' $L | tail -1; echo "failed steps since start: $(grep -c '^Error in rule' $L)"; }
  echo "jobs in queue: $(squeue -u "$USER" -h | wc -l)" ;;
test)
  ov_activate
  T="$P/tmp/origovar_synthetic_test"
  python tests/make_synthetic.py --out "$T" --repo "$ORIGOVAR_HOME"
  TEST_CORES=4 python tests/run_chain.py "$T/config/config.yaml"
  echo "test outputs: $T/results/results" ;;
*) sed -n '2,10p' "$0" ;;
esac
