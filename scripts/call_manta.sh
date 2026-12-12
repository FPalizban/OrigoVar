#!/usr/bin/env bash
# Manta 1.6 in tumor-only mode (as the cohort), restricted to the analysed chromosomes.
# usage: call_manta.sh <bam|cram> <ref> <run_dir> <threads> <manta_bin> <tools_bin> "<chromosomes>"
set -euo pipefail
IN=$1; REF=$2; RUN=$3; THREADS=$4; MB=$5; TOOLS=$6; CHROMS=$7
# Manta's helper scripts start with "#!/usr/bin/env python2": put a python2 on the PATH.
SHIM="$(dirname "$RUN")/.python2_shim"; mkdir -p "$SHIM"
PY=$(ls "$MB/python2" "$MB/python2.7" "$MB/python" 2>/dev/null | head -1)
ln -sf "$PY" "$SHIM/python2"
export PATH="$SHIM:$MB:$PATH"
BGZ=$(command -v bgzip || echo "$TOOLS/bgzip"); TBX=$(command -v tabix || echo "$TOOLS/tabix")
[[ -x "$TOOLS/bgzip" ]] && BGZ="$TOOLS/bgzip"; [[ -x "$TOOLS/tabix" ]] && TBX="$TOOLS/tabix"
python2 -c 'import sys; sys.stdout.write("python2 %d.%d\n" % sys.version_info[:2])'
rm -rf "$RUN"; mkdir -p "$(dirname "$RUN")"
BED="$RUN.callRegions.bed"
for c in $CHROMS; do awk -v c="$c" -F'\t' '$1==c{print $1"\t0\t"$2}' "$REF.fai"; done > "$BED"
[[ -s "$BED" ]] || { echo "ERROR: no chromosome of '$CHROMS' found in $REF.fai"; exit 1; }
"$BGZ" -f "$BED" && "$TBX" -f -p bed "$BED.gz"
python2 "$MB/configManta.py" --tumorBam "$IN" --referenceFasta "$REF" --callRegions "$BED.gz" --runDir "$RUN"
python2 "$RUN/runWorkflow.py" -m local -j "$THREADS" -g 60
rm -rf "$RUN/workspace" "$BED.gz" "$BED.gz.tbi"
ls -l "$RUN/results/variants/tumorSV.vcf.gz"
