#!/usr/bin/env bash
# FreeBayes 1.3.6 with DEFAULT arguments (as the cohort), run per region in parallel.
# usage: call_freebayes.sh <bam|cram> <reference.fa> <out.vcf.gz> <threads> <regions.tsv> "<modules>" <tools_bin>
set -euo pipefail
IN=$1; REF=$2; OUT=$3; THREADS=$4; REGIONS=$5; MODULES=$6; TOOLS=$7
if [[ -n "$MODULES" ]]; then          # optional environment modules (HPC); empty = freebayes on PATH
  module purge >/dev/null 2>&1 || true
  # shellcheck disable=SC2086
  module load $MODULES
fi
export PATH="$PATH:$TOOLS"
ulimit -n "$(ulimit -Hn)" 2>/dev/null || true
case "$IN" in
  *.cram) [[ -s "$IN.crai" ]] || samtools index -@ "$THREADS" "$IN" ;;
  *.bam)  [[ -s "$IN.bai" || -s "${IN%.bam}.bai" ]] || samtools index -@ "$THREADS" "$IN" ;;
esac
PARTS="$OUT.parts"; mkdir -p "$PARTS"
export IN REF PARTS
one() {
  set -o pipefail
  local id=$1 reg=$2
  [[ -e "$PARTS/$id.done" ]] && return 0
  freebayes -f "$REF" -r "$reg" "$IN" | bgzip -c > "$PARTS/$id.vcf.gz.tmp" \
    && mv "$PARTS/$id.vcf.gz.tmp" "$PARTS/$id.vcf.gz" && touch "$PARTS/$id.done"
}
export -f one
N=$(wc -l < "$REGIONS")
awk -F'\t' '{print $1" "$2}' "$REGIONS" | xargs -P "$THREADS" -n 2 bash -c 'one "$0" "$1"' || true
ND=$(ls "$PARTS"/*.done 2>/dev/null | wc -l)
[[ "$ND" -eq "$N" ]] || { echo "ERROR: $ND of $N regions finished; rerun to resume" >&2; exit 1; }
cut -f1 "$REGIONS" | sed "s#^#$PARTS/#; s#\$#.vcf.gz#" > "$PARTS/list.txt"
bcftools concat -f "$PARTS/list.txt" -Ou | bcftools norm -d exact -Oz -o "$OUT.tmp"
tabix -f -p vcf "$OUT.tmp"
nchr=$(bcftools index -s "$OUT.tmp" | grep -cE '^chr([0-9]+|X|Y)\b' || true)
[[ "$nchr" -ge 22 ]] || { echo "ERROR: only $nchr main chromosomes in $OUT" >&2; exit 1; }
mv "$OUT.tmp" "$OUT"; mv "$OUT.tmp.tbi" "$OUT.tbi"
rm -rf "$PARTS"
echo "FreeBayes done: $OUT ($(bcftools index -n "$OUT") records, $nchr chromosomes)"
