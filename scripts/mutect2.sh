#!/usr/bin/env bash
# GATK Mutect2, per chromosome in parallel, then FilterMutectCalls.
# usage: mutect2.sh <to|tn> <tumor.bam> <normal.bam|-> <ref> <gnomad_af.vcf.gz> <pon.vcf.gz> <out.vcf.gz> <threads> <tools_bin> "<chromosomes>" <extra>
set -euo pipefail
MODE=$1; TUM=$2; NOR=$3; REF=$4; GN=$5; PON=$6; OUT=$7; T=$8; TOOLS=$9; CHROMS=${10}; EXTRA=${11:-}
export PATH="$TOOLS:$PATH"
W="$OUT.work"; mkdir -p "$W"
NORMAL_ARGS=""
if [[ "$MODE" == tn ]]; then
  NS=$(samtools view -H "$NOR" | awk -F'\t' '/^@RG/{for(i=1;i<=NF;i++) if($i~/^SM:/){print substr($i,4); exit}}')
  NORMAL_ARGS="-I $NOR -normal $NS"
fi
export TUM REF GN PON W NORMAL_ARGS EXTRA
one() {
  local c=$1
  [[ -s "$W/$c.vcf.gz.stats" ]] && return 0
  gatk --java-options "-Xmx5g -XX:ParallelGCThreads=1" Mutect2 -R "$REF" -I "$TUM" $NORMAL_ARGS \
    --germline-resource "$GN" --panel-of-normals "$PON" -L "$c" -O "$W/$c.vcf.gz" $EXTRA > "$W/$c.log" 2>&1
}
export -f one
echo $CHROMS | tr ' ' '\n' | xargs -P "$(( T / 2 > 1 ? T / 2 : 1 ))" -I{} bash -c 'one {}'
for c in $CHROMS; do [[ -s "$W/$c.vcf.gz.stats" ]] || { echo "ERROR: Mutect2 failed on $c"; tail -20 "$W/$c.log"; exit 1; }; done
gatk MergeVcfs $(for c in $CHROMS; do echo -n " -I $W/$c.vcf.gz"; done) -O "$W/merged.vcf.gz" > "$W/merge.log" 2>&1
gatk MergeMutectStats $(for c in $CHROMS; do echo -n " -stats $W/$c.vcf.gz.stats"; done) -O "$W/merged.stats" >> "$W/merge.log" 2>&1
gatk --java-options "-Xmx8g" FilterMutectCalls -R "$REF" -V "$W/merged.vcf.gz" --stats "$W/merged.stats" -O "$OUT" $EXTRA > "$W/filter.log" 2>&1
echo "Mutect2 ($MODE) PASS calls: $(bcftools view -H -f PASS "$OUT" | wc -l)"
rm -rf "$W"
