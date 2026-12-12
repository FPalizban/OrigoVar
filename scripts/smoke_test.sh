#!/usr/bin/env bash
# 15-minute test of the three external steps (Manta, BAMSurgeon, Mutect2) on a 2 Mb slice of one
# control genome, with the same scripts the pipeline uses. Run on a compute node:
#   srun -c 16 --mem 120G --time 2:00:00 --pty bash      then      bash scripts/smoke_test.sh
set -euo pipefail
cd "$(dirname "$0")/.."; source scripts/env.sh && ov_activate
eval "$(python - <<'PY'
import sys; sys.path.insert(0, ".")
from origovar.util import load_config
c = load_config("config/config.yaml"); s = c["software"]; r = c["resources"]
print(f'O="{c["outdir"]}"; REF="{c["reference"]["fasta"]}"; TOOLS="{s["tools_bin"]}"; MB="{s["manta_bin"]}"; BS="{s["bamsurgeon_bin"]}"')
print(f'GN="{r["gnomad_af_vcf"]}"; PON="{r["panel_of_normals"]}"; PICARD="{s.get("picard_jar") or c["project"] + "/tools/picard.jar"}"')
PY
)"
T=${SLURM_CPUS_PER_TASK:-4}; REG=chr21:30000000-32000000
W="$P/tmp/origovar_smoke"; rm -rf "$W"; mkdir -p "$W"
SRC=$(for b in "$O"/spike/source_bam/*.bam; do [[ -s "$b.bai" ]] && echo "$b"; done | head -1 || true)
[[ -n "$SRC" ]] || { echo "ERROR: no converted control BAM in $O/spike/source_bam"; exit 1; }
echo "== slice $REG of $(basename "$SRC")"
# whole read pairs (mates outside the slice too): BAMSurgeon re-aligns pairs and Picard rejects orphan mates
FP=""; "$TOOLS/samtools" view --help 2>&1 | grep -q fetch-pairs && FP="--fetch-pairs"
echo "samtools $("$TOOLS/samtools" --version | head -1 | cut -d' ' -f2) ${FP:-(no --fetch-pairs: orphan mates possible)}"
"$TOOLS/samtools" view -@ 4 -u $FP "$SRC" "$REG" | "$TOOLS/samtools" sort -@ 4 -o "$W/normal.bam" - \
  && "$TOOLS/samtools" index "$W/normal.bam"
echo "reads: $("$TOOLS/samtools" view -c "$W/normal.bam")"
# 12 SNVs and 6 indels at VAF 0.3
python - "$REF" "$W" <<'PY'
import sys
sys.path.insert(0, ".")
from origovar.annot import Fasta
fa = Fasta(sys.argv[1]); w = sys.argv[2]
with open(f"{w}/snv.txt", "w") as s, open(f"{w}/indel.txt", "w") as d:
    for i in range(12):
        p = 30_100_000 + i * 150_000
        ref = fa.fetch("chr21", p - 1, p).upper()
        s.write(f"chr21 {p} {p} 0.3 {'A' if ref != 'A' else 'C'}\n")
    for i in range(6):
        p = 30_150_000 + i * 300_000
        d.write(f"chr21 {p} {p + 1} 0.3 INS ACGT\n" if i % 2 else f"chr21 {p} {p + 3} 0.3 DEL\n")
PY
echo; echo "== 1/3 BAMSurgeon"
bash scripts/bamsurgeon.sh "$W/normal.bam" "$REF" "$W/snv.txt" "$W/indel.txt" "$W/SMOKE_P30.bam" "$T" "$BS" "$TOOLS" 1 10 "$W/realized.tsv" "$PICARD" 2>&1 | grep -vE "^\s+at " | tail -25
echo "variants added: $(( $(wc -l < "$W/realized.tsv") - 1 )) of 18"
echo; echo "== 2/3 Mutect2 tumor/normal + tumor-only (chr21)"
bash scripts/mutect2.sh tn "$W/SMOKE_P30.bam" "$W/normal.bam" "$REF" "$GN" "$PON" "$W/m2_tn.vcf.gz" "$T" "$TOOLS" "chr21" "" 2>&1 | tail -2
bash scripts/mutect2.sh to "$W/SMOKE_P30.bam" - "$REF" "$GN" "$PON" "$W/m2_to.vcf.gz" "$T" "$TOOLS" "chr21" "" 2>&1 | tail -2
hit=$("$TOOLS/bcftools" view -H -f PASS "$W/m2_tn.vcf.gz" | awk 'NR==FNR{if(FNR>1)k[$1":"$2]=1;next}($1":"$2 in k)' "$W/realized.tsv" - | wc -l)
echo "spiked sites found by Mutect2 tumor/normal (exact position): $hit"
echo; echo "== 3/3 Manta"
bash scripts/call_manta.sh "$W/SMOKE_P30.bam" "$REF" "$W/manta" "$T" "$MB" "$TOOLS" "chr21" 2>&1 | grep -E "python2|ERROR|tumorSV|Error" | tail -5
echo
if [[ -s "$W/m2_tn.vcf.gz" && -s "$W/m2_to.vcf.gz" && -s "$W/manta/results/variants/tumorSV.vcf.gz" && $(wc -l < "$W/realized.tsv") -gt 5 ]]; then
  echo "SMOKE TEST OK"; rm -rf "$W"
else
  echo "SMOKE TEST FAILED - keep $W and send this output"
fi
