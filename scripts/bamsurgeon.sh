#!/usr/bin/env bash
# Spike designed SNVs then indels into a control BAM with BAMSurgeon, rename the sample
# (so Mutect2 tumor/normal can pair it with the original), sort and index.
# usage: bamsurgeon.sh <in.bam> <ref> <snv.txt> <indel.txt> <out.bam> <threads> <bamsurgeon_bin> <tools_bin> <seed> <mindepth> <realized.tsv> [picard.jar]
set -euo pipefail
IN=$1; REF=$2; SNV=$3; IND=$4; OUT=$5; T=$6; BS=$7; TOOLS=$8; SEED=$9; MIND=${10}; REAL=${11}; PICARD=${12:-}
export PATH="$BS:$PATH:$TOOLS"
ulimit -n "$(ulimit -Hn)" 2>/dev/null || ulimit -n 4096 2>/dev/null || true
# BAMSurgeon re-aligns the edited reads with bwa mem and needs picard.jar (SamToFastq) for that
if [[ -z "$PICARD" || ! -s "$PICARD" ]]; then
  PICARD=$(ls "$BS"/../share/picard*/picard.jar "$TOOLS"/../share/picard*/picard.jar 2>/dev/null | head -1 || true)
fi
[[ -n "$PICARD" && -s "$PICARD" ]] || { echo "ERROR: picard.jar not found (see: bash scripts/get_picard.sh)"; exit 1; }
PICARD=$(readlink -f "$PICARD")
for x in java bwa samtools addsnv.py addindel.py; do command -v "$x" >/dev/null || { echo "ERROR: $x not on PATH"; exit 1; }; done
# (re)index when the index is missing or older than the BAM
[[ -s "$IN.bai" && "$IN.bai" -nt "$IN" ]] || samtools index -@ "$T" "$IN"
echo "picard: $PICARD | java: $(java -version 2>&1 | head -1) | open files: $(ulimit -n)"
W="$OUT.work"; rm -rf "$W"; mkdir -p "$W/bin"; cd "$W"
# BAMSurgeon converts each edited read set to FASTQ with "java -jar picard.jar SamToFastq". Picard's
# write check fails on this filesystem ("parent directory is not writable"), so that one call is served
# by samtools instead (same output: primary reads, interleaved pairs, reverse reads re-reversed).
# Any other java call goes to the real java.
REALJAVA=$(command -v java)
cat > "$W/bin/java" <<SHIM
#!/usr/bin/env bash
if [[ " \$* " == *" SamToFastq "* ]]; then
  for a in "\$@"; do case \$a in INPUT=*) IN=\${a#INPUT=};; FASTQ=*) FQ=\${a#FASTQ=};; esac; done
  set -o pipefail
  $TOOLS/samtools collate -u -O "\$IN" "\$FQ.collate" | $TOOLS/samtools fastq -n -F 0x900 -s /dev/null -0 /dev/null - > "\$FQ"
  exit \$?
fi
exec "$REALJAVA" "\$@"
SHIM
chmod +x "$W/bin/java"; export PATH="$W/bin:$PATH"
addsnv.py -v "$SNV" -f "$IN" -r "$REF" -o snv.bam -p "$T" --aligner mem --picardjar "$PICARD" --mindepth "$MIND" \
  --seed "$SEED" --maxopen 500 --tmpdir "$W/tmp_snv" > addsnv.log 2>&1 || { grep -vE "^\s+at " addsnv.log | tail -40; exit 1; }
samtools sort -@ "$T" -o snv.sorted.bam snv.bam && samtools index -@ "$T" snv.sorted.bam && rm -f snv.bam
addindel.py -v "$IND" -f snv.sorted.bam -r "$REF" -o ind.bam -p "$T" --aligner mem --picardjar "$PICARD" --mindepth "$MIND" \
  --seed "$SEED" --maxopen 500 --tmpdir "$W/tmp_indel" > addindel.log 2>&1 || { grep -vE "^\s+at " addindel.log | tail -40; exit 1; }
samtools sort -@ "$T" -o ind.sorted.bam ind.bam && rm -f ind.bam snv.sorted.bam*
SM=$(samtools view -H ind.sorted.bam | awk -F'\t' '/^@RG/{for(i=1;i<=NF;i++) if($i~/^SM:/){print substr($i,4); exit}}')
NEW=$(basename "$OUT" .bam)
samtools view -H ind.sorted.bam | sed "/^@RG/s/SM:$SM/SM:$NEW/" > h.sam
samtools reheader h.sam ind.sorted.bam > "$OUT.tmp"
samtools index -@ "$T" "$OUT.tmp"
# variants BAMSurgeon reports as added (its output VCFs); used to drop designed variants that failed
{ echo -e "chr\tpos"; cat ./*.vcf 2>/dev/null | grep -v '^#' | cut -f1,2 | sort -u; } > "$REAL" || true
n=$(( $(wc -l < "$REAL") - 1 ))
[[ "$n" -gt 0 ]] || { echo "ERROR: BAMSurgeon added no variant"; tail -30 addsnv.log; exit 1; }
mv "$OUT.tmp" "$OUT"; mv "$OUT.tmp.bai" "$OUT.bai"
cd - >/dev/null; rm -rf "$W"
echo "spiked BAM: $OUT (sample $NEW), variants added: $n"
