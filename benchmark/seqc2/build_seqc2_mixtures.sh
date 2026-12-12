#!/usr/bin/env bash
# Build the public SEQC2 truth set used in the paper: in-silico HCC1395 / HCC1395BL read mixtures.
# Only public data are used (NCBI SRA, NCBI FTP). Run it on a machine with internet and ~1.5 TB free.
#
#   bash benchmark/seqc2/build_seqc2_mixtures.sh <out_dir> <GRCh38_no_alt.fa> [threads]
#
# Steps: 1) download the SEQC2 v1.2 truth (SNV, indel, high-confidence BED)
#        2) download WGS reads of HCC1395 (SRR7890824) and HCC1395BL (SRR7890827) from SRA
#        3) align with bwa-mem2, mark duplicates
#        4) mix tumor reads into normal reads at 10, 20, 40, 60, 80% and downsample to 35x
# Needs: sra-tools (prefetch, fasterq-dump), bwa-mem2, samtools >= 1.15, mosdepth, tabix, wget.
set -euo pipefail
OUT=${1:?out_dir}; REF=${2:?reference fasta (GRCh38 no-alt, UCSC names)}; T=${3:-16}
HERE="$(cd "$(dirname "$0")" && pwd)"
FRACS=(0.10 0.20 0.40 0.60 0.80); DEPTH=35; SEED=20261014
TRUTH_URL=https://ftp-trace.ncbi.nlm.nih.gov/ReferenceSamples/seqc/Somatic_Mutation_WG/release/latest
mkdir -p "$OUT"/{truth,fastq,sra,bam,mixtures}
log() { echo "[$(date +%H:%M:%S)] $*"; }

# 1) truth
for f in high-confidence_sSNV_in_HC_regions_v1.2.vcf.gz high-confidence_sINDEL_in_HC_regions_v1.2.vcf.gz High-Confidence_Regions_v1.2.bed; do
  [[ -s "$OUT/truth/$f" ]] || { log "truth: $f"; wget -q -c -O "$OUT/truth/$f.part" "$TRUTH_URL/$f" && mv "$OUT/truth/$f.part" "$OUT/truth/$f"; }
done
for f in "$OUT"/truth/*.vcf.gz; do
  [[ -s "$f.tbi" ]] || tabix -f -p vcf "$f" 2>/dev/null || { zcat "$f" | bgzip -c > "$f.tmp" && mv "$f.tmp" "$f" && tabix -f -p vcf "$f"; }
done

# 2-3) reads and alignment
[[ -s "$REF.bwt.2bit.64" ]] || { log "bwa-mem2 index (one time)"; bwa-mem2 index "$REF"; }
for pair in "SRR7890824 HCC1395" "SRR7890827 HCC1395BL"; do
  set -- $pair; acc=$1; sm=$2; bam="$OUT/bam/$sm.markdup.bam"
  [[ -s "$bam.bai" ]] && { log "$sm aligned"; continue; }
  if [[ ! -s "$OUT/fastq/${acc}_1.fastq" ]]; then
    log "download $acc ($sm)"; prefetch --max-size 400G -O "$OUT/sra" "$acc"
    fasterq-dump --split-files --threads "$T" --temp "$OUT/sra" -O "$OUT/fastq" "$OUT/sra/$acc"; rm -rf "$OUT/sra/$acc"
  fi
  log "align $sm"; tmp="$OUT/bam/tmp_$sm"; mkdir -p "$tmp"
  bwa-mem2 mem -t "$T" -K 100000000 -Y -R "@RG\tID:$sm\tSM:$sm\tLB:${sm}_lib\tPL:ILLUMINA" "$REF" \
      "$OUT/fastq/${acc}_1.fastq" "$OUT/fastq/${acc}_2.fastq" \
    | samtools fixmate -m -u -@ 4 - - | samtools sort -u -@ 8 -m 2G -T "$tmp/s" - \
    | samtools markdup -@ 8 -T "$tmp/m" --write-index - "$bam##idx##$bam.bai"
  rm -rf "$tmp"; mosdepth --no-per-base --fast-mode -t 4 "$OUT/bam/$sm" "$bam"
done

# 4) mixtures
for f in "${FRACS[@]}"; do
  name="MIX_TF$(printf '%03d' "$(python3 -c "print(round($f*100))")")"; out="$OUT/mixtures/$name.bam"
  [[ -s "$out.bai" ]] && { log "$name exists"; continue; }
  read -r st sn ct cn d < <(python3 "$HERE/mix_plan.py" "$OUT/bam/HCC1395.mosdepth.summary.txt" \
      "$OUT/bam/HCC1395BL.mosdepth.summary.txt" "$f" "$DEPTH" "$(IFS=,; echo "${FRACS[*]}")")
  log "$name: tumor fraction of reads $f, depth ${d}x (subsample tumor $st, normal $sn)"
  tmp="$OUT/mixtures/tmp_$name"; mkdir -p "$tmp"
  samtools view -@ 4 -b --subsample "$st" --subsample-seed "$SEED" -o "$tmp/t.bam" "$OUT/bam/HCC1395.markdup.bam"
  samtools view -@ 4 -b --subsample "$sn" --subsample-seed "$((SEED + 1))" -o "$tmp/n.bam" "$OUT/bam/HCC1395BL.markdup.bam"
  samtools merge -@ 8 -f -o "$tmp/m.bam" "$tmp/t.bam" "$tmp/n.bam"
  samtools view -H "$tmp/m.bam" | grep -v '^@RG' > "$tmp/h.sam"
  printf "@RG\tID:%s\tSM:%s\tLB:%s_lib\tPL:ILLUMINA\n" "$name" "$name" "$name" >> "$tmp/h.sam"
  samtools reheader "$tmp/h.sam" "$tmp/m.bam" > "$tmp/r.bam"
  samtools addreplacerg -@ 8 -m overwrite_all -R "$name" -o "$out" "$tmp/r.bam"; samtools index -@ 8 "$out"; rm -rf "$tmp"
done
log "done. Point config.yaml -> seqc2 at $OUT (normal_bam: bam/HCC1395BL.markdup.bam, mixture_glob: mixtures/MIX_TF*.bam, truth files in truth/)"
