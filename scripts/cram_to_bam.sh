#!/usr/bin/env bash
# usage: cram_to_bam.sh <cram> <ref> <out.bam> <threads> <tools_bin>
set -euo pipefail
export PATH="$PATH:$5"
samtools view -@ "$4" -b -T "$2" -o "$3.tmp.bam" "$1"
samtools index -@ "$4" "$3.tmp.bam"
mv "$3.tmp.bam" "$3"; mv "$3.tmp.bam.bai" "$3.bai"
