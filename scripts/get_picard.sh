#!/usr/bin/env bash
# picard.jar for BAMSurgeon (login node; needs internet only if no copy exists in the environments).
set -euo pipefail
cd "$(dirname "$0")/.."; source scripts/env.sh
J="$P/tools/picard.jar"; mkdir -p "$P/tools"
if [[ ! -s "$J" ]]; then
  # Picard 2.27.5: last release that takes the INPUT=... syntax BAMSurgeon uses
  if wget -q -O "$J.part" https://github.com/broadinstitute/picard/releases/download/2.27.5/picard.jar; then
    mv "$J.part" "$J"; echo "downloaded picard 2.27.5"
  else
    rm -f "$J.part"; have=$(ls "$P"/conda_envs/*/share/picard*/picard.jar 2>/dev/null | head -1 || true)
    [[ -n "$have" ]] || { echo "ERROR: could not download picard.jar and no copy in the environments"; exit 1; }
    cp "$(readlink -f "$have")" "$J"; echo "download failed; copied $have"
  fi
fi
sz=$(stat -c %s "$J"); [[ "$sz" -gt 10000000 ]] || { echo "ERROR: $J looks incomplete ($sz bytes)"; exit 1; }
JAVA="$P/conda_envs/ib-bench/bin/java"; [[ -x "$JAVA" ]] || JAVA=$(command -v java)
echo "java: $("$JAVA" -version 2>&1 | head -1)"
"$JAVA" -jar "$J" SamToFastq INPUT=/dev/null FASTQ=/dev/null 2>&1 | grep -qiE "unrecognized|not a valid" \
  && { echo "ERROR: this picard.jar does not accept INPUT=... syntax"; exit 1; } || true
echo "picard ok: $J ($sz bytes)"
