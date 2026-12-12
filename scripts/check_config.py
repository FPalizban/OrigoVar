"""Pre-flight: inputs, resources, software and SLURM limits. Exit 1 on any blocking problem."""
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from origovar.util import load_config, read_gene_list  # noqa: E402

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "config/config.yaml")
err, warn = [], []
sh = Path(cfg["inputs"]["sheets_dir"])
if not (sh / "samples.tsv").exists():
    err.append("sample sheets missing -> bash run.sh sheets")
else:
    S = pd.read_csv(sh / "samples.tsv", sep="\t")
    T = pd.read_csv(sh / "truth.tsv", sep="\t")
    print("samples by role:", S["role"].value_counts().to_dict(), "| truth samples:", len(T))
    for p in S.loc[S["group"].isin(["case", "control"]), "path"]:
        if not os.path.exists(p):
            err.append(f"input missing: {p}")
    if (S["role"] == "case").sum() < 5:
        err.append("fewer than 5 usable cases")
ref = cfg["reference"]["fasta"]
for f in (ref, ref + ".fai", ref.rsplit(".", 1)[0] + ".dict"):
    if not os.path.exists(f):
        err.append(f"reference file missing: {f}")
r = cfg["resources"]
for k in ("gencode_gtf", "clinvar_vcf", "gnomad_af_vcf", "panel_of_normals"):
    if not os.path.exists(r[k]):
        err.append(f"resource missing ({k}): {r[k]} -> bash run.sh resources")
for k in ("segdup_bed", "blacklist_bed", "difficult_regions_bed"):
    if not os.path.exists(r[k]):
        warn.append(f"optional region file missing ({k}); flag set to 0")
if not list(Path(r["civic_dir"]).glob("*.tsv")):
    warn.append(f"no CIViC .tsv in {r['civic_dir']}; actionability matching off")
for k, v in r["gene_sets"].items():
    if not read_gene_list(v):
        err.append(f"gene set empty: {k}")
sw = cfg["software"]
for name, path in (("samtools", f"{sw['tools_bin']}/samtools"), ("bcftools", f"{sw['tools_bin']}/bcftools"),
                   ("gatk", f"{sw['tools_bin']}/gatk"), ("bwa", f"{sw['tools_bin']}/bwa"),
                   ("Manta", f"{sw['manta_bin']}/configManta.py"), ("BAMSurgeon", f"{sw['bamsurgeon_bin']}/addsnv.py")):
    if not os.path.exists(path):
        err.append(f"{name} not found at {path}")
for k, v in cfg["slurm"].items():
    if v["threads"] > 20 or v["mem_mb"] > 200000:
        err.append(f"slurm.{k} exceeds 20 cores / 200 GB")
s2 = cfg["seqc2"]
if s2.get("enabled"):
    for k in ("reference", "normal_bam", "truth_snv_vcf"):
        if not s2.get(k) or not os.path.exists(s2[k]):
            warn.append(f"SEQC2 {k} missing: {s2.get(k)} (SEQC2 truth set skipped)")
for w in warn:
    print("WARNING:", w)
for e in err:
    print("ERROR:", e)
print("config OK" if not err else f"{len(err)} blocking problem(s)")
sys.exit(1 if err else 0)
