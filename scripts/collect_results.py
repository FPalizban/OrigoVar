"""Collect the finished analysis into one small shareable bundle.

Only aggregate results go in: benchmark tables (truth sets), cross-validation metrics, cohort-level
summaries, gene-level clinical counts, figures. No reads, no VCFs, no variant-level patient tables.
Every sample ID is replaced by a code (case_01, control_01, ...); the key stays on the cluster.

usage: python scripts/collect_results.py config/config.yaml
"""
from __future__ import annotations

import datetime
import json
import shutil
import sys
import tarfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from origovar.util import load_config  # noqa: E402

cfg = load_config(sys.argv[1])
O = Path(cfg["outdir"])
R = O / "results"
P = Path(cfg.get("project", O.parent))
stamp = datetime.date.today().strftime("%Y%m%d")
B = P / "origovar_share" / f"origovar_results_{stamp}"
if B.exists():
    shutil.rmtree(B)
B.mkdir(parents=True)

# --------------------------------------------------------------- sample codes
S = pd.read_csv(Path(cfg["inputs"]["sheets_dir"]) / "samples.tsv", sep="\t", dtype=str)
prefix = {"case": "case", "background": "control", "spike_source": "spikectrl", "seqc2_normal": "seqc2_normal"}
codes = {}
for role, p in prefix.items():
    ids = sorted(S.loc[S["role"] == role, "sample_id"])
    for i, s in enumerate(ids, 1):
        codes[s] = p if role == "seqc2_normal" else f"{p}_{i:02d}"
for s in S["sample_id"]:
    if s.startswith("MIX_") or s.startswith("HCC1395"):
        codes.pop(s, None)                      # public SEQC2 names stay
EXCL = Path(cfg["inputs"]["sheets_dir"]) / "excluded_samples.tsv"
excl = pd.read_csv(EXCL, sep="\t", dtype=str) if EXCL.exists() else pd.DataFrame(columns=["sample_id", "group"])
for i, s in enumerate(sorted(set(excl["sample_id"]) - set(codes)), 1):
    codes[s] = f"excluded_{i:02d}"
key = sorted(codes.items(), key=lambda kv: -len(kv[0]))
key_file = O / "results" / "sample_code_key.tsv"   # stays on the cluster
pd.DataFrame(sorted(codes.items()), columns=["sample_id", "code"]).to_csv(key_file, sep="\t", index=False)


def code(text: str) -> str:
    for a, b in key:
        text = text.replace(a, b)
    return text


def put(src: Path, rel: str):
    if not src.exists() or src.stat().st_size == 0:
        return
    dst = B / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix in (".tsv", ".json", ".md", ".txt"):
        dst.write_text(code(src.read_text()))
    else:
        shutil.copy2(src, dst)


def put_df(df: pd.DataFrame, rel: str):
    dst = B / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(code(df.to_csv(sep="\t", index=False)))


def read(p):
    p = Path(p)
    return pd.read_csv(p, sep="\t", low_memory=False) if p.exists() and p.stat().st_size else None


# ------------------------------------------------------------- copied as is
put(R / "results_summary.md", "results_summary.md")
for f in sorted((R / "benchmark").glob("*")):
    put(f, f"benchmark/{f.name}")
for n in ["cv_metrics_summary.tsv", "cv_metrics_by_fold.tsv", "class_profiles.tsv", "cohort_overview.json",
          "predictions_per_case.tsv", "discovery_by_set_and_vaf.tsv", "discovery_gene_ranking.tsv",
          "gene_by_predicted_origin.tsv", "concordance_results.tsv", "concordance_overview.json",
          "concordance_external_set_qc.tsv"]:
    put(R / "cohort" / n, f"cohort/{n}")
for n in ["labeling_function_summary.tsv", "label_model_classes.tsv", "label_model.json"]:
    put(O / "labels" / n, f"labels/{n}")
put(R / "clinical" / "clinical_summary.json", "clinical/clinical_summary.json")
for f in sorted((R / "figures").glob("*.p*")):
    put(f, f"figures/{f.name}")
for d in sorted((O / "models" / "final").glob("*")):
    for n in ("metrics.json", "history.tsv", "fit.json"):
        put(d / n, f"models_final/{d.name}/{n}")

# manuscript numbers without the per-case clinical records
mn = R / "manuscript_numbers.json"
if mn.exists():
    j = json.loads(mn.read_text())
    j.pop("clinical_per_case", None)
    (B / "manuscript_numbers.json").write_text(code(json.dumps(j, indent=1, default=str)))

# --------------------------------------------- clinical layers, gene level only
C = R / "clinical"
som = read(C / "somatic_coding_resolved.tsv")
if som is not None and len(som):
    g = som.groupby("cds_gene").agg(n_cases=("sample_id", "nunique"), n_variants=("pos", "size"),
                                     driver_gene=("driver_gene", "max"), civic_gene=("civic_gene", "max"),
                                     n_civic_exact=("civic_exact", "sum"),
                                     consequences=("consequence", lambda x: ",".join(sorted(set(x))))).reset_index()
    put_df(g.sort_values(["n_cases", "n_variants"], ascending=False), "clinical/somatic_coding_by_gene.tsv")
    rec = som.groupby(["cds_gene", "protein_change"]).agg(n_cases=("sample_id", "nunique")).reset_index()
    put_df(rec[rec["n_cases"] >= 2].sort_values("n_cases", ascending=False), "clinical/somatic_recurrent_protein_changes.tsv")
ger = read(C / "germline_predisposition_plp.tsv")
if ger is not None and len(ger):
    put_df(ger.groupby("gene").agg(n_cases=("sample_id", "nunique"), n_variants=("pos", "size"))
           .reset_index().sort_values("n_cases", ascending=False), "clinical/germline_plp_by_gene.tsv")
ch = read(C / "ch_like_calls.tsv")
if ch is not None and len(ch):
    put_df(ch.groupby("gene").agg(n_cases=("sample_id", "nunique"), n_variants=("pos", "size"),
                                  median_vaf=("vaf", "median")).reset_index(), "clinical/ch_like_by_gene.tsv")
pgx = read(C / "pgx_genotypes.tsv")
if pgx is not None and len(pgx):
    pgx["imbalanced_segment"] = pgx["imbalanced_segment"].astype(str).str.lower().eq("true")
    put_df(pgx.groupby(["gene", "rsid", "allele", "genotype"]).agg(
        n_cases=("sample_id", "nunique"), n_in_imbalanced_segment=("imbalanced_segment", "sum")).reset_index(),
        "clinical/pgx_genotype_counts.tsv")
pc = read(C / "per_case_clinical_summary.tsv")
if pc is not None and len(pc):
    num = pc.select_dtypes("number")
    put_df(pd.DataFrame({"measure": num.columns, "cases_with_ge1": [(num[c].fillna(0) > 0).sum() for c in num],
                         "median": num.median().values, "n_cases": len(pc)}), "clinical/per_case_measures_summary.tsv")
sp = read(C / "spectra96.tsv")
if sp is not None and len(sp.columns) > 1:
    sp = sp.set_index(sp.columns[0])
    out = pd.DataFrame({lab: sp[[c for c in sp.columns if c.endswith("|" + lab)]].sum(axis=1)
                        for lab in ("somatic", "germline")})
    put_df(out.reset_index().rename(columns={"index": "channel"}), "clinical/spectra96_by_class_total.tsv")
ex = C / "signature_exposures.tsv"
if ex.exists():
    e = pd.read_csv(ex, sep="\t", index_col=0)
    e["class"] = [i.split("|")[-1] for i in e.index]
    m = e.groupby("class").mean().T
    put_df(m[(m > 0.02).any(axis=1)].reset_index().rename(columns={"index": "signature"}),
           "clinical/signature_exposure_mean_by_class.tsv")

# ----------------------------------------------- tumour fraction / context
rows = []
for j in sorted((O / "context").glob("*.context.json")):
    c = json.loads(j.read_text())
    rows.append({"sample": j.name.replace(".context.json", ""),
                 **{k: c.get(k) for k in ("tumor_fraction", "tumor_fraction_used", "tumor_fraction_method",
                                          "tumor_fraction_cna", "tumor_fraction_snv", "n_segments",
                                          "n_imbalanced_segments", "fraction_genome_imbalanced")}})
if rows:
    put_df(pd.DataFrame(rows), "context/tumor_fraction_estimates.tsv")

# ---------------------------------------- for the manuscript: reports, QC, settings
ROOT = Path(cfg["_root"])
for f, rel in [(ROOT / "slurm_logs" / "FINAL_REPORT.txt", "reports/benchmark_diagnostics_report.txt"),
               (ROOT / "slurm_logs" / "gates_now.txt", "reports/stage_checks.txt"),
               (ROOT / "slurm_logs" / "COMPARATORS_REPORT.txt", "reports/comparators_report.txt"),
               (ROOT / "slurm_logs" / "software_versions.txt", "reports/software_versions.txt"),
               (ROOT / "slurm_logs" / "final_check.txt", "reports/final_check.txt"),
               (ROOT / "VERSION", "reports/pipeline_VERSION.txt")]:
    put(f, rel)
if len(excl):
    put_df(excl.drop(columns=[c for c in ("path",) if c in excl.columns]), "cohort/excluded_samples.tsv")
# tumour-fraction model v4 details per genome
rows = []
for j in sorted((O / "context").glob("*.context.json")):
    c = json.loads(j.read_text())
    rows.append({"sample": j.name.replace(".context.json", ""),
                 **{k: (v if not isinstance(v, (list, dict)) else None) for k, v in c.items()}})
if rows:
    put_df(pd.DataFrame(rows), "context/sample_context_all_fields.tsv")
# per-genome QC from the FreeBayes features (counts and medians only)
from origovar.util import ext, read_table  # noqa: E402
qc = []
for s in S["sample_id"]:
    f = O / "features" / f"{s}{ext(cfg)}"
    if not f.exists():
        continue
    try:
        d = read_table(f, columns=["dp", "variant_type", "vaf"])
    except Exception:  # noqa: BLE001
        continue
    qc.append({"sample": s, "role": S.loc[S["sample_id"] == s, "role"].iat[0], "n_variants": len(d),
               "n_snv": int((d["variant_type"] == "SNV").sum()), "n_indel": int((d["variant_type"] != "SNV").sum()),
               "median_depth_at_variants": float(d["dp"].median()), "median_vaf": float(d["vaf"].median())})
if qc:
    q = pd.DataFrame(qc)
    put_df(q, "cohort/per_genome_qc.tsv")
    put_df(q.groupby("role").agg(n=("sample", "size"), median_depth=("median_depth_at_variants", "median"),
                                 median_n_variants=("n_variants", "median")).reset_index(), "cohort/qc_by_role.tsv")
# analysis settings (paths removed)


def nopaths(x):
    if isinstance(x, dict):
        return {k: nopaths(v) for k, v in x.items() if not str(k).startswith("_")}
    if isinstance(x, list):
        return [nopaths(v) for v in x if not (isinstance(v, str) and v.startswith("/"))]
    return "<path>" if isinstance(x, str) and ("/" in x and (x.startswith("/") or x.startswith("~"))) else x


(B / "reports").mkdir(exist_ok=True)
(B / "reports" / "analysis_settings.json").write_text(code(json.dumps(nopaths(cfg), indent=1, default=str)))

# ------------------------------------------------------------ run record
info = {"bundle": B.name, "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "pipeline_version": (Path(cfg["_root"]) / "VERSION").read_text().strip() if (Path(cfg["_root"]) / "VERSION").exists() else "",
        "complete": (R / "results_summary.md").exists() and (R / "figures" / "DONE").exists(),
        "n_samples_by_role": S["role"].value_counts().to_dict()}
(B / "run_info.json").write_text(json.dumps(info, indent=1))

tgz = B.with_suffix(".tar.gz")
with tarfile.open(tgz, "w:gz") as t:
    t.add(B, arcname=B.name)
files = [p for p in B.rglob("*") if p.is_file()]
# privacy check: no original sample ID may appear in any text file of the bundle
leak = []
for p in files:
    if p.suffix in (".tsv", ".json", ".md", ".txt"):
        txt = p.read_text(errors="ignore")
        leak += [f"{p.name}: {a}" for a, _ in key if a in txt]
if leak:
    tgz.unlink(); shutil.rmtree(B)
    print("PRIVACY CHECK FAILED - bundle deleted. Original IDs found in:\n" + "\n".join(leak[:20])); sys.exit(2)
mb = tgz.stat().st_size / 1e6
if mb > 200:
    print(f"WARNING: bundle is {mb:.0f} MB")
print(f"bundle: {tgz}  ({tgz.stat().st_size / 1e6:.1f} MB, {len(files)} files)")
print(f"sample code key (keep on the cluster): {key_file}")
