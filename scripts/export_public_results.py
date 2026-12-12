"""Export the aggregate, shareable results of a finished run (a results bundle from
scripts/collect_results.py) into results/tables. The page data are then built by scripts/build_site_data.py.

Only truth-set metrics and cohort-level summaries are exported. Nothing per patient,
per case, per gene or per variant leaves the bundle.

usage: python scripts/export_public_results.py <bundle_dir> <repo_dir> [filter_comparison.tsv]

Without the third argument, the filter comparison is read from section B of
reports/benchmark_diagnostics_report.txt in the bundle.
"""
import json, re, sys
from pathlib import Path
import pandas as pd

B, R = Path(sys.argv[1]), Path(sys.argv[2])
T = R / "results/tables"; T.mkdir(parents=True, exist_ok=True)
def rd(f): return pd.read_csv(B / f, sep="\t")
def wavg(d, by, val, w):
    d = d.assign(_k=d[val] * d[w]); g = d.groupby(by, sort=False).agg(_k=("_k", "sum"), _n=(w, "sum")).reset_index()
    g[val] = g._k / g._n; return g.drop(columns=["_k"]).rename(columns={"_n": w})

out = {}
sd = rd("benchmark/somatic_detection_summary.tsv"); sd.to_csv(T / "somatic_detection_summary.tsv", sep="\t", index=False)
cl = rd("benchmark/classification_summary.tsv"); cl.to_csv(T / "classification_summary.tsv", sep="\t", index=False)
rv = wavg(rd("benchmark/somatic_recall_by_vaf.tsv"), ["truth_set", "method", "vaf_bin"], "somatic_recall", "n_true_somatic")
rv.to_csv(T / "somatic_recall_by_vaf.tsv", sep="\t", index=False)
cc = rd("benchmark/conformal_coverage.tsv"); cc = cc[cc.calibration == 0].groupby(["truth_set", "purity"]).mean(numeric_only=True).reset_index().drop(columns="calibration")
cc.to_csv(T / "conformal_coverage.tsv", sep="\t", index=False)
cv = rd("cohort/cv_metrics_summary.tsv"); cv.to_csv(T / "cv_agreement_with_weak_labels.tsv", sep="\t", index=False)
lf = rd("labels/labeling_function_summary.tsv"); lf.to_csv(T / "labeling_functions.tsv", sep="\t", index=False)
lm = rd("labels/label_model_classes.tsv"); lm.to_csv(T / "weak_label_classes.tsv", sep="\t", index=False)
tf = rd("context/tumor_fraction_estimates.tsv"); tf = tf[tf["sample"].str.startswith("MIX")].copy()
tf["true_tumor_fraction"] = tf["sample"].str.extract(r"TF(\d+)")[0].astype(float) / 100
tf[["sample", "true_tumor_fraction", "tumor_fraction_used", "fraction_genome_imbalanced"]].to_csv(T / "seqc2_tumor_fraction.tsv", sep="\t", index=False)
cp = rd("cohort/class_profiles.tsv").drop(columns=["n_sampled"]); cp.to_csv(T / "cohort_class_profiles.tsv", sep="\t", index=False)
dv = rd("cohort/discovery_by_set_and_vaf.tsv"); dv.to_csv(T / "cohort_unresolved_by_vaf.tsv", sep="\t", index=False)
ov = json.loads((B / "cohort/cohort_overview.json").read_text())
cohort = {"n_cases": ov["n_cases"], "total_calls": ov["total_calls"], "median_per_case": ov["median_per_case"],
          "n_unresolved_qual20": ov["n_discovery_candidates_qual"]}
(T / "cohort_overview.json").write_text(json.dumps(cohort, indent=1))
def filter_table(report):
    """Section B of the benchmark diagnostics report: Mutect2 call sets with and without filters."""
    rows, on = [], False
    for ln in Path(report).read_text().splitlines():
        if ln.startswith("======== B."):
            on = True; continue
        if on and ln.startswith("========"):
            break
        m = re.match(r"\s*(seqc2|spike)\s+([\d.]+)\s+(.+?)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", ln)
        if on and m:
            rows.append({"ts": m[1], "tf": float(m[2]), "set": m[3], "P": float(m[5]), "R": float(m[6]), "F1": float(m[9])})
    return pd.DataFrame(rows)
if len(sys.argv) > 3:
    fc = pd.read_csv(sys.argv[3], sep="\t")
elif (B / "reports/benchmark_diagnostics_report.txt").exists():
    fc = filter_table(B / "reports/benchmark_diagnostics_report.txt")
else:
    fc = None
if fc is not None:  # the exploratory easy-region call sets are not reported
    fc[~fc["set"].str.contains("easy regions")].to_csv(T / "germline_filter_comparison.tsv", sep="\t", index=False)

print("exported", len(list(T.iterdir())), "tables; next: python scripts/build_site_data.py <bundle> <repo>")
