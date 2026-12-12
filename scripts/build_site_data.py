"""Build docs/data/origovar_data.js, the aggregate data behind the interactive page (docs/index.html).

usage: python scripts/build_site_data.py <results_bundle_dir> <repo_dir>

Only aggregate numbers are written: truth-set metrics (spike-in genomes averaged per tumor fraction, no sample IDs)
and cohort-level summaries from results/tables. Run scripts/export_public_results.py first.
"""
import sys
import json, pandas as pd, numpy as np
from pathlib import Path
B = sys.argv[1].rstrip("/") + "/"; R = sys.argv[2].rstrip("/") + "/"; T = R + "results/tables/"
cbs = pd.read_csv(B + "benchmark/classification_by_sample.tsv", sep="\t")
cbs = cbs[(cbs.method == "full") & (cbs.calibration_sample == 0)]
sds = pd.read_csv(B + "benchmark/somatic_detection_by_sample.tsv", sep="\t")
sds = sds[(sds.method == "full") & (sds.calibration_sample == 0)]
cc = pd.read_csv(T + "conformal_coverage.tsv", sep="\t")
tf = pd.read_csv(T + "seqc2_tumor_fraction.tsv", sep="\t")
gf = pd.read_csv(T + "germline_filter_comparison.tsv", sep="\t")
cases = []
for (ts, pur), g in cbs.groupby(["truth_set", "purity"]):
    n = g.sample_id.nunique(); cls = {}
    for c, q in g.groupby("class"):
        tp, fp, fn = q.tp.mean(), q.fp.mean(), q.fn.mean()
        cls[c] = dict(pred=round(tp + fp), true=round(tp + fn), tp=round(tp), precision=round(tp / (tp + fp), 4) if tp + fp else 0,
                      recall=round(tp / (tp + fn), 4) if tp + fn else 0, f1=round(q.f1.mean(), 4))
    s = sds[(sds.truth_set == ts) & (sds.purity == pur)]
    som = dict(fp_germline=round(s.fp_germline.mean()), fp_artifact=round(s.fp_artifact.mean()), n_truth=round(s.n_truth_somatic.mean()))
    c = cc[(cc.truth_set == ts) & (cc.purity == pur)].mean(numeric_only=True)
    t = tf[tf.true_tumor_fraction == pur] if ts == "seqc2" else None
    est = float(t.tumor_fraction_used.iloc[0]) if t is not None and len(t) else None
    imb = float(t.fraction_genome_imbalanced.iloc[0]) if t is not None and len(t) else 0.0
    filt = {r.set: dict(P=r.P, R=r.R, F1=r.F1) for r in gf[(gf.ts == ts) & (gf.tf == pur)].itertuples()}
    cases.append(dict(id=f"{ts}_{int(pur*100)}", truth_set=ts, tf=pur, n_genomes=n, classes=cls, somatic_fp=som,
                      coverage=dict(germline=round(c.coverage_germline, 3), somatic=round(c.coverage_somatic, 3)),
                      tf_est=est, imbalanced=imb, filters=filt))
co = json.load(open(T + "cohort_overview.json")); prof = pd.read_csv(T + "cohort_class_profiles.tsv", sep="\t")
unres = pd.read_csv(T + "cohort_unresolved_by_vaf.tsv", sep="\t")
data = dict(
    cases=cases,
    cohort=dict(overview=co, profiles=prof.round(4).to_dict("records"), unresolved=unres.to_dict("records")),
    cv=pd.read_csv(T + "cv_agreement_with_weak_labels.tsv", sep="\t")[["spec", "reference", "macro_f1_mean", "macro_f1_std", "balanced_accuracy_mean", "ece_mean"]].round(4).to_dict("records"),
    classification=pd.read_csv(T + "classification_summary.tsv", sep="\t")[["truth_set", "purity", "method", "class", "precision", "recall", "f1"]].round(4).to_dict("records"),
    somatic=pd.read_csv(T + "somatic_detection_summary.tsv", sep="\t")[["truth_set", "purity", "method", "precision", "recall"]].round(4).to_dict("records"),
    recall_vaf=pd.read_csv(T + "somatic_recall_by_vaf.tsv", sep="\t").round(4).to_dict("records"),
    lfs=pd.read_csv(T + "labeling_functions.tsv", sep="\t")[["labeling_function", "votes_for", "coverage"]].fillna("").round(7).to_dict("records"),
    weak=pd.read_csv(T + "weak_label_classes.tsv", sep="\t").round(6).to_dict("records"),
    seqc2_tf=tf.round(4).to_dict("records"),
    filters=gf.to_dict("records"),
)
pf = Path(T + "private_germline_summary.tsv")
if pf.exists():
    pv = pd.read_csv(pf, sep="\t")
    pv = pv[pv.stratum.isin(["all", "private"]) & pv.method.isin(["full", "label_model", "manuscript_rules_v2", "controls_PoN", "gnomAD_or_controls", "hgb_full", "logistic_full"])]
    data["private"] = pv.round(4).to_dict("records")
import math
def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list): return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)): return None if math.isnan(o) else float(o)
    if isinstance(o, np.integer): return int(o)
    return o
data = clean(data)
txt = "window.ORIGOVAR = " + json.dumps(data, separators=(",", ":"), allow_nan=False, default=float) + ";\n"
open(R + "docs/data/origovar_data.js", "w").write(txt); print("wrote docs/data/origovar_data.js,", len(txt), "bytes")
