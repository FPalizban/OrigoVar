"""Rebuild the figures of the OrigoVar paper (Fig. 2-4, Supplementary Fig. S1-S2) from the results bundle of a full run.

usage: python paper/make_figures.py <results_bundle_dir> <out_dir>

The bundle is written by scripts/collect_results.py at the end of a run; Fig. 4 also needs
benchmark/private_germline_summary.tsv (scripts/private_germline.py, copied into the bundle). The paper bundle
contains cohort data and is not public; the aggregate numbers behind every panel are in results/tables.
Fig. 1 is drawn from paper/fig1_framework.html.
"""
import json, re, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
B = sys.argv[1]; OUT = sys.argv[2]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25,
                     "legend.frameon": False, "savefig.dpi": 400})
C = dict(full="#257de0", label_model="#00b894", rules="#f2a600", pop="#ee7fac", to="#7f7f7f", tn="#191919",
         ctrl="#f47230", both="#008a17", viewb="#6a4ce2", hgb="#ec4647", logistic="#9c9c9c")
NAME = dict(full="OrigoVar", label_model="Label model", manuscript_rules_v2="Previous rules (v2)",
            population_filter="Population filter", mutect2_to="Mutect2 tumor-only", mutect2_tn="Mutect2 tumor/normal",
            view_B_only="View B only", hgb_full="Gradient boosting", logistic_full="Logistic regression",
            no_context="No sample context", no_recon="No reconstruction", hgb_view_B="Gradient boosting, view B")
CK = dict(full="full", label_model="label_model", manuscript_rules_v2="rules", population_filter="pop", mutect2_to="to",
          mutect2_tn="tn", view_B_only="viewb", hgb_full="hgb", logistic_full="logistic")
def t(f): return pd.read_csv(f"{B}/{f}", sep="\t")
def lab(ax, s): ax.set_title(s, loc="left")
def save(fig, n): fig.savefig(f"{OUT}/{n}.png", bbox_inches="tight"); fig.savefig(f"{OUT}/{n}.pdf", bbox_inches="tight"); plt.close(fig)

# ---------------- Figure 2: agreement vs accuracy
cv = t("cohort/cv_metrics_summary.tsv"); cv = cv[cv.reference == "vs_label_model"].sort_values("macro_f1_mean")
cl = t("benchmark/classification_summary.tsv"); sd = t("benchmark/somatic_detection_summary.tsv"); rv = t("benchmark/somatic_recall_by_vaf.tsv")
fig, ax = plt.subplots(2, 2, figsize=(10, 7.4))
a = ax[0, 0]
cols = [C.get(CK.get(s, ""), "#b0b0b0") for s in cv.spec]
a.barh([NAME.get(s, s) for s in cv.spec], cv.macro_f1_mean, xerr=cv.macro_f1_std, color=cols, height=.6, capsize=2)
a.set_xlim(0, 1.02); a.set_xlabel("Macro-F1 vs weak labels (held-out patients)"); a.grid(axis="y", alpha=0)
lab(a, "A  Agreement with weak labels")
for y, v in enumerate(cv.macro_f1_mean): a.text(v + .02, y, f"{v:.2f}", va="center", fontsize=8)
a = ax[0, 1]
g = cl[(cl["class"] == "germline") & cl.method.isin(["full", "label_model", "manuscript_rules_v2", "population_filter"])]
for m, gg in g.groupby("method"):
    s = gg[gg.truth_set == "seqc2"].sort_values("purity"); p = gg[gg.truth_set == "spike"].sort_values("purity")
    a.plot(s.purity, s.f1, "-o", color=C[CK[m]], lw=2, ms=5, label=NAME[m])
    a.plot(p.purity, p.f1, "--s", color=C[CK[m]], lw=1.4, ms=5, mfc="white")
a.set_ylim(.8, 1.0); a.set_xlabel("Tumor fraction"); a.set_ylabel("Germline F1")
lab(a, "B  Germline accuracy on truth genomes"); a.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2)
a.text(.02, .03, "solid: SEQC2   dashed: spike-ins", transform=a.transAxes, ha="left", fontsize=7.5, color="#666")
a = ax[1, 0]
s = sd[(sd.truth_set == "seqc2") & sd.method.isin(["full", "mutect2_to", "mutect2_tn"])]
for m, gg in s.groupby("method"):
    gg = gg.sort_values("purity")
    a.plot(gg.purity, gg.precision, "-o", color=C[CK[m]], lw=2, ms=5, label=f"{NAME[m]}: precision")
    a.plot(gg.purity, gg.recall, ":^", color=C[CK[m]], lw=1.6, ms=5, label=f"{NAME[m]}: recall")
a.set_ylim(0, 1.02); a.set_xlabel("Tumor fraction (SEQC2)"); a.set_ylabel("Somatic precision / recall")
lab(a, "C  Somatic calling, single sample vs Mutect2"); a.legend(fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2)
a = ax[1, 1]
r = rv[(rv.truth_set == "spike") & rv.method.isin(["full", "view_B_only", "label_model"])].copy()
r["k"] = r.somatic_recall * r.n_true_somatic
r = r.groupby(["method", "vaf_bin"], sort=False).agg(k=("k", "sum"), n=("n_true_somatic", "sum")).reset_index()
bins = list(dict.fromkeys(rv.vaf_bin)); xb = np.arange(len(bins)); w = .26
for i, m in enumerate(["full", "label_model", "view_B_only"]):
    gg = r[r.method == m].set_index("vaf_bin").reindex(bins)
    a.bar(xb + (i - 1) * w, gg.k / gg.n, w * .92, color=C[CK[m]], label=NAME[m])
a.set_xticks(xb, [b.replace("(", "").replace("]", "").replace(", ", "–").replace("1.01", "1") for b in bins], fontsize=8)
a.set_xlabel("Observed VAF of spiked somatic variant"); a.set_ylabel("Recall"); a.set_ylim(0, 1.02)
lab(a, "D  Somatic recall by VAF (spike-ins)"); a.legend(fontsize=7.5, loc="upper right")
fig.tight_layout(); save(fig, "Fig2_agreement_vs_accuracy")

# ---------------- Figure 3: tumor fraction, labelling functions, conformal
tf = t("context/tumor_fraction_estimates.tsv"); tf = tf[tf["sample"].str.startswith("MIX")].copy()
tf["true"] = tf["sample"].str.extract(r"TF(\d+)").astype(float)[0] / 100
lf = t("labels/labeling_function_summary.tsv"); cc = t("benchmark/conformal_coverage.tsv")
fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
a = ax[0]; a.plot([0, 1], [0, 1], color="#bbb", lw=1)
a.plot(tf["true"], tf.tumor_fraction_used, "o", color=C["full"], ms=8)
for _, x in tf.iterrows(): a.annotate(f"{x.tumor_fraction_used:.2f}", (x["true"], x.tumor_fraction_used), xytext=(6, -10), textcoords="offset points", fontsize=8)
a.set_xlim(0, .9); a.set_ylim(0, .9); a.set_xlabel("True tumor fraction (SEQC2)"); a.set_ylabel("Estimated tumor fraction")
lab(a, "A  Tumor fraction from copy-number imbalance")
a.text(.05, .85, "r = 0.98, median |error| 0.05", transform=a.transAxes, fontsize=8)
a = ax[1]
lf = lf.copy(); lf["votes_for"] = lf.votes_for.fillna("never fires"); lf["cov"] = lf.coverage.clip(lower=1e-7)
cmap = {"artifact": "#7f7f7f", "germline": C["full"], "somatic": C["ctrl"], "CH_like": C["viewb"], "never fires": "#d0d0d0"}
lf = lf.sort_values("cov")
a.barh(lf.labeling_function.str.replace("lf_", ""), lf["cov"], color=[cmap[v] for v in lf.votes_for], height=.65)
a.set_xscale("log"); a.set_xlim(5e-8, 1.5); a.set_xlabel("Coverage (share of variants labelled, log)"); a.grid(axis="y", alpha=0)
from matplotlib.patches import Patch
a.legend(handles=[Patch(color=v, label=k) for k, v in cmap.items()], fontsize=7, loc="lower right"); lab(a, "B  Labelling functions")
a = ax[2]
g = cc[cc.calibration == 0].groupby(["truth_set", "purity"]).mean(numeric_only=True).reset_index()
for ts, mk, ls in (("seqc2", "o", "-"), ("spike", "s", "--")):
    q = g[g.truth_set == ts]
    a.plot(q.purity, q.coverage_germline, ls, marker=mk, color=C["full"], lw=2, label=f"germline, {ts.replace('seqc2', 'SEQC2').replace('spike', 'spike-ins')}")
    a.plot(q.purity, q.coverage_somatic, ls, marker=mk, color=C["ctrl"], lw=2, label=f"somatic, {ts.replace('seqc2', 'SEQC2').replace('spike', 'spike-ins')}")
a.axhline(.9, color="#191919", ls=":", lw=1); a.text(.82, .91, "target 0.90", fontsize=7.5, ha="right")
a.set_ylim(.4, 1.02); a.set_xlabel("Tumor fraction"); a.set_ylabel("Conformal coverage")
lab(a, "C  Conformal coverage on truth genomes"); a.legend(fontsize=7, loc="lower right")
fig.tight_layout(); save(fig, "Fig3_tumor_fraction_labels_conformal")

# ---------------- Figure 4: germline filter on Mutect2 tumor-only calls
txt = open(f"{B}/reports/benchmark_diagnostics_report.txt").read()
sec = txt.split("======== B. somatic call sets")[1]
rows = []
for l in sec.splitlines():
    m = re.match(r"\s*(seqc2|spike)\s+([\d.]+)\s+(.+?)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", l)
    if m: rows.append(dict(ts=m[1], tf=float(m[2]), set=m[3], P=float(m[5]), R=float(m[6]), F1=float(m[9])))
d = pd.DataFrame(rows); d.to_csv(f"{OUT}/filter_comparison.tsv", sep="\t", index=False)
S = {"Mutect2 TO": ("Mutect2 tumor-only", C["to"], "-", "o"),
     "Mutect2 TO - seen in cohort controls": ("TO − seen in 98 cohort controls", C["ctrl"], "-", "s"),
     "Mutect2 TO - ours germline": ("TO − OrigoVar germline label", C["full"], "-", "D"),
     "Mutect2 TN (paired reference)": ("Mutect2 tumor/normal (paired reference)", C["tn"], ":", "x")}
fig, ax = plt.subplots(2, 3, figsize=(12, 7.6))
for i, (ts, nm) in enumerate([("seqc2", "SEQC2 mixtures"), ("spike", "Spike-in genomes")]):
    for j, met in enumerate(["P", "R", "F1"]):
        a = ax[i, j]
        for k, (lbl, c, ls, mk) in S.items():
            q = d[(d.ts == ts) & (d.set == k)].sort_values("tf")
            a.plot(q.tf, q[met], color=c, ls=ls, marker=mk, lw=2, ms=6, label=lbl)
        a.set_ylim(0, 1.02); a.set_xticks(sorted(d[d.ts == ts].tf.unique())); a.set_xlabel("Tumor fraction")
        lab(a, f"{'ABCDEF'[i * 3 + j]}  {nm}: {dict(P='precision', R='recall', F1='F1')[met]}")
h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, fontsize=8.5)
fig.tight_layout(rect=(0, .05, 1, 1)); save(fig, "FigS2_germline_filter_all_tumor_fractions")

# ---------------- Figure 4: low tumor fraction - private germline variants and the germline filter
pv = t("benchmark/private_germline_summary.tsv")
G = [("seqc2", 0.1, "SEQC2\n10% tumor"), ("seqc2", 0.2, "SEQC2\n20% tumor"), ("spike", 0.3, "Spike-ins\n30% tumor")]
def pval(ts, tf, st, m, col):
    q = pv[(pv.truth_set == ts) & (np.isclose(pv.purity, tf)) & (pv.stratum == st) & (pv.method == m)]
    return float(q[col].iloc[0])
fig, ax = plt.subplots(2, 2, figsize=(11.5, 8.2))
xb = np.arange(len(G))
# A: private germline recall
a = ax[0, 0]
MA = [("full", "OrigoVar", C["full"]), ("label_model", "Label model (weak labels)", C["label_model"]),
      ("manuscript_rules_v2", "Previous rules (v2)", C["rules"]), ("controls_PoN", "Panel of normals (98 controls)", C["ctrl"]),
      ("gnomAD_or_controls", "gnomAD or controls", C["pop"])]
w = .16
for i, (m, nm, c) in enumerate(MA):
    v = [pval(ts, tf, "private", m, "germline_recall") for ts, tf, _ in G]
    a.bar(xb + (i - 2) * w, v, w * .9, color=c, label=nm)
    for x, y in zip(xb + (i - 2) * w, v):
        a.text(x, y + .015, f"{y:.2f}" if y > 0 else "0", ha="center", fontsize=7)
a.set_xticks(xb, [g[2] for g in G]); a.set_ylim(0, 1.08); a.set_ylabel("Recall of private germline variants")
a.legend(fontsize=7.5, loc="upper left", ncol=1); a.grid(axis="x", alpha=0)
lab(a, "A  Private germline variants (in no database, no control)")
# B: true somatic lost when used as a germline filter
a = ax[0, 1]
MB = [("full", "OrigoVar", C["full"]), ("controls_PoN", "Panel of normals (98 controls)", C["ctrl"]), ("gnomAD_or_controls", "gnomAD or controls", C["pop"])]
w = .25
for i, (m, nm, c) in enumerate(MB):
    v = [100 * pval(ts, tf, "all", m, "true_somatic_called_germline") / pval(ts, tf, "all", m, "n_true_somatic") for ts, tf, _ in G]
    a.bar(xb + (i - 1) * w, v, w * .9, color=c, label=nm)
    for x, y in zip(xb + (i - 1) * w, v):
        a.text(x, y + .15, f"{y:.1f}%", ha="center", fontsize=7.5)
a.set_xticks(xb, [g[2] for g in G]); a.set_ylim(0, 8.5); a.set_ylabel("True somatic variants removed (%)")
a.legend(fontsize=7.5, loc="upper right"); a.grid(axis="x", alpha=0)
lab(a, "B  Cost of germline filtering (lower is better)")
# C, D: Mutect2 tumor-only with filters
FS = [("Mutect2 TO", "Mutect2 tumor-only", C["to"]), ("Mutect2 TO - seen in cohort controls", "TO − panel of normals", C["ctrl"]),
      ("Mutect2 TO - ours germline", "TO − OrigoVar germline", C["full"]),
      ("Mutect2 TN (paired reference)", "Mutect2 tumor/normal (paired)", C["tn"])]
w = .2
for k, (met, nmm) in enumerate((("P", "precision"), ("F1", "F1"))):
    a = ax[1, k]
    for i, (key, nm, c) in enumerate(FS):
        v = [float(d[(d.ts == ts) & np.isclose(d.tf, tf) & (d.set == key)][met].iloc[0]) for ts, tf, _ in G]
        a.bar(xb + (i - 1.5) * w, v, w * .9, color=c, label=nm, hatch="//" if "TN" in key else None, edgecolor="white" if "TN" in key else None)
        for x, y in zip(xb + (i - 1.5) * w, v):
            a.text(x, y + .015, f"{y:.2f}", ha="center", fontsize=7)
    a.set_xticks(xb, [g[2] for g in G]); a.set_ylim(0, 1.1); a.set_ylabel(f"Somatic {nmm}"); a.grid(axis="x", alpha=0)
    lab(a, f"{'CD'[k]}  Mutect2 tumor-only calls after filtering: {nmm}")
h, l = ax[1, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, fontsize=8.5)
fig.tight_layout(rect=(0, .045, 1, 1)); save(fig, "Fig4_low_tumor_fraction")

# ---------------- Figure 5: cohort application and the unresolved layer
pc = t("cohort/predictions_per_case.tsv"); cp = t("cohort/class_profiles.tsv"); dv = t("cohort/discovery_by_set_and_vaf.tsv")
fig, ax = plt.subplots(1, 3, figsize=(12, 3.9))
a = ax[0]
med = pc[["n_germline", "n_somatic", "n_artifact", "n_discovery"]].median() / 1e6
names = ["Germline", "Somatic", "Artifact", "Unresolved"]; colsx = [C["full"], C["ctrl"], "#7f7f7f", C["viewb"]]
a.bar(names, med.values, color=colsx, width=.6)
for x, v in enumerate(med.values): a.text(x, v + .2, f"{v:.2f} M" if v >= .1 else f"{v * 1e3:.0f} k", ha="center", fontsize=8)
a.set_ylabel("Median calls per case (millions)"); a.grid(axis="x", alpha=0); lab(a, "A  Predicted classes, 23 cases")
a = ax[1]
mets = [("frac_population_af_ge_1pct", "Population\nAF ≥ 1%"), ("frac_seen_in_controls", "Seen in\ncontrols"), ("frac_difficult_or_segdup", "Difficult\nregion")]
xb = np.arange(len(mets)); w = .26
for i, (cls, c) in enumerate(zip(["germline", "somatic", "artifact"], [C["full"], C["ctrl"], "#7f7f7f"])):
    row = cp[cp.pred == cls].iloc[0]
    a.bar(xb + (i - 1) * w, [row[m] for m, _ in mets], w * .92, color=c, label=f"{cls} (Ti/Tv {row.ti_tv:.2f})")
a.set_xticks(xb, [n for _, n in mets]); a.set_ylim(0, 1.05); a.set_ylabel("Share of predicted class")
a.legend(fontsize=7.5, loc="upper left"); a.grid(axis="x", alpha=0); lab(a, "B  Profiles of predicted classes")
a = ax[2]
dv = dv.copy(); dv["set"] = dv["set"].map({"none": "neither class", "germline|somatic": "germline or somatic"})
bins = ["(0.1, 0.2]", "(0.2, 0.35]", "(0.35, 0.65]", "(0.65, 0.85]", "(0.85, 1.01]"]
xb = np.arange(len(bins))
bot = np.zeros(len(bins))
for sname, c in (("neither class", C["viewb"]), ("germline or somatic", C["ctrl"])):
    q = dv[dv["set"] == sname].set_index("vaf_bin").reindex(bins)["n"].fillna(0).values / 1e3
    a.bar(xb, q, .6, bottom=bot, color=c, label=f"set = {sname}"); bot += q
a.set_xticks(xb, ["0.1–0.2", "0.2–0.35", "0.35–0.65", "0.65–0.85", "0.85–1"], fontsize=8)
a.set_xlabel("VAF"); a.set_ylabel("Unresolved variants, QUAL ≥ 20 (thousands)"); a.legend(fontsize=7.5, loc="upper right")
a.grid(axis="x", alpha=0); lab(a, "C  Unresolved (discovery) layer by VAF")
fig.tight_layout(); save(fig, "FigS1_cohort_unresolved_layer")
print("ok")
