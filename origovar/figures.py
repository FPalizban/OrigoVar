"""Publication figures (PDF + 300 dpi PNG). Each method keeps one colour across all panels;
series are also separated by marker or position so identity never depends on colour alone."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .util import LOG, mkdir, read_json  # noqa: E402

PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948", "#8a8985"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MARK = ["o", "s", "^", "D", "v", "P", "X", "*", "h"]
plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "xtick.labelsize": 10.5,
                     "ytick.labelsize": 10.5, "legend.fontsize": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": MUTED, "pdf.fonttype": 42})
METHOD_ORDER = ["full", "full+conformal_resolved", "view_B_only", "no_context", "no_recon", "hgb_full",
                "logistic_full", "hgb_view_B", "label_model", "manuscript_rules_v2", "population_filter",
                "mutect2_to", "mutect2_tn", "deepsomatic_to", "clairs_to", "freebayes_any_call (ceiling)"]
NICE = {"full": "Proposed (full)", "full+conformal_resolved": "Proposed, resolved only",
        "view_B_only": "Proposed, view B only", "no_context": "No sample context", "no_recon": "No denoising",
        "hgb_full": "Gradient boosting", "logistic_full": "Logistic regression", "hgb_view_B": "GBT, view B only",
        "label_model": "Label model", "manuscript_rules_v2": "Rules (manuscript)", "population_filter": "Population filter",
        "mutect2_to": "Mutect2 tumor-only", "mutect2_tn": "Mutect2 tumor/normal", "deepsomatic_to": "DeepSomatic TO",
        "clairs_to": "ClairS-TO", "freebayes_any_call (ceiling)": "FreeBayes call (ceiling)"}
COL = {m: PAL[i % len(PAL)] for i, m in enumerate(["full", "mutect2_tn", "mutect2_to", "population_filter",
                                                   "label_model", "view_B_only", "hgb_full", "manuscript_rules_v2",
                                                   "freebayes_any_call (ceiling)"])}


def _c(m):
    return COL.get(m, "#8a8985")


def _t(ax, s):
    ax.set_title(s, loc="left", fontweight="bold")


def _save(fig, out, name):
    for e, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(out / f"{name}.{e}", bbox_inches="tight", **kw)
    plt.close(fig)
    LOG.info("figure %s", name)


def _read(p):
    p = Path(p)
    return pd.read_csv(p, sep="\t") if p.exists() and p.stat().st_size > 0 else None


def fig_benchmark(cfg, res, out):
    det = _read(res / "benchmark" / "somatic_detection_summary.tsv")
    vafr = _read(res / "benchmark" / "somatic_recall_by_vaf.tsv")
    cls = _read(res / "benchmark" / "classification_summary.tsv")
    if det is None:
        return
    show = ["full", "full+conformal_resolved", "mutect2_to", "mutect2_tn", "population_filter", "label_model",
            "deepsomatic_to", "clairs_to"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), constrained_layout=True)
    for k, (metric, ax) in enumerate((("precision", axes[0, 0]), ("recall", axes[0, 1]))):
        d = det[det["truth_set"] == "spike"]
        for i, m in enumerate([m for m in show if m in set(d["method"])]):
            g = d[d["method"] == m].sort_values("purity")
            ax.errorbar(g["purity"] + (i - 3) * 0.006, g[metric], yerr=[g[metric] - g[f"{metric}_lo"], g[f"{metric}_hi"] - g[metric]],
                        fmt=MARK[i % len(MARK)] + "-", color=_c(m), label=NICE.get(m, m), capsize=3, ms=6, lw=1.6)
        ax.set_xlabel("Leukemic cell fraction (spike-in purity)")
        ax.set_ylabel(f"Somatic {metric}")
        ax.set_ylim(0, 1.02)
        ax.grid(color=GRID)
        _t(ax, f"{'AB'[k]}  Somatic {metric}, spike-in truth (held-out controls)")
    axes[0, 1].legend(frameon=False, loc="lower left", fontsize=9)
    ax = axes[1, 0]
    if vafr is not None:
        d = vafr[(vafr["truth_set"] == "spike")]
        for i, m in enumerate([m for m in ["full", "mutect2_to", "mutect2_tn", "population_filter", "label_model"]
                               if m in set(d["method"])]):
            g = d[d["method"] == m].groupby("vaf_bin", sort=False).apply(
                lambda x: np.average(x["somatic_recall"], weights=x["n_true_somatic"])).reset_index(name="r")
            ax.plot(range(len(g)), g["r"], MARK[i] + "-", color=_c(m), label=NICE.get(m, m), ms=6)
            ax.set_xticks(range(len(g)), g["vaf_bin"], rotation=25)
        ax.set_xlabel("Observed VAF bin")
        ax.set_ylabel("Somatic recall among called variants")
        ax.set_ylim(0, 1.02)
        ax.grid(color=GRID)
        ax.legend(frameon=False, fontsize=9)
    _t(ax, "C  Recall by VAF: the germline-like range is the hard part")
    ax = axes[1, 1]
    s2 = det[det["truth_set"] == "seqc2"]
    if len(s2):
        for i, m in enumerate([m for m in show if m in set(s2["method"])]):
            g = s2[s2["method"] == m].sort_values("purity")
            f1 = 2 * g["precision"] * g["recall"] / (g["precision"] + g["recall"]).replace(0, np.nan)
            ax.plot(g["purity"], f1, MARK[i % len(MARK)] + "-", color=_c(m), label=NICE.get(m, m), ms=6)
        ax.set_xlabel("Tumour fraction (SEQC2 HCC1395 in HCC1395BL)")
        ax.set_ylabel("Somatic F1")
        ax.set_ylim(0, 1.02)
        ax.grid(color=GRID)
        ax.legend(frameon=False, fontsize=9)
        _t(ax, "D  External truth: SEQC2 mixtures")
    elif cls is not None:
        d = cls[(cls["class"] == "germline")]
        _t(ax, "D  Germline F1 by method")
        g = d.groupby("method")["f1"].mean().reindex([m for m in METHOD_ORDER if m in set(d["method"])])
        ax.barh(range(len(g)), g.values, color=[_c(m) for m in g.index])
        ax.set_yticks(range(len(g)), [NICE.get(m, m) for m in g.index])
        ax.set_xlim(0, 1)
    _save(fig, out, "Fig2_truth_benchmark")


def fig_weak(cfg, res, outdir, out):
    lf = _read(Path(outdir) / "labels" / "labeling_function_summary.tsv")
    cv = _read(res / "cohort" / "cv_metrics_summary.tsv")
    cov = _read(res / "benchmark" / "conformal_coverage.tsv")
    ts = _read(Path(cfg["inputs"]["sheets_dir"]) / "truth.tsv")
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), constrained_layout=True)
    ax = axes[0, 0]
    if lf is not None:
        lf = lf.sort_values("coverage")
        y = np.arange(len(lf))
        ax.barh(y - 0.2, lf["coverage"], 0.38, color=PAL[0], label="coverage (share of variants voted)")
        ax.barh(y + 0.2, lf["estimated_precision"], 0.38, color=PAL[1], label="estimated precision (label model)")
        ax.set_yticks(y, [f"{a.replace('lf_', '')} -> {b if isinstance(b, str) else 'never fired'}"
                          for a, b in zip(lf["labeling_function"], lf["votes_for"])], fontsize=9)
        ax.set_xlim(0, 1)
        ax.legend(frameon=False, loc="lower right", fontsize=9)
    _t(ax, "A  Labeling functions, estimated without truth")
    ax = axes[0, 1]
    if cv is not None:
        d = cv[cv["reference"] == "vs_label_model"].set_index("spec")
        order = [m for m in ["full", "no_recon", "no_context", "view_B_only", "hgb_full", "hgb_view_B", "logistic_full"] if m in d.index]
        ax.barh(range(len(order)), d.loc[order, "macro_f1_mean"], xerr=d.loc[order, "macro_f1_std"],
                color=[_c(m) for m in order], capsize=3)
        ax.set_yticks(range(len(order)), [NICE.get(m, m) for m in order])
        ax.set_xlim(0, 1)
        ax.set_xlabel("Macro-F1 vs label-model labels (held-out patients)")
    _t(ax, "B  Agreement with weak labels; view B never sees rule inputs")
    ax = axes[1, 0]
    if ts is not None:
        rows = []
        for r in ts.itertuples():
            j = Path(outdir) / "context" / f"{r.sample_id}.context.json"
            if j.exists():
                c = read_json(j)
                rows.append((r.truth_set, r.purity, c.get("tumor_fraction_used"), c.get("tumor_fraction_method", "")))
        if rows:
            d = pd.DataFrame(rows, columns=["set", "true", "est", "method"])
            d["est"] = pd.to_numeric(d["est"], errors="coerce")
            d = d[d["est"].notna()]                      # not identifiable (no copy-number evidence): not plotted
            for i, (k, g) in enumerate(d.groupby("set")):
                ax.scatter(g["true"], g["est"], marker=MARK[i], s=60, color=PAL[i], label=k)
            ax.plot([0, 1], [0, 1], "--", color="#8a8985")
            ax.set_xlabel("True tumour fraction")
            ax.set_ylabel("Estimated tumour fraction")
            ax.legend(frameon=False)
            ax.grid(color=GRID)
    _t(ax, "C  Tumour-fraction estimate on truth samples")
    ax = axes[1, 1]
    if cov is not None:
        d = cov[cov["calibration"] == 0]
        cls = [c for c in ["germline", "somatic"] if f"coverage_{c}" in d]
        x = np.arange(len(cls))
        vals = [d[f"coverage_{c}"].mean() for c in cls]
        lo = [d[f"coverage_{c}"].min() for c in cls]
        hi = [d[f"coverage_{c}"].max() for c in cls]
        ax.bar(x, vals, color=PAL[2], yerr=[np.array(vals) - lo, np.array(hi) - vals], capsize=4)
        ax.axhline(1 - cfg["model"]["conformal_alpha"], color=INK, ls="--", lw=1)
        ax.set_xticks(x, cls)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Coverage on test truth samples (mean, range)")
    _t(ax, "D  Conformal sets keep their coverage guarantee")
    _save(fig, out, "Fig3_weak_supervision_calibration")


def fig_cohort(cfg, res, out):
    pc = _read(res / "cohort" / "predictions_per_case.tsv")
    prof = _read(res / "cohort" / "class_profiles.tsv")
    dis = _read(res / "cohort" / "discovery_by_set_and_vaf.tsv")
    if pc is None:
        return
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.5), constrained_layout=True)
    ax = axes[0]
    cls = ["germline", "somatic", "CH_like", "artifact"]
    pcs = pc.sort_values("n_somatic")
    for i, c in enumerate(cls):
        ax.scatter(pcs[f"n_{c}"], range(len(pcs)), marker=MARK[i], color=PAL[i], label=c, s=36)
    ax.set_xscale("log")
    ax.set_yticks(range(len(pcs)), [f"case {i + 1}" for i in range(len(pcs))], fontsize=8)
    ax.set_xlabel("Variants per case (held-out predictions)")
    ax.legend(frameon=False, fontsize=9)
    _t(ax, "A  Deconvolution of each patient's sample")
    ax = axes[1]
    if prof is not None:
        cols = [("frac_in_population_db", "in population DB"), ("frac_population_af_ge_1pct", "population AF >= 1%"),
                ("frac_seen_in_controls", "seen in controls"), ("frac_difficult_or_segdup", "difficult/segdup"),
                ("frac_resolved", "resolved (single-class set)")]
        mat = prof.set_index("pred")[[c for c, _ in cols]]
        im = ax.imshow(mat.to_numpy(float), cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(cols)), [b for _, b in cols], rotation=30, ha="right")
        ax.set_yticks(range(len(mat)), mat.index)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat.iat[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9, color="white" if v > 0.6 else INK)
        fig.colorbar(im, ax=ax, shrink=0.8)
        for i, r in enumerate(prof.itertuples()):
            ax.text(len(cols) - 0.4, i, f"Ti/Tv {r.ti_tv:.2f}", va="center", fontsize=9, color=MUTED)
    _t(ax, "B  Orthogonal evidence by predicted class")
    ax = axes[2]
    if dis is not None and len(dis):
        piv = dis.pivot_table(index="vaf_bin", columns="set", values="n", aggfunc="sum", fill_value=0)
        top = piv.sum().sort_values(ascending=False).index[:5]
        x = np.arange(len(piv))
        w = 0.8 / len(top)
        for i, c in enumerate(top):
            ax.bar(x - 0.4 + w / 2 + i * w, piv[c], w, color=PAL[(i + 3) % len(PAL)], label=c or "empty set")
        ax.set_xticks(x, piv.index, rotation=25)
        ax.set_yscale("log")
        ax.set_ylabel("Unresolved variants (QUAL >= 20)")
        ax.legend(frameon=False, fontsize=9, title="prediction set")
    _t(ax, "C  Discovery layer: what stays unresolved")
    _save(fig, out, "Fig4_cohort_deconvolution")


def fig_clinical(cfg, res, out):
    pc = _read(res / "clinical" / "per_case_clinical_summary.tsv")
    if pc is None:
        return
    cols = [c for c in ["n_driver_gene_hits", "n_civic_exact", "n_germline_plp_cpg", "n_ch_like", "pgx_unreliable",
                        "tumor_fraction_estimate"] if c in pc]
    lab = {"n_driver_gene_hits": "somatic driver-gene\ncoding hits", "n_civic_exact": "CIViC exact\nmatches",
           "n_germline_plp_cpg": "germline P/LP\n(predisposition)", "n_ch_like": "CH-like calls",
           "pgx_unreliable": "PGx calls in\nimbalanced segments", "tumor_fraction_estimate": "estimated\ntumour fraction"}
    M = pc[cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(float)
    fig, ax = plt.subplots(figsize=(2.2 * len(cols) + 3, 0.38 * len(pc) + 2), constrained_layout=True)
    Mn = M / np.maximum(M.max(0), 1e-9)
    ax.imshow(Mn, cmap="Blues", aspect="auto", vmin=0, vmax=1)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, f"{v:.2f}" if cols[j] == "tumor_fraction_estimate" else f"{int(v)}", ha="center",
                    va="center", fontsize=9, color="white" if Mn[i, j] > 0.6 else INK)
    ax.set_xticks(range(len(cols)), [lab[c] for c in cols])
    ax.set_yticks(range(len(pc)), [f"case {i + 1}" for i in range(len(pc))], fontsize=8)
    ax.xaxis.tick_top()
    _t(ax, "One sample, four clinical questions")
    _save(fig, out, "Fig5_clinical_layers")


def run(cfg):
    outdir = Path(cfg["outdir"])
    res = outdir / "results"
    out = mkdir(res / "figures")
    for f, args in ((fig_benchmark, (cfg, res, out)), (fig_weak, (cfg, res, outdir, out)),
                    (fig_cohort, (cfg, res, out)), (fig_clinical, (cfg, res, out))):
        try:
            f(*args)
        except Exception as e:  # one missing table must not block the rest
            LOG.warning("figure %s failed: %s", f.__name__, e)
    (out / "DONE").write_text("ok\n")
