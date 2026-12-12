"""Benchmark on the truth sets.

Two views of accuracy, both with 95% bootstrap intervals over truth samples:
  A. classification of every FreeBayes call (germline / somatic / artifact) by every
     method that labels FreeBayes calls (our models, label model, the manuscript rules,
     a population-frequency heuristic, classical baselines);
  B. somatic detection: each method's somatic call set against all truth somatic
     variants, including conventional callers that make their own calls (Mutect2
     tumor-only and tumor/normal with the true matched normal; DeepSomatic / ClairS-TO
     when enabled). Precision ignores 'ambiguous' sites.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from . import conformal as CF
from .labels import rules_as_origin
from .train import CLASSES, label_probs, load
from .truth import label_calls
from .util import LOG, ext, mkdir, read_json, read_table, write_json

THREE = {"germline": 0, "somatic": 1, "CH_like": 1, "artifact": 2}
THREE_NAMES = ["germline", "somatic", "artifact"]
VAF_BINS = [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 1.01]


def to3(labels):
    return np.array([THREE.get(x, -1) for x in labels])


def prf(y, yhat, c):
    tp = int(((yhat == c) & (y == c)).sum()); fp = int(((yhat == c) & (y != c)).sum()); fn = int(((yhat != c) & (y == c)).sum())
    p = tp / (tp + fp) if tp + fp else np.nan
    r = tp / (tp + fn) if tp + fn else np.nan
    f = 2 * p * r / (p + r) if (p == p and r == r and p + r > 0) else np.nan
    return p, r, f, tp, fp, fn


def vcf_calls(path, chroms, pass_only=True):
    import gzip
    rows = []
    if not path or not Path(path).exists():
        return None
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            x = line.split("\t", 8)
            if x[0] not in chroms or (pass_only and x[6] not in ("PASS", ".")):
                continue
            for a in x[4].split(","):
                rows.append((x[0], int(x[1]), x[3], a))
    return pd.DataFrame(rows, columns=["chr", "pos", "ref", "alt"])


def truth_found(truth, calls, window=10):
    """Number of truth somatic variants detected: SNVs by exact position and allele,
    indels by any indel call within `window` bp."""
    from .truth import _near
    snv_calls = set(calls["chr"] + ":" + calls["pos"].astype(str) + ":" + calls["alt"])
    t_snv = truth[truth["type"] == "SNV"]
    n = int((t_snv["chr"] + ":" + t_snv["pos"].astype(str) + ":" + t_snv["alt"]).isin(snv_calls).sum())
    ind = calls[(calls["ref"].str.len() != 1) | (calls["alt"].str.len() != 1)]
    t_ind = truth[truth["type"] != "SNV"]
    if len(t_ind) and len(ind):
        n += int(_near(t_ind["chr"].to_numpy(), t_ind["pos"].to_numpy(np.int64), ind["chr"].to_numpy(),
                       ind["pos"].to_numpy(np.int64), window).sum())
    return n


def run(cfg, truth_sheet):
    outdir = Path(cfg["outdir"])
    res = mkdir(outdir / "results" / "benchmark")
    e = ext(cfg)
    chroms = set(cfg["reference"]["chromosomes"])
    ts = pd.read_csv(truth_sheet, sep="\t", dtype={"purity": float})
    specs = list(cfg["model"]["specs"])
    primary = cfg["model"]["primary"]
    alpha = cfg["model"]["conformal_alpha"]
    # ---- conformal calibration on the calibration control (all purities) -------------
    cal = ts[ts["calibration"] == 1]["sample_id"].tolist()
    Pc, yc = [], []
    for s in cal:
        pr = read_table(outdir / "predictions" / "truth" / primary / f"{s}{e}")
        tl = read_table(outdir / "truth" / "labels" / f"{s}{e}")
        y = CF.truth_two_class(tl["truth"].to_numpy())
        ok = y >= 0
        Pc.append(CF.two_class(pr.loc[ok, [f"p_{c}" for c in CLASSES]].to_numpy())); yc.append(y[ok])
    q, ncal = CF.fit(np.concatenate(Pc), np.concatenate(yc), alpha, 2)
    write_json({"alpha": alpha, "classes": ["germline", "somatic (incl. CH-like)"], "thresholds": q.tolist(),
                "n_calibration": ncal.tolist(), "calibration_samples": cal}, res / "conformal_thresholds.json")
    rows_a, rows_b, rows_vaf, rows_cov, rows_pr = [], [], [], [], []
    # SEQC2 truth is defined only inside its high-confidence regions: calls outside them are neither
    # true nor false positives (as for the per-call labels), for every method alike
    hc_bed = None
    if cfg.get("seqc2", {}).get("truth_bed") and Path(cfg["seqc2"]["truth_bed"]).exists():
        from .annot import Regions
        hc_bed = Regions(cfg["seqc2"]["truth_bed"], cfg["reference"]["chromosomes"])
    for t in ts.itertuples():
        s = t.sample_id
        tl = read_table(outdir / "truth" / "labels" / f"{s}{e}")
        feat = load(cfg, s, ["chr", "pos", "ref", "alt", "vaf", "qual", "ao", "dp", "gnomad_af", "control_seen_count",
                             "weak_origin_v2", "variant_type", "is_pediatric_leukemia_driver_gene", "is_CH_like_gene",
                             "is_germline_predisposition_gene", "clinvar_pathogenic", "near_sv_10kb",
                             "llr_germ_vs_som"])
        y3 = to3(tl["truth"].to_numpy())
        ev = y3 >= 0
        methods = {}
        probs = {}
        for sp in specs:
            f = outdir / "predictions" / "truth" / sp / f"{s}{e}"
            if f.exists():
                pr = read_table(f)
                P = pr[[f"p_{c}" for c in CLASSES]].to_numpy()
                methods[sp] = to3(pr["pred"].to_numpy())
                probs[sp] = P[:, 1] + P[:, 2]
                if sp == primary:
                    setlab, size = CF.label_sets(P, q)
                    mp = {"germline": 0, "somatic": 1, "artifact": 2}
                    methods[f"{sp}+conformal_resolved"] = np.array([mp.get(x, 3) for x in setlab])
                    S = CF.predict_sets(CF.two_class(P), q)
                    yy = CF.truth_two_class(tl["truth"].to_numpy())
                    cov = CF.coverage(S[yy >= 0], yy[yy >= 0], 2)
                    rows_cov.append({"sample_id": s, "truth_set": t.truth_set, "purity": t.purity,
                                     "calibration": t.calibration, "coverage_germline": cov[0], "coverage_somatic": cov[1],
                                     "fraction_resolved": float(np.isin(setlab[ev], ["germline", "somatic", "artifact"]).mean()),
                                     "fraction_unresolved_true_somatic": float((setlab[yy == 1] == "germline|somatic").mean())
                                     if (yy == 1).any() else np.nan})
        lm = label_probs(cfg, feat)
        okl = ~np.isnan(lm[:, 0])
        methods["label_model"] = np.where(okl, to3(np.array(CLASSES, dtype=object)[np.nan_to_num(lm).argmax(1)]), 3)
        probs["label_model"] = np.where(okl, np.nan_to_num(lm[:, 1] + lm[:, 2]), 0)
        rv = rules_as_origin(feat["weak_origin_v2"].astype(str).to_numpy())
        methods["manuscript_rules_v2"] = np.array([THREE.get(CLASSES[i], -1) if i >= 0 else 3 for i in rv])
        gaf = np.nan_to_num(feat["gnomad_af"].to_numpy(float))
        heur = (feat["qual"].to_numpy(float) >= cfg["rules"]["min_qual"]) & (feat["ao"].to_numpy(float) >= 3) \
            & (gaf < 0.001) & (feat["control_seen_count"].to_numpy(float) < 2)
        methods["population_filter"] = np.where(heur, 1, np.where(gaf >= 0.001, 0, 2))
        for m, yhat in methods.items():
            for c, cn in enumerate(THREE_NAMES):
                p, r, f, tp, fp, fn = prf(y3[ev], yhat[ev], c)
                rows_a.append({"sample_id": s, "truth_set": t.truth_set, "purity": t.purity, "method": m, "class": cn,
                               "precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn,
                               "calibration_sample": t.calibration})
            if m in probs:
                yb = (y3[ev] == 1).astype(int)
                if yb.sum() and (1 - yb).sum():
                    rows_pr.append({"sample_id": s, "truth_set": t.truth_set, "purity": t.purity, "method": m,
                                    "somatic_auprc": float(average_precision_score(yb, probs[m][ev])),
                                    "somatic_prevalence": float(yb.mean())})
            vb = pd.cut(feat["vaf"].to_numpy(float), VAF_BINS)
            for b in vb.categories:
                mm = ev & (vb == b) & (y3 == 1)
                if mm.sum():
                    rows_vaf.append({"sample_id": s, "truth_set": t.truth_set, "purity": t.purity, "method": m,
                                     "vaf_bin": str(b), "n_true_somatic": int(mm.sum()),
                                     "somatic_recall": float((yhat[mm] == 1).mean())})
        # ---- B: somatic detection against all truth somatic variants --------------
        truth_som = read_table(outdir / "truth" / "somatic" / f"{s}{e}")
        gconf = read_table(outdir / "truth" / "germline" / f"{t.normal_id}.conf{e}")
        gall = read_table(outdir / "truth" / "germline" / f"{t.normal_id}.all{e}")
        n_truth = len(truth_som)
        calls = {m: feat.loc[yhat == 1, ["chr", "pos", "ref", "alt"]] for m, yhat in methods.items()}
        calls["freebayes_any_call (ceiling)"] = feat[["chr", "pos", "ref", "alt"]]
        for caller in ("mutect2_to", "mutect2_tn", "deepsomatic_to", "clairs_to"):
            f = outdir / "comparators" / caller / f"{s}.vcf.gz"
            c = vcf_calls(f, chroms)
            if c is not None:
                calls[caller] = c
        for m, c in calls.items():
            if c is None or c.empty:
                continue
            lab, _ = label_calls(c.reset_index(drop=True), truth_som, gconf, gall,
                                 hc_bed if t.truth_set == "seqc2" else None)
            tp_calls = np.isin(lab, ["somatic", "CH_like"]).sum()
            fp_calls = np.isin(lab, ["germline", "artifact"]).sum()
            found = truth_found(truth_som, c)
            rows_b.append({"sample_id": s, "truth_set": t.truth_set, "purity": t.purity, "method": m,
                           "n_truth_somatic": n_truth, "found": found, "recall": found / max(n_truth, 1),
                           "somatic_calls_tp": int(tp_calls), "somatic_calls_fp": int(fp_calls),
                           "precision": tp_calls / max(tp_calls + fp_calls, 1),
                           "fp_germline": int((lab == "germline").sum()), "fp_artifact": int((lab == "artifact").sum()),
                           "calibration_sample": t.calibration})
        LOG.info("benchmark %s done", s)
    A = pd.DataFrame(rows_a); B = pd.DataFrame(rows_b)
    A.to_csv(res / "classification_by_sample.tsv", sep="\t", index=False)
    B.to_csv(res / "somatic_detection_by_sample.tsv", sep="\t", index=False)
    pd.DataFrame(rows_vaf).to_csv(res / "somatic_recall_by_vaf.tsv", sep="\t", index=False)
    pd.DataFrame(rows_cov).to_csv(res / "conformal_coverage.tsv", sep="\t", index=False)
    pd.DataFrame(rows_pr).to_csv(res / "somatic_auprc.tsv", sep="\t", index=False)
    # ---- summaries with bootstrap CIs over test truth samples ---------------------
    rng = np.random.default_rng(cfg["seed"])

    def boot(df, val_cols, group):
        out = []
        for key, g in df.groupby(group):
            rec = dict(zip(group, key if isinstance(key, tuple) else (key,)))
            samples = g["sample_id"].unique()
            for v in val_cols:
                agg = g.groupby("sample_id")[v].mean()
                bs = [agg.reindex(rng.choice(samples, len(samples))).mean() for _ in range(1000)]
                rec[v] = float(agg.mean()); rec[f"{v}_lo"] = float(np.nanpercentile(bs, 2.5))
                rec[f"{v}_hi"] = float(np.nanpercentile(bs, 97.5))
            rec["n_samples"] = len(samples)
            out.append(rec)
        return pd.DataFrame(out)
    At = A[A["calibration_sample"] == 0]
    boot(At, ["precision", "recall", "f1"], ["truth_set", "purity", "method", "class"]).to_csv(
        res / "classification_summary.tsv", sep="\t", index=False)
    Bt = B[B["calibration_sample"] == 0]
    boot(Bt, ["precision", "recall"], ["truth_set", "purity", "method"]).to_csv(
        res / "somatic_detection_summary.tsv", sep="\t", index=False)
    LOG.info("benchmark written to %s", res)
