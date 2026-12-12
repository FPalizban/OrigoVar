"""Cohort analyses on held-out (out-of-fold) predictions of the leukemia cases.

cohort-predictions  OOF probabilities of the primary model + conformal prediction sets
                    (thresholds calibrated on the spike-in calibration control)
summary             CV agreement tables, prediction landscape, orthogonal evidence
                    (population AF, recurrence, Ti/Tv, region classes), discovery layer,
                    external catalog concordance
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import conformal as CF
from .concordance import run as concordance_run
from .train import CLASSES, load
from .util import LOG, ext, mkdir, read_json, read_table, write_json, write_table

TS = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}


def cohort_predictions(cfg, cases):
    out = Path(cfg["outdir"])
    e = ext(cfg)
    q = np.array(read_json(out / "results" / "benchmark" / "conformal_thresholds.json")["thresholds"])
    for s in cases:
        pr = read_table(out / "predictions" / "oof" / cfg["model"]["primary"] / f"{s}{e}")
        P = pr[[f"p_{c}" for c in CLASSES]].to_numpy()
        pr["set"], pr["set_size"] = CF.label_sets(P, q)
        write_table(pr, out / "predictions" / "cohort" / f"{s}{e}")
    LOG.info("cohort predictions with conformal sets: %d cases", len(cases))


def cv_summary(cfg):
    out = Path(cfg["outdir"])
    rows = []
    for spec in cfg["model"]["specs"]:
        for f in sorted((out / "models" / "cv" / spec).glob("fold*/metrics.json")):
            m = read_json(f)
            for ref in ("vs_label_model", "vs_rules_v2"):
                h = m[ref]
                rec = {"spec": spec, "fold": m["fold"], "reference": ref, "macro_f1": h.get("macro_f1"),
                       "balanced_accuracy": h.get("balanced_accuracy"), "ece": h.get("ece_top_label"),
                       "n": h.get("n")}
                for c, d in h.get("per_class", {}).items():
                    rec[f"f1_{c}"] = d.get("f1")
                rows.append(rec)
    df = pd.DataFrame(rows)
    res = mkdir(out / "results" / "cohort")
    df.to_csv(res / "cv_metrics_by_fold.tsv", sep="\t", index=False)
    if len(df):
        num = [c for c in df.columns if c not in ("spec", "fold", "reference")]
        g = df.groupby(["spec", "reference"])[num].agg(["mean", "std"])
        g.columns = [f"{a}_{b}" for a, b in g.columns]
        g.reset_index().to_csv(res / "cv_metrics_summary.tsv", sep="\t", index=False)


def summary(cfg, cases):
    out = Path(cfg["outdir"])
    e = ext(cfg)
    res = mkdir(out / "results" / "cohort")
    cv_summary(cfg)
    rec = {}
    per_case, prof_rows, disc = [], [], []
    keep = []
    for s in cases:
        pr = read_table(out / "predictions" / "cohort" / f"{s}{e}")
        f = load(cfg, s, ["vaf", "dp", "gene", "gnomad_af", "control_seen_count", "in_difficult", "in_segdup",
                          "in_blacklist", "variant_type", "qual", "near_sv_10kb"])
        d = pd.concat([pr.reset_index(drop=True), f.reset_index(drop=True)], axis=1)
        d["sample_id"] = s
        d["key"] = d["chr"] + ":" + d["pos"].astype(str) + ":" + d["ref"] + ":" + d["alt"]
        cnt = d["pred"].value_counts()
        per_case.append({"sample_id": s, "n_calls": len(d), **{f"n_{c}": int(cnt.get(c, 0)) for c in CLASSES},
                         "n_resolved": int((d["set_size"] == 1).sum()), "n_discovery": int((d["set_size"] != 1).sum())})
        q = d[(d["qual"] >= cfg["rules"]["min_qual"])]
        keep.append(q[q["pred"].isin(["somatic", "CH_like"]) | (q["set_size"] != 1)][
            ["sample_id", "key", "chr", "pos", "ref", "alt", "pred", "set", "set_size", "vaf", "dp", "gene",
             "gnomad_af", "control_seen_count", "in_difficult", "in_segdup", "in_blacklist", "near_sv_10kb"]
            + [f"p_{c}" for c in CLASSES]])
        sub = d.sample(min(len(d), 400000), random_state=0)
        prof_rows.append(sub[["sample_id", "key", "pred", "set_size", "vaf", "gnomad_af", "control_seen_count",
                              "in_difficult", "in_segdup", "ref", "alt", "variant_type"]])
    pc = pd.DataFrame(per_case)
    pc.to_csv(res / "predictions_per_case.tsv", sep="\t", index=False)
    K = pd.concat(keep, ignore_index=True)
    rc = K[K["pred"] == "somatic"].groupby("key")["sample_id"].nunique()
    K["n_cases_somatic_same_allele"] = K["key"].map(rc).fillna(0).astype(int)
    prof = pd.concat(prof_rows, ignore_index=True)
    rows = []
    for c in CLASSES:
        g = prof[prof["pred"] == c]
        if g.empty:
            continue
        snv = g[g["variant_type"] == "SNV"]
        ts = np.array([(a, b) in TS for a, b in zip(snv["ref"], snv["alt"])])
        rows.append({"pred": c, "n_sampled": len(g), "median_vaf": g["vaf"].median(),
                     "frac_in_population_db": float((g["gnomad_af"].fillna(0) > 0).mean()),
                     "frac_population_af_ge_1pct": float((g["gnomad_af"].fillna(0) >= 0.01).mean()),
                     "frac_seen_in_controls": float((g["control_seen_count"] > 0).mean()),
                     "frac_difficult_or_segdup": float(((g["in_difficult"] > 0) | (g["in_segdup"] > 0)).mean()),
                     "ti_tv": float(ts.sum() / max((~ts).sum(), 1)), "frac_resolved": float((g["set_size"] == 1).mean())})
    pd.DataFrame(rows).to_csv(res / "class_profiles.tsv", sep="\t", index=False)
    # discovery layer: unresolved sets, ranked by interpretable evidence
    D = K[K["set_size"] != 1].copy()
    clean = (D["in_difficult"] == 0) & (D["in_segdup"] == 0) & (D["in_blacklist"] == 0)
    D["clean_region"] = clean.astype(int)
    D["score"] = (0.35 * D["p_somatic"].fillna(0) + 0.15 * D["p_CH_like"].fillna(0) + 0.2 * clean
                  + 0.15 * (D["control_seen_count"] == 0) + 0.15 * (D["gnomad_af"].fillna(0) == 0))
    D.sort_values("score", ascending=False).head(cfg["discovery"]["top_n_variants"]).to_csv(
        res / "discovery_top_variants.tsv", sep="\t", index=False)
    D["vaf_bin"] = pd.cut(D["vaf"], [0, 0.05, 0.1, 0.2, 0.35, 0.65, 0.85, 1.01]).astype(str)
    D.groupby(["set", "vaf_bin"]).size().rename("n").reset_index().to_csv(res / "discovery_by_set_and_vaf.tsv", sep="\t", index=False)

    def gene_rank(x, tag):
        x = x[x["gene"].astype(str) != ""]
        g = x.groupby("gene").agg(n_variants=("pos", "size"), n_cases=("sample_id", "nunique"),
                                  max_score=("score", "max"), frac_clean=("clean_region", "mean")).reset_index()
        g = g.sort_values(["n_cases", "max_score"], ascending=False)
        g[f"rank_{tag}"] = np.arange(1, len(g) + 1)
        return g
    ga, gc = gene_rank(D, "all"), gene_rank(D[D["clean_region"] == 1], "clean")
    ga.merge(gc[["gene", "rank_clean"]], on="gene", how="left").to_csv(res / "discovery_gene_ranking.tsv", sep="\t", index=False)
    # resolved somatic genes for concordance
    R = K[(K["set_size"] == 1) & K["pred"].isin(["somatic", "CH_like"]) & (K["gene"].astype(str) != "")]
    gt = R.groupby(["gene", "pred"])["sample_id"].nunique().rename("n_samples").reset_index().rename(columns={"pred": "pred_origin"})
    gt.to_csv(res / "gene_by_predicted_origin.tsv", sep="\t", index=False)
    try:
        concordance_run(cfg, gt)
    except Exception as ex:  # concordance must not block the rest
        LOG.warning("concordance failed: %s", ex)
    write_json({"n_cases": len(cases), "total_calls": int(pc["n_calls"].sum()),
                "median_per_case": pc.drop(columns="sample_id").median().to_dict(),
                "n_discovery_candidates_qual": int(len(D)), "n_recurrent_somatic_alleles": int((rc >= 2).sum())},
               res / "cohort_overview.json")
    LOG.info("cohort summary written")
