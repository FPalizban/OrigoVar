"""results/results_summary.md + results/manuscript_numbers.json: every number the manuscript cites,
each labelled with what it measures (truth-set accuracy vs agreement with weak labels)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .util import LOG, write_json


def _r(p):
    p = Path(p)
    if not p.exists() or p.stat().st_size == 0:
        return None
    return json.loads(p.read_text()) if p.suffix == ".json" else pd.read_csv(p, sep="\t")


def _f(x, d=3):
    return "NA" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def run(cfg):
    o = Path(cfg["outdir"])
    r = o / "results"
    nums = {}
    L = ["# Results summary", "",
         "Sections 1-2 are accuracy against truth (spike-ins into held-out control genomes; SEQC2 mixtures). "
         "Section 3 is agreement with weak labels on held-out patients, which measures how well the labelling "
         "framework is reproduced, not biological accuracy.", ""]
    det = _r(r / "benchmark" / "somatic_detection_summary.tsv")
    if det is not None:
        L += ["## 1. Somatic detection on truth sets (test samples only; 95% bootstrap CI over samples)", "",
              "| truth set | purity | method | precision | recall |", "|---|---|---|---|---|"]
        for x in det.sort_values(["truth_set", "purity", "method"]).itertuples():
            L.append(f"| {x.truth_set} | {x.purity:g} | {x.method} | {_f(x.precision)} ({_f(x.precision_lo)}-{_f(x.precision_hi)}) "
                     f"| {_f(x.recall)} ({_f(x.recall_lo)}-{_f(x.recall_hi)}) |")
        nums["somatic_detection"] = det.to_dict(orient="records")
        L.append("")
    cls = _r(r / "benchmark" / "classification_summary.tsv")
    if cls is not None:
        L += ["## 2. Germline / somatic / artifact classification of FreeBayes calls (F1, test truth samples)", "",
              "| truth set | purity | method | germline F1 | somatic F1 | artifact F1 |", "|---|---|---|---|---|---|"]
        p = cls.pivot_table(index=["truth_set", "purity", "method"], columns="class", values="f1").reset_index()
        for x in p.itertuples():
            L.append(f"| {x.truth_set} | {x.purity:g} | {x.method} | {_f(getattr(x, 'germline', np.nan))} | "
                     f"{_f(getattr(x, 'somatic', np.nan))} | {_f(getattr(x, 'artifact', np.nan))} |")
        nums["classification"] = cls.to_dict(orient="records")
        L.append("")
    cov = _r(r / "benchmark" / "conformal_coverage.tsv")
    thr = _r(r / "benchmark" / "conformal_thresholds.json")
    if cov is not None:
        t = cov[cov["calibration"] == 0]
        cc = {c: float(t[f"coverage_{c}"].mean()) for c in ["germline", "somatic"] if f"coverage_{c}" in t}
        L += [f"Conformal prediction sets (alpha = {thr['alpha'] if thr else 'NA'}; calibrated on one held-out control): "
              f"mean class coverage on test truth samples {', '.join(f'{k} {_f(v)}' for k, v in cc.items())}; "
              f"resolved fraction {_f(float(t['fraction_resolved'].mean()))}; true somatic variants left unresolved "
              f"(germline|somatic) {_f(float(t['fraction_unresolved_true_somatic'].mean()))}.", ""]
        nums["conformal"] = {"coverage": cc, "fraction_resolved": float(t["fraction_resolved"].mean()), "thresholds": thr}
    cv = _r(r / "cohort" / "cv_metrics_summary.tsv")
    if cv is not None:
        L += ["## 3. Agreement with weak labels, held-out patients (mean +/- SD over folds)", "",
              "| model | vs label model (macro-F1) | vs manuscript rules (macro-F1) |", "|---|---|---|"]
        for spec, g in cv.groupby("spec"):
            a = g[g["reference"] == "vs_label_model"]
            b = g[g["reference"] == "vs_rules_v2"]
            fa = f"{_f(a['macro_f1_mean'].iat[0])} +/- {_f(a['macro_f1_std'].iat[0])}" if len(a) else "NA"
            fb = f"{_f(b['macro_f1_mean'].iat[0])} +/- {_f(b['macro_f1_std'].iat[0])}" if len(b) else "NA"
            L.append(f"| {spec} | {fa} | {fb} |")
        L += ["", "`view_B_only` never sees VAF, depth, population frequency, gene lists, ClinVar or SV proximity, "
              "which are the inputs of the labeling functions. Its agreement is learned from independent evidence.", ""]
        nums["cv"] = cv.to_dict(orient="records")
    lf = _r(o / "labels" / "labeling_function_summary.tsv")
    if lf is not None:
        L += ["## 4. Labeling functions (label model estimates, no truth used)", "",
              "| function | votes for | coverage | conflict rate | estimated precision |", "|---|---|---|---|---|"]
        for x in lf.itertuples():
            L.append(f"| {x.labeling_function} | {x.votes_for} | {_f(x.coverage)} | {_f(x.conflict_rate)} | {_f(x.estimated_precision)} |")
        L.append("")
        nums["labeling_functions"] = lf.to_dict(orient="records")
    ts = _r(Path(cfg["inputs"]["sheets_dir"]) / "truth.tsv")
    if ts is not None:
        rows = []
        for x in ts.itertuples():
            j = o / "context" / f"{x.sample_id}.context.json"
            if j.exists():
                c = json.loads(j.read_text())
                rows.append({"sample_id": x.sample_id, "true": x.purity, "estimated": c.get("tumor_fraction_used"),
                             "method": c.get("tumor_fraction_method")})
        if rows:
            d = pd.DataFrame(rows)
            d["estimated"] = pd.to_numeric(d["estimated"], errors="coerce")
            ok = d["estimated"].notna()
            err = (d.loc[ok, "estimated"] - d.loc[ok, "true"]).abs()
            L += [f"Tumour-fraction estimate on truth samples: identifiable (copy-number evidence) in {int(ok.sum())} "
                  f"of {len(d)}; median absolute error where identifiable "
                  f"{_f(float(err.median()) if len(err) else float('nan'), 2)}.", ""]
            nums["tumor_fraction_truth"] = rows
    co = _r(r / "cohort" / "cohort_overview.json")
    prof = _r(r / "cohort" / "class_profiles.tsv")
    if co is not None:
        L += ["## 5. Leukemia cohort (held-out predictions)", "",
              f"- Cases: {co['n_cases']}; calls: {co['total_calls']:,}",
              f"- Recurrent somatic alleles (>= 2 cases): {co['n_recurrent_somatic_alleles']}",
              f"- Unresolved (discovery) variants with QUAL >= 20: {co['n_discovery_candidates_qual']:,}", ""]
        nums["cohort"] = co
    if prof is not None:
        L += ["| predicted class | population DB | population AF >= 1% | seen in controls | Ti/Tv | resolved |",
              "|---|---|---|---|---|---|"]
        for x in prof.itertuples():
            L.append(f"| {x.pred} | {_f(x.frac_in_population_db, 2)} | {_f(x.frac_population_af_ge_1pct, 2)} | "
                     f"{_f(x.frac_seen_in_controls, 2)} | {_f(x.ti_tv, 2)} | {_f(x.frac_resolved, 2)} |")
        L.append("")
    cl = _r(r / "clinical" / "per_case_clinical_summary.tsv")
    if cl is not None:
        L += ["## 6. Clinical layers (per case)", ""]
        for c in ("n_driver_gene_hits", "n_civic_exact", "n_germline_plp_cpg", "n_ch_like", "pgx_unreliable"):
            if c in cl:
                L.append(f"- {c}: cases with >= 1: {int((pd.to_numeric(cl[c], errors='coerce').fillna(0) > 0).sum())} / {len(cl)}")
        L.append("")
        nums["clinical_per_case"] = cl.to_dict(orient="records")
    (r / "results_summary.md").write_text("\n".join(L) + "\n")
    write_json(nums, r / "manuscript_numbers.json")
    LOG.info("report written")
