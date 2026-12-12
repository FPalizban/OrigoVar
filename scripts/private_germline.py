"""Where does the model help? Germline accuracy split by how rare the variant is.

Most germline variants are common and easy to classify. The hard ones are rare or private germline
variants that no population database or panel of normals contains; in tumor-only data these become false
somatic calls. This script scores every method on the truth genomes, separately for each stratum:

  common            gnomAD AF >= 1%
  rare              0 < gnomAD AF < 1%
  in controls only  absent from gnomAD, seen in >= 1 of the background controls
  private           absent from gnomAD and from every control
  private, easy     private and outside segmental duplications, blacklist and GIAB difficult regions

Methods: every trained model variant, the label model, the earlier rules (v2), the population filter, and
two simple filters a reviewer would ask for:
  controls_PoN        germline = seen in any background control (a cohort panel of normals)
  gnomAD_or_controls  germline = gnomAD AF >= 0.001 or seen in any control
For the main model against each baseline, the difference in germline F1 is given with a 95% bootstrap
interval over chromosomes (1,000 resamples), for every truth genome.

Reads only finished outputs (features, predictions, truth labels); writes two tables and prints a report.
Only counts and rates are printed. Runtime: minutes per genome.

usage: python scripts/private_germline.py [config.yaml]
"""
from __future__ import annotations

import os
import sys
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from origovar.benchmark import THREE, to3  # noqa: E402
from origovar.labels import rules_as_origin  # noqa: E402
from origovar.train import CLASSES, label_probs, load  # noqa: E402
from origovar.util import ext, load_config, read_table  # noqa: E402

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "config/config.yaml")
O = Path(cfg["outdir"]); E = ext(cfg)
T = pd.read_csv(Path(cfg["inputs"]["sheets_dir"]) / "truth.tsv", sep="\t", dtype={"purity": float})
T = T[T["calibration"] == 0]
SPECS = list(cfg["model"]["specs"]); PRIMARY = cfg["model"]["primary"]
BASELINES = ["label_model", "hgb_full", "logistic_full", "no_context", "no_recon", "view_B_only",
             "manuscript_rules_v2", "population_filter", "controls_PoN", "gnomAD_or_controls"]
COLS = ["chr", "pos", "ref", "alt", "vaf", "qual", "ao", "dp", "gnomad_af", "control_seen_count",
        "weak_origin_v2", "variant_type", "is_pediatric_leukemia_driver_gene", "is_CH_like_gene",
        "is_germline_predisposition_gene", "clinvar_pathogenic", "near_sv_10kb", "llr_germ_vs_som",
        "in_segdup", "in_blacklist", "in_difficult"]
NBOOT = 1000


def counts(y, yhat, chrom_idx, n_chrom):
    """Per-chromosome germline tp, fp, fn (class 0 = germline)."""
    tp = np.bincount(chrom_idx[(yhat == 0) & (y == 0)], minlength=n_chrom)
    fp = np.bincount(chrom_idx[(yhat == 0) & (y != 0)], minlength=n_chrom)
    fn = np.bincount(chrom_idx[(yhat != 0) & (y == 0)], minlength=n_chrom)
    return np.stack([tp, fp, fn])


def f1(c):
    """c: (3, n_chrom) or (3, n_boot, n_chrom) array of tp, fp, fn."""
    tp, fp, fn = c[0].sum(-1), c[1].sum(-1), c[2].sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), np.nan)


def one(t):
    t = SimpleNamespace(**t)
    s = t.sample_id
    tl = read_table(O / "truth" / "labels" / f"{s}{E}")
    feat = load(cfg, s, COLS)
    y = to3(tl["truth"].to_numpy())
    methods = {}
    for sp in SPECS:
        f = O / "predictions" / "truth" / sp / f"{s}{E}"
        if f.exists():
            methods[sp] = to3(read_table(f, columns=["pred"])["pred"].to_numpy())
    lm = label_probs(cfg, feat); ok = ~np.isnan(lm[:, 0])
    methods["label_model"] = np.where(ok, to3(np.array(CLASSES, dtype=object)[np.nan_to_num(lm).argmax(1)]), 3)
    rv = rules_as_origin(feat["weak_origin_v2"].astype(str).to_numpy())
    methods["manuscript_rules_v2"] = np.array([THREE.get(CLASSES[i], -1) if i >= 0 else 3 for i in rv])
    gaf = np.nan_to_num(feat["gnomad_af"].to_numpy(float)); ctl = np.nan_to_num(feat["control_seen_count"].to_numpy(float))
    heur = (feat["qual"].to_numpy(float) >= cfg["rules"]["min_qual"]) & (feat["ao"].to_numpy(float) >= 3) & (gaf < 0.001) & (ctl < 2)
    methods["population_filter"] = np.where(heur, 1, np.where(gaf >= 0.001, 0, 2))
    methods["controls_PoN"] = np.where(ctl >= 1, 0, 1)
    methods["gnomAD_or_controls"] = np.where((gaf >= 0.001) | (ctl >= 1), 0, 1)
    hard = np.zeros(len(feat), bool)
    for c in ("in_segdup", "in_blacklist", "in_difficult"):
        hard |= np.nan_to_num(feat[c].to_numpy(float)) > 0
    strata = {"all": np.ones(len(feat), bool), "common (gnomAD AF >= 1%)": gaf >= 0.01,
              "rare (0 < gnomAD AF < 1%)": (gaf > 0) & (gaf < 0.01), "in controls only": (gaf == 0) & (ctl >= 1),
              "private": (gaf == 0) & (ctl == 0), "private, easy regions": (gaf == 0) & (ctl == 0) & ~hard}
    ev = y >= 0
    chroms = feat["chr"].astype(str).to_numpy()
    uc, cidx = np.unique(chroms, return_inverse=True)
    rng = np.random.default_rng(cfg["seed"])
    boot_idx = rng.integers(0, len(uc), size=(NBOOT, len(uc)))
    rows, diffs = [], []
    for sname, sm in strata.items():
        m = ev & sm
        yy, ci = y[m], cidx[m]
        n_g, n_s, n_a = int((yy == 0).sum()), int((yy == 1).sum()), int((yy == 2).sum())
        C = {}
        for meth, yhat in methods.items():
            yh = yhat[m]; C[meth] = counts(yy, yh, ci, len(uc))
            tp, fp, fn = C[meth].sum(1)
            rows.append({"sample_id": s, "truth_set": t.truth_set, "purity": t.purity, "stratum": sname, "method": meth,
                         "n_true_germline": n_g, "n_true_somatic": n_s, "n_true_artifact": n_a,
                         "germline_precision": tp / (tp + fp) if tp + fp else np.nan,
                         "germline_recall": tp / (tp + fn) if tp + fn else np.nan,
                         "germline_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
                         "true_somatic_called_germline": int(((yh == 0) & (yy == 1)).sum())})
        if PRIMARY in C:
            for b in BASELINES:
                if b not in C or b == PRIMARY:
                    continue
                d0 = f1(C[PRIMARY]) - f1(C[b])
                bd = f1(C[PRIMARY][:, boot_idx]) - f1(C[b][:, boot_idx]) if len(uc) > 1 else np.array([np.nan])
                diffs.append({"sample_id": s, "truth_set": t.truth_set, "purity": t.purity, "stratum": sname,
                              "baseline": b, "f1_difference": d0, "ci_low": np.nanpercentile(bd, 2.5),
                              "ci_high": np.nanpercentile(bd, 97.5)})
    return rows, diffs


def counts_check():
    miss = []
    for t in T.itertuples():
        for p in (O / "features" / f"{t.sample_id}{E}", O / "truth" / "labels" / f"{t.sample_id}{E}",
                  O / "predictions" / "truth" / PRIMARY / f"{t.sample_id}{E}"):
            if not p.exists():
                miss.append(str(p))
    return miss


if __name__ == "__main__":
    if "--check" in sys.argv:
        m = counts_check()
        print(f"truth genomes to score: {len(T)}")
        if m:
            print("MISSING inputs:"); print("\n".join(m[:20])); sys.exit(1)
        print("all inputs present"); sys.exit(0)
    workers = int(os.environ.get("ORIGOVAR_PRIV_WORKERS", "3"))
    with Pool(workers) as pool:
        out = pool.map(one, T.to_dict("records"), chunksize=1)
    R = pd.DataFrame([r for a, _ in out for r in a]); D = pd.DataFrame([d for _, b in out for d in b])
    res = O / "results" / "benchmark"; res.mkdir(parents=True, exist_ok=True)
    R.to_csv(res / "private_germline_by_sample.tsv", sep="\t", index=False)
    D.to_csv(res / "private_germline_f1_difference.tsv", sep="\t", index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 500)
    show = ["full", "hgb_full", "logistic_full", "label_model", "manuscript_rules_v2", "population_filter", "controls_PoN", "gnomAD_or_controls"]
    # spike-in genomes: mean over genomes of the same tumor fraction
    A = R.groupby(["truth_set", "purity", "stratum", "method"], sort=False).mean(numeric_only=True).reset_index()
    print("======== 1. Size of each stratum (true germline / somatic / artifact calls, mean per genome)")
    sz = A[A["method"] == PRIMARY][["truth_set", "purity", "stratum", "n_true_germline", "n_true_somatic", "n_true_artifact"]]
    for c in ("n_true_germline", "n_true_somatic", "n_true_artifact"):
        sz[c] = sz[c].round(0).astype(int)
    print(sz.to_string(index=False))
    print("\nNote: controls_PoN, gnomAD_or_controls and population_filter cannot call a private variant germline")
    print("by construction (it is in no database and no control); only learned methods can.")
    for k, metric in zip("abc", ("germline_f1", "germline_recall", "germline_precision")):
        print(f"\n======== 2{k}. {metric} by stratum (rows) and method (columns)")
        for (ts, pu), g in A.groupby(["truth_set", "purity"], sort=False):
            p = g.pivot(index="stratum", columns="method", values=metric)
            print(f"\n--- {ts}  tumor fraction {pu}")
            print(p[[c for c in show if c in p]].reindex(g["stratum"].unique()).round(3).to_string())
    print("\n======== 3. True somatic variants wrongly called germline (mean per genome; the cost of a germline filter)")
    for (ts, pu), g in A.groupby(["truth_set", "purity"], sort=False):
        p = g.pivot(index="stratum", columns="method", values="true_somatic_called_germline")
        print(f"\n--- {ts}  tumor fraction {pu}")
        print(p[[c for c in show if c in p]].reindex(g["stratum"].unique()).round(0).to_string())
    print(f"\n======== 4. Germline F1 of {PRIMARY} minus each baseline, 95% bootstrap interval over chromosomes")
    print("(an interval that does not include 0 means a real difference for that genome)")
    for st in ("all", "private", "private, easy regions"):
        q = D[D["stratum"] == st].copy()
        q["result"] = q.apply(lambda r: f"{r.f1_difference:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]", axis=1)
        p = q.pivot_table(index=["truth_set", "purity", "sample_id"], columns="baseline", values="result", aggfunc="first")
        print(f"\n--- stratum: {st}")
        print(p[[c for c in ("label_model", "hgb_full", "logistic_full", "manuscript_rules_v2", "controls_PoN") if c in p]].to_string())
    print("\nTables: results/benchmark/private_germline_by_sample.tsv, private_germline_f1_difference.tsv")
