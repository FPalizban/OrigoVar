"""Why do the somatic calls lose to Mutect2, and does the model help as a filter of Mutect2 tumor-only
calls (the realistic single-sample setting)? Runs in minutes on the finished outputs; no rebuild.

For every truth genome (calibration control excluded), against the truth somatic set:
  A. our somatic calls, split by region (easy vs segdup/blacklist/GIAB-difficult) and by false-positive
     type (private germline in the normal vs artifact);
  B. somatic call sets: Mutect2 tumor-only (TO), TO minus calls our model labels germline, TO minus
     germline or artifact, TO kept only where our model says somatic, our somatic calls in easy regions
     only, and Mutect2 tumor/normal (TN, the paired reference).
SEQC2 precision is computed inside its high-confidence regions, as the per-call truth labels are.
Prints counts and rates only.

usage: python scripts/benchmark_diagnostics.py [config.yaml]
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
from origovar.annot import Regions  # noqa: E402
from origovar.benchmark import truth_found, vcf_calls  # noqa: E402
from origovar.context import easy_mask  # noqa: E402
from origovar.train import load  # noqa: E402
from origovar.truth import label_calls  # noqa: E402
from origovar.util import ext, load_config, read_table  # noqa: E402

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "config/config.yaml")
O = Path(cfg["outdir"]); E = ext(cfg); SH = Path(cfg["inputs"]["sheets_dir"])
T = pd.read_csv(SH / "truth.tsv", sep="\t", dtype={"purity": float})
chroms = set(cfg["reference"]["chromosomes"])
primary = cfg["model"]["primary"]
RES = cfg["resources"]
HARD = [Regions(RES[k], cfg["reference"]["chromosomes"]) for k in ("segdup_bed", "blacklist_bed", "difficult_regions_bed")
        if RES.get(k) and Path(RES[k]).exists()]


def easy_calls(c):
    m = np.ones(len(c), bool)
    for r in HARD:
        m &= r.contains(c["chr"].to_numpy(), c["pos"].to_numpy(np.int64)) == 0
    return m


hc = Regions(cfg["seqc2"]["truth_bed"], cfg["reference"]["chromosomes"]) \
    if cfg.get("seqc2", {}).get("truth_bed") and Path(cfg["seqc2"]["truth_bed"]).exists() else None


def model_label_for(calls, feat, pred, missing="not called by FreeBayes"):
    """Our model's label (or any per-call value) for each external call: SNVs by position+allele,
    indels by the nearest FreeBayes indel within 10 bp; `missing` when FreeBayes has no matching call."""
    out = np.full(len(calls), missing, dtype=object)
    k_f = feat["chr"] + ":" + feat["pos"].astype(str) + ":" + feat["alt"]
    m = dict(zip(k_f, pred))
    is_snv = (calls["ref"].str.len() == 1) & (calls["alt"].str.len() == 1)
    k_c = calls["chr"] + ":" + calls["pos"].astype(str) + ":" + calls["alt"]
    out[is_snv.to_numpy()] = [m.get(k, missing) for k in k_c[is_snv]]
    fi = feat[(feat["ref"].str.len() != 1) | (feat["alt"].str.len() != 1)]
    ci = np.where(~is_snv.to_numpy())[0]
    for c in calls["chr"].iloc[ci].unique():
        g = fi[fi["chr"] == c].sort_values("pos")
        if g.empty:
            continue
        gp, gl = g["pos"].to_numpy(np.int64), pred[g.index.to_numpy()]
        idx = ci[calls["chr"].iloc[ci].to_numpy() == c]
        p = calls["pos"].to_numpy(np.int64)[idx]
        j = np.clip(np.searchsorted(gp, p), 1, len(gp) - 1)
        jj = np.where(np.abs(gp[j - 1] - p) <= np.abs(gp[j] - p), j - 1, j)
        ok = np.abs(gp[jj] - p) <= 10
        out[idx[ok]] = gl[jj[ok]]
    return out


def score(calls, truth_som, gconf, gall, bed):
    if calls is None or calls.empty:
        return dict(precision=np.nan, recall=0.0, n_calls=0)
    lab, _ = label_calls(calls.reset_index(drop=True), truth_som, gconf, gall, bed)
    tp = int(np.isin(lab, ["somatic", "CH_like"]).sum()); fp = int(np.isin(lab, ["germline", "artifact"]).sum())
    return dict(precision=tp / max(tp + fp, 1), recall=truth_found(truth_som, calls) / max(len(truth_som), 1),
                n_calls=len(calls), fp_germline=int((lab == "germline").sum()), fp_artifact=int((lab == "artifact").sum()))


def one(t):
    rows_a, rows_b = [], []
    s = t.sample_id
    feat = load(cfg, s, ["chr", "pos", "ref", "alt", "vaf", "qual", "control_seen_count", "in_segdup", "in_blacklist", "in_difficult"])
    pr = read_table(O / "predictions" / "truth" / primary / f"{s}{E}")
    tl = read_table(O / "truth" / "labels" / f"{s}{E}")
    pred = pr["pred"].astype(str).to_numpy()
    easy = easy_mask(feat, cfg)
    bed = hc if t.truth_set == "seqc2" else None
    truth_som = read_table(O / "truth" / "somatic" / f"{s}{E}")
    gconf = read_table(O / "truth" / "germline" / f"{t.normal_id}.conf{E}")
    gall = read_table(O / "truth" / "germline" / f"{t.normal_id}.all{E}")
    # A. where our somatic calls go wrong (per-call truth labels)
    som = np.isin(pred, ["somatic", "CH_like"])
    y = tl["truth"].astype(str).to_numpy()
    for reg, m in (("easy", easy), ("difficult/segdup", ~easy)):
        mm = som & m
        rows_a.append({"truth_set": t.truth_set, "purity": t.purity, "region": reg, "somatic_calls": int(mm.sum()),
                       "true_somatic": int(np.isin(y[mm], ["somatic", "CH_like"]).sum()),
                       "fp_germline": int((y[mm] == "germline").sum()), "fp_artifact": int((y[mm] == "artifact").sum()),
                       "share_of_all_calls_in_region": float(m.mean())})
    # B. call sets
    to = vcf_calls(O / "comparators" / "mutect2_to" / f"{s}.vcf.gz", chroms)
    tn = vcf_calls(O / "comparators" / "mutect2_tn" / f"{s}.vcf.gz", chroms)
    sets = {"ours: somatic": feat.loc[som, ["chr", "pos", "ref", "alt"]],
            "ours: somatic, easy regions": feat.loc[som & easy, ["chr", "pos", "ref", "alt"]]}
    if to is not None and len(to):
        ml = model_label_for(to, feat, pred)
        sets["Mutect2 TO"] = to
        sets["Mutect2 TO - ours germline"] = to[ml != "germline"]
        sets["Mutect2 TO - ours germline/artifact"] = to[~np.isin(ml, ["germline", "artifact"])]
        to_easy = easy_calls(to)
        sets["Mutect2 TO, easy regions"] = to[to_easy]
        sets["Mutect2 TO - ours germline, easy regions"] = to[(ml != "germline") & to_easy]
        sets["Mutect2 TO & ours somatic"] = to[np.isin(ml, ["somatic", "CH_like"])]
        # simple baseline the model must beat: drop TO calls seen in any of the cohort's background controls
        seen = model_label_for(to, feat, feat["control_seen_count"].fillna(0).to_numpy(float), missing=0.0).astype(float) >= 1
        sets["Mutect2 TO - seen in cohort controls"] = to[~seen]
        sets["Mutect2 TO - seen in cohort controls, easy regions"] = to[~seen & to_easy]
        sets["Mutect2 TO - (controls or ours germline), easy regions"] = to[~seen & (ml != "germline") & to_easy]
        for k, v in pd.Series(ml).value_counts().items():
            rows_b.append({"truth_set": t.truth_set, "purity": t.purity, "scope": "genome", "set": f"[TO calls our model labels: {k}]",
                           "n_calls": int(v)})
    # other tumor-only callers (run by scripts/extra_comparators.sh): the same filters
    seen_all = None
    for caller, label in (("deepsomatic_to", "DeepSomatic TO"), ("clairs_to", "ClairS-TO")):
        x = vcf_calls(O / "comparators" / caller / f"{s}.vcf.gz", chroms)
        if x is None or not len(x):
            continue
        xl = model_label_for(x, feat, pred)
        xs = model_label_for(x, feat, feat["control_seen_count"].fillna(0).to_numpy(float), missing=0.0).astype(float) >= 1
        xe = easy_calls(x)
        sets[label] = x
        sets[f"{label} - ours germline"] = x[xl != "germline"]
        sets[f"{label} - seen in cohort controls"] = x[~xs]
        sets[f"{label} - (controls or ours germline), easy regions"] = x[~xs & (xl != "germline") & xe]
    if tn is not None and len(tn):
        sets["Mutect2 TN (paired reference)"] = tn
    scopes = [("genome", None)]
    if t.truth_set == "seqc2":
        scopes.append(("chr1 only", "chr1"))   # DeepSomatic's tumor-only model was trained on HCC1395 with chr1 held out
    for scope, chrom in scopes:
        ts = truth_som if chrom is None else truth_som[truth_som["chr"] == chrom]
        for name, c in sets.items():
            cc = c if chrom is None else c[c["chr"] == chrom]
            rows_b.append({"truth_set": t.truth_set, "purity": t.purity, "scope": scope, "set": name,
                           **score(cc.reset_index(drop=True), ts, gconf, gall, bed)})
    print(f"done {s}", file=sys.stderr, flush=True)
    return rows_a, rows_b


FAILED_MSG = O / "results" / "benchmark" / "diagnostics_failed_genomes.txt"
FAILED_MSG.unlink(missing_ok=True)


def safe_one(t):
    """one genome; an error in one genome is reported and does not stop the others"""
    import traceback
    try:
        return one(t)
    except Exception as e:  # noqa: BLE001
        with open(FAILED_MSG, "a") as fh:
            fh.write(f"{t.sample_id}: {type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}\n")
        print(f"FAILED {t.sample_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return [], []


rows_a, rows_b = [], []
with Pool(int(os.environ.get("ORIGOVAR_DIAG_WORKERS", 6))) as pool:
    for a, b in pool.imap_unordered(safe_one, [SimpleNamespace(**r) for r in T[T["calibration"] == 0].to_dict("records")]):
        rows_a += a; rows_b += b
if not rows_b:
    print("NO GENOME COULD BE SCORED\n" + (FAILED_MSG.read_text() if FAILED_MSG.exists() else "")); sys.exit(1)
if FAILED_MSG.exists():
    print("NOTE: some genomes could not be scored (see the end of this report)")

pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
A = pd.DataFrame(rows_a).groupby(["truth_set", "purity", "region"]).sum(numeric_only=True).reset_index()
A["precision"] = A["true_somatic"] / A["somatic_calls"].clip(lower=1)
A["share_of_all_calls_in_region"] = A["share_of_all_calls_in_region"] / A.groupby(["truth_set", "purity"])["region"].transform("size")
print("======== A. our somatic calls by region (per-call truth labels)")
print(A.round(3).to_string(index=False))
B = pd.DataFrame(rows_b)
counts = B[B["set"].str.startswith("[")].groupby(["truth_set", "purity", "set"])["n_calls"].mean().reset_index()
print("\n======== B0. how our model labels the Mutect2 tumor-only calls (mean per genome)")
counts["n_calls"] = counts["n_calls"].round(0).astype(int)
print(counts.to_string(index=False))
S = B[~B["set"].str.startswith("[")].groupby(["scope", "truth_set", "purity", "set"]).mean(numeric_only=True).reset_index()
S["F1"] = 2 * S["precision"] * S["recall"] / (S["precision"] + S["recall"]).replace(0, np.nan)
order = ["Mutect2 TN (paired reference)"]
for x in ("Mutect2 TO", "DeepSomatic TO", "ClairS-TO"):
    order += [x, f"{x} - seen in cohort controls", f"{x} - ours germline", f"{x} - (controls or ours germline), easy regions"]
order += ["Mutect2 TO, easy regions", "Mutect2 TO - ours germline/artifact", "Mutect2 TO - ours germline, easy regions",
          "Mutect2 TO - seen in cohort controls, easy regions", "Mutect2 TO & ours somatic", "ours: somatic", "ours: somatic, easy regions"]
S["o"] = S["set"].map({k: i for i, k in enumerate(order)})
S = S.sort_values(["scope", "truth_set", "purity", "o"]).drop(columns="o")
(O / "results" / "benchmark").mkdir(parents=True, exist_ok=True)
S.to_csv(O / "results" / "benchmark" / "filter_sets_summary.tsv", sep="\t", index=False)
for scope, g in S.groupby("scope", sort=True):
    head = "whole genome" if scope == "genome" else "SEQC2, chromosome 1 only (held out from DeepSomatic training)"
    print(f"\n======== B. somatic call sets vs truth: {head} (mean per genome; SEQC2 within high-confidence regions)")
    print(g.drop(columns="scope").round(3).to_string(index=False))
if FAILED_MSG.exists():
    print("\n======== genomes that failed\n" + FAILED_MSG.read_text())
