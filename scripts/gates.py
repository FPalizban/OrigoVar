"""Automatic checks of each finished stage. Used by the supervisor every cycle.

Each check returns OK, WARN or FAIL. FAIL means the outputs are scientifically broken (the run
should stop before later stages are built on them); WARN means worth reporting but not stopping.
Only stages whose outputs exist are checked. Prints counts and estimates only (no variant data).

usage: python scripts/gates.py [config.yaml]          exit code 0 = no FAIL, 3 = at least one FAIL
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from origovar.util import load_config  # noqa: E402

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "config/config.yaml")
O = Path(cfg["outdir"]); R = O / "results"; SH = Path(cfg["inputs"]["sheets_dir"])
S = pd.read_csv(SH / "samples.tsv", sep="\t"); T = pd.read_csv(SH / "truth.tsv", sep="\t")
cases = S.loc[S.role == "case", "sample_id"].tolist()
spikes = T.loc[T.truth_set == "spike", "sample_id"].tolist()
seqc2 = T.loc[T.truth_set == "seqc2", "sample_id"].tolist()
purity = T.set_index("sample_id")["purity"].to_dict()
out = []


def add(stage, level, msg):
    out.append((stage, level, msg))


def newest(paths):
    t = [p.stat().st_mtime for p in paths if p.exists()]
    return max(t) if t else 0.0


# ------------------------------------------------------------ 1. sample context ---
ctx = {}
for s in cases + spikes + seqc2:
    j = O / "context" / f"{s}.context.json"
    if j.exists():
        c = json.loads(j.read_text())
        if "tumor_fraction_identifiable" in c:          # current model only (v4)
            ctx[s] = c
if ctx:
    n_all = len(cases) + len(spikes) + len(seqc2)
    add("context", "OK", f"{len(ctx)}/{n_all} genomes with the current sample-context model")
    rho = {s: c.get("overdispersion_estimated") for s, c in ctx.items()}
    bad = [s for s, r in rho.items() if r is None or not (0.001 <= r <= 0.1)]
    if bad:
        add("context", "FAIL", f"read-count overdispersion outside 0.001-0.1 in {len(bad)} genomes: {bad[:3]}")
    hc = [s for s, c in ctx.items() if not (0.44 <= (c.get("het_centre") or 0) <= 0.52)]
    if hc:
        add("context", "FAIL", f"heterozygote centre outside 0.44-0.52 in {len(hc)} genomes: {hc[:3]}")
    # spiked genomes are normal genomes: no large copy-number change may be called
    fi = {s: ctx[s].get("fraction_genome_imbalanced", 0) for s in spikes if s in ctx}
    over = [s for s, v in fi.items() if v > 0.05]
    if over:
        add("context", "FAIL", f"normal (spike-in) genomes called >5% imbalanced: {len(over)} "
                               f"(max {max(fi.values()):.2f}) -> false imbalance")
    elif fi:
        add("context", "OK", f"spike-in genomes: max imbalanced fraction {max(fi.values()):.3f}")
    # SEQC2: where identifiable, estimates should track the mixture fraction
    rows = [(s, purity[s], ctx[s].get("tumor_fraction_used")) for s in seqc2 if s in ctx]
    rows = [(s, t, e) for s, t, e in rows if e is not None]
    if len(rows) >= 3:
        err = np.median([abs(e - t) for _, t, e in rows])
        corr = np.corrcoef([t for _, t, _ in rows], [e for _, _, e in rows])[0, 1]
        lvl = "FAIL" if (err > 0.3 or corr < 0.5) else ("WARN" if err > 0.15 else "OK")
        add("context", lvl, f"SEQC2 tumour fraction: median |error| {err:.2f}, correlation {corr:.2f} (n={len(rows)})")
    cv = [ctx[s].get("tumor_fraction_used") for s in cases if s in ctx]
    ident = [v for v in cv if v is not None]
    if len(cv) >= 10:
        add("context", "OK", f"cases: tumour fraction identifiable in {len(ident)}/{len(cv)}")
        if len(ident) >= 5 and len(set(np.round(ident, 2))) == 1:
            add("context", "FAIL", f"all identifiable cases share one tumour fraction ({ident[0]:.2f})")
        if len(ident) >= 5 and np.mean(np.array(ident) < 0.2) > 0.5:
            add("context", "WARN", "most identifiable cases have a tumour fraction below 0.2")

# ------------------------------------------------------------ 2. label model -----
lm = O / "labels" / "label_model_classes.tsv"
feats = [O / "features" / f"{s}.parquet" for s in cases] + [O / "features" / f"{s}.tsv.gz" for s in cases]
if lm.exists():
    if lm.stat().st_mtime < newest(feats):
        add("labels", "OK", "label model older than the features (will be rebuilt)")
    else:
        x = pd.read_csv(lm, sep="\t")
        sh = dict(zip(x["class"], x["share_of_labelled_rows"]))
        if max(sh.values()) > 0.97:
            add("labels", "FAIL", f"one class takes >97% of the weak labels: {sh}")
        elif sh.get("germline", 0) < 0.02:
            add("labels", "FAIL", f"germline <2% of weak labels: {sh}")
        else:
            lvl = "WARN" if sh.get("somatic", 0) < 0.002 else "OK"
            add("labels", lvl, "weak-label shares " + ", ".join(f"{k} {v:.3f}" for k, v in sh.items()))
        lf = O / "labels" / "labeling_function_summary.tsv"
        if lf.exists():
            f = pd.read_csv(lf, sep="\t")
            dead = f.loc[f["coverage"].fillna(0) == 0, "labeling_function"].tolist()
            if dead:
                add("labels", "WARN", f"labelling functions that never fire: {dead}")

# ------------------------------------------------------------ 3. models ----------
cvf = R / "cohort" / "cv_metrics_summary.tsv"
if cvf.exists():
    c = pd.read_csv(cvf, sep="\t")
    a = c[(c["spec"] == "full") & (c["reference"] == "vs_label_model")]
    if len(a):
        v = float(a["macro_f1_mean"].iat[0])
        add("models", "FAIL" if v < 0.3 else ("WARN" if v < 0.5 else "OK"),
            f"full model vs weak labels, held-out patients: macro-F1 {v:.3f}")

# ------------------------------------------------------------ 4. benchmark -------
det = R / "benchmark" / "somatic_detection_summary.tsv"
if det.exists():
    d = pd.read_csv(det, sep="\t")
    m = d[(d["method"] == "mutect2_tn") & (d["truth_set"] == "seqc2") & (d["purity"] >= 0.4)]
    if len(m):
        r = float(m["recall"].median())
        add("benchmark", "WARN" if r < 0.3 else "OK",
            f"comparator check: Mutect2 tumor/normal recall on SEQC2 >=40%: {r:.2f}")
    f = d[(d["method"] == "full")]
    if len(f):
        add("benchmark", "OK", "full model somatic detection: " + "; ".join(
            f"{x.truth_set} {x.purity:g}: P {x.precision:.2f} R {x.recall:.2f}" for x in f.itertuples())[:600])
cls = R / "benchmark" / "classification_summary.tsv"
if cls.exists():
    d = pd.read_csv(cls, sep="\t")
    g = d[(d["method"] == "full") & (d["class"] == "germline")]
    if len(g) and float(g["f1"].median()) < 0.5:
        add("benchmark", "WARN", f"germline F1 of the full model on truth genomes {float(g['f1'].median()):.2f}")
if (R / "results_summary.md").exists() and (R / "figures" / "DONE").exists():
    add("final", "OK", "results summary and figures written")

for st, lv, m in out:
    print(f"{lv:4s}  {st:10s} {m}")
sys.exit(3 if any(lv == "FAIL" for _, lv, _ in out) else 0)
