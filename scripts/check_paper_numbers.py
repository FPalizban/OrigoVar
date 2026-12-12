"""Check that the numbers quoted in the paper, the README and the page match results/tables.

    python scripts/check_paper_numbers.py            # from the repository folder
    python scripts/check_paper_numbers.py <tables>   # another tables folder, e.g. freshly exported

Each check recomputes one quoted number from the tables and compares it at the precision it is quoted with.
Prints one line per check and ends with "ALL N CHECKS PASSED" or exits with an error.
"""
import json
from decimal import Decimal, ROUND_HALF_UP
import sys
from pathlib import Path

import numpy as np
import pandas as pd

T = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "results" / "tables")
rd = lambda f: pd.read_csv(T / f, sep="\t")  # noqa: E731
fails, n = [], 0


def check(what, value, quoted, nd):
    """value rounded to nd decimals must equal the quoted number."""
    global n
    n += 1
    # round half up, as in the paper (Python's round() gives 0.24 for 0.245)
    r = float(Decimal(repr(float(value))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))
    ok = abs(r - quoted) < 10 ** (-nd) / 2 + 1e-12
    print(f"  {'ok  ' if ok else 'FAIL'}  {what}: {float(value):.4f} (quoted {quoted})")
    if not ok:
        fails.append(what)


pg = rd("private_germline_summary.tsv")
def pgv(ts, pu, st, m, col):  # noqa: E302
    r = pg[(pg.truth_set == ts) & np.isclose(pg.purity, pu) & (pg.stratum == st) & (pg.method == m)]
    return float(r[col].iloc[0])


print("Low tumor fraction: private germline variants (Fig. 4A)")
for ts, pu, q in (("seqc2", .1, .73), ("seqc2", .2, .72), ("spike", .3, .85)):
    check(f"OrigoVar private germline recall, {ts} {pu:.0%}", pgv(ts, pu, "private", "full", "germline_recall"), q, 2)
    check(f"panel of normals private germline recall, {ts} {pu:.0%}", pgv(ts, pu, "private", "controls_PoN", "germline_recall"), 0, 2)

print("True somatic variants removed by each filter, % (Fig. 4B)")
for ts, pu, qo, qp in (("seqc2", .1, .5, 6.6), ("seqc2", .2, 2.3, 5.9), ("spike", .3, 0.0, 4.1)):
    for m, q in (("full", qo), ("controls_PoN", qp)):
        v = 100 * pgv(ts, pu, "all", m, "true_somatic_called_germline") / pgv(ts, pu, "all", m, "n_true_somatic")
        check(f"{m} removes true somatic, {ts} {pu:.0%}", v, q, 1)

gf = rd("germline_filter_comparison.tsv")
def gfv(ts, tf, s, c):  # noqa: E302
    return float(gf[(gf.ts == ts) & np.isclose(gf.tf, tf) & (gf.set == s)][c].iloc[0])


print("Mutect2 tumor-only calls after filtering (Fig. 4C-D)")
for ts, tf, p0, p1, f0, f1, fp in (("seqc2", .1, .16, .58, .17, .28, .25), ("seqc2", .2, .32, .67, .38, .54, .51),
                                   ("spike", .3, .03, .23, .06, .35, .20)):
    check(f"tumor-only precision, {ts} {tf:.0%}", gfv(ts, tf, "Mutect2 TO", "P"), p0, 2)
    check(f"tumor-only precision with OrigoVar filter, {ts} {tf:.0%}", gfv(ts, tf, "Mutect2 TO - ours germline", "P"), p1, 2)
    check(f"tumor-only F1, {ts} {tf:.0%}", gfv(ts, tf, "Mutect2 TO", "F1"), f0, 2)
    check(f"tumor-only F1 with OrigoVar filter, {ts} {tf:.0%}", gfv(ts, tf, "Mutect2 TO - ours germline", "F1"), f1, 2)
    check(f"tumor-only F1 with panel of normals, {ts} {tf:.0%}", gfv(ts, tf, "Mutect2 TO - seen in cohort controls", "F1"), fp, 2)
for ts, tf, q in (("seqc2", .1, .24), ("seqc2", .2, .52)):
    check(f"paired tumor/normal F1, {ts} {tf:.0%}", gfv(ts, tf, "Mutect2 TN (paired reference)", "F1"), q, 2)
check("paired tumor/normal precision, lowest at 10-30% tumor",
      min(gfv("seqc2", .1, "Mutect2 TN (paired reference)", "P"), gfv("seqc2", .2, "Mutect2 TN (paired reference)", "P"),
          gfv("spike", .3, "Mutect2 TN (paired reference)", "P")), .99, 2)

print("Germline accuracy on truth genomes (Fig. 2B)")
cl = rd("classification_summary.tsv")
g = cl[(cl.method == "full") & (cl["class"] == "germline")]
check("germline F1 SEQC2, lowest", g[g.truth_set == "seqc2"].f1.min(), .92, 2)
check("germline F1 SEQC2, highest", g[g.truth_set == "seqc2"].f1.max(), .98, 2)
check("germline F1 spike-ins (mean of tumor fractions)", g[g.truth_set == "spike"].f1.mean(), .99, 2)

print("Tumor fraction (Fig. 3A)")
tf = rd("seqc2_tumor_fraction.tsv")
check("Pearson r, estimated vs true", np.corrcoef(tf.true_tumor_fraction, tf.tumor_fraction_used)[0, 1], .98, 2)
check("median absolute error", (tf.true_tumor_fraction - tf.tumor_fraction_used).abs().median(), .05, 2)

print("Agreement with weak labels (Fig. 2A), conformal coverage (Fig. 3C), weak labels (Fig. 3B)")
cv = rd("cv_agreement_with_weak_labels.tsv"); cv = cv[cv.reference == "vs_label_model"].set_index("spec")
check("macro-F1 vs weak labels, OrigoVar", cv.loc["full", "macro_f1_mean"], .92, 2)
check("expected calibration error vs weak labels, OrigoVar", cv.loc["full", "ece_mean"], .002, 3)
cc = rd("conformal_coverage.tsv")
check("germline coverage, spike-ins (mean)", cc[cc.truth_set == "spike"].coverage_germline.mean(), .94, 2)
check("germline coverage, SEQC2, lowest", cc[cc.truth_set == "seqc2"].coverage_germline.min(), .49, 2)
wl = rd("weak_label_classes.tsv").set_index("class")
for c, q in (("artifact", 76.7), ("germline", 22.7), ("somatic", 0.6)):
    check(f"weak labels, % {c}", 100 * wl.loc[c, "share_of_labelled_rows"], q, 1)

print("Somatic recall by VAF on spike-ins (Fig. 2D)")
rv = rd("somatic_recall_by_vaf.tsv"); rv = rv[(rv.truth_set == "spike") & (rv.method == "full")].set_index("vaf_bin")
for b, q in (("(0.05, 0.1]", 0), ("(0.1, 0.2]", 7), ("(0.2, 0.3]", 97)):
    check(f"recall, VAF {b}, %", 100 * rv.loc[b, "somatic_recall"], q, 0)

print("Cohort (Section 3.7, Supp. Fig. S1)")
ov = json.loads((T / "cohort_overview.json").read_text())
check("cases", ov["n_cases"], 23, 0)
check("total calls, millions", ov["total_calls"] / 1e6, 471, 0)
m = ov["median_per_case"]
check("median germline per case, millions", m["n_germline"] / 1e6, 4.51, 2)
check("median somatic per case, millions", m["n_somatic"] / 1e6, .22, 2)
check("median artifact per case, millions", m["n_artifact"] / 1e6, 16.52, 2)
check("median unresolved per case, thousands", m["n_discovery"] / 1e3, 66, 0)
check("unresolved with QUAL >= 20", ov["n_unresolved_qual20"], 1271010, 0)

print()
if fails:
    sys.exit(f"{len(fails)} OF {n} CHECKS FAILED: " + "; ".join(fails))
print(f"ALL {n} CHECKS PASSED")
