"""Turn the report of scripts/private_germline.sh into the two aggregate tables of the paper.

    python scripts/private_germline_tables.py slurm_logs/PRIVATE_GERMLINE_REPORT.txt results/tables

Writes private_germline_summary.tsv (means per truth set, tumor fraction, rarity stratum and method, with
the number of true variants) and private_germline_f1_difference.tsv (per truth genome, with bootstrap
intervals). Spike-in genomes are named spike_ctrl_1, spike_ctrl_2, ... so no original sample ID is written.
"""
import re
import sys
from pathlib import Path

import pandas as pd

rep, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
L = rep.read_text().splitlines()
STRATA = ["all", "common (gnomAD AF >= 1%)", "rare (0 < gnomAD AF < 1%)", "in controls only", "private",
          "private, easy regions"]
SEC = {"2a": "germline_f1", "2b": "germline_recall", "2c": "germline_precision", "3": "true_somatic_called_germline"}

# sections 2a-2c and 3: one row per stratum, one column per method
rows, sec, ts, pu, cols = [], None, None, None, None
for ln in L:
    m = re.match(r"======== (2a|2b|2c|3)\.", ln)
    if m:
        sec = SEC[m.group(1)]; continue
    if ln.startswith("======== 4"):
        sec = None
    if sec is None:
        continue
    m = re.match(r"--- (\w+)\s+tumor fraction ([\d.]+)", ln)
    if m:
        ts, pu = m.group(1), float(m.group(2)); continue
    if ln.startswith("method"):
        cols = ln.split()[1:]; continue
    for st in STRATA:
        if ln.startswith(st + " ") and not ln.startswith(st + ","):
            rest = ln[len(st):].split()
            if cols and len(rest) == len(cols):
                rows += [dict(truth_set=ts, purity=pu, stratum=st, method=c, metric=sec, value=float(v))
                         for c, v in zip(cols, rest)]
            break
W = pd.DataFrame(rows).pivot_table(index=["truth_set", "purity", "stratum", "method"], columns="metric",
                                   values="value").reset_index()

# section 1: number of true variants per stratum
sz = []
for ln in L:
    m = re.match(r"\s+(spike|seqc2)\s+([\d.]+)\s+(.+?)\s+(\d+)\s+(\d+)\s+(\d+)$", ln)
    if m:
        sz.append(dict(truth_set=m.group(1), purity=float(m.group(2)), stratum=m.group(3),
                       n_true_germline=int(m.group(4)), n_true_somatic=int(m.group(5)), n_true_artifact=int(m.group(6))))
W = W.merge(pd.DataFrame(sz), on=["truth_set", "purity", "stratum"], how="left")
W.to_csv(out / "private_germline_summary.tsv", sep="\t", index=False)

# section 4: F1 difference, OrigoVar minus each baseline, per genome
base = ["label_model", "hgb_full", "logistic_full", "manuscript_rules_v2", "controls_PoN"]
diff, st, code, cur_ts, cur_pu = [], None, {}, None, None
start = next(i for i, l in enumerate(L) if l.startswith("======== 4"))
for ln in L[start:]:
    m = re.match(r"--- stratum: (.+)$", ln)
    if m:
        st = m.group(1); continue
    vals = re.findall(r"([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]", ln)
    if len(vals) != len(base):
        continue
    head = ln[:ln.index(vals[0][0] + " [")].split()
    if head and head[0] in ("seqc2", "spike"):
        cur_ts = head.pop(0)
    if head and re.match(r"^[\d.]+$", head[0]):
        cur_pu = float(head.pop(0))
    sid = head[0]
    if cur_ts == "spike":  # code the control genome
        g, rest = sid.split("_P")[0], sid.split("_P")[1]
        sid = code.setdefault(g, f"spike_ctrl_{len(code) + 1}") + "_P" + rest
    for b, (d, lo, hi) in zip(base, vals):
        diff.append(dict(truth_set=cur_ts, purity=cur_pu, genome=sid, stratum=st, baseline=b,
                         f1_difference=float(d), ci_low=float(lo), ci_high=float(hi)))
pd.DataFrame(diff).to_csv(out / "private_germline_f1_difference.tsv", sep="\t", index=False)
print(f"wrote {out}/private_germline_summary.tsv ({len(W)} rows) and private_germline_f1_difference.tsv ({len(diff)} rows)")
