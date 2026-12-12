"""Sample sheets from the CRAM folders (and the SEQC2 files), written once by `run.sh sheets`.

samples.tsv  every genome that is variant-called:
             sample_id, group (case|control|spiked|seqc2), role, path, ref (REF|ALT_REF|SEQC2)
truth.tsv    every truth sample: sample_id, truth_set (spike|seqc2), normal_id, purity, calibration
"""
from __future__ import annotations

import csv
import glob
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

MAIN = [f"chr{c}" for c in list(range(1, 23)) + ["X", "Y"]]


def _m5(lines):
    out = {}
    for line in lines:
        if line.startswith("@SQ"):
            f = dict(x.split(":", 1) for x in line.rstrip("\n").split("\t")[1:] if ":" in x)
            if f.get("SN") in MAIN and "M5" in f:
                out[f["SN"]] = f["M5"].lower()
    return out


def _clinical(path):
    if not path or not os.path.exists(path):
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _match(sample, rows):
    s = sample.upper()
    for r in rows:
        for k, v in r.items():
            v = (v or "").strip()
            if len(v) >= 6 and re.fullmatch(r"[A-Za-z0-9_.\-]+", v) and v.upper() in s:
                return r
    return None


def detect_seqc2_truth(cfg):
    """Fill empty SEQC2 truth paths from files already downloaded into the project
    (ib_results/truth), and write them back to the config so every later step uses them."""
    s2 = cfg["seqc2"]
    roots = [Path(cfg["project"]) / "ib_results" / "truth", Path(cfg["project"]) / "ib_results" / "resources"]
    found = {}
    for r in roots:
        for f in sorted(r.glob("*")) if r.exists() else []:
            n = f.name.lower()
            if n.endswith((".vcf.gz", ".vcf")) and ("ssnv" in n or ("snv" in n and "high" in n)) and "germ" not in n:
                found.setdefault("truth_snv_vcf", str(f))
            elif n.endswith((".vcf.gz", ".vcf")) and ("sindel" in n or ("indel" in n and "high" in n)) and "germ" not in n:
                found.setdefault("truth_indel_vcf", str(f))
            elif n.endswith((".bed", ".bed.gz")) and ("high" in n or "hc" in n or "confiden" in n):
                found.setdefault("truth_bed", str(f))
    changed = False
    for k, v in found.items():
        if not s2.get(k):
            s2[k] = v
            changed = True
    if changed:
        import yaml
        p = cfg["_config_path"]
        raw = yaml.safe_load(open(p))
        raw["seqc2"].update({k: s2[k] for k in found})
        txt = open(p).read()
        for k in found:   # minimal in-place edit keeps the file's comments
            import re as _re
            txt = _re.sub(rf'(\n  {k}: )""', rf'\1{s2[k]}', txt)
        open(p, "w").write(txt)
        print("SEQC2 truth files found:", {k: s2[k] for k in found})


def build(cfg, work):
    """work: folder with quickcheck.tsv (group, path, ok) and headers/<group>__<id>.txt"""
    ref_m5 = _m5(open(cfg["reference"]["fasta"].rsplit(".", 1)[0] + ".dict"))
    alt_dict = Path(work) / "alt_ref.dict"
    alt_m5 = _m5(open(alt_dict)) if alt_dict.exists() else {}
    clin = {"case": _clinical(cfg["inputs"]["case_clinical"]), "control": _clinical(cfg["inputs"]["control_clinical"])}
    rows = []
    for line in open(Path(work) / "quickcheck.tsv"):
        group, path, ok = line.rstrip("\n").split("\t")
        sid = re.sub(r"\.(cram|bam)$", "", Path(path).name)
        h = _m5(open(Path(work) / "headers" / f"{group}__{sid}.txt", errors="replace"))
        if h and all(ref_m5.get(c) == v for c, v in h.items()):
            ref = "REF"
        elif h and alt_m5 and all(alt_m5.get(c) == v for c, v in h.items()):
            ref = "ALT_REF"
        elif not h:
            ref = "REF"           # no checksums in header: decode with the cohort reference
        else:
            ref = "NO_MATCH"
        r = _match(sid, clin[group])
        keep = (r or {}).get("wgs_grch38_keep", "").strip().lower()
        usable = ok == "ok" and ref != "NO_MATCH" and keep not in ("false", "0", "no", "n")
        rows.append({"sample_id": sid, "group": group, "path": path, "ref": ref, "quickcheck": ok,
                     "clinical_match": "yes" if r else "no", "wgs_grch38_keep": keep or "NA",
                     "usable": "yes" if usable else "no"})
    df = pd.DataFrame(rows)
    if df["sample_id"].duplicated().any():
        raise SystemExit("duplicated sample ids: " + ", ".join(df.loc[df["sample_id"].duplicated(), "sample_id"]))
    use = df[df["usable"] == "yes"].copy()
    rng = np.random.default_rng(cfg["seed"])
    ctrl = sorted(use.loc[use["group"] == "control", "sample_id"])
    n_spike = int(cfg["controls"]["n_spike"])
    spike = sorted(rng.choice(ctrl, min(n_spike, max(len(ctrl) - 5, 0)), replace=False).tolist()) if n_spike else []
    bg = [c for c in ctrl if c not in spike]
    if cfg["controls"].get("max_background"):
        bg = bg[: int(cfg["controls"]["max_background"])]
    use["role"] = np.where(use["group"] == "case", "case",
                           np.where(use["sample_id"].isin(spike), "spike_source",
                                    np.where(use["sample_id"].isin(bg), "background", "unused")))
    use = use[use["role"] != "unused"]
    out = Path(cfg["inputs"]["sheets_dir"])
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "all_inputs.tsv", sep="\t", index=False)
    samples = [use[["sample_id", "group", "role", "path", "ref"]]]
    truth = []
    spike_bam = Path(cfg["outdir"]) / "spike" / "bam"
    for i, c in enumerate(spike):
        for p in cfg["spike"]["purities"]:
            sid = f"{c}_P{int(round(p * 100)):02d}"
            samples.append(pd.DataFrame([{"sample_id": sid, "group": "spiked", "role": "truth",
                                          "path": str(spike_bam / f"{sid}.bam"), "ref": "REF"}]))
            truth.append({"sample_id": sid, "truth_set": "spike", "normal_id": c, "purity": p,
                          "calibration": int(i == 0)})
    s2 = cfg.get("seqc2", {})
    if s2.get("enabled"):
        detect_seqc2_truth(cfg)
    seqc2_ok = (s2.get("enabled") and os.path.exists(s2.get("normal_bam", "")) and s2.get("truth_snv_vcf")
                and os.path.exists(s2["truth_snv_vcf"]))
    if s2.get("enabled") and not seqc2_ok:
        print("SEQC2: normal BAM or truth VCF not found -> SEQC2 truth set skipped "
              "(set seqc2.normal_bam / truth_snv_vcf / truth_indel_vcf / truth_bed in config.yaml)")
    if seqc2_ok:
        samples.append(pd.DataFrame([{"sample_id": "HCC1395BL", "group": "seqc2", "role": "seqc2_normal",
                                      "path": s2["normal_bam"], "ref": "SEQC2"}]))
        for f in sorted(glob.glob(s2["mixture_glob"])):
            sid = Path(f).name.replace(".bam", "")
            m = re.search(r"TF0*(\d+)", sid)
            pur = int(m.group(1)) / 100 if m else np.nan
            samples.append(pd.DataFrame([{"sample_id": sid, "group": "seqc2", "role": "truth", "path": f, "ref": "SEQC2"}]))
            truth.append({"sample_id": sid, "truth_set": "seqc2", "normal_id": "HCC1395BL", "purity": pur, "calibration": 0})
    S = pd.concat(samples, ignore_index=True)
    S.to_csv(out / "samples.tsv", sep="\t", index=False)
    pd.DataFrame(truth, columns=["sample_id", "truth_set", "normal_id", "purity", "calibration"]).to_csv(
        out / "truth.tsv", sep="\t", index=False)
    rep = [f"inputs: {dict(Counter(zip(df['group'], df['usable'])))}",
           f"reference per CRAM: {dict(Counter(df['ref']))}",
           f"cases: {int((S['role'] == 'case').sum())}",
           f"background controls: {len(bg)}",
           f"spike-in controls (held out): {len(spike)} -> {len(spike) * len(cfg['spike']['purities'])} spiked genomes",
           f"SEQC2 samples: {int((S['group'] == 'seqc2').sum())}",
           f"total genomes to call: {len(S)}"]
    (out / "SHEETS_REPORT.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))
