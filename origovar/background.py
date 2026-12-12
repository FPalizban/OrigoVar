"""Unrelated non-cancer control background (Version 2/3 features).

Built per chromosome so genome-wide runs stay within memory:
  1. control_extract  (one job per control): compact allele table per chromosome
                       + PASS Manta breakpoints.
  2. control_merge    (one job per chromosome): aggregate across controls.
Formulas follow the original analysis, with two corrections:
  * site-level counts are joined by position, not only through exact alleles;
  * 'pass fraction' uses QUAL >= min_qual (FreeBayes FILTER is always '.').
Controls reserved for V3 training rows are excluded from the background, so
no control row ever contributes to its own background features.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .util import LOG, mkdir, read_table, write_table
from .vcf import parse_freebayes, parse_manta


def allele_hash(ref, alt):
    s = pd.Series(ref, dtype=object).astype(str) + ">" + pd.Series(alt, dtype=object).astype(str)
    return pd.util.hash_array(s.to_numpy(dtype=object)).astype(np.uint64).view(np.int64)


def control_extract(sample, fb_vcf, manta_vcf, chroms, outdir, fmt_ext):
    out = mkdir(Path(outdir) / sample)
    df = parse_freebayes(fb_vcf, chroms)
    df = df[["chr", "pos", "ref", "alt", "qual", "dp", "ao"]].copy()
    with np.errstate(invalid="ignore", divide="ignore"):
        df["vaf"] = (df["ao"] / df["dp"]).astype(np.float32)
    df["ah"] = allele_hash(df["ref"], df["alt"])
    for c in chroms:
        sub = df[df["chr"] == c].drop(columns=["chr"])
        write_table(sub, out / f"{c}{fmt_ext}")
    sv = parse_manta(manta_vcf, chroms) if manta_vcf else parse_manta("", chroms)
    sv = sv[sv["is_pass"] == 1][["chr", "pos", "svtype"]].assign(sample_id=sample)
    write_table(sv, out / f"sv_breakpoints{fmt_ext}")
    (out / "DONE").write_text(f"{len(df)}\n")
    LOG.info("control %s: %d alleles, %d PASS breakpoints", sample, len(df), len(sv))


def control_merge(chrom, samples, ctrl_dir, out_path, min_qual, fmt_ext):
    parts = []
    for s in samples:
        t = read_table(Path(ctrl_dir) / s / f"{chrom}{fmt_ext}")
        t["sid"] = np.int32(len(parts))
        parts.append(t)
    n = len(samples)
    if not parts:
        raise SystemExit("no control tables")
    df = pd.concat(parts, ignore_index=True)
    LOG.info("%s: %d control alleles from %d controls", chrom, len(df), n)
    v = df["vaf"]
    df["is_q"] = (df["qual"] >= min_qual).astype(np.float32)
    df["low"] = ((v >= 0.02) & (v < 0.15)).astype(np.float32)
    df["som"] = ((v >= 0.03) & (v < 0.35)).astype(np.float32)
    df["germ"] = (((v >= 0.35) & (v <= 0.65)) | (v >= 0.85)).astype(np.float32)
    g = df.groupby(["pos", "ah"], sort=False)
    bg = g.agg(control_seen_count=("sid", "nunique"), control_total_records=("sid", "size"),
               control_median_vaf=("vaf", "median"), control_max_vaf=("vaf", "max"),
               control_median_dp=("dp", "median"), control_median_ao=("ao", "median"),
               control_median_qual=("qual", "median"), control_pass_fraction=("is_q", "mean"),
               control_low_vaf_fraction=("low", "mean"), control_somatic_range_fraction=("som", "mean"),
               control_germline_vaf_fraction=("germ", "mean")).reset_index()
    bg["control_seen_fraction"] = bg["control_seen_count"] / max(n, 1)
    bg["control_common_germline_score"] = 0.6 * bg["control_seen_fraction"] + 0.4 * bg["control_germline_vaf_fraction"]
    lowq = bg["control_median_qual"].rank(pct=True, ascending=True).fillna(0)
    bg["control_artifact_recurrence_score"] = (0.4 * bg["control_seen_fraction"]
                                               + 0.2 * (1 - bg["control_pass_fraction"].fillna(1))
                                               + 0.2 * bg["control_low_vaf_fraction"] + 0.2 * lowq)
    site = df.groupby("pos").agg(control_site_seen_count=("sid", "nunique"),
                                 control_site_total_records=("sid", "size")).reset_index()
    site["control_site_seen_fraction"] = site["control_site_seen_count"] / max(n, 1)
    for c in bg.columns:
        if bg[c].dtype == np.float64:
            bg[c] = bg[c].astype(np.float32)
    write_table(bg, out_path)
    write_table(site, str(out_path).replace("background_", "site_background_"))
    LOG.info("%s: %d background alleles, %d sites", chrom, len(bg), len(site))


def control_sv_merge(samples, ctrl_dir, out_path, fmt_ext):
    parts = [read_table(Path(ctrl_dir) / s / f"sv_breakpoints{fmt_ext}") for s in samples]
    sv = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["chr", "pos", "svtype", "sample_id"])
    write_table(sv, out_path)


CONTROL_COLS = ["control_seen_count", "control_total_records", "control_median_vaf", "control_max_vaf",
                "control_median_dp", "control_median_ao", "control_median_qual", "control_pass_fraction",
                "control_low_vaf_fraction", "control_somatic_range_fraction", "control_germline_vaf_fraction",
                "control_seen_fraction", "control_common_germline_score", "control_artifact_recurrence_score",
                "control_site_seen_count", "control_site_total_records", "control_site_seen_fraction"]


def add_control_features(df, bg_dir, fmt_ext):
    """Join background onto a per-sample feature table (in place by chromosome)."""
    df["ah"] = allele_hash(df["ref"], df["alt"])
    out = []
    for c, sub in df.groupby("chr", sort=False):
        f = Path(bg_dir) / f"background_{c}{fmt_ext}"
        if not f.exists():
            raise SystemExit(f"missing control background for {c}: {f}")
        bg = read_table(f)
        site = read_table(Path(bg_dir) / f"site_background_{c}{fmt_ext}")
        bg["ah"] = bg["ah"].astype(np.int64)
        sub = sub.merge(bg, on=["pos", "ah"], how="left").merge(site, on="pos", how="left")
        out.append(sub)
    df = pd.concat(out, ignore_index=True)
    for c in CONTROL_COLS:
        df[c] = df[c].fillna(0).astype(np.float32)
    df["control_variant_seen"] = (df["control_seen_count"] > 0).astype(np.int8)
    df["control_site_seen"] = (df["control_site_seen_count"] > 0).astype(np.int8)
    df["control_background_score"] = (0.5 * df["control_common_germline_score"]
                                      + 0.3 * df["control_artifact_recurrence_score"]
                                      + 0.2 * df["control_seen_fraction"]).astype(np.float32)
    df["control_common_background_flag"] = ((df["control_seen_fraction"] >= 0.05)
                                            | (df["control_seen_count"] >= 2)).astype(np.int8)
    return df.drop(columns=["ah"])
