"""Per-sample feature table: one row per alternate allele.

Columns fall into named FEATURE GROUPS (used for ablations and the label-disjoint
model) plus key/label/evaluation-only columns that are never model inputs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import labels as L
from .annot import Fasta, GeneIndex, GeneSets, Regions, clinvar_lookup, load_clinvar
from .background import add_control_features, allele_hash
from .util import LOG, read_table
from .vcf import parse_freebayes, parse_manta

# ---------------------------------------------------------------- registry ----
FEATURE_GROUPS = {
    "technical_qc": ["qual", "dp", "ro", "ao", "qa", "qr", "alt_qual_per_alt_read", "ref_qual_per_ref_read",
                     "mqm", "mqmr", "mq_delta_alt_ref", "saf", "sar", "srf", "srr", "alt_strand_balance",
                     "alt_strand_bias_proxy", "rpl", "rpr", "read_pos_balance", "paired", "epp", "rpp", "sap",
                     "srp", "odds", "run", "log_dp", "log_ao", "log_qa", "is_pass_or_dot"],
    "vaf_raw": ["vaf"],
    "vaf_engineered": ["germline_het_distance", "germline_hom_distance", "somatic_low_vaf_score",
                       "germline_vaf_score"],
    "variant": ["length", "is_snv", "is_indel", "is_chrX_or_chrY"],
    "sv": ["near_sv_10kb", "near_sv_100kb", "nearest_sv_distance", "log_nearest_sv_distance",
           "near_sv_10kb_any", "nearest_sv_distance_any", "nearest_sv_germline_like"],
    "biology": ["is_CH_like_gene", "is_pediatric_leukemia_driver_gene", "is_germline_predisposition_gene",
                "in_clinvar", "clinvar_pathogenic", "clinvar_benign", "nearest_gene_distance",
                "log_nearest_gene_distance"],
    "control": ["control_seen_count", "control_total_records", "control_median_vaf", "control_max_vaf",
                "control_median_dp", "control_median_ao", "control_median_qual", "control_pass_fraction",
                "control_low_vaf_fraction", "control_somatic_range_fraction", "control_germline_vaf_fraction",
                "control_seen_fraction", "control_common_germline_score", "control_artifact_recurrence_score",
                "control_site_seen_count", "control_site_total_records", "control_site_seen_fraction",
                "control_variant_seen", "control_site_seen", "control_background_score",
                "control_common_background_flag"],
    "region": ["in_segdup", "in_blacklist", "in_difficult"],
}
CAT_GROUPS = {
    "variant": ["chr", "variant_type", "gt"],
    "sv": ["nearest_svtype"],
    "biology": ["gene_type", "gene_relation"],
    "gene_identity": ["gene"],
}
KEY_COLS = ["sample_id", "cohort", "chr", "pos", "ref", "alt"]
EVAL_ONLY = ["trinuc_context", "substitution", "clinvar_clnsig", "gene", "nearest_svid"]
LABEL_HEADS = ["origin", "role", "event", "conf"]


def label_col(head, version):
    return f"weak_{head}_{version}"


# ------------------------------------------------------------- helpers --------
def _nearest(chrom, pos, points):
    """Distance to the nearest point per chromosome; returns dist, index into points[c]."""
    d = np.full(len(pos), np.nan)
    j_out = np.full(len(pos), -1)
    chrom = np.asarray(chrom).astype(str)
    for c in np.unique(chrom):
        pts = points.get(c)
        if pts is None or len(pts) == 0:
            continue
        idx = np.where(chrom == c)[0]
        p = pos[idx]
        j = np.searchsorted(pts, p)
        jl = np.clip(j - 1, 0, len(pts) - 1)
        jr = np.clip(j, 0, len(pts) - 1)
        dl, dr = np.abs(p - pts[jl]), np.abs(pts[jr] - p)
        use_r = dr < dl
        d[idx] = np.where(use_r, dr, dl)
        j_out[idx] = np.where(use_r, jr, jl)
    return d, j_out


def _points(sv):
    pts, types = {}, {}
    for c, g in sv.groupby("chr"):
        g = g.sort_values("pos")
        pts[c] = g["pos"].to_numpy(np.int64)
        types[c] = g["svtype"].to_numpy(object)
    return pts, types


def germline_like_breakpoints(sv, control_sv, window, min_controls):
    """Flag case breakpoints within `window` bp of a breakpoint in >= min_controls controls."""
    if control_sv is None or control_sv.empty or sv.empty:
        return np.zeros(len(sv), dtype=bool)
    counts = np.zeros(len(sv), dtype=np.int32)
    for (_, c), g in control_sv.groupby(["sample_id", "chr"]):
        pts = np.sort(g["pos"].to_numpy(np.int64))
        m = (sv["chr"] == c).to_numpy()
        if not m.any():
            continue
        p = sv.loc[m, "pos"].to_numpy(np.int64)
        j = np.searchsorted(pts, p)
        dl = np.abs(p - pts[np.clip(j - 1, 0, len(pts) - 1)])
        dr = np.abs(pts[np.clip(j, 0, len(pts) - 1)] - p)
        counts[np.where(m)[0]] += (np.minimum(dl, dr) <= window).astype(np.int32)
    return counts >= min_controls


def trinuc(df, fasta):
    """Pyrimidine-centred 96-class context for SNVs, e.g. 'A[C>T]G'; '' otherwise (vectorised)."""
    n = len(df)
    ctx = np.full(n, "", dtype=object)
    sub = np.full(n, "", dtype=object)
    if fasta is None or not fasta.idx:
        return ctx, sub
    comp = {"A": "T", "C": "G", "G": "C", "T": "A"}
    vt = df["variant_type"].to_numpy()
    chrom = df["chr"].to_numpy()
    for c in np.unique(chrom[vt == "SNV"]):
        seq = fasta.chrom_seq(c)
        if not seq:
            continue
        arr = np.frombuffer(seq.encode(), dtype="S1").astype(str)
        ii = np.where((vt == "SNV") & (chrom == c))[0]
        p0 = df["pos"].to_numpy(np.int64)[ii] - 1
        ok = (p0 >= 1) & (p0 + 1 < len(arr))
        ii, p0 = ii[ok], p0[ok]
        left, mid, right = arr[p0 - 1], arr[p0], arr[p0 + 1]
        ref = df["ref"].to_numpy()[ii].astype(str)
        alt = df["alt"].to_numpy()[ii].astype(str)
        good = (mid == ref) & np.isin(left, list("ACGT")) & np.isin(right, list("ACGT")) & np.isin(alt, list("ACGT"))
        ii, left, right, ref, alt = ii[good], left[good], right[good], ref[good], alt[good]
        flip = np.isin(ref, ["G", "A"])
        cmap = np.vectorize(comp.get, otypes=[object])
        if flip.any():
            l2, r2 = cmap(right[flip]), cmap(left[flip])
            left = left.astype(object); right = right.astype(object)
            ref = ref.astype(object); alt = alt.astype(object)
            left[flip], right[flip] = l2, r2
            ref[flip], alt[flip] = cmap(ref[flip]), cmap(alt[flip])
        s = np.char.add(np.char.add(ref.astype(str), ">"), alt.astype(str))
        ctx[ii] = np.char.add(np.char.add(np.char.add(left.astype(str), "["), s), np.char.add("]", right.astype(str)))
        sub[ii] = s
    return ctx, sub


# ------------------------------------------------------------- builder --------
class Annotators:
    """Resources loaded once per job."""

    def __init__(self, cfg, chroms):
        r = cfg["resources"]
        self.cfg = cfg
        self.chroms = chroms
        self.genes = GeneIndex(r["gencode_gtf"], chroms)
        self.sets = GeneSets(r["gene_sets"])
        self.clinvar = load_clinvar(r.get("clinvar_vcf"), chroms)
        self.segdup = Regions(r.get("segdup_bed"), chroms)
        self.blacklist = Regions(r.get("blacklist_bed"), chroms)
        self.difficult = Regions(r.get("difficult_regions_bed"), chroms)
        self.fasta = Fasta(r.get("reference_fasta")) if r.get("reference_fasta") else None


def build_features(sample, cohort, fb_vcf, manta_vcf, ann, control_sv=None, bg_dir=None,
                   gnomad_dir=None, fmt_ext=".parquet"):
    cfg = ann.cfg
    p = cfg["features"]
    df = parse_freebayes(fb_vcf, ann.chroms)
    LOG.info("%s: %d alleles on %d chromosomes", sample, len(df), df["chr"].nunique())
    df.insert(0, "sample_id", sample)
    df.insert(1, "cohort", cohort)

    # --- variant / technical features (formulas as in the original analysis)
    t = df["fb_type"].str.lower()
    vt = pd.Series(np.select([t.str.contains("snp"), t.str.contains("ins"), t.str.contains("del"),
                              t.str.contains("mnp")], ["SNV", "INS", "DEL", "MNV"], default=""), index=df.index)
    lr, la = df["ref"].str.len(), df["alt"].str.len()
    by_len = np.select([(lr == 1) & (la == 1), lr < la, lr > la, (lr == la) & (lr > 1)],
                       ["SNV", "INS", "DEL", "MNV"], default="COMPLEX")
    df["variant_type"] = np.where(vt != "", vt, by_len)
    with np.errstate(invalid="ignore", divide="ignore"):
        df["vaf"] = np.where(df["dp"] > 0, df["ao"] / df["dp"], np.nan).astype(np.float32)
        df["alt_qual_per_alt_read"] = np.where(df["ao"] > 0, df["qa"] / df["ao"], np.nan)
        df["ref_qual_per_ref_read"] = np.where(df["ro"] > 0, df["qr"] / df["ro"], np.nan)
        df["mq_delta_alt_ref"] = df["mqm"] - df["mqmr"]
        atot = df["saf"] + df["sar"]
        df["alt_strand_balance"] = np.where(atot > 0, np.minimum(df["saf"], df["sar"]) / atot, np.nan)
        df["alt_strand_bias_proxy"] = np.where(atot > 0, (df["saf"] - df["sar"]).abs() / atot, np.nan)
        rtot = df["rpl"] + df["rpr"]
        df["read_pos_balance"] = np.where(rtot > 0, np.minimum(df["rpl"], df["rpr"]) / rtot, np.nan)
    df["length"] = np.where(lr != la, (la - lr).abs(), lr)
    df["is_snv"] = (df["variant_type"] == "SNV").astype(np.int8)
    df["is_indel"] = df["variant_type"].isin(["INS", "DEL", "COMPLEX"]).astype(np.int8)
    df["is_pass_or_dot"] = df["filter"].isin(["PASS", "."]).astype(np.int8)
    df["log_dp"] = np.log1p(df["dp"].clip(lower=0))
    df["log_ao"] = np.log1p(df["ao"].clip(lower=0))
    df["log_qa"] = np.log1p(df["qa"].clip(lower=0))
    v = df["vaf"]
    df["germline_het_distance"] = (v - 0.5).abs()
    df["germline_hom_distance"] = (v - 1.0).abs()
    r = cfg["rules"]
    df["somatic_low_vaf_score"] = ((v >= 0.03) & (v < r["het_lo"])).astype(np.int8)
    df["germline_vaf_score"] = (((v >= r["het_lo"]) & (v <= r["het_hi"])) | (v >= r["hom_lo"])).astype(np.int8)
    df["is_chrX_or_chrY"] = df["chr"].isin(["chrX", "chrY", "X", "Y"]).astype(np.int8)

    # --- structural-variant context
    sv = parse_manta(manta_vcf, ann.chroms) if manta_vcf else parse_manta("", ann.chroms)
    pos = df["pos"].to_numpy(np.int64)
    pts_any, _ = _points(sv)
    d_any, _ = _nearest(df["chr"], pos, pts_any)
    df["nearest_sv_distance_any"] = d_any
    df["near_sv_10kb_any"] = (np.nan_to_num(d_any, nan=1e12) <= p["sv_window"]).astype(np.int8)
    svp = sv[sv["is_pass"] == 1].reset_index(drop=True)
    germ = germline_like_breakpoints(svp, control_sv, p["germline_sv_window"], p["germline_sv_min_controls"])
    svk = svp[~germ]
    pts, types = _points(svk)
    d, j = _nearest(df["chr"], pos, pts)
    df["nearest_sv_distance"] = d
    df["near_sv_10kb"] = (np.nan_to_num(d, nan=1e12) <= p["sv_window"]).astype(np.int8)
    df["near_sv_100kb"] = (np.nan_to_num(d, nan=1e12) <= 100000).astype(np.int8)
    df["log_nearest_sv_distance"] = np.log1p(np.nan_to_num(d, nan=1e9))
    nst = np.full(len(df), "", dtype=object)
    chrom_arr = df["chr"].to_numpy(object)
    for c, ty in types.items():
        m = (chrom_arr == c) & (j >= 0)
        nst[m] = ty[j[m]]
    df["nearest_svtype"] = nst
    pts_g, _ = _points(svp[germ])
    dg, _ = _nearest(df["chr"], pos, pts_g)
    df["nearest_sv_germline_like"] = (np.nan_to_num(dg, nan=1e12) <= p["sv_window"]).astype(np.int8)
    LOG.info("%s: %d breakpoints (%d PASS, %d PASS germline-like)", sample, len(sv), len(svp), int(germ.sum()))

    # --- genes, gene sets, ClinVar, regions
    g, gt, gd, rel = ann.genes.annotate(df["chr"].to_numpy(), pos, p["nearest_gene_window"])
    df["gene"], df["gene_type"], df["nearest_gene_distance"], df["gene_relation"] = g, gt, gd, rel
    df["log_nearest_gene_distance"] = np.log1p(np.nan_to_num(gd, nan=1e9))
    genes = df["gene"].to_numpy(object)
    df["is_CH_like_gene"] = ann.sets.flag("ch_like", genes)
    df["is_pediatric_leukemia_driver_gene"] = ann.sets.flag("leukemia_driver", genes)
    df["is_germline_predisposition_gene"] = ann.sets.flag("predisposition", genes)
    sig, pth, ben = clinvar_lookup(ann.clinvar, df["chr"].to_numpy(), pos, df["ref"].to_numpy(), df["alt"].to_numpy())
    df["clinvar_clnsig"], df["clinvar_pathogenic"], df["clinvar_benign"] = sig, pth, ben
    df["in_clinvar"] = (sig != "").astype(np.int8)
    df["in_segdup"] = ann.segdup.contains(df["chr"], pos)
    df["in_blacklist"] = ann.blacklist.contains(df["chr"], pos)
    df["in_difficult"] = ann.difficult.contains(df["chr"], pos)

    # --- evaluation-only annotations (never model inputs)
    df["trinuc_context"], df["substitution"] = trinuc(df, ann.fasta)
    df["gnomad_af"] = np.nan
    if gnomad_dir:
        df = add_gnomad(df, gnomad_dir)
    gaf = df["gnomad_af"].to_numpy(float)
    df["in_gnomad"] = (np.nan_to_num(gaf) > 0).astype(np.int8)
    df["gnomad_log_af"] = np.log10(np.nan_to_num(gaf, nan=0.0) + 1e-6).astype(np.float32)

    # --- control background
    if bg_dir:
        df = add_control_features(df, bg_dir, fmt_ext)

    # --- weak labels, both rule versions
    for ver in ("v1", "v2"):
        lab = L.apply_rules(df, ver, r)
        if cohort == "control":
            lab = L.control_labels(lab)
        for h in ("origin", "role", "event", "conf"):
            df[label_col(h, ver)] = lab[h]
        df[f"weak_reason_{ver}"] = lab["reason"]
    df = df.drop(columns=["fb_type"])
    for c in df.columns:
        if df[c].dtype == np.float64:
            df[c] = df[c].astype(np.float32)
    return df


def add_gnomad(df, gnomad_dir):
    """Join population allele frequencies (exact allele) from per-chromosome tables
    gnomad_<chr>.parquet / .tsv.gz with columns pos, ah (allele hash), af."""
    df["ah"] = allele_hash(df["ref"], df["alt"])
    parts = []
    for c, sub in df.groupby("chr", sort=False):
        f = None
        for e in (".parquet", ".tsv.gz"):
            if (Path(gnomad_dir) / f"gnomad_{c}{e}").exists():
                f = Path(gnomad_dir) / f"gnomad_{c}{e}"
                break
        if f is not None:
            gn = read_table(f)
            if "ah" not in gn:      # raw 5-column dump: chr pos ref alt af
                gn = pd.read_csv(f, sep="\t", header=None, names=["chr", "pos", "ref", "alt", "af"],
                                 dtype={"chr": str, "ref": str, "alt": str}, na_values=["."])
                gn["ah"] = allele_hash(gn["ref"], gn["alt"])
            gn = gn.drop_duplicates(["pos", "ah"])[["pos", "ah", "af"]].rename(columns={"af": "gnomad_af2"})
            sub = sub.drop(columns=["gnomad_af"], errors="ignore").merge(gn, on=["pos", "ah"], how="left")
            sub = sub.rename(columns={"gnomad_af2": "gnomad_af"})
        parts.append(sub)
    return pd.concat(parts, ignore_index=True).drop(columns=["ah"])


def gnomad_table(tsv_in, out_path):
    """bcftools query dump (chr pos ref alt AF, multi-allelics split) -> compact table."""
    from .util import write_table
    gn = pd.read_csv(tsv_in, sep="\t", header=None, names=["chr", "pos", "ref", "alt", "af"],
                     dtype={"chr": str, "ref": str, "alt": str}, na_values=["."])
    gn["ah"] = allele_hash(gn["ref"], gn["alt"])
    gn["af"] = gn["af"].astype(np.float32)
    write_table(gn[["pos", "ah", "af"]], out_path)
    return len(gn)


def feature_columns(groups, drop=(), use_gene_identity=False, extra_drop=()):
    """Numeric and categorical model inputs for a set of feature groups."""
    num, cat = [], []
    for gname in groups:
        if gname in drop:
            continue
        num += FEATURE_GROUPS.get(gname, [])
        cat += CAT_GROUPS.get(gname, [])
    if use_gene_identity and "gene_identity" not in drop:
        cat += CAT_GROUPS["gene_identity"]
    num = [c for c in dict.fromkeys(num) if c not in extra_drop]
    cat = [c for c in dict.fromkeys(cat) if c not in extra_drop]
    return num, cat
