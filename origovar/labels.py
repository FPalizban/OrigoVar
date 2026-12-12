"""Deterministic weak-labelling rules.

v1 = the rule set used for the submitted manuscript (kept so results can be
     compared before/after correction).
v2 = corrected rules:
     * QUAL threshold replaces the FILTER check (FreeBayes leaves FILTER '.', so
       the v1 non-PASS rule never fired);
     * SV context uses PASS, non-germline-like Manta breakpoints only, and gets
       its own role ('sv_context_candidate') instead of 'leukemia_driver_candidate';
     * variants with VAF strictly between the heterozygous and homozygous
       windows get an explicit origin 'allelic_imbalance' instead of falling
       into 'unknown' (in v1 this gap became the whole 'unknown' layer);
     * 'unknown' is kept only for missing evidence.
Rules are vectorised with np.select; the first matching condition wins.
"""
from __future__ import annotations

import numpy as np

ORIGIN_V1 = ["likely_artifact", "likely_germline", "likely_leukemia_somatic", "likely_CH_like",
             "likely_somatic_passenger", "sv_proximal_candidate", "unknown"]
ROLE_V1 = ["artifact", "benign_or_private_germline", "predisposition_candidate", "leukemia_driver_candidate",
           "CH_recurrent_candidate", "passenger_or_VUS", "unknown"]
ORIGIN_V2 = ["likely_artifact", "likely_germline", "likely_leukemia_somatic", "likely_CH_like",
             "likely_somatic_passenger", "sv_context_candidate", "allelic_imbalance", "unknown"]
ROLE_V2 = ["artifact", "benign_or_private_germline", "predisposition_candidate", "leukemia_driver_candidate",
           "CH_recurrent_candidate", "sv_context_candidate", "passenger_or_VUS", "allelic_imbalance_or_cnv",
           "unknown"]
EVENT = ["SNV", "INS", "DEL", "MNV", "COMPLEX", "SV_proximal_SNV_indel"]
CONF = ["tier1_strong", "tier2_moderate", "tier3_exploratory", "tier4_unknown"]


def classes(version):
    if version == "v1":
        return {"origin": ORIGIN_V1, "role": ROLE_V1, "event": EVENT, "conf": CONF}
    return {"origin": ORIGIN_V2, "role": ROLE_V2, "event": EVENT, "conf": CONF}


def _arr(df, c, default=np.nan, dtype=float):
    return df[c].to_numpy(dtype=dtype) if c in df else np.full(len(df), default, dtype=dtype)


def apply_rules(df, version, r):
    """Return dict of label arrays: origin, role, conf, reason, event."""
    dp, ao, vaf = _arr(df, "dp"), _arr(df, "ao"), _arr(df, "vaf")
    mqm, sb, qual = _arr(df, "mqm"), _arr(df, "alt_strand_balance"), _arr(df, "qual")
    drv = _arr(df, "is_pediatric_leukemia_driver_gene", 0, int).astype(bool)
    ch = _arr(df, "is_CH_like_gene", 0, int).astype(bool)
    cpg = _arr(df, "is_germline_predisposition_gene", 0, int).astype(bool)
    path = _arr(df, "clinvar_pathogenic", 0, int).astype(bool)
    benign = _arr(df, "clinvar_benign", 0, int).astype(bool)
    with np.errstate(invalid="ignore"):
        missing = np.isnan(dp) | np.isnan(ao) | np.isnan(vaf)
        low_support = (dp < r["min_dp"]) | (ao < r["min_ao"])
        germ_vaf = ((vaf >= r["het_lo"]) & (vaf <= r["het_hi"])) | (vaf >= r["hom_lo"])
        very_low = (vaf < r["very_low_vaf"]) & ((ao < 5) | (~np.isnan(sb) & (sb < 0.10)))
        low_mq = (~np.isnan(mqm)) & (mqm < 20) & (vaf < 0.10)
        drv_vaf = (vaf >= 0.03) & (vaf <= r["het_hi"])
        ch_vaf = (vaf >= 0.02) & (vaf <= 0.25)
        somatic_vaf = (vaf >= 0.03) & (vaf < r["het_lo"])
        if version == "v1":
            non_pass = _arr(df, "is_pass_or_dot", 1, int) == 0
            near = _arr(df, "near_sv_10kb_any", 0, int).astype(bool)
            conds = [missing, low_support, non_pass, very_low, low_mq,
                     cpg & path & germ_vaf, cpg & germ_vaf, benign & germ_vaf,
                     drv & drv_vaf, ch & ch_vaf, near & drv_vaf, somatic_vaf, germ_vaf]
            out = [("unknown", "unknown", "tier4_unknown", "missing_evidence"),
                   ("likely_artifact", "artifact", "tier2_moderate", "low_depth_or_alt_support"),
                   ("likely_artifact", "artifact", "tier2_moderate", "non_pass_filter"),
                   ("likely_artifact", "artifact", "tier1_strong", "very_low_vaf_or_strand_biased"),
                   ("likely_artifact", "artifact", "tier2_moderate", "low_mapping_quality_low_vaf"),
                   ("likely_germline", "predisposition_candidate", "tier1_strong", "cpg_clinvar_pathogenic_germline_vaf"),
                   ("likely_germline", "predisposition_candidate", "tier2_moderate", "cpg_gene_germline_vaf"),
                   ("likely_germline", "benign_or_private_germline", "tier2_moderate", "clinvar_benign_germline_vaf"),
                   ("likely_leukemia_somatic", "leukemia_driver_candidate", "tier2_moderate", "driver_gene_somatic_or_mixed_vaf"),
                   ("likely_CH_like", "CH_recurrent_candidate", "tier2_moderate", "CH_gene_low_vaf"),
                   ("sv_proximal_candidate", "leukemia_driver_candidate", "tier2_moderate", "within_10kb_of_SV_breakpoint"),
                   ("likely_somatic_passenger", "passenger_or_VUS", "tier3_exploratory", "somatic_vaf_no_catalog_support"),
                   ("likely_germline", "benign_or_private_germline", "tier3_exploratory", "germline_like_vaf_no_catalog_support")]
            default = ("unknown", "unknown", "tier4_unknown", "ambiguous_tumor_only")
            near_event = near
        else:
            low_qual = (~np.isnan(qual)) & (qual < r["min_qual"])
            near = _arr(df, "near_sv_10kb", 0, int).astype(bool)          # PASS, non-germline SVs
            imbalance = (vaf > r["het_hi"]) & (vaf < r["hom_lo"])
            conds = [missing, low_support, low_qual, very_low, low_mq,
                     cpg & path & germ_vaf, cpg & germ_vaf, benign & germ_vaf,
                     drv & drv_vaf, ch & ch_vaf, near & drv_vaf, somatic_vaf, germ_vaf, imbalance]
            out = [("unknown", "unknown", "tier4_unknown", "missing_evidence"),
                   ("likely_artifact", "artifact", "tier2_moderate", "low_depth_or_alt_support"),
                   ("likely_artifact", "artifact", "tier2_moderate", "low_qual"),
                   ("likely_artifact", "artifact", "tier1_strong", "very_low_vaf_or_strand_biased"),
                   ("likely_artifact", "artifact", "tier2_moderate", "low_mapping_quality_low_vaf"),
                   ("likely_germline", "predisposition_candidate", "tier1_strong", "cpg_clinvar_pathogenic_germline_vaf"),
                   ("likely_germline", "predisposition_candidate", "tier2_moderate", "cpg_gene_germline_vaf"),
                   ("likely_germline", "benign_or_private_germline", "tier2_moderate", "clinvar_benign_germline_vaf"),
                   ("likely_leukemia_somatic", "leukemia_driver_candidate", "tier2_moderate", "driver_gene_somatic_or_mixed_vaf"),
                   ("likely_CH_like", "CH_recurrent_candidate", "tier2_moderate", "CH_gene_low_vaf"),
                   ("sv_context_candidate", "sv_context_candidate", "tier3_exploratory", "near_pass_somatic_like_sv"),
                   ("likely_somatic_passenger", "passenger_or_VUS", "tier3_exploratory", "somatic_vaf_no_catalog_support"),
                   ("likely_germline", "benign_or_private_germline", "tier3_exploratory", "germline_like_vaf_no_catalog_support"),
                   ("allelic_imbalance", "allelic_imbalance_or_cnv", "tier3_exploratory", "vaf_between_het_and_hom")]
            default = ("unknown", "unknown", "tier4_unknown", "ambiguous_tumor_only")
            near_event = near
    res = {}
    for k, name in enumerate(["origin", "role", "conf", "reason"]):
        res[name] = np.select(conds, [o[k] for o in out], default=default[k]).astype(object)
    vt = df["variant_type"].to_numpy(dtype=object)
    res["event"] = np.where(near_event, "SV_proximal_SNV_indel", vt).astype(object)
    return res


def control_labels(lab):
    """Labels for control rows (V3 controls-in-training): no leukemia interpretation."""
    o = lab["origin"].copy()
    o[np.isin(o, ["likely_leukemia_somatic", "sv_proximal_candidate", "sv_context_candidate"])] = "likely_somatic_passenger"
    r = lab["role"].copy()
    r[np.isin(r, ["leukemia_driver_candidate", "sv_context_candidate"])] = "passenger_or_VUS"
    return {**lab, "origin": o, "role": r}


# Features that directly encode a rule condition (hidden in the 'label_disjoint' feature set).
RULE_INPUT_FEATURES = [
    "is_pediatric_leukemia_driver_gene", "is_CH_like_gene", "is_germline_predisposition_gene",
    "in_clinvar", "clinvar_pathogenic", "clinvar_benign", "near_sv_10kb", "near_sv_10kb_any",
    "somatic_low_vaf_score", "germline_vaf_score", "is_pass_or_dot",
]

# Strict label-disjoint set: additionally hides every variable from which a rule
# input can be recomputed (VAF, depth and ALT/REF counts in any form, QUAL, MQM,
# strand counts, genotype, genotype odds, SV distances). What is left is evidence
# the rules never look at: read-position/strand ratios, base qualities, control
# background, region class, variant shape and gene type/distance.
RULE_DERIVABLE_FEATURES = RULE_INPUT_FEATURES + [
    "vaf", "germline_het_distance", "germline_hom_distance", "dp", "ao", "ro", "qa", "qr", "log_dp", "log_ao",
    "log_qa", "qual", "mqm", "mq_delta_alt_ref", "alt_strand_balance", "alt_strand_bias_proxy", "saf", "sar",
    "srf", "srr", "rpl", "rpr", "odds", "gt", "near_sv_100kb", "nearest_sv_distance", "log_nearest_sv_distance",
    "nearest_sv_distance_any", "nearest_svtype", "nearest_sv_germline_like",
]


# =============================================================================
# Labeling functions for the label model (weak supervision, view A only).
# Each function votes for one class or abstains (-1). They read only view-A
# evidence: VAF, depth, ALT count, QUAL, population frequency, curated gene
# lists, ClinVar and structural-variant proximity. The end model's view B
# (read-level QC, control background, region, sequence shape) is never used here.
# =============================================================================
ORIGIN = ["germline", "somatic", "CH_like", "artifact"]
GERM, SOM, CH, ART = range(4)


def _num(df, c, fill=np.nan):
    return df[c].to_numpy(dtype=float) if c in df else np.full(len(df), fill)


def labeling_functions(df, r):
    """Return (names, votes[n_rows, n_lfs]) with class indices or -1."""
    v, dp, ao, q = _num(df, "vaf"), _num(df, "dp"), _num(df, "ao"), _num(df, "qual")
    gaf = _num(df, "gnomad_af")
    in_pop = np.nan_to_num(gaf, nan=0) >= r["gnomad_common"]
    absent_pop = ~(np.nan_to_num(gaf, nan=0) > 0)
    support = (np.nan_to_num(dp) >= r["min_dp"]) & (np.nan_to_num(ao) >= r["min_ao"]) & (np.nan_to_num(q) >= r["min_qual"])
    drv = _num(df, "is_pediatric_leukemia_driver_gene", 0) > 0
    chg = _num(df, "is_CH_like_gene", 0) > 0
    cpg = _num(df, "is_germline_predisposition_gene", 0) > 0
    clp = _num(df, "clinvar_pathogenic", 0) > 0
    nsv = _num(df, "near_sv_10kb", 0) > 0
    het = (v >= r["het_lo"]) & (v <= r["het_hi"])
    hom = v >= r["hom_lo"]
    llr = _num(df, "llr_germ_vs_som")                      # sample-context read-count log-likelihood ratio
    llr_t = r.get("context_llr", 4.0)
    rules = [
        ("lf_low_support", (np.nan_to_num(dp) < r["min_dp"]) | (np.nan_to_num(ao) < r["min_ao"]), ART),
        ("lf_low_qual", np.nan_to_num(q) < r["min_qual"], ART),
        ("lf_very_low_vaf", np.nan_to_num(v, nan=1) < r["very_low_vaf"], ART),
        ("lf_het_window", support & het, GERM),
        ("lf_hom_window", support & hom, GERM),
        ("lf_population", support & in_pop, GERM),
        ("lf_cpg_pathogenic", support & cpg & clp & (het | hom), GERM),
        ("lf_low_vaf_private", support & absent_pop & (v >= r["somatic_vaf_lo"]) & (v < r["somatic_vaf_hi"]), SOM),
        ("lf_driver_private", support & absent_pop & drv & (v < r["het_hi"]), SOM),
        ("lf_sv_context", support & absent_pop & nsv & (v < r["het_hi"]), SOM),
        ("lf_ch_gene_low_vaf", support & absent_pop & chg & (v >= r["ch_vaf_lo"]) & (v < r["ch_vaf_hi"]), CH),
        ("lf_context_germline", support & (np.nan_to_num(llr) > llr_t), GERM),
        ("lf_context_somatic", support & absent_pop & (np.nan_to_num(llr) < -llr_t), SOM),
    ]
    names = [n for n, _, _ in rules]
    votes = np.full((len(df), len(rules)), -1, dtype=np.int8)
    for j, (_, m, c) in enumerate(rules):
        votes[np.asarray(m, bool), j] = c
    return names, votes


RULE_TO_ORIGIN = {"likely_artifact": ART, "likely_germline": GERM, "allelic_imbalance": GERM,
                  "likely_leukemia_somatic": SOM, "likely_somatic_passenger": SOM, "sv_context_candidate": SOM,
                  "sv_proximal_candidate": SOM, "likely_CH_like": CH}


def rules_as_origin(labels):
    """Map rule-set origin labels (v1/v2) onto the 4-class scheme; unknown -> -1."""
    return np.array([RULE_TO_ORIGIN.get(x, -1) for x in labels], dtype=np.int8)
