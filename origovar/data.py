"""Feature views, preprocessing and patient-level folds.

View A  - the evidence the labeling functions read (VAF, depth, ALT count, QUAL,
          population frequency, gene lists, ClinVar, SV proximity).
View B  - evidence the labels never read: read-level QC ratios, strand/position
          tests, mapping quality, control background, region class, variant shape.
context - sample-aware read-count likelihoods (tumour fraction, local allelic balance).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .context import CONTEXT_COLS

VIEW_A = ["vaf", "dp", "ao", "log_dp", "log_ao", "qual", "odds", "germline_het_distance", "germline_hom_distance",
          "gnomad_log_af", "in_gnomad", "is_CH_like_gene", "is_pediatric_leukemia_driver_gene",
          "is_germline_predisposition_gene", "in_clinvar", "clinvar_pathogenic", "clinvar_benign", "near_sv_10kb",
          "near_sv_100kb", "log_nearest_sv_distance", "nearest_sv_germline_like"]
VIEW_B = ["alt_qual_per_alt_read", "ref_qual_per_ref_read", "mqm", "mqmr", "mq_delta_alt_ref", "alt_strand_balance",
          "alt_strand_bias_proxy", "read_pos_balance", "paired", "epp", "rpp", "sap", "srp", "run",
          "length", "is_snv", "is_indel", "is_chrX_or_chrY", "log_nearest_gene_distance",
          "control_seen_count", "control_seen_fraction", "control_median_vaf", "control_max_vaf",
          "control_median_qual", "control_pass_fraction", "control_low_vaf_fraction",
          "control_somatic_range_fraction", "control_germline_vaf_fraction", "control_common_germline_score",
          "control_artifact_recurrence_score", "control_site_seen_count", "control_site_seen_fraction",
          "control_variant_seen", "control_site_seen", "control_background_score", "control_common_background_flag",
          "in_segdup", "in_blacklist", "in_difficult"]
VIEW_B_CAT = ["variant_type", "gene_type", "gene_relation"]
VIEW_A_CAT = []
CONTEXT = CONTEXT_COLS
KEYS = ["sample_id", "chr", "pos", "ref", "alt"]


def view_columns(views):
    num, cat = [], []
    if "A" in views:
        num += VIEW_A; cat += VIEW_A_CAT
    if "B" in views:
        num += VIEW_B; cat += VIEW_B_CAT
    if "context" in views:
        num += CONTEXT
    return list(dict.fromkeys(num)), list(dict.fromkeys(cat))


class Preprocessor:
    """Standardise numeric columns (+ missing indicators) and one-hot encode small categoricals."""

    def fit(self, df, num_cols, cat_cols, max_levels=30):
        self.num_cols, self.cat_cols = [c for c in num_cols if c in df], [c for c in cat_cols if c in df]
        x = df[self.num_cols].astype(np.float64).replace([np.inf, -np.inf], np.nan)
        self.mean = x.mean().fillna(0).to_numpy()
        sd = x.std().fillna(1).to_numpy()
        self.std = np.where(sd > 0, sd, 1.0)
        self.miss_cols = [c for c in self.num_cols if x[c].isna().mean() > 0.001]
        self.levels = {c: list(df[c].astype(str).value_counts().index[:max_levels]) for c in self.cat_cols}
        return self

    def transform(self, df):
        x = np.column_stack([df[c].to_numpy(dtype=np.float64) if c in df else np.full(len(df), np.nan)
                             for c in self.num_cols]) if self.num_cols else np.zeros((len(df), 0))
        x = np.where(np.isfinite(x), x, np.nan)
        miss = np.column_stack([np.isnan(x[:, self.num_cols.index(c)]) for c in self.miss_cols]) \
            if self.miss_cols else np.zeros((len(df), 0), bool)
        x = np.where(np.isnan(x), self.mean, x)
        x = np.clip((x - self.mean) / self.std, -8, 8)
        parts = [x, miss.astype(np.float64)]
        for c in self.cat_cols:
            v = df[c].astype(str).to_numpy() if c in df else np.full(len(df), "")
            parts.append(np.column_stack([(v == l) for l in self.levels[c]]).astype(np.float64)
                         if self.levels[c] else np.zeros((len(df), 0)))
        return np.hstack(parts).astype(np.float32)

    @property
    def names(self):
        return (self.num_cols + [f"missing:{c}" for c in self.miss_cols]
                + [f"{c}={l}" for c in self.cat_cols for l in self.levels[c]])

    def to_dict(self):
        return {"num_cols": self.num_cols, "cat_cols": self.cat_cols, "mean": self.mean.tolist(),
                "std": self.std.tolist(), "miss_cols": self.miss_cols, "levels": self.levels}

    @classmethod
    def from_dict(cls, d):
        p = cls()
        p.num_cols, p.cat_cols, p.miss_cols, p.levels = d["num_cols"], d["cat_cols"], d["miss_cols"], d["levels"]
        p.mean, p.std = np.array(d["mean"]), np.array(d["std"])
        return p


def make_folds(samples, k, seed, val_fraction):
    """Patient-level folds: each case is a test patient exactly once; validation patients
    (early stopping, temperature, calibration) come from that fold's training patients."""
    rng = np.random.default_rng(seed)
    s = list(rng.permutation(sorted(samples)))
    k = min(k, len(s))
    test_sets = [s[i::k] for i in range(k)]
    folds = []
    for i, test in enumerate(test_sets):
        rest = [x for x in s if x not in test]
        nv = max(1, int(round(val_fraction * len(rest))))
        val = list(rng.permutation(rest)[:nv])
        folds.append({"fold": i, "test": sorted(test), "val": sorted(val),
                      "train": sorted(x for x in rest if x not in val)})
    return folds
