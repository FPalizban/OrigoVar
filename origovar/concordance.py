"""External gene-catalog concordance, controlled for circularity and gene length.

For every framework gene set x external gene set:
  * Fisher exact test on the framework background (genes with >= 1 variant);
  * the same test after removing ALL seed genes (driver, CH-like, predisposition
    lists used by the labelling rules) from sets and background;
  * a gene-length-matched permutation test (random sets drawn within length
    deciles), because long genes carry more variants and SV breakpoints.
External lists are validated against GENCODE gene names; a list where < 50% of
entries are gene symbols (e.g. text parsed from a workbook) is reported and skipped.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from .annot import GeneIndex
from .util import LOG, mkdir, read_gene_list, write_json


def _sets(cfg, g):
    c = cfg["concordance"]
    s = {}
    for name, d in c["framework_sets"].items():
        x = g[g["pred_origin"].isin(d["classes"]) & (g["n_samples"] >= d["min_samples"])]
        s[name] = set(x["gene"])
    return s


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def run(cfg, gene_table):
    out = mkdir(Path(cfg["outdir"]) / "results" / "cohort")
    c = cfg["concordance"]
    ext_dir = cfg["resources"].get("external_gene_sets")
    if not ext_dir or not Path(ext_dir).exists():
        LOG.warning("concordance: no external gene-set folder configured; skipped")
        pd.DataFrame(columns=["framework_set", "external_set", "mode"]).to_csv(
            out / "concordance_results.tsv", sep="\t", index=False)
        return
    gi = GeneIndex(cfg["resources"]["gencode_gtf"])
    valid = set(gi.genes["gene"])
    glen = gi.gene_lengths()
    background = set(gene_table["gene"]) & valid
    seed = set()
    for k in ("leukemia_driver", "ch_like", "predisposition"):
        seed |= read_gene_list(cfg["resources"]["gene_sets"][k])
    fw = {k: v & background for k, v in _sets(cfg, gene_table).items()}
    ext_sets, qc = {}, []
    for f in sorted(Path(ext_dir).glob("*.txt")):
        raw = read_gene_list(f)
        ok = raw & valid
        frac = len(ok) / max(len(raw), 1)
        use = frac >= 0.5 and len(ok) >= 5
        qc.append({"external_set": f.stem, "n_entries": len(raw), "n_valid_symbols": len(ok),
                   "frac_valid": frac, "used": use, "n_in_background": len(ok & background)})
        if use:
            ext_sets[f.stem] = ok
    pd.DataFrame(qc).to_csv(out / "concordance_external_set_qc.tsv", sep="\t", index=False)

    bg = sorted(background)
    lens = glen.reindex(bg).fillna(glen.median()).to_numpy()
    dec = pd.qcut(lens, 10, labels=False, duplicates="drop")
    bins = {b: np.array(bg)[dec == b] for b in np.unique(dec)}
    gene_bin = dict(zip(bg, dec))
    rng = np.random.default_rng(cfg["seed"])
    rows = []
    for fn, fs in fw.items():
        for en, es in ext_sets.items():
            for mode in ("all_genes", "seed_genes_excluded"):
                B = background - seed if mode == "seed_genes_excluded" else background
                A, E = fs & B, es & B
                a = len(A & E); b = len(A - E); c_ = len(E - A); d = len(B) - a - b - c_
                if len(A) == 0 or len(E) == 0:
                    rows.append({"framework_set": fn, "external_set": en, "mode": mode, "n_framework": len(A),
                                 "n_external": len(E), "n_background": len(B), "overlap": a})
                    continue
                orr, p = fisher_exact([[a, b], [c_, d]], alternative="greater")
                # length-matched permutation
                nperm = int(c.get("n_permutations", 2000))
                comp = [gene_bin[gname] for gname in A if gname in gene_bin]
                cb = pd.Series(comp).value_counts()
                Eb = {k: np.isin(v, list(E)) for k, v in bins.items()}
                Bb = {k: np.isin(v, list(B)) for k, v in bins.items()}
                null = np.zeros(nperm)
                for k_bin, n_k in cb.items():
                    pool = np.where(Bb[k_bin])[0]
                    if len(pool) == 0:
                        continue
                    hits = Eb[k_bin][pool]
                    n_k = min(n_k, len(pool))
                    for i in range(nperm):
                        null[i] += hits[rng.choice(len(pool), n_k, replace=False)].sum()
                p_perm = (1 + (null >= a).sum()) / (nperm + 1)
                rows.append({"framework_set": fn, "external_set": en, "mode": mode, "n_framework": len(A),
                             "n_external": len(E), "n_background": len(B), "overlap": a, "odds_ratio": orr,
                             "p_fisher": p, "expected_overlap_length_matched": float(null.mean()),
                             "p_length_matched_permutation": p_perm,
                             "overlap_genes": ",".join(sorted(A & E)[:200])})
    res = pd.DataFrame(rows)
    if "p_fisher" in res:
        for mode in res["mode"].unique():
            m = (res["mode"] == mode) & res["p_fisher"].notna()
            res.loc[m, "fdr_fisher"] = bh(res.loc[m, "p_fisher"])
            res.loc[m, "fdr_length_matched"] = bh(res.loc[m, "p_length_matched_permutation"])
    res.to_csv(out / "concordance_results.tsv", sep="\t", index=False)
    write_json({"framework_sets": {k: len(v) for k, v in fw.items()}, "n_background": len(background),
                "n_seed_genes_in_background": len(seed & background)}, out / "concordance_overview.json")
    LOG.info("concordance: %d tests", len(res))
