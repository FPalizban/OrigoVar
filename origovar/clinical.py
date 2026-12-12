"""Clinical layers on the leukemia cases (held-out predictions only).

somatic      predicted somatic, resolved (conformal set = {somatic}), coding consequence,
             CIViC evidence by gene + protein change, curated driver genes
germline     predicted germline ClinVar pathogenic / likely pathogenic in predisposition genes
pgx          TPMT / NUDT15 genotypes (positions from ClinVar RS ids), each flagged when the
             variant lies in an allelically imbalanced segment of the leukemic sample, where
             a germline genotype read from that sample is not reliable
ch           CH-like calls in CH genes
signatures   96-channel spectra of predicted somatic vs germline SNVs; COSMIC SBS fit by
             non-negative least squares when a COSMIC matrix is available
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from .annot import Fasta
from .consequence import CDSIndex, annotate_table
from .util import LOG, mkdir, read_gene_list, read_json, read_table, smart_open, write_json

CHANNELS = [f"{a}[{s}]{b}" for s in ("C>A", "C>G", "C>T", "T>A", "T>C", "T>G") for a in "ACGT" for b in "ACGT"]


def civic_table(civic_dir):
    """gene + variant name pairs from any CIViC TSV export found in the folder."""
    rows = []
    for f in sorted(glob.glob(os.path.join(str(civic_dir), "*.tsv"))):
        try:
            t = pd.read_csv(f, sep="\t", dtype=str, low_memory=False, on_bad_lines="skip")
        except Exception:
            continue
        gcol = next((c for c in t.columns if c.lower() in ("gene", "feature_name", "gene_name", "molecular_profile")), None)
        vcol = next((c for c in t.columns if c.lower() in ("variant", "variant_name", "name")), None)
        if gcol and vcol:
            rows.append(t[[gcol, vcol]].rename(columns={gcol: "gene", vcol: "variant"}).assign(source=Path(f).name))
    if not rows:
        return pd.DataFrame(columns=["gene", "variant", "source"])
    t = pd.concat(rows).dropna()
    t["gene"] = t["gene"].str.upper().str.split().str[0]
    t["variant"] = t["variant"].str.upper().str.strip()
    return t.drop_duplicates(["gene", "variant"])


def pgx_positions(clinvar_vcf, rsids):
    want = {r.lower().replace("rs", ""): r for r in rsids}
    out = {}
    with smart_open(clinvar_vcf) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            x = line.split("\t", 8)
            i = x[7].find("RS=")
            if i < 0:
                continue
            rs = x[7][i + 3:].split(";")[0].strip()
            if rs in want:
                c = x[0] if x[0].startswith("chr") else "chr" + x[0]
                out.setdefault(want[rs], []).append((c, int(x[1]), x[3], x[4]))
    return out


def nnls_fit(counts, sig_matrix):
    if counts.sum() == 0:
        return pd.Series(0.0, index=sig_matrix.columns)
    w, _ = nnls(sig_matrix.to_numpy(), counts.to_numpy(float))
    return pd.Series(w / max(w.sum(), 1e-9), index=sig_matrix.columns)


def cosmic_matrix():
    """COSMIC SBS GRCh38 matrix shipped with SigProfilerAssignment, if installed."""
    try:
        import SigProfilerAssignment
        base = Path(SigProfilerAssignment.__file__).parent
        hits = sorted(base.rglob("COSMIC_v3*_SBS_GRCh38.txt"))
        if hits:
            m = pd.read_csv(hits[-1], sep="\t", index_col=0)
            return m.reindex(CHANNELS).fillna(0), hits[-1].name
    except Exception:
        pass
    return None, None


def run(cfg, cases, pred_dir, feat_dir, ctx_dir, ext):
    out = mkdir(Path(cfg["outdir"]) / "results" / "clinical")
    r = cfg["resources"]
    chroms = cfg["reference"]["chromosomes"]
    fasta = Fasta(cfg["reference"]["fasta"])
    cds = CDSIndex(r["gencode_gtf"], set(chroms))
    civ = civic_table(r.get("civic_dir", ""))
    civ_keys = set(zip(civ["gene"], civ["variant"]))
    civ_genes = set(civ["gene"])
    drivers = read_gene_list(r["gene_sets"]["leukemia_driver"])
    cpg = read_gene_list(r["gene_sets"]["predisposition"])
    chg = read_gene_list(r["gene_sets"]["ch_like"])
    pgx = pd.read_csv(r["pgx_variants"], sep="\t")
    pos = pgx_positions(r["clinvar_vcf"], pgx["rsid"].tolist()) if r.get("clinvar_vcf") else {}
    som_rows, germ_rows, pgx_rows, ch_rows, spectra = [], [], [], [], {}
    for s in cases:
        p = read_table(Path(pred_dir) / f"{s}{ext}")
        f = read_table(Path(feat_dir) / f"{s}{ext}", columns=["chr", "pos", "ref", "alt", "vaf", "dp", "ao", "gene",
                                                               "clinvar_clnsig", "clinvar_pathogenic", "substitution",
                                                               "trinuc_context", "ctx_seg_mbaf"])
        d = pd.concat([p.reset_index(drop=True), f.drop(columns=["chr", "pos", "ref", "alt"]).reset_index(drop=True)], axis=1)
        som = d[(d["pred"] == "somatic") & (d["set"] == "somatic")]
        if len(som):
            a = annotate_table(som[["chr", "pos", "ref", "alt"]].reset_index(drop=True), cds, fasta)
            a = pd.concat([a, som[["vaf", "dp", "ao", "p_somatic"]].reset_index(drop=True)], axis=1)
            a = a[a["consequence"].isin(["missense", "stop_gained", "stop_lost", "start_lost", "frameshift",
                                         "inframe_indel", "splice_region"])]
            a["civic_exact"] = [(g.upper(), pc.upper()) in civ_keys for g, pc in zip(a["cds_gene"], a["protein_change"])]
            a["civic_gene"] = a["cds_gene"].str.upper().isin(civ_genes)
            a["driver_gene"] = a["cds_gene"].str.upper().isin(drivers)
            som_rows.append(a.assign(sample_id=s))
        g = d[(d["set"] == "germline") & (d["clinvar_pathogenic"] == 1) & d["gene"].str.upper().isin(cpg)]
        germ_rows.append(g[["chr", "pos", "ref", "alt", "gene", "clinvar_clnsig", "vaf", "dp", "p_germline",
                            "ctx_seg_mbaf"]].assign(sample_id=s))
        ch = d[(d["pred"] == "CH_like") & (d["set"] == "somatic") & d["gene"].str.upper().isin(chg)]
        ch_rows.append(ch[["chr", "pos", "ref", "alt", "gene", "vaf", "dp", "p_CH_like"]].assign(sample_id=s))
        key = d["chr"] + ":" + d["pos"].astype(str) + ":" + d["ref"] + ":" + d["alt"]
        kmap = dict(zip(key, d.index))
        for rr in pgx.itertuples():
            for (c, ps, ref, alt) in pos.get(rr.rsid, []):
                i = kmap.get(f"{c}:{ps}:{ref}:{alt}")
                if i is None:
                    pgx_rows.append({"sample_id": s, "gene": rr.gene, "rsid": rr.rsid, "allele": rr.allele,
                                     "genotype": "not called (reference assumed)", "vaf": np.nan, "dp": np.nan,
                                     "imbalanced_segment": np.nan, "predicted_origin": ""})
                else:
                    v = float(d.at[i, "vaf"])
                    imb = float(d.at[i, "ctx_seg_mbaf"]) if pd.notna(d.at[i, "ctx_seg_mbaf"]) else 0.0
                    pgx_rows.append({"sample_id": s, "gene": rr.gene, "rsid": rr.rsid, "allele": rr.allele,
                                     "genotype": "hom alt" if v >= 0.85 else "het", "vaf": v, "dp": d.at[i, "dp"],
                                     "imbalanced_segment": imb >= 0.05, "predicted_origin": d.at[i, "pred"]})
        for lab in ("somatic", "germline"):
            sn = d[(d["pred"] == lab) & (d["trinuc_context"].astype(str).str.len() == 7)]
            vc = sn["trinuc_context"].value_counts().reindex(CHANNELS).fillna(0)
            spectra[(s, lab)] = vc
    cat = lambda L: pd.concat(L, ignore_index=True) if L else pd.DataFrame()
    som, germ, chx, pg = cat(som_rows), cat(germ_rows), cat(ch_rows), pd.DataFrame(pgx_rows)
    som.to_csv(out / "somatic_coding_resolved.tsv", sep="\t", index=False)
    germ.to_csv(out / "germline_predisposition_plp.tsv", sep="\t", index=False)
    chx.to_csv(out / "ch_like_calls.tsv", sep="\t", index=False)
    pg.to_csv(out / "pgx_genotypes.tsv", sep="\t", index=False)
    spec = pd.DataFrame({f"{s}|{lab}": v for (s, lab), v in spectra.items()})
    spec.to_csv(out / "spectra96.tsv", sep="\t")
    summ = {"n_cases": len(cases), "civic_rows": int(len(civ)),
            "pgx_positions_found": {k: len(v) for k, v in pos.items()}}
    per_case = pd.DataFrame({"sample_id": cases})
    if len(som):
        per_case = per_case.merge(som.groupby("sample_id").agg(
            n_somatic_coding=("pos", "size"), n_driver_gene_hits=("driver_gene", "sum"),
            n_civic_exact=("civic_exact", "sum"), driver_genes=("cds_gene", lambda x: ",".join(sorted(set(
                g for g in x if g.upper() in drivers))))).reset_index(), on="sample_id", how="left")
    if len(germ):
        per_case = per_case.merge(germ.groupby("sample_id").agg(n_germline_plp_cpg=("pos", "size"), plp_genes=(
            "gene", lambda x: ",".join(sorted(set(x))))).reset_index(), on="sample_id", how="left")
    if len(chx):
        per_case = per_case.merge(chx.groupby("sample_id").size().rename("n_ch_like").reset_index(), on="sample_id", how="left")
    if len(pg):
        flag = pg[pg["genotype"] != "not called (reference assumed)"].groupby("sample_id").agg(
            pgx_variants=("rsid", lambda x: ",".join(x)), pgx_unreliable=("imbalanced_segment", lambda x: int(x.astype(str).str.lower().eq("true").sum()))).reset_index()
        per_case = per_case.merge(flag, on="sample_id", how="left")
    tf = []
    for s in cases:
        j = Path(ctx_dir) / f"{s}.context.json"
        tf.append(read_json(j).get("tumor_fraction") if j.exists() else np.nan)
    per_case["tumor_fraction_estimate"] = tf
    per_case.to_csv(out / "per_case_clinical_summary.tsv", sep="\t", index=False)
    m, name = cosmic_matrix()
    if m is not None and len(spec.columns):
        fit = pd.DataFrame({c: nnls_fit(spec[c], m) for c in spec.columns}).T
        fit.to_csv(out / "signature_exposures.tsv", sep="\t")
        summ["cosmic_matrix"] = name
    write_json(summ, out / "clinical_summary.json")
    LOG.info("clinical layers written for %d cases", len(cases))
