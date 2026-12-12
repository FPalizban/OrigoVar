"""Truth sets.

1. Spike-ins into held-out control genomes (BAMSurgeon): exact somatic truth at chosen
   purities, the control's own germline as germline truth, the unspiked BAM as a true
   matched normal.
2. SEQC2 HCC1395 / HCC1395BL tumour-in-normal mixtures: published somatic truth, the
   normal cell line's germline as germline truth.

Every FreeBayes call in a truth sample receives one label:
  somatic / CH_like  - matches a spiked (or SEQC2 truth) somatic variant
  germline           - matches a confident germline call of the matched normal
  artifact           - neither, and nothing at all was called there in the normal
  ambiguous          - anything else (low-confidence normal call, near a spike but
                       represented differently, outside the SEQC2 confident regions);
                       excluded from scoring
"""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from .annot import Fasta, Regions
from .util import LOG, mkdir, read_gene_list, smart_open, write_json
from .vcf import parse_freebayes

AUTOSOMES = [f"chr{i}" for i in range(1, 23)]


# ------------------------------------------------------------------ design ----
def _cds_positions(gtf, genes):
    """All CDS positions (1-based) of the given genes from a GENCODE GTF: list of (chr, start, end)."""
    genes = {g.upper() for g in genes}
    iv = []
    with smart_open(gtf) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            x = line.split("\t", 9)
            if len(x) < 9 or x[2] != "CDS":
                continue
            a = x[8]
            i = a.find('gene_name "')
            if i < 0:
                continue
            g = a[i + 11:a.index('"', i + 11)].upper()
            if g in genes and 'tag "Ensembl_canonical"' in a:
                iv.append((x[0], int(x[3]), int(x[4])))
    return iv


def design_spikes(control_vcf, cfg, seed, out_dir, sample):
    """Write BAMSurgeon variant files for every purity and the truth table."""
    s = cfg["spike"]
    rng = np.random.default_rng(seed)
    fa = Fasta(cfg["reference"]["fasta"])
    auto = [c for c in cfg["reference"]["chromosomes"] if c in AUTOSOMES and fa.length(c) > 0]
    black = Regions(cfg["resources"].get("blacklist_bed"), auto)
    pure = parse_freebayes(control_vcf, auto)[["chr", "pos"]]
    occupied = {c: np.sort(g["pos"].to_numpy(np.int64)) for c, g in pure.groupby("chr")}
    lens = {c: fa.length(c) for c in auto}
    margin = {c: int(min(1_000_000, lens[c] // 10)) for c in auto}
    dmin = int(s["min_distance_to_variant"])
    taken = {c: [] for c in auto}

    def ok(c, p, span=1):
        occ = occupied.get(c, np.array([], np.int64))
        j = np.searchsorted(occ, p)
        for jj in (j - 1, j):
            if 0 <= jj < len(occ) and abs(occ[jj] - p) <= dmin + span:
                return False
        if any(abs(t - p) <= 2 * dmin for t in taken[c]):
            return False
        if black.contains(pd.Series([c]), np.array([p]))[0]:
            return False
        seq = fa.fetch(c, p - 1, p + span + 1).upper()
        return len(seq) == span + 2 and "N" not in seq

    rows = []

    def add_snv(c, p, cat):
        ref = fa.fetch(c, p - 1, p).upper()
        alt = rng.choice([b for b in "ACGT" if b != ref])
        taken[c].append(p)
        rows.append({"chr": c, "pos": p, "type": "SNV", "ref": ref, "alt": alt, "length": 1, "category": cat})

    w = np.array([lens[c] for c in auto], float); w /= w.sum()
    n = 0
    while n < s["n_snv_random"]:
        c = auto[rng.choice(len(auto), p=w)]
        p = int(rng.integers(margin[c], lens[c] - margin[c]))
        if ok(c, p):
            add_snv(c, p, "random"); n += 1
    for key, cat in (("n_snv_driver_cds", "driver_cds"), ("n_snv_ch_cds", "ch_cds")):
        gs = read_gene_list(cfg["resources"]["gene_sets"]["leukemia_driver" if cat == "driver_cds" else "ch_like"])
        iv = [t for t in _cds_positions(cfg["resources"]["gencode_gtf"], gs) if t[0] in auto]
        if not iv:
            LOG.warning("no CDS intervals for %s", cat)
            continue
        size = np.array([e - b + 1 for _, b, e in iv], float)
        n, tries = 0, 0
        while n < s[key] and tries < 100 * s[key]:
            tries += 1
            c, b, e = iv[rng.choice(len(iv), p=size / size.sum())]
            p = int(rng.integers(b, e + 1))
            if ok(c, p):
                add_snv(c, p, cat); n += 1
    n = 0
    while n < s["n_indel_random"]:
        c = auto[rng.choice(len(auto), p=w)]
        p = int(rng.integers(margin[c], lens[c] - margin[c]))
        L = int(rng.integers(1, 11))
        if not ok(c, p, span=L):
            continue
        if rng.random() < 0.5:
            seq = "".join(rng.choice(list("ACGT"), L))
            rows.append({"chr": c, "pos": p, "type": "INS", "ref": ".", "alt": seq, "length": L, "category": "random"})
        else:
            rows.append({"chr": c, "pos": p, "type": "DEL", "ref": fa.fetch(c, p - 1, p - 1 + L).upper(), "alt": ".",
                         "length": L, "category": "random"})
        taken[c].append(p); n += 1
    t = pd.DataFrame(rows)
    t["clone"] = np.where(t["category"] == "ch_cds", "CH",
                          np.where(rng.random(len(t)) < s["subclonal_fraction"], "subclonal", "clonal"))
    t["subclone_scale"] = np.where(t["clone"] == "subclonal", rng.uniform(0.2, 0.7, len(t)), 1.0)
    t["ch_vaf"] = np.where(t["clone"] == "CH", rng.uniform(0.02, 0.12, len(t)), np.nan)
    t = t.sort_values(["chr", "pos"], key=lambda x: x.map(lambda v: auto.index(v)) if x.name == "chr" else x)
    t.insert(0, "spike_id", [f"{sample}_s{i:05d}" for i in range(len(t))])
    out = mkdir(out_dir)
    for pur in s["purities"]:
        tag = f"P{int(round(pur * 100)):02d}"
        v = np.where(t["clone"] == "CH", t["ch_vaf"], pur / 2 * t["subclone_scale"]).clip(0.01, 0.95)
        tt = t.assign(vaf_target=np.round(v, 4), purity=pur)
        tt.to_csv(out / f"truth_{tag}.tsv", sep="\t", index=False)
        snv = tt[tt["type"] == "SNV"]
        with open(out / f"snv_{tag}.txt", "w") as fh:
            for r in snv.itertuples():
                fh.write(f"{r.chr} {r.pos} {r.pos} {r.vaf_target} {r.alt}\n")
        ind = tt[tt["type"] != "SNV"]
        with open(out / f"indel_{tag}.txt", "w") as fh:
            for r in ind.itertuples():
                if r.type == "INS":
                    fh.write(f"{r.chr} {r.pos} {r.pos + 1} {r.vaf_target} INS {r.alt}\n")
                else:
                    fh.write(f"{r.chr} {r.pos} {r.pos + r.length} {r.vaf_target} DEL\n")
    write_json({"sample": sample, "n_spikes": len(t), "by_category": t["category"].value_counts().to_dict(),
                "by_type": t["type"].value_counts().to_dict(), "by_clone": t["clone"].value_counts().to_dict()},
               out / "design.json")
    LOG.info("spike design %s: %d variants", sample, len(t))
    return t


# --------------------------------------------------------------- labelling ----
def _near(chrom, pos, ref_chrom, ref_pos, window):
    """Boolean: is (chrom, pos) within `window` bp of any reference position?"""
    out = np.zeros(len(pos), bool)
    for c in np.unique(chrom):
        rp = np.sort(np.asarray(ref_pos)[np.asarray(ref_chrom) == c])
        if not len(rp):
            continue
        idx = np.where(chrom == c)[0]
        p = pos[idx]
        j = np.searchsorted(rp, p)
        dl = np.abs(p - rp[np.clip(j - 1, 0, len(rp) - 1)])
        dr = np.abs(rp[np.clip(j, 0, len(rp) - 1)] - p)
        out[idx] = np.minimum(dl, dr) <= window
    return out


def label_calls(df, somatic, germ_conf, normal_all, bed=None):
    """Truth label per call. somatic: chr,pos,type,alt[,clone]; germ_conf / normal_all: chr,pos,ref,alt."""
    chrom = df["chr"].to_numpy().astype(str)
    pos = df["pos"].to_numpy(np.int64)
    is_snv = (df["ref"].str.len() == 1) & (df["alt"].str.len() == 1)
    key = df["chr"] + ":" + df["pos"].astype(str) + ":" + df["ref"] + ":" + df["alt"]
    lab = np.full(len(df), "artifact", dtype=object)
    sub = np.full(len(df), "", dtype=object)
    # somatic SNVs: exact position + allele; indels: within 10 bp
    s_snv = somatic[somatic["type"] == "SNV"]
    snv_key = dict(zip(s_snv["chr"] + ":" + s_snv["pos"].astype(str) + ":" + s_snv["alt"], s_snv["clone"]))
    k2 = (df["chr"] + ":" + df["pos"].astype(str) + ":" + df["alt"]).to_numpy()
    hit_snv = np.array([snv_key.get(k) for k in k2], dtype=object)
    s_ind = somatic[somatic["type"] != "SNV"]
    near_ind = _near(chrom, pos, s_ind["chr"].to_numpy(), s_ind["pos"].to_numpy(), 10) & ~is_snv.to_numpy()
    near_any_spike = _near(chrom, pos, somatic["chr"].to_numpy(), somatic["pos"].to_numpy(), 10)
    gset = set(germ_conf["chr"] + ":" + germ_conf["pos"].astype(str) + ":" + germ_conf["ref"] + ":" + germ_conf["alt"])
    in_germ = key.isin(gset).to_numpy()
    npos = normal_all["chr"] + ":" + normal_all["pos"].astype(str)
    in_normal_site = (df["chr"] + ":" + df["pos"].astype(str)).isin(set(npos)).to_numpy()
    near_normal_indel = _near(chrom, pos, normal_all.loc[(normal_all["ref"].str.len() != 1) | (normal_all["alt"].str.len() != 1), "chr"].to_numpy(),
                              normal_all.loc[(normal_all["ref"].str.len() != 1) | (normal_all["alt"].str.len() != 1), "pos"].to_numpy(), 10)
    lab[in_normal_site | near_normal_indel] = "ambiguous"
    lab[in_germ] = "germline"
    lab[near_any_spike & ~in_germ] = "ambiguous"
    som = (hit_snv != None) | near_ind  # noqa: E711
    lab[som] = "somatic"
    clone_ind = np.full(len(df), "", dtype=object)
    if len(s_ind):
        clone_ind[near_ind] = "indel"
    sub[som] = np.where(hit_snv[som] != None, hit_snv[som], clone_ind[som])  # noqa: E711
    lab[(lab == "somatic") & (sub == "CH")] = "CH_like"
    if bed is not None:
        lab[~bed.contains(df["chr"], pos).astype(bool)] = "ambiguous"
    return lab, sub


def germline_sets(normal_vcf, chroms, min_qual=30, min_dp=10, min_ao=3, min_vaf=0.15):
    n = parse_freebayes(normal_vcf, chroms)
    with np.errstate(invalid="ignore", divide="ignore"):
        vaf = n["ao"] / n["dp"]
    conf = n[(n["qual"] >= min_qual) & (n["dp"] >= min_dp) & (n["ao"] >= min_ao) & (vaf >= min_vaf)]
    return conf[["chr", "pos", "ref", "alt"]], n[["chr", "pos", "ref", "alt"]]


def seqc2_somatic(snv_vcf, indel_vcf, chroms):
    rows = []
    for f, ty in ((snv_vcf, "SNV"), (indel_vcf, "INDEL")):
        if not f or not Path(f).exists():
            continue
        with smart_open(f) as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                x = line.split("\t", 6)
                if x[0] not in chroms:
                    continue
                for alt in x[4].split(","):
                    t = "SNV" if len(x[3]) == 1 and len(alt) == 1 else ("INS" if len(alt) > len(x[3]) else "DEL")
                    rows.append({"chr": x[0], "pos": int(x[1]), "type": t, "ref": x[3], "alt": alt, "clone": "clonal"})
    return pd.DataFrame(rows, columns=["chr", "pos", "type", "ref", "alt", "clone"])
