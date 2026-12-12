"""Annotation resources: GENCODE genes, gene sets, ClinVar, BED regions, FASTA context.

All lookups are vectorised per chromosome (numpy searchsorted), so genome-wide
tables of tens of millions of variants annotate in minutes.
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .util import LOG, read_gene_list, smart_open

_ATTR = re.compile(r'(\S+) "([^"]*)"')


def _alias(c):
    c = str(c)
    return c[3:] if c.startswith("chr") else "chr" + c


class GeneIndex:
    """Gene overlap / nearest-gene lookup built from a GENCODE GTF ('gene' lines)."""

    def __init__(self, gtf, chroms=None):
        rows = []
        chroms = set(chroms) if chroms else None
        with smart_open(gtf) as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                x = line.split("\t", 8)
                if len(x) < 9 or x[2] != "gene":
                    continue
                c = x[0]
                if chroms is not None and c not in chroms and _alias(c) not in chroms:
                    continue
                a = dict(_ATTR.findall(x[8]))
                name = (a.get("gene_name") or a.get("gene_id") or "").upper()
                rows.append((c, int(x[3]), int(x[4]), name, a.get("gene_type", a.get("gene_biotype", ""))))
        g = pd.DataFrame(rows, columns=["chr", "start", "end", "gene", "gene_type"])
        if g.empty:
            raise SystemExit(f"no gene records read from {gtf}")
        g["length"] = g["end"] - g["start"] + 1
        self.genes = g
        self.n_chrom = g["chr"].nunique()
        LOG.info("GTF: %d genes on %d chromosomes", len(g), self.n_chrom)
        self._build()

    def _build(self):
        self.seg = {}
        self.near = {}
        prio = {"protein_coding": 0, "lncRNA": 1}
        for c, g in self.genes.groupby("chr"):
            g = g.assign(p=g["gene_type"].map(prio).fillna(2)).sort_values(["p", "length"])
            # segment the chromosome so each segment carries its best overlapping gene
            bps = np.unique(np.concatenate([g["start"].to_numpy(), g["end"].to_numpy() + 1]))
            seg_gene = np.full(len(bps), "", dtype=object)
            seg_type = np.full(len(bps), "", dtype=object)
            filled = np.zeros(len(bps), dtype=bool)
            for s, e, name, gt in zip(g["start"], g["end"], g["gene"], g["gene_type"]):
                i0 = np.searchsorted(bps, s)
                i1 = np.searchsorted(bps, e + 1)
                sl = slice(i0, i1)
                free = ~filled[sl]
                if free.any():
                    idx = np.arange(i0, i1)[free]
                    seg_gene[idx] = name
                    seg_type[idx] = gt
                    filled[idx] = True
            self.seg[c] = (bps, seg_gene, seg_type)
            gs = g.sort_values("start")
            ge = g.sort_values("end")
            self.near[c] = (gs["start"].to_numpy(), gs["gene"].to_numpy(), gs["gene_type"].to_numpy(),
                            ge["end"].to_numpy(), ge["gene"].to_numpy(), ge["gene_type"].to_numpy())

    def annotate(self, chrom, pos, window=100000):
        """Return gene, gene_type, distance (0 = overlap), relation for each position."""
        n = len(pos)
        gene = np.full(n, "", dtype=object)
        gtype = np.full(n, "", dtype=object)
        dist = np.full(n, np.nan)
        rel = np.full(n, "intergenic", dtype=object)
        chrom = np.asarray(chrom).astype(str)
        pos = np.asarray(pos, dtype=np.int64)
        for c in np.unique(chrom):
            key = c if c in self.seg else _alias(c)
            if key not in self.seg:
                continue
            idx = np.where(chrom == c)[0]
            p = pos[idx]
            bps, sg, st = self.seg[key]
            j = np.searchsorted(bps, p, side="right") - 1
            ok = j >= 0
            ov = np.zeros(len(p), dtype=bool)
            ov[ok] = sg[j[ok]] != ""
            gene[idx[ov]] = sg[j[ov]]
            gtype[idx[ov]] = st[j[ov]]
            dist[idx[ov]] = 0
            rel[idx[ov]] = "overlap"
            # nearest gene for the rest
            s, sn, stp, e, en, etp = self.near[key]
            rest = ~ov
            pr = p[rest]
            k = np.searchsorted(s, pr)                       # next gene starting after pos
            d_down = np.where(k < len(s), s[np.minimum(k, len(s) - 1)] - pr, np.inf)
            m = np.searchsorted(e, pr) - 1                   # previous gene ending before pos
            d_up = np.where(m >= 0, pr - e[np.maximum(m, 0)], np.inf)
            use_down = d_down <= d_up
            d = np.where(use_down, d_down, d_up)
            nm = np.where(use_down, sn[np.minimum(k, len(s) - 1)], en[np.maximum(m, 0)])
            nt = np.where(use_down, stp[np.minimum(k, len(s) - 1)], etp[np.maximum(m, 0)])
            ridx = idx[rest]
            fin = np.isfinite(d)
            dist[ridx[fin]] = d[fin]
            close = fin & (d <= window)
            gene[ridx[close]] = nm[close]
            gtype[ridx[close]] = nt[close]
            rel[ridx[close]] = "nearest"
        return gene, gtype, dist, rel

    def gene_lengths(self):
        return self.genes.groupby("gene")["length"].max()


class GeneSets:
    def __init__(self, cfg_sets):
        self.sets = {k: read_gene_list(v) for k, v in cfg_sets.items()}
        for k, v in self.sets.items():
            LOG.info("gene set %s: %d genes", k, len(v))
            if not v:
                LOG.warning("gene set %s is empty", k)

    def flag(self, name, genes):
        s = self.sets.get(name, set())
        return np.fromiter((g in s for g in genes), dtype=np.int8, count=len(genes))


def load_clinvar(path, chroms):
    """dict chrom -> dict (pos, ref, alt) -> CLNSIG (lower case)."""
    out = defaultdict(dict)
    if not path:
        return out
    chroms = set(chroms)
    n = 0
    with smart_open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            x = line.split("\t", 8)
            c = x[0] if x[0].startswith("chr") else "chr" + x[0]
            if c not in chroms:
                continue
            m = re.search(r"CLNSIG=([^;\t]+)", x[7])
            if not m:
                continue
            sig = m.group(1).lower()
            for alt in x[4].split(","):
                out[c][(int(x[1]), x[3], alt)] = sig
                n += 1
    LOG.info("ClinVar: %d allele records on analysis chromosomes", n)
    return out


def clinvar_lookup(cv, chrom, pos, ref, alt):
    sig = np.full(len(pos), "", dtype=object)
    for i, (c, p, r, a) in enumerate(zip(chrom, pos, ref, alt)):
        d = cv.get(c)
        if d:
            sig[i] = d.get((p, r, a), "")
    path = np.array([("pathogenic" in s and "conflicting" not in s) for s in sig], dtype=np.int8)
    benign = np.array([("benign" in s and "pathogenic" not in s) for s in sig], dtype=np.int8)
    return sig, path, benign


class Regions:
    """Union of BED intervals; membership by searchsorted on merged intervals."""

    def __init__(self, path, chroms=None):
        self.iv = {}
        if not path or not Path(path).exists():
            if path:
                LOG.warning("region file missing: %s", path)
            return
        rows = []
        with smart_open(path) as fh:
            for line in fh:
                if line.startswith(("#", "track", "browser")):
                    continue
                x = line.split("\t")
                if len(x) < 3:
                    continue
                c = x[0] if x[0].startswith("chr") else "chr" + x[0]
                if chroms and c not in chroms:
                    continue
                try:
                    rows.append((c, int(x[1]), int(x[2])))
                except ValueError:
                    continue
        df = pd.DataFrame(rows, columns=["chr", "s", "e"])
        for c, g in df.groupby("chr"):
            g = g.sort_values("s")
            s, e = g["s"].to_numpy(), g["e"].to_numpy()
            ms, me = [s[0]], [e[0]]
            for a, b in zip(s[1:], e[1:]):
                if a <= me[-1]:
                    me[-1] = max(me[-1], b)
                else:
                    ms.append(a)
                    me.append(b)
            self.iv[c] = (np.array(ms), np.array(me))

    def contains(self, chrom, pos):
        out = np.zeros(len(pos), dtype=np.int8)
        chrom = np.asarray(chrom).astype(str)
        p0 = np.asarray(pos, dtype=np.int64) - 1
        for c in np.unique(chrom):
            if c not in self.iv:
                continue
            idx = np.where(chrom == c)[0]
            s, e = self.iv[c]
            j = np.searchsorted(s, p0[idx], side="right") - 1
            ok = j >= 0
            out[idx[ok]] = (p0[idx[ok]] < e[j[ok]]).astype(np.int8)
        return out


class Fasta:
    """Minimal indexed FASTA reader (.fai) for trinucleotide context."""

    def __init__(self, path):
        self.path = path
        self.idx = {}
        if not path:
            return
        with open(str(path) + ".fai") as fh:
            for line in fh:
                n, ln, off, lb, lbytes = line.split("\t")[:5]
                self.idx[n] = (int(ln), int(off), int(lb), int(lbytes))
        self.fh = open(path, "rb")

    def fetch(self, chrom, start0, end0):
        if chrom not in self.idx:
            return ""
        ln, off, lb, lbytes = self.idx[chrom]
        start0, end0 = max(0, start0), min(ln, end0)
        if end0 <= start0:
            return ""
        b0 = off + (start0 // lb) * lbytes + start0 % lb
        b1 = off + (end0 // lb) * lbytes + end0 % lb
        self.fh.seek(b0)
        return self.fh.read(b1 - b0).replace(b"\n", b"").replace(b"\r", b"").decode().upper()

    def chrom_seq(self, chrom):
        return self.fetch(chrom, 0, self.idx[chrom][0]) if chrom in self.idx else ""

    def length(self, chrom):
        return self.idx[chrom][0] if chrom in self.idx else 0
