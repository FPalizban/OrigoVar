"""Minimal coding-consequence annotator (GENCODE canonical transcripts, standard code).

Enough for the clinical layers: missense / synonymous / stop-gained / start-lost for
SNVs with the protein change in one-letter form (e.g. G12D, matching CIViC variant
names), frameshift / in-frame for indels, and splice-site (+/-2 bp of a CDS exon edge).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .util import smart_open

CODON = {}
_b = "TCAG"
_aa = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
_i = 0
for a in _b:
    for b in _b:
        for c in _b:
            CODON[a + b + c] = _aa[_i]
            _i += 1
COMP = str.maketrans("ACGTN", "TGCAN")


class CDSIndex:
    def __init__(self, gtf, chroms=None):
        segs = defaultdict(list)
        info = {}
        with smart_open(gtf) as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                x = line.rstrip("\n").split("\t")
                if len(x) < 9 or x[2] != "CDS" or (chroms and x[0] not in chroms):
                    continue
                a = x[8]
                if 'tag "Ensembl_canonical"' not in a:
                    continue
                tid = a.split('transcript_id "')[1].split('"')[0]
                gname = a.split('gene_name "')[1].split('"')[0] if 'gene_name "' in a else ""
                segs[tid].append((int(x[3]), int(x[4])))
                info[tid] = (x[0], x[6], gname)
        self.tx = {}
        by_chr = defaultdict(list)
        for tid, s in segs.items():
            c, strand, g = info[tid]
            s = sorted(s, reverse=(strand == "-"))
            lens = [e - b + 1 for b, e in s]
            cum = np.concatenate([[0], np.cumsum(lens)])
            self.tx[tid] = {"chr": c, "strand": strand, "gene": g, "segs": s, "cum": cum}
            for b, e in s:
                by_chr[c].append((b, e, tid))
        self.iv = {}
        for c, L in by_chr.items():
            L.sort()
            self.iv[c] = (np.array([b for b, _, _ in L]), np.array([e for _, e, _ in L]), [t for _, _, t in L])

    def _hits(self, c, pos, pad=0):
        if c not in self.iv:
            return []
        b, e, t = self.iv[c]
        j = np.searchsorted(b, pos + pad, side="right")
        out = []
        for k in range(max(0, j - 50), j):
            if b[k] - pad <= pos <= e[k] + pad:
                out.append((b[k], e[k], t[k]))
        return out

    def _offset(self, tx, pos):
        for i, (b, e) in enumerate(tx["segs"]):
            if b <= pos <= e:
                return int(tx["cum"][i] + (pos - b if tx["strand"] == "+" else e - pos))
        return None

    def _genomic(self, tx, off):
        for i, (b, e) in enumerate(tx["segs"]):
            if tx["cum"][i] <= off < tx["cum"][i + 1]:
                d = off - tx["cum"][i]
                return b + d if tx["strand"] == "+" else e - d
        return None

    def annotate(self, c, pos, ref, alt, fasta):
        """Return (gene, consequence, protein_change) for one allele ('' if non-coding)."""
        hits = self._hits(c, pos, pad=2)
        if not hits:
            return "", "", ""
        best = None
        for b, e, tid in hits:
            tx = self.tx[tid]
            if not (b <= pos <= e):                    # within 2 bp outside a CDS exon edge
                cand = (tx["gene"], "splice_region", "")
                best = best or cand
                continue
            if len(ref) == 1 and len(alt) == 1:
                off = self._offset(tx, pos)
                ci, ph = off // 3, off % 3
                gpos = [self._genomic(tx, 3 * ci + k) for k in range(3)]
                if any(g is None for g in gpos):
                    return tx["gene"], "coding_incomplete_codon", ""
                bases = "".join(fasta.fetch(c, g - 1, g) for g in gpos)
                if tx["strand"] == "-":
                    bases = bases.translate(COMP)
                a = alt if tx["strand"] == "+" else alt.translate(COMP)
                mut = bases[:ph] + a + bases[ph + 1:]
                aa0, aa1 = CODON.get(bases, "X"), CODON.get(mut, "X")
                if aa0 == aa1:
                    cons = "synonymous"
                elif aa1 == "*":
                    cons = "stop_gained"
                elif aa0 == "*":
                    cons = "stop_lost"
                elif ci == 0 and aa0 == "M":
                    cons = "start_lost"
                else:
                    cons = "missense"
                return tx["gene"], cons, f"{aa0}{ci + 1}{aa1}"
            d = len(alt) - len(ref)
            off = self._offset(tx, pos)
            pc = f"{off // 3 + 1}" if off is not None else ""
            return tx["gene"], ("frameshift" if d % 3 else "inframe_indel"), pc
        return best if best else ("", "", "")


def annotate_table(df, cds, fasta):
    g, cons, pc = [], [], []
    for r in df[["chr", "pos", "ref", "alt"]].itertuples(index=False):
        a, b, c = cds.annotate(r.chr, int(r.pos), r.ref, r.alt, fasta)
        g.append(a); cons.append(b); pc.append(c)
    out = df.copy()
    out["cds_gene"], out["consequence"], out["protein_change"] = g, cons, pc
    return out
