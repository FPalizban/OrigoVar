"""Streaming parsers for single-sample FreeBayes and Manta VCFs.

FreeBayes: one row per ALTERNATE allele (multi-allelic records split, as in the
original analysis). No normalisation is applied here, so representation matches
the manuscript; cases and controls are parsed identically.
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd

from .util import smart_open

NUM_INFO = ["MQM", "MQMR", "SRF", "SRR", "SRP", "ODDS", "RUN", "QR", "RO", "DP"]
PER_ALT_INFO = ["AO", "QA", "SAF", "SAR", "RPL", "RPR", "PAIRED", "EPP", "RPP", "SAP"]


def _f(x):
    if x is None or x in ("", "."):
        return np.nan
    try:
        return float(x)
    except ValueError:
        return np.nan


def _alt_item(v, i):
    if v is None:
        return None
    parts = v.split(",")
    return parts[i] if i < len(parts) else parts[0]


def vcf_chromosomes(path, max_lines=None):
    """Count records per chromosome (streams the file)."""
    cnt = Counter()
    with smart_open(path) as fh:
        for n, line in enumerate(fh):
            if line.startswith("#"):
                continue
            cnt[line.split("\t", 1)[0]] += 1
            if max_lines and n >= max_lines:
                break
    return cnt


def parse_freebayes(path, chroms):
    chroms = set(chroms)
    cols = {k: [] for k in ["chr", "pos", "ref", "alt", "qual", "filter", "gt", "dp", "ro", "ao",
                            "qa", "qr", "mqm", "mqmr", "saf", "sar", "srf", "srr", "rpl", "rpr",
                            "paired", "epp", "rpp", "sap", "srp", "odds", "run", "fb_type"]}
    with smart_open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            x = line.rstrip("\n").split("\t")
            if len(x) < 8 or x[0] not in chroms:
                continue
            chrom, pos, _, ref, alts, qual, flt, info = x[:8]
            d = {}
            for it in info.split(";"):
                if "=" in it:
                    k, v = it.split("=", 1)
                    d[k] = v
            fm = dict(zip(x[8].split(":"), x[9].split(":"))) if len(x) > 9 else {}
            gt = fm.get("GT", "")
            for ai, alt in enumerate(alts.split(",")):
                if alt in (".", "*"):
                    continue
                ro = _f(d.get("RO", fm.get("RO")))
                ao = _f(_alt_item(d.get("AO", fm.get("AO")), ai))
                if np.isnan(ao) and "AD" in fm:
                    ad = fm["AD"].split(",")
                    ro = _f(ad[0]) if np.isnan(ro) and ad else ro
                    ao = _f(ad[ai + 1]) if len(ad) > ai + 1 else ao
                dp = _f(d.get("DP", fm.get("DP")))
                if np.isnan(dp) and not (np.isnan(ao) or np.isnan(ro)):
                    dp = ao + ro
                cols["chr"].append(chrom); cols["pos"].append(int(pos)); cols["ref"].append(ref)
                cols["alt"].append(alt); cols["qual"].append(_f(qual)); cols["filter"].append(flt)
                cols["gt"].append(gt); cols["dp"].append(dp); cols["ro"].append(ro); cols["ao"].append(ao)
                cols["qa"].append(_f(_alt_item(d.get("QA"), ai))); cols["qr"].append(_f(d.get("QR")))
                cols["mqm"].append(_f(_alt_item(d.get("MQM"), ai))); cols["mqmr"].append(_f(d.get("MQMR")))
                cols["saf"].append(_f(_alt_item(d.get("SAF"), ai))); cols["sar"].append(_f(_alt_item(d.get("SAR"), ai)))
                cols["srf"].append(_f(d.get("SRF"))); cols["srr"].append(_f(d.get("SRR")))
                cols["rpl"].append(_f(_alt_item(d.get("RPL"), ai))); cols["rpr"].append(_f(_alt_item(d.get("RPR"), ai)))
                cols["paired"].append(_f(_alt_item(d.get("PAIRED"), ai)))
                cols["epp"].append(_f(_alt_item(d.get("EPP"), ai))); cols["rpp"].append(_f(_alt_item(d.get("RPP"), ai)))
                cols["sap"].append(_f(_alt_item(d.get("SAP"), ai))); cols["srp"].append(_f(d.get("SRP")))
                cols["odds"].append(_f(d.get("ODDS"))); cols["run"].append(_f(_alt_item(d.get("RUN"), ai)))
                cols["fb_type"].append(_alt_item(d.get("TYPE"), ai) or "")
    df = pd.DataFrame(cols)
    df["pos"] = df["pos"].astype(np.int64)
    for c in df.columns:
        if c not in ("chr", "pos", "ref", "alt", "filter", "gt", "fb_type"):
            df[c] = df[c].astype(np.float32)
    return df


_BND = re.compile(r"[\[\]]([^:\[\]]+):(\d+)[\[\]]")


def parse_manta(path, chroms):
    """Return one row per breakpoint end: chr, pos, svtype, is_pass, sv_id."""
    rows = []
    chroms = set(chroms)
    if not path:
        return pd.DataFrame(columns=["chr", "pos", "svtype", "is_pass", "sv_id"])
    with smart_open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            x = line.rstrip("\n").split("\t")
            if len(x) < 8:
                continue
            chrom, pos, vid, _, alt, _, flt, info = x[:8]
            d = dict(it.split("=", 1) for it in info.split(";") if "=" in it)
            svt = d.get("SVTYPE", "")
            ok = int(flt == "PASS")
            if chrom in chroms:
                rows.append((chrom, int(pos), svt, ok, vid))
            if svt == "BND":
                m = _BND.search(alt)
                if m and m.group(1) in chroms:
                    rows.append((m.group(1), int(m.group(2)), svt, ok, vid))
            elif "END" in d and chrom in chroms:
                try:
                    rows.append((chrom, int(float(d["END"])), svt, ok, vid))
                except ValueError:
                    pass
    df = pd.DataFrame(rows, columns=["chr", "pos", "svtype", "is_pass", "sv_id"])
    return df.drop_duplicates(["chr", "pos", "svtype"]).reset_index(drop=True)


def variant_type(ref, alt):
    lr, la = ref.str.len().to_numpy(), alt.str.len().to_numpy()
    out = np.full(len(lr), "COMPLEX", dtype=object)
    out[(lr == 1) & (la == 1)] = "SNV"
    out[(lr < la)] = "INS"
    out[(lr > la)] = "DEL"
    out[(lr == la) & (lr > 1)] = "MNV"
    return out
