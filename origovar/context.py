"""Sample context: allelic-imbalance / depth segments, tumour-fraction estimate and
per-variant read-count likelihoods.

Why: in leukemic blood, blasts are often 60-95% of cells, so a clonal somatic
variant sits at VAF 0.30-0.47, inside the fixed "germline heterozygous" window,
and loss of heterozygosity pushes germline variants out of it. The likelihoods
below replace fixed VAF windows with read-count models that know the sample's
tumour fraction and local allelic balance.

1. Read-count model: beta-binomial whose heterozygote centre (reference bias) and
   overdispersion are estimated per sample from common heterozygous SNPs on
   balanced autosomal segments. (A fixed overdispersion that is too small makes the
   ordinary spread of heterozygote VAFs look like genome-wide allelic imbalance.)
2. Segments (common SNPs outside segdups/blacklist/GIAB difficult regions): 2-Mb bins of mirrored BAF and depth, recursive binary segmentation;
   per-segment allelic offset by maximum likelihood. A segment is imbalanced only
   with a clear offset (>= 0.06 on >= 10 Mb, or >= 0.04 on >= 30 Mb) and a
   likelihood ratio >= 30 against balance; chrX/chrY are not used.
3. Tumour fraction: from imbalanced segments (CN-LOH / loss / gain chosen by depth
   relative to balanced segments; at least 20 Mb of events). Without such events it
   is not identifiable from one sample and the somatic likelihoods are averaged over
   tumour fractions 0.2-0.9. (A private-SNV peak estimate is computed and reported, but
   not used: on real WGS it is biased by the shape of the heterozygote peak.)
4. Per-variant log-likelihoods of the observed ALT count under: germline het (with
   the local imbalance), germline hom, clonal somatic, subclonal somatic, CH-like
   clone and sequencing noise, and their log-ratios.

Validated on whole-genome simulations (tests/simulate_context.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import betaln, gammaln, logsumexp

CONTEXT_COLS = ["ctx_seg_mbaf", "ctx_seg_depth_ratio", "ctx_seg_n_markers", "ctx_tumor_fraction",
                "ll_germ_het", "ll_germ_hom", "ll_som_clonal", "ll_som_subclonal", "ll_ch", "ll_noise",
                "llr_germ_vs_som", "llr_som_vs_noise", "llr_ch_vs_som", "llr_hom_vs_het", "ctx_depth_ratio_site"]


def bb_logpmf(k, n, p, rho):
    """Beta-binomial log pmf with mean p and overdispersion rho (vectorised)."""
    p = np.clip(p, 1e-4, 1 - 1e-4)
    s = (1 - rho) / rho
    a, b = p * s, (1 - p) * s
    return (gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
            + betaln(k + a, n - k + b) - betaln(a, b))


def bb_logpmf_trunc(k, n, p, rho, kmin):
    """Beta-binomial log pmf conditional on k >= kmin (the private-SNV selection requires kmin ALT reads;
    without this, low-level artefacts selected for >= kmin reads look like a clonal peak at VAF ~0.1-0.2)."""
    low = logsumexp(np.stack([bb_logpmf(np.full_like(n, j), n, p, rho) for j in range(kmin)]), axis=0)
    return bb_logpmf(k, n, p, rho) - np.log(np.clip(-np.expm1(low), 1e-300, None))


def easy_mask(df, cfg):
    """Outside segmental duplications, the blacklist and GIAB difficult regions. Paralogous mis-mapping
    there produces heterozygote-like and ~0.25-0.3 VAF artefact peaks that distort both the allelic
    offsets and the private-SNV peak."""
    if not cfg["sample_context"].get("easy_regions_only", True):
        return np.ones(len(df), bool)
    m = np.ones(len(df), bool)
    for c in ("in_segdup", "in_blacklist", "in_difficult"):
        if c in df:
            m &= ~df[c].fillna(False).astype(bool).to_numpy()
    return m


# ------------------------------------------------------------- segmentation --
def _binseg(X, thr, min_size=3):
    """Recursive binary segmentation of a multi-track series X[n, tracks]; the split
    statistic is the root of the summed squared two-sample t statistics of all tracks."""
    X = np.atleast_2d(np.asarray(X, float))
    if X.shape[0] == 1 and X.shape[1] > 1:
        X = X.T
    cps = []

    def rec(lo, hi):
        seg = X[lo:hi]
        n = len(seg)
        if n < 2 * min_size:
            return
        cs = np.cumsum(seg, axis=0)
        tot = cs[-1]
        sd = seg.std(0) + 1e-9
        i = np.arange(min_size, n - min_size + 1)
        m1 = cs[i - 1] / i[:, None]
        m2 = (tot - cs[i - 1]) / (n - i)[:, None]
        t = np.abs(m1 - m2) / (sd * np.sqrt(1 / i + 1 / (n - i))[:, None])
        stat = np.sqrt((t ** 2).sum(1))
        a = int(np.argmax(stat))
        if stat[a] >= thr:
            cut = lo + int(i[a])
            cps.append(cut)
            rec(lo, cut)
            rec(cut, hi)

    rec(0, len(X))
    return sorted(cps)


def segments(df, cfg):
    """Mirrored-BAF and depth segments from common germline SNPs."""
    c = cfg["sample_context"]
    gaf = df["gnomad_af"].to_numpy(float) if "gnomad_af" in df else np.full(len(df), np.nan)
    m = ((np.nan_to_num(gaf) >= 0.01) & (df["variant_type"].to_numpy() == "SNV")
         & (df["qual"].to_numpy(float) >= 30) & (df["dp"].to_numpy(float) >= 10)
         & (df["vaf"].to_numpy(float) > 0.05) & (df["vaf"].to_numpy(float) < 0.95)
         & easy_mask(df, cfg))
    mk = df.loc[m, ["chr", "pos", "vaf", "dp"]].copy()
    med_dp = float(np.median(mk["dp"])) if len(mk) else 1.0
    binsize = int(c["bin_mb"] * 1e6)
    mk["bin"] = (mk["pos"] // binsize).astype(np.int64)
    mk["mbaf"] = (mk["vaf"] - 0.5).abs()
    rows = []
    for ch, g in mk.groupby("chr", sort=False):
        b = g.groupby("bin").agg(mbaf=("mbaf", "median"), dp=("dp", "median"), n=("vaf", "size")).reset_index()
        b = b[b["n"] >= c["min_markers_per_bin"]].reset_index(drop=True)
        if b.empty:
            continue
        b["dr"] = np.log2(b["dp"] / med_dp)
        cps = _binseg(b[["mbaf", "dr"]].to_numpy(), c["segment_threshold"])
        edges = [0] + cps + [len(b)]
        for i in range(len(edges) - 1):
            s = b.iloc[edges[i]:edges[i + 1]]
            rows.append({"chr": ch, "start": int(s["bin"].min() * binsize), "end": int((s["bin"].max() + 1) * binsize),
                         "n_bins": len(s), "n_markers": int(s["n"].sum()),
                         "seg_mbaf": float(np.average(s["mbaf"], weights=s["n"])),
                         "seg_depth_ratio": float(2 ** np.average(s["dr"], weights=s["n"]))})
    seg = pd.DataFrame(rows, columns=["chr", "start", "end", "n_bins", "n_markers", "seg_mbaf", "seg_depth_ratio"])
    # Heterozygote centre (reference bias puts it slightly below 0.5) and the sample's read-count
    # overdispersion are estimated from the data: with a fixed, too small overdispersion the extra
    # spread of heterozygote VAFs is mistaken for allelic imbalance across the whole genome.
    auto = ~mk["chr"].isin(["chrX", "chrY", "X", "Y"])
    v = mk.loc[auto, "vaf"].to_numpy(); dpv = mk.loc[auto, "dp"].to_numpy(float)
    w_ = (v > 0.25) & (v < 0.75)                  # read-weighted mean (a median of k/n is discrete)
    c_het = float(np.clip((v[w_] * dpv[w_]).sum() / max(dpv[w_].sum(), 1), 0.44, 0.52)) if w_.sum() > 100 else 0.5
    d_grid = np.arange(0.0, 0.5, 0.01)
    r_grid = np.geomspace(0.001, 0.12, 24)

    def seg_markers(r, nmax):
        g = mk[(mk["chr"] == r.chr) & (mk["pos"] >= r.start) & (mk["pos"] < r.end)]
        if len(g) > nmax:
            g = g.sample(nmax, random_state=0)
        return np.round(g["vaf"].to_numpy() * g["dp"].to_numpy()), g["dp"].to_numpy(float)

    def offset_ll(k, n, d, rho):
        return float((np.logaddexp(bb_logpmf(k, n, np.clip(c_het + d, 1e-3, 0.999), rho),
                                   bb_logpmf(k, n, np.clip(c_het - d, 1e-3, 0.999), rho)) - np.log(2)).sum())

    # 1) joint (offset, overdispersion) per autosomal segment -> sample overdispersion = weighted median
    r_hat, r_w = [], []
    for r in seg.itertuples():
        if r.chr in ("chrX", "chrY", "X", "Y"):
            continue
        k, n = seg_markers(r, 1500)
        if len(k) < 50:
            continue
        best = max(((offset_ll(k, n, d, rr), rr) for d in d_grid[::2] for rr in r_grid))
        r_hat.append(best[1]); r_w.append(len(k))
    if r_hat:
        o = np.argsort(r_hat)
        cw = np.cumsum(np.array(r_w, float)[o]) / np.sum(r_w)
        rho = float(np.array(r_hat)[o][np.searchsorted(cw, 0.5)])
    else:
        rho = float(c["overdispersion"])
    # 2) offset per segment at that overdispersion, 3) overdispersion refined jointly over all autosomal
    #    segments at their offsets (continuous, so the estimate is not limited by the grid), 4) final offsets
    llr_out = []

    def offsets(rho_):
        out = []
        llr_out.clear()
        for r in seg.itertuples():
            k, n = seg_markers(r, 4000)
            if not len(k):
                out.append(0.0); llr_out.append(0.0); continue
            ll = [offset_ll(k, n, d, rho_) for d in d_grid]
            i = int(np.argmax(ll))
            out.append(float(d_grid[i])); llr_out.append(float(ll[i] - ll[0]))   # vs balanced (d = 0)
        return out

    d_hat = offsets(rho)
    # Refine on the most balanced autosomal segments with the offset fixed at 0 (a free offset absorbs
    # part of the spread and biases the overdispersion downwards). "Most balanced" = offset <= 0.04 or
    # within the lower half of offsets, so a too-low starting value cannot leave no segment to refine
    # on. Two rounds.
    from scipy.optimize import minimize_scalar
    for _ in range(2):
        auto_d = [d for r, d in zip(seg.itertuples(), d_hat) if r.chr not in ("chrX", "chrY", "X", "Y")]
        if not auto_d:
            break
        data = []
        for cut in (0.04, float(np.quantile(auto_d, 0.25)), float(np.quantile(auto_d, 0.5))):
            data = [seg_markers(r, 1500) for r, d in zip(seg.itertuples(), d_hat)
                    if r.chr not in ("chrX", "chrY", "X", "Y") and d <= cut]
            data = [kn for kn in data if len(kn[0]) >= 50]
            if sum(len(kn[0]) for kn in data) >= 5000:
                break
        if sum(len(kn[0]) for kn in data) < 2000:
            break
        nll = lambda lr: -sum(offset_ll(kn[0], kn[1], 0.0, float(np.exp(lr))) for kn in data)
        rho = float(np.exp(minimize_scalar(nll, bounds=(np.log(5e-4), np.log(0.2)), method="bounded",
                                           options={"xatol": 0.02}).x))
        d_hat = offsets(rho)
    seg["seg_offset"] = d_hat if len(seg) else []
    seg["seg_offset_llr"] = list(llr_out) if len(seg) else []
    seg.attrs["rho"], seg.attrs["het_centre"] = rho, c_het
    base = float(np.average(seg["seg_mbaf"], weights=seg["n_markers"])) if len(seg) else 0.05
    # depth relative to allelically balanced segments (diploid reference), not to the genome median,
    # which moves with aneuploidy (e.g. high hyperdiploid ALL)
    seg["seg_length_mb"] = (seg["end"] - seg["start"]) / 1e6
    bal = seg[(seg["seg_offset"] <= 0.03) & (seg["seg_length_mb"] >= 5)]
    if bal["n_markers"].sum() >= 0.1 * max(seg["n_markers"].sum(), 1):
        ref_dr = float(np.average(bal["seg_depth_ratio"], weights=bal["n_markers"]))
    else:
        ref_dr = 1.0
    seg["seg_depth_rel"] = seg["seg_depth_ratio"] / max(ref_dr, 1e-6)
    # an imbalance call needs a clear allelic offset on a long segment. Reference bias, mapping
    # artefacts and GC/depth waves give offsets up to ~0.05 and depth deviations up to ~20% in normal
    # genomes; male chrX/chrY carry no heterozygous markers and are not used.
    c = cfg["sample_context"]
    d_min, len_min = c.get("min_offset", 0.06), c.get("min_segment_mb", 10)
    auto = ~seg["chr"].isin(["chrX", "chrY", "X", "Y"])
    strong = seg["seg_offset_llr"] >= c.get("min_offset_llr", 30.0)      # likelihood ratio vs balanced
    seg["imbalanced"] = auto & strong & (((seg["seg_length_mb"] >= len_min) & (seg["seg_offset"] >= d_min))
                                         | ((seg["seg_length_mb"] >= 3 * len_min) & (seg["seg_offset"] >= 0.04)))
    return seg, med_dp, base


def purity_from_segments(seg, cfg=None):
    """Tumour fraction f from strongly imbalanced segments.

    For a clonal event in a fraction f of cells the allelic offset d of germline heterozygotes and
    the depth relative to diploid are
        copy-neutral LOH   d = f/2             depth 1
        single-copy loss   d = f/(2(2-f))      depth (2-f)/2
        single-copy gain   d = f/(2(2+f))      depth (2+f)/2
    Each segment's event is the one whose predicted depth matches the observed depth best; f is the
    marker-weighted median over segments (at least 20 Mb of imbalanced genome in total)."""
    c = (cfg or {}).get("sample_context", {})
    s = seg[seg["imbalanced"]]
    # one short event is not enough to set the tumour fraction of the whole sample
    if s.empty or float(s["seg_length_mb"].sum()) < c.get("cna_min_total_mb", 20):
        return np.nan, int(len(s))
    est, w, lower = [], [], []
    for r in s.itertuples():
        d, dr = min(r.seg_offset, 0.49), r.seg_depth_rel
        f_loh = min(2 * d, 1.0)
        f_loss = min(4 * d / (1 + 2 * d), 1.0)
        f_gain = 4 * d / (1 - 2 * d) if d < 0.165 else np.inf          # a gain cannot exceed d = 1/6
        cands = [(abs(dr - 1.0), f_loh), (abs(dr - (2 - f_loss) / 2), f_loss)]
        if f_gain <= 1.0:
            cands.append((abs(dr - (2 + f_gain) / 2), f_gain))
        err, f = min(cands)
        lower.append(f_loh)
        if err < 0.12:
            est.append(f); w.append(r.n_markers)
    # optional floor at the largest 2 x offset (exact for CN-LOH); off by default because one outlying
    # segment (e.g. a constitutional event) then sets the whole estimate
    lo = float(max(lower)) if c.get("cna_lower_bound", False) else 0.0
    if not est:
        return (min(lo, 1.0) if lo > 0 else np.nan), len(lower)
    o = np.argsort(est)
    cw = np.cumsum(np.array(w, float)[o]) / np.sum(w)
    f = float(np.array(est)[o][np.searchsorted(cw, 0.5)])
    return float(min(max(f, lo), 1.0)), len(est)


def _assign(df, seg):
    out = np.full((len(df), 3), np.nan)
    chrom = df["chr"].to_numpy()
    pos = df["pos"].to_numpy(np.int64)
    for ch, s in seg.groupby("chr"):
        idx = np.where(chrom == ch)[0]
        if not len(idx):
            continue
        s = s.sort_values("start")
        j = np.searchsorted(s["start"].to_numpy(), pos[idx], side="right") - 1
        ok = (j >= 0) & (pos[idx] < s["end"].to_numpy()[np.clip(j, 0, None)])
        jj = np.clip(j, 0, None)
        out[idx[ok], 0] = s["seg_mbaf"].to_numpy()[jj[ok]]
        out[idx[ok], 1] = s["seg_depth_ratio"].to_numpy()[jj[ok]]
        out[idx[ok], 2] = s["n_markers"].to_numpy()[jj[ok]]
    return out


# --------------------------------------------------------- tumour fraction ---
def _seg_values(df, seg, col):
    o = np.full(len(df), np.nan)
    if not len(seg):
        return o
    chrom = df["chr"].to_numpy(); pos = df["pos"].to_numpy(np.int64)
    for ch, sg in seg.groupby("chr"):
        idx = np.where(chrom == ch)[0]
        sg = sg.sort_values("start")
        j = np.searchsorted(sg["start"].to_numpy(), pos[idx], side="right") - 1
        ok = (j >= 0) & (pos[idx] < sg["end"].to_numpy()[np.clip(j, 0, None)])
        o[idx[ok]] = sg[col].to_numpy()[np.clip(j, 0, None)[ok]]
    return o


def tumor_fraction(df, seg, cfg, base):
    """Grid maximum-likelihood tumour fraction from private SNVs in balanced segments."""
    rho = seg.attrs.get("rho", cfg["sample_context"]["overdispersion"])
    c_het = seg.attrs.get("het_centre", 0.5)
    gaf = df["gnomad_af"].to_numpy(float) if "gnomad_af" in df else np.full(len(df), np.nan)
    ctrl = df["control_seen_count"].to_numpy(float) if "control_seen_count" in df else np.zeros(len(df))
    off = _seg_values(df, seg, "seg_offset")
    balanced = np.isnan(off) | (off <= 0.04)
    m = (~(np.nan_to_num(gaf) > 0) & (ctrl == 0) & (df["variant_type"].to_numpy() == "SNV")
         & (df["qual"].to_numpy(float) >= 30) & (df["dp"].to_numpy(float) >= 15) & (df["ao"].to_numpy(float) >= 3)
         & balanced & easy_mask(df, cfg))
    k = df["ao"].to_numpy(float)[m]
    n = df["dp"].to_numpy(float)[m]
    if len(k) < 50:
        return np.nan, {"n_private": int(len(k))}
    KMIN = 3
    T = lambda p: bb_logpmf_trunc(k, n, p, rho, KMIN)
    lhom = T(0.985)                                   # homozygous private variants (no VAF cut: a cut
                                                      # would truncate the heterozygote peak)
    lnoise = logsumexp(np.stack([T(v) for v in (0.02, 0.04, 0.07, 0.10)]), axis=0) - np.log(4)
    # the heterozygote centre is re-fitted here (+/- 0.02): a small error in it is otherwise absorbed
    # by a spurious "clonal" component just below 0.5
    hets = {c: T(c) for c in np.round(np.arange(c_het - 0.02, c_het + 0.0201, 0.005), 4)}
    # above this a clonal peak (f/2) cannot be told apart from heterozygotes
    grid = np.arange(0.16, 2 * (c_het - 0.12) + 1e-9, 0.02)      # f up to ~0.72

    def em(L):
        w = np.full(len(L), 1 / len(L))
        for _ in range(60):
            R = L + np.log(w)[:, None]
            R = np.exp(R - logsumexp(R, axis=0))
            w = np.clip(R.mean(1), 1e-4, None); w /= w.sum()
        return float(logsumexp(L + np.log(w)[:, None], axis=0).sum()), w

    ll0 = max(em(np.stack([h, lnoise, lhom]))[0] for h in hets.values())     # heterozygotes + noise only
    best = (-np.inf, np.nan, None)
    trace = []
    for f in grid:
        # no free subclonal component: it lets a large f explain a low-VAF peak with its subclonal part
        lcl = T(f / 2)
        ll, w = max((em(np.stack([h, lcl, lnoise, lhom])) for h in hets.values()), key=lambda x: x[0])
        trace.append((f, ll, w[1]))
        if ll > best[0]:
            best = (ll, f, w)
    gain = best[0] - ll0
    # with very overdispersed read counts the clonal and heterozygote peaks are too broad to separate
    ok = gain > max(30.0, 0.002 * len(k)) and best[2][1] > 0.02 and rho <= 0.035
    f_hat = float(best[1]) if ok else np.nan
    return f_hat, {"n_private": int(len(k)), "snv_loglik_gain": float(gain), "snv_estimate": float(best[1]),
                   "w_het": float(best[2][0]), "w_clonal": float(best[2][1]),
                   "w_noise": float(best[2][2]), "w_hom": float(best[2][3]),
                            "trace": [(float(a), float(b)) for a, b, _ in trace]}


# ------------------------------------------------------ per-variant features --
def add_context(df, cfg):
    """Adds CONTEXT_COLS to df (in place) and returns (df, sample summary dict, segments)."""
    seg, med_dp, base = segments(df, cfg)
    rho = seg.attrs.get("rho", cfg["sample_context"]["overdispersion"])
    c_het = seg.attrs.get("het_centre", 0.5)
    f_snv, info = tumor_fraction(df, seg, cfg, base)
    f_cna, n_cna = purity_from_segments(seg, cfg)
    # A point estimate only from copy-number/LOH evidence. The private-SNV peak is reported but not used by
    # default: on real WGS the private heterozygote peak has a low-VAF shoulder (reference and mapping
    # bias) that a "clonal" component fits in every genome (tests: context_diagnostics.py).
    use_snv = cfg["sample_context"].get("use_snv_peak", False)
    if np.isfinite(f_cna):
        f, method = f_cna, "copy-number/LOH segments"
    elif use_snv and np.isfinite(f_snv):
        f, method = f_snv, "private SNV peak"
    else:
        f, method = np.nan, "not identifiable (likelihoods averaged over 0.2-0.9)"
    # not identifiable: average the somatic likelihoods over tumour fractions instead of assuming one
    f_grid = np.array([f]) if np.isfinite(f) else np.arange(0.2, 0.91, 0.1)
    loc = _assign(df, seg)
    off = np.zeros(len(df))
    if len(seg):
        o = np.full((len(df),), np.nan)
        chrom = df["chr"].to_numpy(); pos = df["pos"].to_numpy(np.int64)
        for ch, sg in seg.groupby("chr"):
            idx = np.where(chrom == ch)[0]
            sg = sg.sort_values("start")
            j = np.searchsorted(sg["start"].to_numpy(), pos[idx], side="right") - 1
            ok = (j >= 0) & (pos[idx] < sg["end"].to_numpy()[np.clip(j, 0, None)])
            o[idx[ok]] = sg["seg_offset"].to_numpy()[np.clip(j, 0, None)[ok]]
        off = np.nan_to_num(o, nan=0.0)
    imb = np.clip(off, 0, 0.45)                                # local allelic offset of germline heterozygotes
    k = np.nan_to_num(df["ao"].to_numpy(float))
    n = np.maximum(np.nan_to_num(df["dp"].to_numpy(float)), k)
    het = np.logaddexp(bb_logpmf(k, n, np.clip(c_het + imb, 1e-3, 0.999), rho),
                       bb_logpmf(k, n, np.clip(c_het - imb, 1e-3, 0.999), rho)) - np.log(2)
    hom = bb_logpmf(k, n, 0.99, rho)
    clonal = logsumexp(np.stack([bb_logpmf(k, n, ff / 2, rho) for ff in f_grid]), axis=0) - np.log(len(f_grid))
    sub = logsumexp(np.stack([bb_logpmf(k, n, ff / 2 * t, rho) for ff in f_grid for t in (0.15, 0.3, 0.5, 0.7)]),
                    axis=0) - np.log(4 * len(f_grid))
    ch = logsumexp(np.stack([bb_logpmf(k, n, v, rho) for v in (0.02, 0.05, 0.1, 0.15)]), axis=0) - np.log(4)
    noise = bb_logpmf(k, n, 0.01, rho)
    som = np.logaddexp(clonal, sub)
    df["ctx_seg_mbaf"] = imb.astype(np.float32)
    df["ctx_seg_depth_ratio"] = loc[:, 1].astype(np.float32)
    df["ctx_seg_n_markers"] = loc[:, 2].astype(np.float32)
    df["ctx_tumor_fraction"] = np.float32(f) if np.isfinite(f) else np.float32(np.nan)   # missing = not identifiable
    for name, val in (("ll_germ_het", het), ("ll_germ_hom", hom), ("ll_som_clonal", clonal),
                      ("ll_som_subclonal", sub), ("ll_ch", ch), ("ll_noise", noise)):
        df[name] = (val / np.maximum(n, 1)).astype(np.float32)          # per-read scale, comparable across depth
    df["llr_germ_vs_som"] = (np.logaddexp(het, hom) - som).astype(np.float32)
    df["llr_som_vs_noise"] = (som - noise).astype(np.float32)
    df["llr_ch_vs_som"] = (ch - som).astype(np.float32)
    df["llr_hom_vs_het"] = (hom - het).astype(np.float32)
    df["ctx_depth_ratio_site"] = (n / max(med_dp, 1)).astype(np.float32)
    summary = {"tumor_fraction": f, "tumor_fraction_used": f if np.isfinite(f) else None,
               "tumor_fraction_identifiable": bool(np.isfinite(f)), "tumor_fraction_method": method,
               "tumor_fraction_cna": f_cna, "n_cna_segments_used": n_cna, "tumor_fraction_snv": f_snv,
               "median_marker_depth": med_dp, "balanced_mbaf": base,
               "overdispersion_estimated": rho, "het_centre": c_het,
               "n_segments": int(len(seg)), "n_imbalanced_segments": int(seg["imbalanced"].sum()),
               "fraction_genome_imbalanced": float(((seg["end"] - seg["start"]) * seg["imbalanced"]).sum()
                                                   / max((seg["end"] - seg["start"]).sum(), 1)), **info}
    return df, summary, seg
