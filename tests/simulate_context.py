"""Whole-genome simulation of the inputs of the sample-context module (common-SNP markers,
private variants), with the artefacts seen in real CAG WGS: reference bias (het VAF ~0.48),
beta-binomial overdispersion, GC/depth waves, male chrX, private germline variants and
low-level artefacts. Scenarios cover spike-ins (no copy-number change), high-hyperdiploid ALL,
focal deletions, CN-LOH and a highly aneuploid SEQC2-like genome.

usage: python tests/simulate_context.py [old_context.py]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CFG = yaml.safe_load(open(ROOT / "config" / "config.yaml"))

LEN = {f"chr{i}": l for i, l in zip(list(range(1, 23)) + ["X"], [
    248956422, 242193529, 198295559, 190214555, 181538259, 170805979, 159345973, 145138636, 138394717,
    133797422, 135086622, 133275309, 114364328, 107043718, 101991189, 90338345, 83257441, 80373285,
    58617616, 64444167, 46709983, 50818468, 156040895])}


def load_module(path):
    spec = importlib.util.spec_from_file_location("ctx_mod", path)
    m = importlib.util.module_from_spec(spec)
    sys.modules["ctx_mod"] = m
    spec.loader.exec_module(m)
    return m


def simulate(seed, f, events=(), male=True, depth=30, n_som=300, spike_purity=None, bias=0.48, rho=0.005,
             het_per_kb=1 / 3.0):
    """events: (chr, start_mb, end_mb, kind) with kind in gain, loss, cnloh, gain2 (two extra copies)."""
    rng = np.random.default_rng(seed)
    rows = []

    def bb(n, p):
        s = (1 - rho) / rho
        q = rng.beta(np.clip(p, 1e-4, 1 - 1e-4) * s, (1 - np.clip(p, 1e-4, 1 - 1e-4)) * s)
        return rng.binomial(n, q)

    for ch, L in LEN.items():
        n_het = int(L / 1000 * het_per_kb)
        pos = np.sort(rng.integers(1, L, n_het))
        # GC / depth wave: smooth multiplicative noise along the chromosome (sd ~8%)
        knots = np.exp(rng.normal(0, 0.08, L // 1_000_000 + 2))
        wave = np.interp(pos / 1e6, np.arange(len(knots)), knots)
        cn_t = np.full(n_het, 2.0)
        a_t = np.full(n_het, 1.0)                    # tumour copies of the haplotype carrying ALT
        hap = rng.integers(0, 2, n_het)              # which haplotype carries ALT
        for (ec, s0, e0, kind) in events:
            if ec != ch:
                continue
            m = (pos >= s0 * 1e6) & (pos < e0 * 1e6)
            if kind == "gain":
                cn_t[m] = 3; a_t[m] = np.where(hap[m] == 0, 2, 1)
            elif kind == "gain2":
                cn_t[m] = 4; a_t[m] = np.where(hap[m] == 0, 3, 1)
            elif kind == "loss":
                cn_t[m] = 1; a_t[m] = np.where(hap[m] == 0, 1, 0)
            elif kind == "cnloh":
                cn_t[m] = 2; a_t[m] = np.where(hap[m] == 0, 2, 0)
        normal_cn = 1.0 if (male and ch == "chrX") else 2.0
        if male and ch == "chrX":
            cn_t[:] = 1; a_t[:] = 1 - hap              # hemizygous: no heterozygous markers
        tot = (1 - f) * normal_cn + f * cn_t
        alt = (1 - f) * (1.0 if not (male and ch == "chrX") else (1 - hap)) + f * a_t
        baf = alt / tot
        baf = np.where((baf > 0.02) & (baf < 0.98), baf * (2 * bias), baf)    # reference bias on hets
        dp = rng.poisson(depth * wave * tot / 2.0)
        ao = bb(dp, np.clip(baf, 0.002, 0.998))
        gaf = rng.uniform(0.01, 0.6, n_het)
        rows.append(pd.DataFrame({"chr": ch, "pos": pos, "dp": dp, "ao": ao, "gnomad_af": gaf,
                                  "control_seen_count": rng.integers(1, 60, n_het)}))
        # private germline heterozygotes (absent from population and controls)
        npv = int(L / 3e9 * 15000)
        pp = np.sort(rng.integers(1, L, npv))
        w2 = np.interp(pp / 1e6, np.arange(len(knots)), knots)
        d2 = rng.poisson(depth * w2 * (normal_cn / 2))
        a2 = bb(d2, (0.5 if normal_cn == 2 else 0.99) * (2 * bias if normal_cn == 2 else 1))
        rows.append(pd.DataFrame({"chr": ch, "pos": pp, "dp": d2, "ao": a2, "gnomad_af": np.nan,
                                  "control_seen_count": 0}))
        # low-level artefacts that pass the filters
        na = int(L / 3e9 * 6000)
        pa = rng.integers(1, L, na)
        d3 = rng.poisson(depth, na)
        rows.append(pd.DataFrame({"chr": ch, "pos": pa, "dp": d3, "ao": bb(d3, 0.06), "gnomad_af": np.nan,
                                  "control_seen_count": 0}))
    G = sum(LEN.values())

    def private_somatic(n, vafs):
        chs = rng.choice(list(LEN), n, p=np.array(list(LEN.values())) / G)
        ps = np.array([rng.integers(1, LEN[c]) for c in chs])
        d = rng.poisson(depth, n)
        return pd.DataFrame({"chr": chs, "pos": ps, "dp": d, "ao": bb(d, vafs), "gnomad_af": np.nan,
                             "control_seen_count": 0})

    if spike_purity is not None:                     # BAMSurgeon-style design: 70% clonal, 30% subclonal
        n = 2400
        v = np.where(rng.random(n) < 0.7, spike_purity / 2, spike_purity / 2 * rng.uniform(0.2, 0.8, n))
        rows.append(private_somatic(n, v))
    if n_som:
        rows.append(private_somatic(n_som, np.full(n_som, f / 2)))
    df = pd.concat(rows, ignore_index=True)
    df = df[df["dp"] > 0].reset_index(drop=True)
    df["vaf"] = df["ao"] / df["dp"]
    df["variant_type"] = "SNV"
    df["qual"] = np.where(df["ao"] >= 2, 60.0, 5.0)
    return df


SCEN = {
    "normal male, spike-in P30": dict(f=0.0, n_som=0, spike_purity=0.3, true=0.3),
    "normal male, spike-in P60": dict(f=0.0, n_som=0, spike_purity=0.6, true=0.6),
    "normal male, spike-in P90": dict(f=0.0, n_som=0, spike_purity=0.9, true=0.9),
    "normal female, spike-in P60": dict(f=0.0, n_som=0, spike_purity=0.6, male=False, true=0.6),
    "hyperdiploid ALL, blasts 0.85": dict(f=0.85, true=0.85, events=[(c, 0, 400, "gain") for c in
                                          ["chr4", "chr6", "chr10", "chr14", "chr17", "chr18"]] +
                                          [("chr21", 0, 60, "gain2"), ("chrX", 0, 160, "gain")]),
    "hyperdiploid ALL, blasts 0.60": dict(f=0.60, true=0.60, events=[(c, 0, 400, "gain") for c in
                                          ["chr4", "chr6", "chr10", "chr14", "chr17", "chr18", "chr21"]]),
    "ETV6-RUNX1-like, focal dels, 0.80": dict(f=0.80, true=0.80, events=[("chr12", 10, 25, "loss"),
                                              ("chr9", 20, 35, "loss"), ("chr6", 90, 110, "loss")]),
    "CN-LOH 9p, blasts 0.70": dict(f=0.70, true=0.70, events=[("chr9", 0, 40, "cnloh"), ("chr13", 30, 60, "loss")]),
    "few events, blasts 0.90": dict(f=0.90, true=0.90, events=[("chr9", 20, 35, "loss")]),
    "no CNA, blasts 0.90": dict(f=0.90, true=0.90, events=[]),
}
ANEU = [("chr1", 0, 120, "cnloh"), ("chr2", 0, 240, "gain"), ("chr3", 0, 90, "loss"), ("chr5", 50, 180, "gain"),
        ("chr6", 0, 60, "loss"), ("chr8", 0, 45, "loss"), ("chr8", 45, 145, "gain2"), ("chr9", 0, 138, "cnloh"),
        ("chr11", 70, 135, "loss"), ("chr13", 0, 114, "loss"), ("chr16", 40, 90, "loss"), ("chr17", 0, 83, "cnloh"),
        ("chr18", 0, 80, "loss"), ("chr20", 0, 64, "gain"), ("chr22", 0, 50, "loss")]
for p in (0.1, 0.2, 0.4, 0.6, 0.8):
    SCEN[f"SEQC2-like aneuploid, female, {p:.1f}"] = dict(f=p, true=p, male=False, events=ANEU, n_som=20000)
# real data: control genomes ~0.01, Kids First case genomes ~0.02-0.03 overdispersion
for name in list(SCEN):
    kw = SCEN[name]
    SCEN[name] = {**kw, "rho": 0.01 if ("spike" in name or "SEQC2" in name) else 0.025}
SCEN["normal male, spike-in P30, rho 0.02"] = dict(f=0.0, n_som=0, spike_purity=0.3, rho=0.02, true=0.3)
SCEN["hyperdiploid ALL 0.85, rho 0.04"] = dict(SCEN["hyperdiploid ALL, blasts 0.85"], rho=0.04)
SCEN["hyperdiploid ALL 0.85, rho 0.005"] = dict(SCEN["hyperdiploid ALL, blasts 0.85"], rho=0.005)


def run(mod, label):
    out = []
    for i, (name, kw) in enumerate(SCEN.items()):
        kw = dict(kw); true = kw.pop("true")
        df = simulate(100 + i, **kw)
        _, summ, _ = mod.add_context(df, CFG)
        out.append({"scenario": name, "true": true, label: summ["tumor_fraction_used"] if summ["tumor_fraction_used"] is not None else np.nan,
                    f"{label}_method": summ["tumor_fraction_method"][:24],
                    f"{label}_imb_frac": round(summ["fraction_genome_imbalanced"], 3),
                    f"{label}_rho": round(summ.get("overdispersion_estimated", np.nan), 4)})
    return pd.DataFrame(out)


if __name__ == "__main__":
    new = run(load_module(ROOT / "origovar" / "context.py"), "new")
    res = new
    if len(sys.argv) > 1:
        old = run(load_module(sys.argv[1]), "old")
        res = old.merge(new, on=["scenario", "true"])
        res["old_err"] = (res["old"] - res["true"]).abs()
    res["new_err"] = (res["new"] - res["true"]).abs()
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))
    print(f"\nmedian abs error: new {res['new_err'].median():.3f}" +
          (f", old {res['old_err'].median():.3f}" if "old_err" in res else ""))
