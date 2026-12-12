"""Synthetic cohort for the end-to-end test of every Python stage (no patient data, no BAMs).

Writes <out>/ with: reference (fasta, fai, dict), GTF, ClinVar (with RS ids), BEDs, population
AF tables, a CIViC-like table, a config, sample sheets, and calls/ (FreeBayes + Manta VCFs)
for leukemia cases, background controls and held-out spike controls. The spiked genomes are
simulated later by `simulate_spiked.py` from the pipeline's own spike design.
"""
import argparse
import gzip
import hashlib
import shutil
import textwrap
from pathlib import Path

import numpy as np
import yaml

CHROMS = {"chr1": 3_000_000, "chr2": 2_500_000, "chr17": 2_500_000, "chr13": 1_500_000, "chr6": 1_500_000}
GENES = {"chr1": ["NRAS", "DNMT3A", "RUNX1", "IKZF1", "PAX5", "ETV6", "CBL", "TP53", "GATA2", "BRCA2", "GENE1A", "GENE1B"],
         "chr2": ["KRAS", "TET2", "JAK2", "NF1", "FLT3", "ATM", "GENE2A", "GENE2B"],
         "chr17": ["NOTCH1", "CREBBP", "SETD2", "SH2B3", "PTPN11", "CHEK2", "GENE3A", "GENE3B"],
         "chr13": ["NUDT15", "GENE13A"], "chr6": ["TPMT", "GENE6A"]}
PGX = [("chr6", "rs1800462"), ("chr6", "rs1800460"), ("chr6", "rs1142345"), ("chr13", "rs116855232")]


def wgz(path, text):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as fh:
        fh.write(text)


def fb_line(c, p, ref, alt, dp, ao, qual, rng, strand_bias=False, low_mq=False):
    ro = max(dp - ao, 0)
    saf = int(rng.binomial(ao, 0.03 if strand_bias else 0.5))
    vaf = ao / max(dp, 1)
    gt = "1/1" if vaf > 0.85 else "0/1"
    t = "snp" if len(ref) == len(alt) == 1 else ("ins" if len(alt) > len(ref) else "del")
    mqm = rng.uniform(5, 18) if low_mq else rng.normal(59, 1.5)
    info = (f"AO={ao};DP={dp};RO={ro};QA={ao * 35};QR={ro * 35};MQM={mqm:.1f};MQMR=60;SAF={saf};SAR={ao - saf};"
            f"SRF={ro // 2};SRR={ro - ro // 2};RPL={ao // 2};RPR={ao - ao // 2};PAIRED=1;EPP={rng.exponential(3):.2f};"
            f"RPP={rng.exponential(3):.2f};SAP={rng.exponential(3 if not strand_bias else 40):.2f};SRP=3;"
            f"ODDS={rng.uniform(1, 50):.2f};RUN=1;TYPE={t}")
    return f"{c}\t{p}\t.\t{ref}\t{alt}\t{qual:.1f}\t.\t{info}\tGT:DP:AD:RO:AO\t{gt}:{dp}:{ro},{ao}:{ro}:{ao}\n"


def bb(rng, dp, p, rho=0.005):
    s = (1 - rho) / rho
    p = float(np.clip(p, 1e-3, 1 - 1e-3))
    return int(rng.binomial(dp, rng.beta(p * s, (1 - p) * s)))


def write_vcf(path, sid, lines):
    lines.sort(key=lambda x: (list(CHROMS).index(x[0]), x[1]))
    seen, body = set(), []
    for c, p, l in lines:
        if (c, p) not in seen:
            seen.add((c, p)); body.append(l)
    hdr = "##fileformat=VCFv4.2\n##source=freeBayes v1.3.6\n" + "".join(
        f"##contig=<ID={c},length={L}>\n" for c, L in CHROMS.items()) + \
        f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{sid}\n"
    wgz(path, hdr + "".join(body))


def write_manta(path, sid, svs):
    mh = "##fileformat=VCFv4.1\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + sid + "\n"
    wgz(path, mh + "".join(f"{c}\t{p}\tMantaDEL:{i}\tN\t<{t}>\t100\t{f}\tSVTYPE={t};END={e}\tGT\t0/1\n"
                           for i, (c, p, t, f, e) in enumerate(svs)))


class World:
    def __init__(self, out, rng):
        self.out, self.rng = Path(out), rng
        self.seqs = {c: rng.choice(list("ACGT"), n) for c, n in CHROMS.items()}
        self.pool = []
        for c, L in CHROMS.items():
            for p in np.sort(rng.choice(np.arange(1000, L - 1000), int(L / 400), replace=False)):
                ref = self.seqs[c][p - 1]
                self.pool.append((c, int(p), ref, rng.choice([b for b in "ACGT" if b != ref]), float(rng.beta(0.5, 2.0))))
        self.art = [(c, int(p)) for c, L in CHROMS.items() for p in rng.choice(np.arange(1000, L - 1000), 120, replace=False)]

    def germline_lines(self, loh=None, f=0.0):
        rng, L = self.rng, []
        for c, p, ref, alt, af in self.pool:
            if rng.random() < min(0.9, af * 1.7):
                hom = rng.random() < af
                dp = int(rng.poisson(35)) + 5
                v = 0.995 if hom else 0.5
                if loh and c == loh[0] and loh[1] <= p <= loh[2] and not hom:
                    v = (1 + f) / 2 if rng.random() < 0.5 else (1 - f) / 2
                ao = bb(rng, dp, v)
                if ao >= 1:
                    L.append((c, p, fb_line(c, p, ref, alt, dp, ao, rng.uniform(30, 900), rng)))
        for _ in range(int(len(self.pool) * 0.05)):             # private germline
            c = rng.choice(list(CHROMS)); p = int(rng.integers(1000, CHROMS[c] - 1000)); ref = self.seqs[c][p - 1]
            dp = int(rng.poisson(35)) + 5
            L.append((c, p, fb_line(c, p, ref, rng.choice([b for b in "ACGT" if b != ref]), dp, bb(rng, dp, 0.5), rng.uniform(30, 600), rng)))
        return L

    def noise_lines(self):
        rng, L = self.rng, []
        for c, p in self.art:
            if rng.random() < 0.3:
                dp = int(rng.poisson(35)) + 5; ref = self.seqs[c][p - 1]
                L.append((c, p, fb_line(c, p, ref, "T" if ref != "T" else "G", dp, int(rng.integers(1, 4)),
                                        rng.uniform(0, 15), rng, strand_bias=rng.random() < .5, low_mq=rng.random() < .3)))
        for _ in range(200):
            c = rng.choice(list(CHROMS)); p = int(rng.integers(1000, CHROMS[c] - 1000)); ref = self.seqs[c][p - 1]
            dp = int(rng.poisson(35)) + 5
            L.append((c, p, fb_line(c, p, ref, "A" if ref != "A" else "C", dp, int(rng.integers(1, 3)),
                                    rng.uniform(0, 25), rng, strand_bias=True)))
        return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--cases", type=int, default=10)
    ap.add_argument("--controls", type=int, default=10)
    a = ap.parse_args()
    rng = np.random.default_rng(3)
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "ref").mkdir(parents=True)
    W = World(out, rng)
    # reference + fai + dict (M5 of each sequence)
    with open(out / "ref/genome.fasta", "w") as fh, open(out / "ref/genome.fasta.fai", "w") as fai, \
            open(out / "ref/genome.dict", "w") as dct:
        off = 0
        dct.write("@HD\tVN:1.6\n")
        for c, s in W.seqs.items():
            hdr = f">{c}\n"; fh.write(hdr); off += len(hdr)
            fai.write(f"{c}\t{len(s)}\t{off}\t60\t61\n")
            j = "".join(s)
            body = "\n".join(j[i:i + 60] for i in range(0, len(j), 60)) + "\n"
            fh.write(body); off += len(body)
            dct.write(f"@SQ\tSN:{c}\tLN:{len(s)}\tM5:{hashlib.md5(''.join(s).encode()).hexdigest()}\n")
    # genes (canonical CDS: three exons)
    gtf, gene_pos = [], {}
    for c, names in GENES.items():
        st = np.sort(rng.choice(np.arange(100_000, CHROMS[c] - 200_000, 10_000), len(names), replace=False))
        for n, s0 in zip(names, st):
            e0 = s0 + int(rng.integers(30_000, 90_000))
            gene_pos[n] = (c, int(s0), int(e0))
            attr = f'gene_id "ENSG_{n}"; transcript_id "ENST_{n}"; gene_type "protein_coding"; gene_name "{n}"; tag "Ensembl_canonical";'
            gtf.append(f'{c}\tHAVANA\tgene\t{s0}\t{e0}\t.\t+\t.\tgene_id "ENSG_{n}"; gene_type "protein_coding"; gene_name "{n}";\n')
            for k in range(3):
                b = s0 + 1000 + k * 5000
                gtf.append(f"{c}\tHAVANA\tCDS\t{b}\t{b + 299}\t.\t+\t0\t{attr}\n")
    wgz(out / "ref/genes.gtf.gz", "".join(gtf))
    # ClinVar with RS ids; PGx sites placed inside TPMT / NUDT15
    cv = ["##fileformat=VCFv4.1\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"]
    for x in W.pool[::30]:
        cv.append(f"{x[0][3:]}\t{x[1]}\t.\t{x[2]}\t{x[3]}\t.\t.\tCLNSIG=Benign;RS={x[1]}\n")
    pgx_sites = []
    for c, rs in PGX:
        g = "TPMT" if c == "chr6" else "NUDT15"
        p = gene_pos[g][1] + 1000 + int(rng.integers(0, 299))
        ref = W.seqs[c][p - 1]; alt = [b for b in "ACGT" if b != ref][0]
        pgx_sites.append((c, p, ref, alt))
        cv.append(f"{c[3:]}\t{p}\t{rs}\t{ref}\t{alt}\t.\t.\tCLNSIG=drug_response;RS={rs[2:]}\n")
        W.pool.append((c, p, ref, alt, 0.08))
    for g in ("TP53", "RUNX1", "GATA2"):
        c, s0, _ = gene_pos[g]; p = s0 + 1100; ref = W.seqs[c][p - 1]; alt = [b for b in "ACGT" if b != ref][1]
        cv.append(f"{c[3:]}\t{p}\t.\t{ref}\t{alt}\t.\t.\tCLNSIG=Pathogenic\n")
        W.pool.append((c, p, ref, alt, 0.02))
    wgz(out / "ref/clinvar.vcf.gz", "".join(cv))
    for name, n in (("segdup", 10), ("blacklist", 4), ("difficult", 25)):
        with open(out / f"ref/{name}.bed", "w") as fh:
            for c, L in CHROMS.items():
                for s0 in np.sort(rng.choice(np.arange(0, L - 20000), n, replace=False)):
                    fh.write(f"{c}\t{s0}\t{s0 + int(rng.integers(2000, 15000))}\n")
    gd = out / "resources/gnomad_sites"; gd.mkdir(parents=True)
    for c in CHROMS:
        rows = [f"{x[0]}\t{x[1]}\t{x[2]}\t{x[3]}\t{x[4]:.4g}\n" for x in W.pool if x[0] == c]
        (gd / f"dump_{c}.tsv").write_text("".join(rows))
    (out / "ref/civic").mkdir()
    (out / "ref/civic/VariantSummaries.tsv").write_text("gene\tvariant\nKRAS\tG12D\nNRAS\tQ61K\nFLT3\tD835Y\n")
    # samples
    calls = out / "results/calls"
    drivers = ["NRAS", "KRAS", "IKZF1", "PAX5", "ETV6", "NOTCH1", "CREBBP", "SETD2", "FLT3", "JAK2", "PTPN11", "CBL"]
    rows_s = []
    for i in range(a.cases):
        sid = f"CASE{i + 1:02d}"
        f = rng.uniform(0.4, 0.95)
        loh = ("chr1", 200_000, 1_200_000) if i % 2 == 0 else None
        L = W.germline_lines(loh, f) + W.noise_lines()
        for _ in range(150):
            c = rng.choice(list(CHROMS)); p = int(rng.integers(1000, CHROMS[c] - 1000)); ref = W.seqs[c][p - 1]
            dp = int(rng.poisson(38)) + 8
            v = f / 2 if rng.random() < 0.7 else f / 2 * rng.uniform(0.2, 0.7)
            L.append((c, p, fb_line(c, p, ref, rng.choice([b for b in "ACGT" if b != ref]), dp, max(3, bb(rng, dp, v)),
                                    rng.uniform(20, 300), rng)))
        for g in rng.choice(drivers, 3, replace=False):
            c, s0, _ = gene_pos[g]; p = s0 + 1000 + int(rng.integers(0, 299)); ref = W.seqs[c][p - 1]
            dp = int(rng.poisson(40)) + 10
            L.append((c, p, fb_line(c, p, ref, rng.choice([b for b in "ACGT" if b != ref]), dp, max(4, bb(rng, dp, f / 2)),
                                    rng.uniform(50, 500), rng)))
        svs = [(c, int(rng.integers(50_000, CHROMS[c] - 50_000)), "DEL", "PASS", 0) for c in rng.choice(list(CHROMS), 3)]
        svs = [(c, p, t, fl, p + 5000) for c, p, t, fl, _ in svs]
        write_vcf(calls / f"freebayes/{sid}.vcf.gz", sid, L)
        write_manta(calls / f"manta/{sid}/results/variants/tumorSV.vcf.gz", sid, svs + [("chr1", 800_000, "DEL", "PASS", 803_000)])
        rows_s.append((sid, "case", "case"))
    for i in range(a.controls + 2):
        sid = f"CTRL{i + 1:02d}"
        L = W.germline_lines() + W.noise_lines()
        write_vcf(calls / f"freebayes/{sid}.vcf.gz", sid, L)
        write_manta(calls / f"manta/{sid}/results/variants/tumorSV.vcf.gz", sid, [("chr1", 800_100, "DEL", "PASS", 803_000)])
        rows_s.append((sid, "control", "background" if i < a.controls else "spike_source"))
    # config
    repo = Path(a.repo)
    cfg = yaml.safe_load(open(repo / "config/config.example.yaml"))
    sheets = out / "config/sheets"; sheets.mkdir(parents=True)
    import pandas as pd
    S = pd.DataFrame(rows_s, columns=["sample_id", "group", "role"]).assign(path="", ref="REF")
    truth = []
    spikes = [r[0] for r in rows_s if r[2] == "spike_source"]
    for j, c in enumerate(spikes):
        for p in cfg["spike"]["purities"]:
            sid = f"{c}_P{int(round(p * 100)):02d}"
            S.loc[len(S)] = [sid, "spiked", "truth", "", "REF"]
            truth.append({"sample_id": sid, "truth_set": "spike", "normal_id": c, "purity": p, "calibration": int(j == 0)})
    S.to_csv(sheets / "samples.tsv", sep="\t", index=False)
    pd.DataFrame(truth).to_csv(sheets / "truth.tsv", sep="\t", index=False)
    for k in ("ch_like", "leukemia_driver", "predisposition"):
        src = repo / cfg["resources"]["gene_sets"][k]
        dst = out / "config/gene_sets" / Path(src).name
        dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy(src, dst)
        cfg["resources"]["gene_sets"][k] = str(dst)
    ext_dir = out / "config/external_gene_sets"; ext_dir.mkdir()
    (ext_dir / "ALL_like.txt").write_text("\n".join(drivers[:8] + ["GENE1A", "GENE2A", "GENE3A"]) + "\n")
    (ext_dir / "junk.txt").write_text("ACADEMIC.OUP.COM\nARTICLE\nBLOOD\nKRAS\n")
    shutil.copy(repo / "config/pgx_variants.tsv", out / "config/pgx_variants.tsv")
    cfg.update({"project": str(out), "outdir": str(out / "results"), "table_format": "auto"})
    cfg["inputs"]["sheets_dir"] = str(sheets)
    cfg["reference"].update({"fasta": str(out / "ref/genome.fasta"), "chromosomes": list(CHROMS)})
    cfg["resources"].update({"gencode_gtf": str(out / "ref/genes.gtf.gz"), "clinvar_vcf": str(out / "ref/clinvar.vcf.gz"),
                             "segdup_bed": str(out / "ref/segdup.bed"), "blacklist_bed": str(out / "ref/blacklist.bed"),
                             "difficult_regions_bed": str(out / "ref/difficult.bed"), "gnomad_dir": str(gd),
                             "civic_dir": str(out / "ref/civic"), "external_gene_sets": str(ext_dir),
                             "pgx_variants": str(out / "config/pgx_variants.tsv")})
    cfg["seqc2"]["enabled"] = False
    cfg["spike"].update({"n_snv_random": 300, "n_indel_random": 60, "n_snv_driver_cds": 60, "n_snv_ch_cds": 40,
                         "min_distance_to_variant": 20})
    cfg["model"].update({"folds": 5, "cap_per_class": 4000, "epochs": 6, "patience": 3, "hidden_dim": 64,
                         "n_members": 4, "batch_size": 1024, "threads": 2})
    cfg["concordance"]["n_permutations"] = 100
    cfg["sample_context"]["min_markers_per_bin"] = 10
    cfg["sample_context"]["bin_mb"] = 0.25
    cfg["sample_context"]["min_segment_mb"] = 1.0          # the synthetic chromosomes are short
    yaml.safe_dump(cfg, open(out / "config/config.yaml", "w"), sort_keys=False)
    print("synthetic project at", out)


if __name__ == "__main__":
    main()
