"""Stand-in for BAMSurgeon + calling in the synthetic test: builds the spiked genomes' FreeBayes,
Manta and Mutect2-like VCFs from the pipeline's own spike design and the pure control calls."""
import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_synthetic import CHROMS, bb, fb_line, wgz  # noqa: E402

cfg = yaml.safe_load(open(sys.argv[1]))
out = Path(cfg["outdir"])
rng = np.random.default_rng(11)
seq = {}
fa = open(cfg["reference"]["fasta"]).read().split(">")[1:]
for blk in fa:
    name, rest = blk.split("\n", 1)
    seq[name] = rest.replace("\n", "")
truth = pd.read_csv(Path(cfg["inputs"]["sheets_dir"]) / "truth.tsv", sep="\t")
for t in truth.itertuples():
    tag = t.sample_id.rsplit("_", 1)[1]
    des = pd.read_csv(out / "spike" / "design" / t.normal_id / f"truth_{tag}.tsv", sep="\t")
    with gzip.open(out / "calls" / "freebayes" / f"{t.normal_id}.vcf.gz", "rt") as fh:
        lines = fh.readlines()
    hdr = [l for l in lines if l.startswith("#")]
    body = [l for l in lines if not l.startswith("#")]
    m2_to, m2_tn = [], []
    for r in des.itertuples():
        dp = int(rng.poisson(35)) + 5
        ao = bb(rng, dp, r.vaf_target)
        if ao < 2:
            continue
        if r.type == "SNV":
            ref, alt = r.ref, r.alt
        elif r.type == "INS":
            ref = seq[r.chr][r.pos - 1]; alt = ref + r.alt
        else:
            ref = seq[r.chr][r.pos - 2:r.pos - 1 + r.length]; alt = ref[0]
        pos = r.pos if r.type == "SNV" else r.pos - (0 if r.type == "INS" else 1)
        body.append(fb_line(r.chr, pos, ref, alt, dp, ao, float(rng.uniform(10, 300)), rng))
        if ao / dp >= 0.04 and rng.random() < 0.85:
            m2_to.append((r.chr, pos, ref, alt))
        if rng.random() < 0.92:
            m2_tn.append((r.chr, pos, ref, alt))
    gl = [l.split("\t") for l in body[: len(body) // 40]]
    for x in gl:
        if rng.random() < 0.03:
            m2_to.append((x[0], int(x[1]), x[3], x[4].split(",")[0]))
    body.sort(key=lambda l: (list(CHROMS).index(l.split("\t")[0]), int(l.split("\t")[1])))
    wgz(out / "calls" / "freebayes" / f"{t.sample_id}.vcf.gz", "".join(hdr) + "".join(body))
    src = out / "calls" / "manta" / t.normal_id / "results" / "variants" / "tumorSV.vcf.gz"
    dst = out / "calls" / "manta" / t.sample_id / "results" / "variants" / "tumorSV.vcf.gz"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(src.read_bytes())
    for name, calls in (("mutect2_to", m2_to), ("mutect2_tn", m2_tn)):
        h = "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        calls = sorted(set(calls), key=lambda x: (list(CHROMS).index(x[0]), x[1]))
        wgz(out / "comparators" / name / f"{t.sample_id}.vcf.gz",
            h + "".join(f"{c}\t{p}\t.\t{r}\t{a}\t.\tPASS\t.\n" for c, p, r, a in calls))
print("spiked genomes simulated:", len(truth))
