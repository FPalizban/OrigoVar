#!/usr/bin/env python3
"""Compute samtools subsampling fractions for an in-silico tumor/normal mixture.

For target depth D and tumor DNA (read) fraction f:
    tumor_frac  = f * D / C_tumor
    normal_frac = (1 - f) * D / C_normal
C = autosomal mean depth from mosdepth *.mosdepth.summary.txt.

Note: f is the fraction of READS from the tumor library. Because HCC1395 is
hyper-diploid, f is not identical to the tumor CELL fraction; we report it as
"tumor DNA fraction" in the manuscript.

Usage: mix_plan.py tumor.summary.txt normal.summary.txt FRACTION DEPTH
Prints: "<tumor_frac> <normal_frac> <C_tumor> <C_normal>"
"""
import re
import sys


def autosomal_mean(path):
    length = bases = 0
    with open(path) as fh:
        next(fh)
        for line in fh:
            chrom, ln, bs, *_ = line.rstrip("\n").split("\t")
            if re.fullmatch(r"(chr)?([1-9]|1[0-9]|2[0-2])", chrom):
                length += int(ln)
                bases += float(bs)
    if length == 0:
        sys.exit(f"no autosomes found in {path}")
    return bases / length


def plan(c_t, c_n, f, depth):
    if not 0 < f < 1:
        raise ValueError("fraction must be in (0,1)")
    st, sn = f * depth / c_t, (1 - f) * depth / c_n
    if st > 1 or sn > 1:
        raise ValueError(
            f"target depth {depth}x not reachable at f={f}: needs tumor {st:.2f}, normal {sn:.2f} (>1). "
            "Lower mixtures.target_depth or add more SEQC2 replicates.")
    return st, sn


def feasible_depth(c_t, c_n, fractions, depth):
    """Largest depth <= target that is reachable for EVERY fraction, so all mixtures
    share one depth (a shallow SEQC2 run then lowers depth instead of failing)."""
    d_max = min(min(c_t / f, c_n / (1 - f)) for f in fractions)
    return min(depth, 0.98 * d_max)


if __name__ == "__main__":
    t, n, f, d = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
    fracs = [float(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else [f]
    ct, cn = autosomal_mean(t), autosomal_mean(n)
    d_use = feasible_depth(ct, cn, fracs, d)
    if d_use < d:
        print(f"WARNING: {d}x not reachable for all fractions (tumor {ct:.1f}x, normal {cn:.1f}x); "
              f"using {d_use:.1f}x for every mixture", file=sys.stderr)
    st, sn = plan(ct, cn, f, d_use)
    print(f"{st:.6f} {sn:.6f} {ct:.2f} {cn:.2f} {d_use:.2f}")
