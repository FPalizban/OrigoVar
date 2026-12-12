#!/usr/bin/env python3
"""Fixed-size regions over the analysis chromosomes: id<TAB>chr:start-end (FreeBayes -r syntax)."""
import sys
fai, mb = sys.argv[1], float(sys.argv[2])
chroms = sys.argv[3].split(",")
lens = {l.split("\t")[0]: int(l.split("\t")[1]) for l in open(fai)}
step, n = int(mb * 1e6), 0
for c in chroms:
    if c not in lens:
        continue
    for s in range(0, lens[c], step):
        print(f"{n:05d}\t{c}:{s}-{min(s + step, lens[c])}")
        n += 1
