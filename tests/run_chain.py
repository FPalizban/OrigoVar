"""Runs every Python stage in dependency order on the synthetic project (no Snakemake needed)."""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

cfgp = sys.argv[1]
cfg = yaml.safe_load(open(cfgp))
here = Path(__file__).resolve().parent
S = pd.read_csv(Path(cfg["inputs"]["sheets_dir"]) / "samples.tsv", sep="\t")
T = pd.read_csv(Path(cfg["inputs"]["sheets_dir"]) / "truth.tsv", sep="\t")
cases = S.loc[S.role == "case", "sample_id"].tolist()
bg = S.loc[S.role == "background", "sample_id"].tolist()
spk = S.loc[S.role == "spike_source", "sample_id"].tolist()
NJ = int(os.environ.get("TEST_CORES", 2))
env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}


def run(*a):
    cmd = [sys.executable, "-m", "origovar.cli", a[0], "--config", cfgp, *a[1:]]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=here.parent, env=env)
    if r.returncode:
        print(" ".join(cmd)); print(r.stderr[-5000:]); sys.exit(1)


def par(jobs):
    with ThreadPoolExecutor(NJ) as ex:
        list(ex.map(lambda j: run(*j), jobs))


sys.path.insert(0, str(here.parent))
from origovar.util import ext, load_config  # noqa: E402
E = ext(load_config(cfgp))
gd = Path(cfg["resources"]["gnomad_dir"])
for f in sorted(gd.glob("dump_*.tsv")):
    c = f.stem.replace("dump_", "")
    run("gnomad-table", "--dump", str(f), "--out", str(gd / f"gnomad_{c}{E}"))
par([("control-extract", "--sample", s) for s in bg])
run("control-merge")
par([("spike-design", "--control", c) for c in spk])
subprocess.run([sys.executable, str(here / "simulate_spiked.py"), cfgp], check=True)
par([("truth-germline", "--normal", c) for c in spk])
par([("features", "--sample", s, "--cohort", "case") for s in cases] +
    [("features", "--sample", s, "--cohort", "truth") for s in T.sample_id])
par([("truth-somatic", "--sample", s) for s in T.sample_id])
par([("truth-labels", "--sample", s) for s in T.sample_id])
run("label-model"); run("folds")
specs = list(cfg["model"]["specs"])
par([("cv", "--spec", sp, "--fold", str(k)) for sp in specs for k in range(cfg["model"]["folds"])])
par([("final", "--spec", sp) for sp in specs])
par([("predict-truth", "--spec", sp, "--sample", s) for sp in specs for s in T.sample_id])
for step in ("benchmark", "cohort-predictions", "cohort-summary", "clinical", "figures", "report"):
    print("step", step, flush=True)
    run(step)
print("CHAIN OK")
