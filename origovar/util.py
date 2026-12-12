"""Shared helpers: config, table I/O (parquet when available, else tsv.gz), logging."""
from __future__ import annotations

import gzip
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

try:  # parquet is used on the cluster; tsv.gz is the fallback (tests)
    import pyarrow  # noqa: F401
    HAVE_PARQUET = True
except Exception:  # pragma: no cover
    HAVE_PARQUET = False

LOG = logging.getLogger("origovar")


def setup_logging(level="INFO"):
    logging.basicConfig(stream=sys.stderr, level=getattr(logging, level),
                        format="[%(asctime)s] %(levelname)s %(message)s", datefmt="%H:%M:%S")


PATH_KEYS = [("inputs", "sheets_dir"), ("resources", "difficult_regions_bed"), ("resources", "gnomad_af_vcf"),
             ("resources", "panel_of_normals"), ("resources", "gnomad_dir"), ("resources", "external_gene_sets"),
             ("resources", "pgx_variants"), ("resources", "gencode_gtf"), ("resources", "clinvar_vcf"),
             ("resources", "segdup_bed"), ("resources", "blacklist_bed"), ("resources", "civic_dir")]


def load_config(path):
    """Read config.yaml; relative paths are resolved against the repository root."""
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    root = Path(path).resolve().parent.parent
    cfg["_config_path"] = str(Path(path).resolve())
    cfg["_root"] = str(root)

    def rel(p):
        return str(root / p) if p and not os.path.isabs(str(p)) else p
    cfg["outdir"] = rel(cfg["outdir"])
    for a, b in PATH_KEYS:
        if cfg.get(a, {}).get(b):
            cfg[a][b] = rel(cfg[a][b])
    for k, v in list(cfg["resources"].get("gene_sets", {}).items()):
        cfg["resources"]["gene_sets"][k] = rel(v)
    cfg["resources"]["reference_fasta"] = cfg["reference"]["fasta"]
    fmt = cfg.get("table_format", "auto")
    cfg["table_format"] = ("parquet" if HAVE_PARQUET else "tsv.gz") if fmt == "auto" else fmt
    return cfg


def ext(cfg):
    return ".parquet" if cfg["table_format"] == "parquet" else ".tsv.gz"


def mkdir(p):
    Path(p).mkdir(parents=True, exist_ok=True)
    return Path(p)


def write_table(df, path):
    path = str(path)
    mkdir(Path(path).parent)
    tmp = path + ".tmp"
    if path.endswith(".parquet"):
        df.to_parquet(tmp, index=False)
    else:
        df.to_csv(tmp, sep="\t", index=False, compression="gzip" if path.endswith(".gz") else None)
    os.replace(tmp, path)


def read_table(path, columns=None):
    path = str(path)
    if path.endswith(".parquet"):
        return pd.read_parquet(path, columns=columns)
    df = pd.read_csv(path, sep="\t", usecols=columns, low_memory=False,
                     dtype={"chr": str, "sample_id": str, "ref": str, "alt": str, "gene": str})
    for c in df.columns:                      # tsv turns "" into NaN; parquet keeps ""
        if df[c].dtype == object:
            df[c] = df[c].fillna("")
    return df


def write_json(obj, path):
    mkdir(Path(path).parent)

    def default(x):
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return None if np.isnan(x) else float(x)
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, (set, tuple)):
            return list(x)
        return str(x)

    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=default)


def read_json(path):
    with open(path) as fh:
        return json.load(fh)


def smart_open(path):
    path = str(path)
    if path.endswith(".gz") or path.endswith(".bgz"):
        return gzip.open(path, "rt", errors="replace")
    return open(path, "rt", errors="replace")


def read_gene_list(path):
    genes = set()
    if not path:
        return genes
    with smart_open(path) as fh:
        for line in fh:
            g = line.strip().split("\t")[0].strip().upper()
            if g and not g.startswith("#"):
                genes.add(g)
    return genes


def read_sheet(path):
    df = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    need = {"sample_id", "freebayes_vcf"}
    if not need <= set(df.columns):
        raise SystemExit(f"{path}: sample sheet needs columns {sorted(need)} (+ optional manta_vcf)")
    if "manta_vcf" not in df:
        df["manta_vcf"] = ""
    if df["sample_id"].duplicated().any():
        raise SystemExit(f"{path}: duplicated sample_id values")
    return df


class Timer:
    def __init__(self, what):
        self.what = what

    def __enter__(self):
        self.t = time.time()
        LOG.info("start: %s", self.what)
        return self

    def __exit__(self, *a):
        LOG.info("done:  %s (%.1fs)", self.what, time.time() - self.t)


def chrom_sort_key(c):
    c = str(c).replace("chr", "")
    order = {"X": 23, "Y": 24, "M": 25, "MT": 25}
    return int(c) if c.isdigit() else order.get(c, 99)
