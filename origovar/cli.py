"""Command line: python -m origovar.cli <command> --config config/config.yaml [options]"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .util import LOG, ext, load_config, mkdir, read_json, read_table, setup_logging, write_json, write_table


def _samples(cfg):
    return pd.read_csv(Path(cfg["inputs"]["sheets_dir"]) / "samples.tsv", sep="\t", dtype=str)


def _truth(cfg):
    return pd.read_csv(Path(cfg["inputs"]["sheets_dir"]) / "truth.tsv", sep="\t", dtype={"purity": float})


def _cases(cfg):
    s = _samples(cfg)
    return s.loc[s["role"] == "case", "sample_id"].tolist()


def _vcf(cfg, s):
    return Path(cfg["outdir"]) / "calls" / "freebayes" / f"{s}.vcf.gz"


def _manta(cfg, s):
    p = Path(cfg["outdir"]) / "calls" / "manta" / s / "results" / "variants" / "tumorSV.vcf.gz"
    return str(p) if p.exists() else ""


# --------------------------------------------------------------- commands ----
def c_sheets(a, cfg):
    from .sheets import build
    build(cfg, a.work)


def c_gnomad_table(a, cfg):
    from .features import gnomad_table
    n = gnomad_table(a.dump, a.out)
    LOG.info("%s: %d population alleles", a.out, n)


def c_control_extract(a, cfg):
    from .background import control_extract
    control_extract(a.sample, _vcf(cfg, a.sample), _manta(cfg, a.sample), cfg["reference"]["chromosomes"],
                    Path(cfg["outdir"]) / "background" / "per_control", ext(cfg))


def c_control_merge(a, cfg):
    from .background import control_merge, control_sv_merge
    s = _samples(cfg)
    bg = s.loc[s["role"] == "background", "sample_id"].tolist()
    d = Path(cfg["outdir"]) / "background"
    e = ext(cfg)
    for c in cfg["reference"]["chromosomes"]:
        control_merge(c, bg, d / "per_control", d / "merged" / f"background_{c}{e}", cfg["rules"]["min_qual"], e)
    control_sv_merge(bg, d / "per_control", d / "merged" / f"control_sv_breakpoints{e}", e)
    write_json({"n_background_controls": len(bg), "controls": bg}, d / "merged" / "background_summary.json")


def c_features(a, cfg):
    from .context import add_context
    from .features import Annotators, build_features
    e = ext(cfg)
    chroms = cfg["reference"]["chromosomes"]
    bgd = Path(cfg["outdir"]) / "background" / "merged"
    csv = read_table(bgd / f"control_sv_breakpoints{e}")
    ann = Annotators(cfg, chroms)
    df = build_features(a.sample, a.cohort, _vcf(cfg, a.sample), _manta(cfg, a.sample), ann, control_sv=csv,
                        bg_dir=bgd, gnomad_dir=cfg["resources"]["gnomad_dir"], fmt_ext=e)
    df, summ, seg = add_context(df, cfg)
    cd = mkdir(Path(cfg["outdir"]) / "context")
    write_json({"sample_id": a.sample, **summ}, cd / f"{a.sample}.context.json")
    seg.to_csv(cd / f"{a.sample}.segments.tsv", sep="\t", index=False)
    for c in df.columns:
        if df[c].dtype == np.float64:
            df[c] = df[c].astype(np.float32)
    write_table(df, Path(cfg["outdir"]) / "features" / f"{a.sample}{e}")
    LOG.info("%s: %d rows, tumour fraction %s (%s)", a.sample, len(df), summ.get("tumor_fraction"),
             summ.get("tumor_fraction_method"))


def c_spike_design(a, cfg):
    from .truth import design_spikes
    import zlib
    design_spikes(_vcf(cfg, a.control), cfg, cfg["seed"] + zlib.crc32(a.control.encode()) % 10000,
                  Path(cfg["outdir"]) / "spike" / "design" / a.control, a.control)


def c_truth_germline(a, cfg):
    from .truth import germline_sets
    conf, allc = germline_sets(_vcf(cfg, a.normal), cfg["reference"]["chromosomes"])
    d = Path(cfg["outdir"]) / "truth" / "germline"
    write_table(conf, d / f"{a.normal}.conf{ext(cfg)}")
    write_table(allc, d / f"{a.normal}.all{ext(cfg)}")


def c_truth_somatic(a, cfg):
    from .truth import seqc2_somatic
    t = _truth(cfg).set_index("sample_id").loc[a.sample]
    d = Path(cfg["outdir"]) / "truth" / "somatic"
    if t["truth_set"] == "spike":
        tag = a.sample.rsplit("_", 1)[1]
        des = pd.read_csv(Path(cfg["outdir"]) / "spike" / "design" / t["normal_id"] / f"truth_{tag}.tsv", sep="\t")
        real = Path(cfg["outdir"]) / "spike" / "realized" / f"{a.sample}.tsv"
        if real.exists():                       # keep only variants BAMSurgeon actually added
            r = pd.read_csv(real, sep="\t", dtype={"chr": str})
            key_r = set(r["chr"] + ":" + r["pos"].astype(str))
            near = des.apply(lambda x: any(f"{x['chr']}:{x['pos'] + k}" in key_r for k in range(-2, 3)), axis=1)
            LOG.info("%s: %d of %d designed variants realised by BAMSurgeon", a.sample, int(near.sum()), len(des))
            des = des[near]
        write_table(des, d / f"{a.sample}{ext(cfg)}")
    else:
        s2 = cfg["seqc2"]
        som = seqc2_somatic(s2["truth_snv_vcf"], s2["truth_indel_vcf"], set(cfg["reference"]["chromosomes"]))
        if s2.get("truth_bed"):
            from .annot import Regions
            bed = Regions(s2["truth_bed"], cfg["reference"]["chromosomes"])
            som = som[bed.contains(som["chr"], som["pos"].to_numpy()).astype(bool)]
        write_table(som, d / f"{a.sample}{ext(cfg)}")


def c_truth_labels(a, cfg):
    from .truth import label_calls
    from .train import load
    t = _truth(cfg).set_index("sample_id").loc[a.sample]
    e = ext(cfg)
    d = Path(cfg["outdir"]) / "truth"
    df = load(cfg, a.sample, ["chr", "pos", "ref", "alt", "vaf"])
    som = read_table(d / "somatic" / f"{a.sample}{e}")
    conf = read_table(d / "germline" / f"{t['normal_id']}.conf{e}")
    allc = read_table(d / "germline" / f"{t['normal_id']}.all{e}")
    bed = None
    if t["truth_set"] == "seqc2" and cfg["seqc2"].get("truth_bed"):
        from .annot import Regions
        bed = Regions(cfg["seqc2"]["truth_bed"], cfg["reference"]["chromosomes"])
    lab, sub = label_calls(df, som, conf, allc, bed)
    write_table(pd.DataFrame({"truth": lab, "truth_detail": sub}), d / "labels" / f"{a.sample}{e}")
    LOG.info("%s truth labels: %s", a.sample, pd.Series(lab).value_counts().to_dict())


def c_label_model(a, cfg):
    from .train import fit_label_model
    fit_label_model(cfg, _cases(cfg))


def c_folds(a, cfg):
    from .data import make_folds
    cases = _cases(cfg)
    d = mkdir(Path(cfg["outdir"]) / "splits")
    write_json(make_folds(cases, cfg["model"]["folds"], cfg["seed"], cfg["model"]["val_fraction"]), d / "folds.json")
    (d / "cases.txt").write_text("\n".join(cases) + "\n")


def c_cv(a, cfg):
    from .train import run_cv
    run_cv(cfg, a.spec, a.fold)


def c_final(a, cfg):
    from .train import run_final
    run_final(cfg, a.spec)


def c_predict_truth(a, cfg):
    from .train import predict_truth_sample
    predict_truth_sample(cfg, a.spec, a.sample)


def c_benchmark(a, cfg):
    from .benchmark import run
    run(cfg, Path(cfg["inputs"]["sheets_dir"]) / "truth.tsv")


def c_cohort_predictions(a, cfg):
    from .analysis import cohort_predictions
    cohort_predictions(cfg, _cases(cfg))


def c_cohort_summary(a, cfg):
    from .analysis import summary
    summary(cfg, _cases(cfg))


def c_clinical(a, cfg):
    from .clinical import run
    o = Path(cfg["outdir"])
    run(cfg, _cases(cfg), o / "predictions" / "cohort", o / "features", o / "context", ext(cfg))


def c_figures(a, cfg):
    from .figures import run
    run(cfg)


def c_report(a, cfg):
    from .report import run
    run(cfg)


def c_selftest(a, cfg):
    from .nn import EnsembleMLP
    rng = np.random.default_rng(0)
    X = rng.standard_normal((3000, 10)).astype(np.float32)
    y = (X[:, 0] > 0).astype(int) + 2 * (X[:, 1] > 1)
    Y = np.eye(4)[y].astype(np.float32)
    m = EnsembleMLP(10, 4, hidden=32, k=4, lr=3e-3)
    m.fit(X[:2500], Y[:2500], np.ones(2500, np.float32), X[2500:], Y[2500:], np.ones(500, np.float32),
          epochs=40, batch=128, patience=40)
    p, _ = m.predict_proba(X[2500:])
    acc = float((p.argmax(1) == y[2500:]).mean())
    print("neural model self-test accuracy:", round(acc, 3), "(expected > 0.9; majority class 0.42)")
    if acc < 0.85:
        raise SystemExit("neural model self-test FAILED")


COMMANDS = {
    "sheets": (c_sheets, [("--work", {"required": True})]),
    "gnomad-table": (c_gnomad_table, [("--dump", {"required": True}), ("--out", {"required": True})]),
    "control-extract": (c_control_extract, [("--sample", {"required": True})]),
    "control-merge": (c_control_merge, []),
    "features": (c_features, [("--sample", {"required": True}), ("--cohort", {"default": "case"})]),
    "spike-design": (c_spike_design, [("--control", {"required": True})]),
    "truth-germline": (c_truth_germline, [("--normal", {"required": True})]),
    "truth-somatic": (c_truth_somatic, [("--sample", {"required": True})]),
    "truth-labels": (c_truth_labels, [("--sample", {"required": True})]),
    "label-model": (c_label_model, []),
    "folds": (c_folds, []),
    "cv": (c_cv, [("--spec", {"required": True}), ("--fold", {"required": True, "type": int})]),
    "final": (c_final, [("--spec", {"required": True})]),
    "predict-truth": (c_predict_truth, [("--spec", {"required": True}), ("--sample", {"required": True})]),
    "benchmark": (c_benchmark, []),
    "cohort-predictions": (c_cohort_predictions, []),
    "cohort-summary": (c_cohort_summary, []),
    "clinical": (c_clinical, []),
    "figures": (c_figures, []),
    "report": (c_report, []),
    "selftest": (c_selftest, []),
}


def main(argv=None):
    p = argparse.ArgumentParser(prog="origovar")
    p.add_argument("--log-level", default="INFO")
    sp = p.add_subparsers(dest="cmd", required=True)
    for name, (fn, args) in COMMANDS.items():
        q = sp.add_parser(name)
        q.add_argument("--config", required=name != "selftest", default=None)
        for flag, kw in args:
            q.add_argument(flag, **kw)
        q.set_defaults(fn=fn)
    a = p.parse_args(argv)
    setup_logging(a.log_level)
    if a.cmd == "selftest":
        a.fn(a, None)
        return
    cfg = load_config(a.config)
    threads = str(cfg.get("model", {}).get("threads", 4))
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, threads)
    a.fn(a, cfg)


if __name__ == "__main__":
    main()
