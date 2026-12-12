"""Weak supervision and model training.

  label-model   fit the label model on the cases' labeling-function votes (no truth)
  cv            patient-level cross-validation of every model spec; out-of-fold predictions
  final         every spec refit on all cases (validation patients held out for early
                stopping and temperature); applied unchanged to the truth sets
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import labels as L
from .data import KEYS, Preprocessor, view_columns
from .labelmodel import LabelModel
from .metrics import head_metrics
from .model_sklearn import SklearnModel
from .nn import EnsembleMLP
from .util import LOG, ext, mkdir, read_json, read_table, write_json, write_table

LF_COLS = ["vaf", "dp", "ao", "qual", "gnomad_af", "is_pediatric_leukemia_driver_gene", "is_CH_like_gene",
           "is_germline_predisposition_gene", "clinvar_pathogenic", "near_sv_10kb", "variant_type", "llr_germ_vs_som"]
CLASSES = L.ORIGIN


def fpath(cfg, s):
    return Path(cfg["outdir"]) / "features" / f"{s}{ext(cfg)}"


def table_columns(path):
    path = str(path)
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        return pq.ParquetFile(path).schema.names
    return pd.read_csv(path, sep="\t", nrows=0).columns.tolist()


def load(cfg, s, cols):
    p = fpath(cfg, s)
    have = set(table_columns(p))
    df = read_table(p, columns=[c for c in dict.fromkeys(cols) if c in have])
    for c in cols:
        if c not in df:
            df[c] = np.nan
    return df


# ------------------------------------------------------------ label model -----
def fit_label_model(cfg, cases):
    out = mkdir(Path(cfg["outdir"]) / "labels")
    rng = np.random.default_rng(cfg["seed"])
    V = []
    for s in cases:
        df = load(cfg, s, LF_COLS)
        names, v = L.labeling_functions(df, cfg["rules"])
        if len(v) > 300000:
            v = v[rng.choice(len(v), 300000, replace=False)]
        V.append(v)
    V = np.concatenate(V)
    lm = LabelModel(len(CLASSES), seed=cfg["seed"]).fit(V)
    write_json({**lm.to_dict(), "lf_names": names, "classes": CLASSES}, out / "label_model.json")
    # diagnostics (Table: labeling functions)
    rows = []
    for j, n in enumerate(names):
        fired = V[:, j] >= 0
        others = np.delete(V, j, axis=1)
        conflict = fired & ((others >= 0) & (others != V[:, [j]])).any(1)
        rows.append({"labeling_function": n, "votes_for": CLASSES[int(np.max(V[fired, j]))] if fired.any() else "",
                     "coverage": float(fired.mean()), "conflict_rate": float(conflict.sum() / max(fired.sum(), 1)),
                     "estimated_precision": lm.lf_accuracy[j]})
    pd.DataFrame(rows).to_csv(out / "labeling_function_summary.tsv", sep="\t", index=False)
    P = lm.predict_proba(V)
    cov = ~np.isnan(P[:, 0])
    pd.DataFrame({"class": CLASSES, "prior": lm.prior, "share_of_labelled_rows":
                  np.bincount(P[cov].argmax(1), minlength=len(CLASSES)) / max(cov.sum(), 1)}).to_csv(
        out / "label_model_classes.tsv", sep="\t", index=False)
    LOG.info("label model: %d votes rows, coverage %.3f", len(V), cov.mean())


def label_probs(cfg, df):
    d = read_json(Path(cfg["outdir"]) / "labels" / "label_model.json")
    lm = LabelModel.from_dict(d)
    _, v = L.labeling_functions(df, cfg["rules"])
    return lm.predict_proba(v)


# ------------------------------------------------------------ training rows ---
def spec_of(cfg, name):
    s = dict(cfg["model"]["specs"][name])
    s.setdefault("backend", "nn")
    s.setdefault("recon", False)
    s["num"], s["cat"] = view_columns(s["views"])
    return s


def rows_for(cfg, cases, spec, cap, seed):
    rng = np.random.default_rng(seed)
    need = list(dict.fromkeys(spec["num"] + spec["cat"] + LF_COLS))
    parts, Ys = [], []
    for s in cases:
        df = load(cfg, s, need)
        P = label_probs(cfg, df)
        ok = ~np.isnan(P[:, 0]) & (np.nan_to_num(P.max(1)) >= cfg["model"]["min_label_confidence"])
        idx = np.where(ok)[0]
        lab = P[idx].argmax(1)
        keep = []
        for c in range(len(CLASSES)):
            ii = idx[lab == c]
            keep.append(rng.choice(ii, cap, replace=False) if len(ii) > cap else ii)
        keep = np.sort(np.concatenate(keep))
        parts.append(df.iloc[keep])
        Ys.append(P[keep])
    X = pd.concat(parts, ignore_index=True)
    Y = np.concatenate(Ys).astype(np.float32)
    freq = np.bincount(Y.argmax(1), minlength=len(CLASSES)).astype(float)
    cw = 1 / np.sqrt(np.maximum(freq, 1))
    cw = cw / (cw * freq).sum() * freq.sum()
    w = cw[Y.argmax(1)].astype(np.float32)
    return X, Y, w


def make_model(cfg, spec, d_in):
    m = cfg["model"]
    if spec["backend"] in ("hgb", "logistic"):
        return SklearnModel(spec["backend"], len(CLASSES), seed=cfg["seed"])
    return EnsembleMLP(d_in, len(CLASSES), hidden=m["hidden_dim"], k=m["n_members"], dropout=m["dropout"],
                       recon=spec["recon"], recon_weight=m["recon_weight"], mask_rate=m["mask_rate"], q=m["gce_q"],
                       lr=m["lr"], weight_decay=m["weight_decay"], seed=cfg["seed"])


def fit_spec(cfg, spec, train, val, out, seed):
    import os
    os.environ.setdefault("OMP_NUM_THREADS", str(cfg["model"]["threads"]))
    cap = cfg["model"]["cap_per_class"]
    Xtr, Ytr, wtr = rows_for(cfg, train, spec, cap, seed)
    Xva, Yva, wva = rows_for(cfg, val, spec, cap, seed + 1)
    pre = Preprocessor().fit(Xtr, spec["num"], spec["cat"])
    A, Av = pre.transform(Xtr), pre.transform(Xva)
    model = make_model(cfg, spec, A.shape[1])
    hist = model.fit(A, Ytr, wtr, Av, Yva, wva, epochs=cfg["model"]["epochs"], batch=cfg["model"]["batch_size"],
                     patience=cfg["model"]["patience"], log=LOG.info)
    T = model.fit_temperature(Av, Yva)
    model.save(out / "model.pkl")
    write_json(pre.to_dict(), out / "preprocessor.json")
    pd.DataFrame(hist or []).to_csv(out / "history.tsv", sep="\t", index=False)
    write_json({"spec": spec, "train": train, "val": val, "temperature": T, "n_train_rows": len(Xtr),
                "n_val_rows": len(Xva), "train_label_mix": np.bincount(Ytr.argmax(1), minlength=4).tolist()},
               out / "fit.json")
    return model, pre


def load_model(d):
    pre = Preprocessor.from_dict(read_json(Path(d) / "preprocessor.json"))
    spec = read_json(Path(d) / "fit.json")["spec"]
    m = SklearnModel.load(Path(d) / "model.pkl") if spec["backend"] in ("hgb", "logistic") \
        else EnsembleMLP.load(Path(d) / "model.pkl")
    return m, pre, spec


def predict_df(cfg, model, pre, spec, df, lm=None):
    P, spread = model.predict_proba(pre.transform(df))
    out = df[KEYS[1:]].copy() if all(k in df for k in KEYS[1:]) else pd.DataFrame(index=df.index)
    for i, c in enumerate(CLASSES):
        out[f"p_{c}"] = P[:, i]
    out["pred"] = np.array(CLASSES, dtype=object)[P.argmax(1)]
    out["member_spread"] = spread
    if lm is not None:
        ok = ~np.isnan(lm[:, 0])
        out["weak_label"] = np.where(ok, np.array(CLASSES, dtype=object)[np.nan_to_num(lm).argmax(1)], "")
        out["weak_confidence"] = np.nan_to_num(np.nanmax(np.where(ok[:, None], lm, 0), axis=1))
    return out


# ------------------------------------------------------------------- CV --------
def current_cases(cfg):
    S = pd.read_csv(Path(cfg["inputs"]["sheets_dir"]) / "samples.tsv", sep="\t", dtype=str)
    return sorted(S.loc[S["role"] == "case", "sample_id"])


def check_folds(cfg, folds):
    """The folds must cover exactly the current cases (the sheets can change after folds were made)."""
    cases = set(current_cases(cfg))
    used = {s for f in folds for k in ("train", "val", "test") for s in f[k]}
    if used != cases:
        raise SystemExit(f"splits/folds.json does not match the current cases (extra: {sorted(used - cases)[:5]}, "
                         f"missing: {sorted(cases - used)[:5]}); delete {cfg['outdir']}/splits and rerun")


def run_cv(cfg, spec_name, fold_id):
    folds = read_json(Path(cfg["outdir"]) / "splits" / "folds.json")
    check_folds(cfg, folds)
    f = folds[fold_id]
    spec = spec_of(cfg, spec_name)
    out = mkdir(Path(cfg["outdir"]) / "models" / "cv" / spec_name / f"fold{fold_id}")
    model, pre = fit_spec(cfg, spec, f["train"], f["val"], out, cfg["seed"] + fold_id)
    keep_pred = spec_name in (cfg["model"]["primary"], "view_B_only")
    need = list(dict.fromkeys(KEYS[1:] + spec["num"] + spec["cat"] + LF_COLS + ["weak_origin_v2", "weak_origin_v1"]))
    ys, ps, yr = [], [], []
    for s in f["test"]:
        df = load(cfg, s, need)
        lm = label_probs(cfg, df)
        pr = predict_df(cfg, model, pre, spec, df, lm)
        if keep_pred:
            write_table(pr, Path(cfg["outdir"]) / "predictions" / "oof" / spec_name / f"{s}{ext(cfg)}")
        ok = pr["weak_confidence"].to_numpy() >= cfg["model"]["min_label_confidence"]
        ys.append(np.nan_to_num(lm[ok]).argmax(1))
        ps.append(pr.loc[ok, [f"p_{c}" for c in CLASSES]].to_numpy())
        yr.append(L.rules_as_origin(df["weak_origin_v2"].astype(str).to_numpy())[ok])
    y, P = np.concatenate(ys), np.concatenate(ps)
    met = {"spec": spec_name, "fold": fold_id, "test": f["test"],
           "vs_label_model": head_metrics(y, P, CLASSES, seed=fold_id)}
    yr = np.concatenate(yr)
    m = yr >= 0
    met["vs_rules_v2"] = head_metrics(yr[m], P[m], CLASSES, seed=fold_id)
    write_json(met, out / "metrics.json")
    LOG.info("cv %s fold %d: macro-F1 vs label model %.3f", spec_name, fold_id, met["vs_label_model"]["macro_f1"])


def run_final(cfg, spec_name):
    cases = current_cases(cfg)
    rng = np.random.default_rng(cfg["seed"] + 999)
    val = sorted(rng.choice(cases, max(1, int(round(cfg["model"]["val_fraction"] * len(cases)))), replace=False))
    train = [c for c in cases if c not in val]
    out = mkdir(Path(cfg["outdir"]) / "models" / "final" / spec_name)
    fit_spec(cfg, spec_of(cfg, spec_name), train, val, out, cfg["seed"] + 500)


def predict_truth_sample(cfg, spec_name, sample):
    model, pre, spec = load_model(Path(cfg["outdir"]) / "models" / "final" / spec_name)
    need = list(dict.fromkeys(KEYS[1:] + spec["num"] + spec["cat"] + LF_COLS))
    df = load(cfg, sample, need)
    pr = predict_df(cfg, model, pre, spec, df, label_probs(cfg, df))
    write_table(pr, Path(cfg["outdir"]) / "predictions" / "truth" / spec_name / f"{sample}{ext(cfg)}")
