#!/usr/bin/env python
"""Is zero-shot performance predictable from embedding geometry?

Fits simple linear models of average zero-shot accuracy on embedding geometry
(alignment, image uniformity, text uniformity; lower is better for all) for the
CC12M models -- the architecture grid PLUS the modality-specific weight-decay
(degraded/fixed) runs -- at the final-epoch checkpoint. Both geometry probe sets
(MSCOCO and Flickr30k) are fit and reported side by side in a single run.

Zero-shot is well predicted by a simple 2-term model, ZS ~ image_uniformity +
alignment; adding text uniformity does not help. The weight-decay runs fall on the
same relation as the grid. This is a predictive correlation, not a causal claim.

The script prints a per-probe, per-predictor-set fit summary (adjusted R^2 and
leave-one-out R^2 with bootstrap confidence intervals) as JSON and writes the tidy
per-model table (CSV) the geometry figures are drawn from.

Usage:
    python bin/zs_perf_regression_geometry.py
        [--exclude-datasets DATASET ...] [--n-boot N] [--out-dir data/analysis] [--out PATH]
"""
import argparse
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.analysis import (load_data, ANALYSIS_DIR, loocv_r2, loo_resid, _base_query,
                          json_num, dump_json)

METRICS = ["alignment", "image_uniformity", "text_uniformity"]

# Probe sets the geometry predictors are measured on; both are reported side by side.
PROBES = ("mscoco_captions", "flickr30k")

# Candidate predictor sets compared in the console fit summary.
PREDICTOR_SETS = [
    ("Image uniformity", ["image_uniformity"]),
    ("Alignment", ["alignment"]),
    ("Text uniformity", ["text_uniformity"]),
    ("Image uniformity + alignment", ["image_uniformity", "alignment"]),
    ("All three", ["image_uniformity", "alignment", "text_uniformity"]),
]


def _cols(probe):
    return [f"{m}_{probe}" for m in METRICS]


@lru_cache(maxsize=None)
def _load_models(probe, exclude_datasets=()):
    """CC12M models (grid + weight-decay) with avg zero-shot and this probe's geometry.

    Geometry (grid and weight-decay alike) is pre-merged into the benchmarks table by
    ``load_data``; here we just aggregate per run and label grid vs weight-decay runs
    via the architecture-grid query.

    ``exclude_datasets`` drops those datasets from the zero-shot target average. The
    geometry predictors are measured on ``probe``, while the default target includes the
    retrieval scores of the probe datasets themselves, so part of the fit is predicting a
    dataset's retrieval score from geometry measured on that same dataset rather than
    transfer to unrelated tasks. Excluding them isolates the transfer claim.
    """
    data = load_data()
    b, ct = data["benchmarks"], data["CHECKPOINT_TYPE"]
    geo = _cols(probe)
    zs = b[(b.super_task == "zeroshot") & (b.pretrain_dataset == "cc12m")
           & (b.checkpoint_type == ct)]
    if exclude_datasets:
        zs = zs[~zs.dataset.isin(exclude_datasets)]
    grp = zs.groupby("run_name")
    df = grp[["vision_name", "text_name", "text_params", "vision_params", *geo]].first()
    df["zs"] = grp["preferred_metric_value"].mean() * 100
    df["n_target_tasks"] = grp.size()
    df = df.dropna(subset=geo)
    grid_runs = b.query(_base_query(data, "cc12m", "zeroshot"))["run_name"].unique()
    df["kind"] = np.where(df.index.isin(grid_runs), "grid", "weight_decay")
    return df.reset_index()


def _fit(df, cols, n_boot=10000, seed=0):
    """Point estimates and percentile bootstrap CIs for ``avg zero-shot ~ cols``.

    Models are resampled with replacement. Coefficients are refit on each resample;
    the LOOCV R^2 is recomputed from the full-fit leave-one-out residuals at the
    resampled indices rather than by re-running cross-validation inside each
    resample, which would place duplicated models in both the fitted and the
    held-out part of a fold and bias the interval optimistically.
    """
    y = df["zs"].to_numpy()
    X = sm.add_constant(df[cols].to_numpy())
    model = sm.OLS(y, X).fit()
    e_loo = loo_resid(model)

    rng = np.random.default_rng(seed)
    n, coefs, loocv = len(y), [], []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        yi = y[i]
        coefs.append(np.linalg.lstsq(X[i], yi, rcond=None)[0])
        loocv.append(1 - np.sum(e_loo[i] ** 2) / np.sum((yi - yi.mean()) ** 2))

    ci = lambda a, axis=None: np.percentile(a, [2.5, 97.5], axis=axis)
    return {
        "adj_r2": json_num(model.rsquared_adj),
        "loocv_r2": json_num(loocv_r2(model)),
        "loocv_r2_ci": [json_num(v) for v in ci(loocv)],
        "coef": [json_num(v) for v in model.params],
        "coef_ci": [[json_num(lo), json_num(hi)] for lo, hi in ci(np.array(coefs), 0).T],
        "n_boot": n_boot,
    }


def _lovo_predictions(df, probe):
    """Leave-one-vision-out predictions of avg zero-shot for the grid models.

    For each vision encoder, fit the 2-predictor geometry model (image uniformity
    + alignment) on all OTHER visions (grid plus their weight-decay runs), then
    predict the held-out vision's grid curve. Returns the grid rows with an added
    ``zs_pred_lovo`` column. This is the data behind the leave-one-vision-out
    figure; the figure itself is drawn in bin/generate_figures.py.
    """
    VIS = ["Atto", "Tiny", "Base", "Giant", "Colossal"]
    cols = [f"image_uniformity_{probe}", f"alignment_{probe}"]  # chosen 2-var model
    d = df.dropna(subset=cols + ["zs", "vision_name"]).set_index("run_name").copy()
    d["zs_pred_lovo"] = np.nan
    for v in VIS:
        train = d[d.vision_name != v]
        test = d[(d.vision_name == v) & (d.kind == "grid")]
        if not len(test):
            continue
        model = sm.OLS(train["zs"].to_numpy(),
                       sm.add_constant(train[cols].to_numpy())).fit()
        d.loc[test.index, "zs_pred_lovo"] = model.predict(
            sm.add_constant(test[cols].to_numpy(), has_constant="add"))
    return d[d.kind == "grid"].reset_index()


def _export_figure_data(out_dir, exclude_datasets=()):
    """Write the tidy per-model table that the geometry figures are drawn from.

    One row per (probe, model): encoder names/params, kind (grid vs weight_decay),
    image uniformity, alignment, observed avg zero-shot, and the leave-one-vision-out
    prediction (grid models only). Consumed by bin/generate_figures.py.
    """
    frames = []
    for probe in PROBES:
        df = _load_models(probe, exclude_datasets)
        lovo = _lovo_predictions(df, probe)[["run_name", "zs_pred_lovo"]]
        out = df.merge(lovo, on="run_name", how="left").rename(columns={
            f"image_uniformity_{probe}": "image_uniformity",
            f"alignment_{probe}": "alignment",
            "zs": "zs_obs",
        })
        out["probe"] = probe
        frames.append(out[["probe", "run_name", "vision_name", "text_name",
                           "text_params", "vision_params", "kind", "image_uniformity",
                           "alignment", "zs_obs", "zs_pred_lovo"]])
    path = Path(out_dir) / (f"geometry_prediction_figure_data{_suffix(exclude_datasets)}.csv")
    pd.concat(frames, ignore_index=True).to_csv(path, index=False)
    return path


def _suffix(exclude_datasets):
    """Filename suffix so excluded-target runs never overwrite the published outputs."""
    return "_excl-" + "-".join(sorted(exclude_datasets)) if exclude_datasets else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude-datasets", nargs="*", default=[], metavar="DATASET",
                    help="Datasets to drop from the zero-shot target average, e.g. "
                         "--exclude-datasets mscoco_captions flickr30k. Use this to "
                         "remove the probe datasets from the target so the fit measures "
                         "transfer to unrelated tasks rather than within-dataset overlap.")
    ap.add_argument("--n-boot", type=int, default=10000,
                    help="Bootstrap resamples used for the confidence intervals.")
    ap.add_argument("--out-dir", default=str(ANALYSIS_DIR),
                    help="Directory for the figure-data CSV.")
    ap.add_argument("--out", default=None,
                    help="Path to persist the JSON fit summary (also printed to stdout). "
                         "Defaults to geometry_prediction_fits[_excl-...].json.")
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    exclude = tuple(args.exclude_datasets)
    out_json = args.out or str(ANALYSIS_DIR / f"geometry_prediction_fits{_suffix(exclude)}.json")

    results = {"excluded_datasets": list(exclude), "probes": {}}
    for probe in PROBES:
        df = _load_models(probe, exclude)
        results["probes"][probe] = {
            "n_target_tasks": int(df["n_target_tasks"].iloc[0]),
            "n_grid": int((df.kind == "grid").sum()),
            "n_weight_decay": int((df.kind == "weight_decay").sum()),
            "fits": {
                label: _fit(df, [f"{c}_{probe}" for c in cols], n_boot=args.n_boot)
                for label, cols in PREDICTOR_SETS
            },
        }
    dump_json(results, out_json)

    csv_path = _export_figure_data(out, exclude)
    print(f"Wrote figure data: {csv_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
