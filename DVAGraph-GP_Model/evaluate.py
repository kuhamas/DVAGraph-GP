from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

import config as project_config


FoldKey = Tuple[str, int, int, int]
METRIC_NAMES = ("PCC", "R2", "MSE", "MAE")

PREDICTION_REQUIRED_COLUMNS = (
    "dataset",
    "trait",
    "repeat",
    "cv_split_seed",
    "fold",
    "sample_index",
    "sample_id",
    "y_true",
    "y_pred",
)

FOLD_KEY_COLUMNS = (
    "trait",
    "repeat",
    "cv_split_seed",
    "fold",
)

RESOURCE_SUMMARY_COLUMNS = (
    "total_trainable_parameters",
    "inference_active_parameters",
    "total_trainable_parameters_millions",
    "inference_active_parameters_millions",
    "flops_per_sample",
    "gflops_per_sample",
    "inner_selection_training_time_seconds",
    "outer_refit_training_time_seconds",
    "inner_reference_graph_build_time_seconds",
    "outer_reference_graph_build_time_seconds",
    "total_training_time_per_outer_fold_seconds",
    "outer_fold_wall_time_seconds",
    "model_forward_batch1_mean_ms_per_sample",
    "model_forward_batch1_median_ms_per_sample",
    "model_forward_batch1_p95_ms_per_sample",
    "end_to_end_batch1_mean_ms_per_sample",
    "end_to_end_batch1_median_ms_per_sample",
    "end_to_end_batch1_p95_ms_per_sample",
    "peak_gpu_allocated_training_gb",
    "peak_gpu_reserved_training_gb",
    "peak_gpu_allocated_inference_gb",
    "peak_gpu_reserved_inference_gb",
    "peak_gpu_allocated_fold_gb",
    "peak_gpu_reserved_fold_gb",
    "peak_process_rss_gb",
)


# =============================================================================
# 1. METRIC CALCULATION
# =============================================================================

def calculate_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    standard_deviation_epsilon: Optional[float] = None,
) -> Dict[str, float]:
    """
    Calculate PCC, coefficient of determination (R2), MSE and MAE.

    Calculations use float64 for numerical stability. R2 is calculated
    independently within the supplied outer-test fold:

        R2 = 1 - sum((y_true - y_pred)^2) / sum((y_true - mean(y_true))^2)

    If y_true is constant (or numerically constant according to epsilon),
    PCC and R2 are undefined and are returned as NaN. If either vector is
    constant, PCC is undefined. MSE and MAE remain defined.

    Negative R2 values are retained; they are not clipped to zero.
    """
    observed = np.asarray(y_true, dtype=np.float64).reshape(-1)
    predicted = np.asarray(y_pred, dtype=np.float64).reshape(-1)

    if observed.size != predicted.size:
        raise ValueError(
            "y_true and y_pred have different lengths: {0} and {1}."
            .format(observed.size, predicted.size)
        )
    if observed.size < 2:
        raise ValueError("At least two test observations are required.")
    if not np.isfinite(observed).all():
        raise ValueError("y_true contains NaN or infinite values.")
    if not np.isfinite(predicted).all():
        raise ValueError("y_pred contains NaN or infinite values.")

    if standard_deviation_epsilon is None:
        standard_deviation_epsilon = float(
            project_config.PREDICTION_STD_EPS
        )
    epsilon = float(standard_deviation_epsilon)

    residual = observed - predicted
    mse = float(np.mean(np.square(residual), dtype=np.float64))
    mae = float(np.mean(np.abs(residual), dtype=np.float64))

    observed_std = float(np.std(observed, ddof=0))
    predicted_std = float(np.std(predicted, ddof=0))

    if observed_std <= epsilon or predicted_std <= epsilon:
        pcc = float("nan")
    else:
        pcc = float(np.corrcoef(observed, predicted)[0, 1])
        if not math.isfinite(pcc):
            pcc = float("nan")

    total_sum_squares = float(
        np.sum(np.square(observed - np.mean(observed)), dtype=np.float64)
    )
    residual_sum_squares = float(
        np.sum(np.square(residual), dtype=np.float64)
    )

    if total_sum_squares <= epsilon * epsilon:
        r2 = float("nan")
    else:
        r2 = float(1.0 - residual_sum_squares / total_sum_squares)

    return {
        "PCC": pcc,
        "R2": r2,
        "MSE": mse,
        "MAE": mae,
    }


# =============================================================================
# 2. RUN MANIFEST AND EXPECTED-FOLD VALIDATION
# =============================================================================

def read_json(path: Path) -> Dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError("Required JSON file not found: {0}".format(path))
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object in {0}.".format(path.name))
    return payload


def _fold_key_from_row(row: pd.Series) -> FoldKey:
    return (
        str(row["trait"]).upper(),
        int(row["repeat"]),
        int(row["cv_split_seed"]),
        int(row["fold"]),
    )


def _expected_fold_keys(
    manifest: Dict[str, object],
    selected_traits: Sequence[str],
) -> Tuple[List[FoldKey], int, int]:
    """
    Construct the expected fold sequence using the run manifest.

    The sequence follows train.py order:
        trait -> repeat -> fold
    This also supports a deliberately limited --max-folds run.
    """
    seeds = [int(value) for value in manifest["outer_cv_seeds"]]
    repeats = int(manifest["outer_repetitions"])
    folds_per_repeat = int(manifest["outer_folds_per_repetition"])
    manifest_traits = [
        str(value).upper()
        for value in manifest.get("traits_requested", selected_traits)
    ]

    if len(seeds) != repeats:
        raise ValueError(
            "Run manifest has {0} seeds but declares {1} repetitions."
            .format(len(seeds), repeats)
        )
    if repeats < 1 or folds_per_repeat < 1:
        raise ValueError("Run manifest has invalid repeated-CV dimensions.")
    if not set(selected_traits).issubset(set(manifest_traits)):
        raise ValueError(
            "Selected traits are not a subset of traits_requested in the "
            "run manifest."
        )

    # planned_outer_folds refers to the complete training run, not to a
    # later --traits filter applied by evaluate.py. Reconstruct the exact
    # train.py execution order first, then filter to the requested traits.
    full_protocol_count = (
        len(manifest_traits) * repeats * folds_per_repeat
    )
    planned_count = int(
        manifest.get("planned_outer_folds", full_protocol_count)
    )

    if planned_count < 1 or planned_count > full_protocol_count:
        raise ValueError(
            "planned_outer_folds={0} is inconsistent with the declared "
            "traits and repeated-CV dimensions ({1}).".format(
                planned_count, full_protocol_count
            )
        )

    all_keys: List[FoldKey] = []
    for trait in manifest_traits:
        for repeat, seed in enumerate(seeds, start=1):
            for fold in range(1, folds_per_repeat + 1):
                all_keys.append((trait, repeat, seed, fold))

    planned_keys = all_keys[:planned_count]
    selected_planned_keys = [
        key for key in planned_keys if key[0] in set(selected_traits)
    ]

    return selected_planned_keys, full_protocol_count, planned_count


def validate_run_coverage(
    manifest: Dict[str, object],
    observed_keys: Set[FoldKey],
    selected_traits: Sequence[str],
    allow_partial: bool,
) -> Dict[str, object]:
    """Check manifest status and prediction coverage before reporting results."""
    expected_keys, full_count, planned_count = _expected_fold_keys(
        manifest,
        selected_traits,
    )

    expected_set = set(expected_keys)
    extra_keys = observed_keys - expected_set
    missing_keys = expected_set - observed_keys

    if extra_keys:
        raise ValueError(
            "Prediction files contain fold keys that were not planned in "
            "the run manifest: {0}".format(sorted(extra_keys)[:10])
        )

    status = str(manifest.get("status", "unknown"))
    completed_count = int(manifest.get("completed_outer_folds", 0))
    is_full_requested_run = planned_count == full_count
    is_complete = (
        status == "completed"
        and completed_count == planned_count
        and not missing_keys
        and is_full_requested_run
    )

    if not is_complete and not allow_partial:
        reasons = []
        if status != "completed":
            reasons.append("manifest status is '{0}'".format(status))
        if completed_count != planned_count:
            reasons.append(
                "manifest records {0}/{1} completed folds".format(
                    completed_count, planned_count
                )
            )
        if missing_keys:
            reasons.append(
                "{0} planned prediction folds are missing".format(
                    len(missing_keys)
                )
            )
        if not is_full_requested_run:
            reasons.append(
                "this is a limited run ({0}/{1} folds planned for the "
                "requested traits)".format(planned_count, full_count)
            )

        raise RuntimeError(
            "Evaluation stopped because the run is incomplete or limited: "
            + "; ".join(reasons)
            + ". Use --allow-partial only for an explicitly labelled "
            "partial/smoke evaluation."
        )

    if not observed_keys:
        raise RuntimeError("No outer-test prediction folds are available.")

    return {
        "run_status": status,
        "is_complete_for_requested_traits": bool(is_complete),
        "allow_partial_requested": bool(allow_partial),
        "full_protocol_folds_for_requested_traits": int(full_count),
        "planned_outer_folds": int(planned_count),
        "manifest_completed_outer_folds": int(completed_count),
        "observed_prediction_folds": int(len(observed_keys)),
        "missing_planned_folds": int(len(missing_keys)),
        "extra_unplanned_folds": int(len(extra_keys)),
        "missing_fold_keys": [list(key) for key in sorted(missing_keys)],
    }


# =============================================================================
# 3. OUTER-TEST PREDICTION INGESTION
# =============================================================================

def _single_value(frame: pd.DataFrame, column: str, file_name: str):
    if column not in frame.columns:
        raise ValueError(
            "{0} is missing required column '{1}'.".format(
                file_name, column
            )
        )
    values = frame[column].drop_duplicates()
    if len(values) != 1:
        raise ValueError(
            "{0} must contain exactly one value for '{1}'.".format(
                file_name, column
            )
        )
    return values.iloc[0]


def load_outer_test_predictions(
    run_dir: Path,
    selected_traits: Sequence[str],
) -> pd.DataFrame:
    """
    Load one prediction file per outer fold and calculate its four metrics.

    Sample-level predictions remain in the source CSV files. This function
    returns a fold-level table with one row per trait/repeat/seed/fold.
    """
    prediction_dir = run_dir / "predictions"
    if not prediction_dir.is_dir():
        raise FileNotFoundError(
            "Prediction directory not found: {0}".format(prediction_dir)
        )

    files = sorted(prediction_dir.glob("outer_test_*.csv"))
    if not files:
        raise FileNotFoundError(
            "No outer_test_*.csv prediction files found in {0}.".format(
                prediction_dir
            )
        )

    selected_trait_set = {str(value).upper() for value in selected_traits}
    rows: List[Dict[str, object]] = []
    seen_keys: Set[FoldKey] = set()

    for path in files:
        frame = pd.read_csv(
            path,
            dtype={"sample_id": "string"},
            encoding="utf-8-sig",
        )

        missing_columns = [
            column
            for column in PREDICTION_REQUIRED_COLUMNS
            if column not in frame.columns
        ]
        if missing_columns:
            raise ValueError(
                "{0} is missing required columns: {1}".format(
                    path.name, missing_columns
                )
            )
        if frame.empty:
            raise ValueError(
                "Prediction file is empty: {0}".format(path.name)
            )

        trait = str(_single_value(frame, "trait", path.name)).upper()
        if trait not in selected_trait_set:
            # A trait filter can intentionally evaluate only part of a run.
            continue

        dataset = str(_single_value(frame, "dataset", path.name))
        repeat = int(_single_value(frame, "repeat", path.name))
        cv_seed = int(_single_value(frame, "cv_split_seed", path.name))
        fold = int(_single_value(frame, "fold", path.name))

        key: FoldKey = (trait, repeat, cv_seed, fold)
        if key in seen_keys:
            raise ValueError(
                "Duplicate prediction files found for fold key {0}."
                .format(key)
            )
        seen_keys.add(key)

        if frame["sample_id"].isna().any():
            raise ValueError(
                "{0} contains missing sample IDs.".format(path.name)
            )
        if frame["sample_index"].isna().any():
            raise ValueError(
                "{0} contains missing sample indices.".format(path.name)
            )
        if frame["sample_id"].duplicated().any():
            raise ValueError(
                "{0} contains duplicate sample IDs within an outer-test fold."
                .format(path.name)
            )
        if frame["sample_index"].duplicated().any():
            raise ValueError(
                "{0} contains duplicate sample indices within an outer-test fold."
                .format(path.name)
            )

        sample_indices = pd.to_numeric(
            frame["sample_index"],
            errors="coerce",
        ).to_numpy(dtype=np.float64)
        if (
            not np.isfinite(sample_indices).all()
            or not np.equal(sample_indices, np.floor(sample_indices)).all()
        ):
            raise ValueError(
                "{0} contains invalid sample indices.".format(path.name)
            )
        if (
            (sample_indices < 0).any()
            or (sample_indices >= int(project_config.EXPECTED_N_SAMPLES)).any()
        ):
            raise ValueError(
                "{0} contains sample indices outside the configured genotype "
                "matrix row range [0, {1}).".format(
                    path.name, project_config.EXPECTED_N_SAMPLES
                )
            )

        y_true = pd.to_numeric(
            frame["y_true"],
            errors="coerce",
        ).to_numpy(dtype=np.float64)
        y_pred = pd.to_numeric(
            frame["y_pred"],
            errors="coerce",
        ).to_numpy(dtype=np.float64)

        metrics = calculate_metrics(y_true, y_pred)

        row: Dict[str, object] = {
            "dataset": dataset,
            "trait": trait,
            "repeat": repeat,
            "cv_split_seed": cv_seed,
            "fold": fold,
            "n_test_samples": int(len(frame)),
            "prediction_file": path.name,
            "selected_epoch": (
                int(_single_value(frame, "selected_epoch", path.name))
                if "selected_epoch" in frame.columns
                else np.nan
            ),
            **metrics,
        }
        rows.append(row)

    if not rows:
        raise RuntimeError(
            "No prediction files matched the selected traits: {0}".format(
                sorted(selected_trait_set)
            )
        )

    result = pd.DataFrame(rows).sort_values(
        ["trait", "repeat", "fold"],
        kind="mergesort",
    ).reset_index(drop=True)

    if result.duplicated(list(FOLD_KEY_COLUMNS)).any():
        raise ValueError("Duplicate fold keys remain after prediction loading.")

    # A genotype has one source-prepared phenotype value for a given trait.
    # Repeated outer-CV appearances of that genotype must therefore retain
    # the same sample ID, row index and observed phenotype value.
    identity_frames = []
    for path in files:
        frame = pd.read_csv(
            path,
            dtype={"sample_id": "string"},
            encoding="utf-8-sig",
        )
        if frame.empty:
            continue
        trait = str(_single_value(frame, "trait", path.name)).upper()
        if trait not in selected_trait_set:
            continue
        identity_frames.append(
            pd.DataFrame(
                {
                    "trait": trait,
                    "sample_id": frame["sample_id"].astype(str),
                    "sample_index": pd.to_numeric(
                        frame["sample_index"], errors="coerce"
                    ),
                    "y_true": pd.to_numeric(
                        frame["y_true"], errors="coerce"
                    ),
                }
            )
        )

    if identity_frames:
        identities = pd.concat(identity_frames, ignore_index=True)
        for column in ("sample_index", "y_true"):
            distinct_counts = identities.groupby(
                ["trait", "sample_id"],
                dropna=False,
            )[column].nunique(dropna=False)
            if (distinct_counts > 1).any():
                bad = distinct_counts[distinct_counts > 1].index.tolist()[:10]
                raise ValueError(
                    "Repeated outer-test appearances have inconsistent "
                    "{0} values for the same trait/sample ID: {1}".format(
                        column, bad
                    )
                )

        reverse_identity_counts = identities.groupby(
            ["trait", "sample_index"],
            dropna=False,
        )["sample_id"].nunique(dropna=False)
        if (reverse_identity_counts > 1).any():
            bad = reverse_identity_counts[
                reverse_identity_counts > 1
            ].index.tolist()[:10]
            raise ValueError(
                "A genotype row index maps to multiple sample IDs: {0}"
                .format(bad)
            )

    return result


# =============================================================================
# 4. FOLD-LEVEL METRIC SUMMARY
# =============================================================================

def _mean_sd(values: pd.Series) -> Tuple[float, float, int]:
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(
        dtype=np.float64
    )
    numeric = numeric[np.isfinite(numeric)]
    n = int(numeric.size)

    if n == 0:
        return float("nan"), float("nan"), 0
    mean = float(np.mean(numeric))
    sd = (
        float(np.std(numeric, ddof=1))
        if n >= 2
        else float("nan")
    )
    return mean, sd, n


def summarize_predictive_metrics(
    fold_metrics: pd.DataFrame,
    selected_traits: Sequence[str],
    expected_folds_per_trait: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Produce numeric wide, long, and publication-ready mean +/- SD tables.

    The SD is the sample SD (ddof=1) across fold-level metric values.
    Undefined fold metrics are excluded from that metric's mean/SD, while
    n_valid is reported explicitly.
    """
    wide_rows: List[Dict[str, object]] = []
    long_rows: List[Dict[str, object]] = []
    publication_rows: List[Dict[str, object]] = []

    for trait in selected_traits:
        subset = fold_metrics.loc[fold_metrics["trait"] == trait]
        wide: Dict[str, object] = {
            "trait": trait,
            "n_folds": int(len(subset)),
            "expected_folds_per_trait": int(expected_folds_per_trait),
            "coverage_fraction": (
                float(len(subset) / expected_folds_per_trait)
                if expected_folds_per_trait
                else float("nan")
            ),
        }
        publication: Dict[str, object] = {
            "trait": trait,
            "n_folds": int(len(subset)),
            "expected_folds_per_trait": int(expected_folds_per_trait),
        }

        for metric in METRIC_NAMES:
            mean, sd, n_valid = _mean_sd(subset[metric])
            wide[metric + "_mean"] = mean
            wide[metric + "_sd"] = sd
            wide[metric + "_n_valid"] = n_valid

            long_rows.append(
                {
                    "trait": trait,
                    "metric": metric,
                    "n_folds": int(len(subset)),
                    "n_valid": n_valid,
                    "mean": mean,
                    "sample_sd": sd,
                    "expected_folds_per_trait": int(
                        expected_folds_per_trait
                    ),
                }
            )

            if n_valid == 0:
                publication[metric + "_mean_sd"] = "NA"
            elif n_valid == 1 or not math.isfinite(sd):
                publication[metric + "_mean_sd"] = "{0:.6f} ± NA".format(
                    mean
                )
            else:
                publication[metric + "_mean_sd"] = (
                    "{0:.6f} ± {1:.6f}".format(mean, sd)
                )

        wide_rows.append(wide)
        publication_rows.append(publication)

    return (
        pd.DataFrame(wide_rows),
        pd.DataFrame(long_rows),
        pd.DataFrame(publication_rows),
    )


# =============================================================================
# 5. COMPUTATIONAL-EFFICIENCY RECORDS AND SUMMARY
# =============================================================================

def load_resource_records(
    run_dir: Path,
    selected_traits: Sequence[str],
) -> pd.DataFrame:
    resource_path = (
        run_dir
        / "computational_efficiency"
        / "fold_resources.csv"
    )
    if not resource_path.is_file():
        raise FileNotFoundError(
            "Computational resource records not found: {0}".format(
                resource_path
            )
        )

    resources = pd.read_csv(
        resource_path,
        encoding="utf-8-sig",
    )

    required = list(FOLD_KEY_COLUMNS)
    missing = [column for column in required if column not in resources]
    if missing:
        raise ValueError(
            "fold_resources.csv is missing key columns: {0}".format(missing)
        )

    resources["trait"] = resources["trait"].astype(str).str.upper()
    resources = resources.loc[
        resources["trait"].isin(
            {str(value).upper() for value in selected_traits}
        )
    ].copy()

    for column in ("repeat", "cv_split_seed", "fold"):
        resources[column] = pd.to_numeric(
            resources[column],
            errors="raise",
        ).astype(int)

    if resources.duplicated(list(FOLD_KEY_COLUMNS)).any():
        duplicates = resources.loc[
            resources.duplicated(list(FOLD_KEY_COLUMNS), keep=False),
            list(FOLD_KEY_COLUMNS),
        ]
        raise ValueError(
            "Duplicate computational records found for fold keys: {0}"
            .format(duplicates.to_dict("records")[:10])
        )

    return resources.sort_values(
        ["trait", "repeat", "fold"],
        kind="mergesort",
    ).reset_index(drop=True)


def merge_metrics_and_resources(
    fold_metrics: pd.DataFrame,
    resources: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Join performance and resource records using the exact outer-fold key."""
    metric_keys = set(
        tuple(row)
        for row in fold_metrics[list(FOLD_KEY_COLUMNS)].itertuples(
            index=False, name=None
        )
    )
    resource_keys = set(
        tuple(row)
        for row in resources[list(FOLD_KEY_COLUMNS)].itertuples(
            index=False, name=None
        )
    )

    missing_resources = metric_keys - resource_keys
    resource_without_prediction = resource_keys - metric_keys

    resource_columns = [
        column for column in resources.columns
        if column not in ("dataset", "method")
        and column not in FOLD_KEY_COLUMNS
    ]

    merged = fold_metrics.merge(
        resources[list(FOLD_KEY_COLUMNS) + resource_columns],
        on=list(FOLD_KEY_COLUMNS),
        how="left",
        validate="one_to_one",
    )

    return merged, {
        "prediction_folds_without_resource_records": int(
            len(missing_resources)
        ),
        "resource_records_without_prediction_folds": int(
            len(resource_without_prediction)
        ),
        "missing_resource_fold_keys": [
            list(key) for key in sorted(missing_resources)
        ],
    }


def summarize_computational_efficiency(
    merged: pd.DataFrame,
    selected_traits: Sequence[str],
) -> pd.DataFrame:
    """
    Summarize per-fold resources by trait.

    Architecture counts and FLOPs should be invariant across folds. They are
    reported as the first observed value plus the number of unique values;
    time, latency and memory are reported as mean and sample SD.
    """
    static_columns = (
        "total_trainable_parameters",
        "inference_active_parameters",
        "total_trainable_parameters_millions",
        "inference_active_parameters_millions",
        "flops_per_sample",
        "gflops_per_sample",
    )

    rows: List[Dict[str, object]] = []

    for trait in selected_traits:
        subset = merged.loc[merged["trait"] == trait].copy()
        row: Dict[str, object] = {
            "trait": trait,
            "n_resource_folds": int(
                subset["total_training_time_per_outer_fold_seconds"].notna().sum()
                if "total_training_time_per_outer_fold_seconds" in subset
                else 0
            ),
        }

        for column in static_columns:
            if column not in subset.columns:
                row[column] = np.nan
                row[column + "_n_unique"] = 0
                continue

            values = pd.to_numeric(
                subset[column],
                errors="coerce",
            ).dropna()
            unique_values = values.drop_duplicates()

            if len(unique_values) > 1:
                raise ValueError(
                    "The architecture-level measurement '{0}' varies across "
                    "outer folds for trait {1}: {2}. Parameter counts and "
                    "analytical FLOPs should be invariant for a fixed model."
                    .format(column, trait, unique_values.tolist()[:10])
                )

            row[column] = (
                float(unique_values.iloc[0])
                if len(unique_values) == 1
                else np.nan
            )
            row[column + "_n_unique"] = int(len(unique_values))

        dynamic_columns = [
            column for column in RESOURCE_SUMMARY_COLUMNS
            if column not in static_columns
        ]

        for column in dynamic_columns:
            if column not in subset.columns:
                row[column + "_mean"] = np.nan
                row[column + "_sd"] = np.nan
                row[column + "_n_valid"] = 0
                continue

            mean, sd, n_valid = _mean_sd(subset[column])
            row[column + "_mean"] = mean
            row[column + "_sd"] = sd
            row[column + "_n_valid"] = n_valid

        # Keep the model-reference comparison visible in the evaluation output.
        for column in (
            "reference_manuscript_parameters_millions",
            "difference_from_reference_millions",
            "difference_from_reference_percent",
            "parameter_count_reconciliation_required",
        ):
            if column in subset.columns:
                values = subset[column].dropna().drop_duplicates()
                row[column] = (
                    values.iloc[0] if len(values) else np.nan
                )

        rows.append(row)

    return pd.DataFrame(rows)


# =============================================================================
# 6. OUTPUT HELPERS
# =============================================================================

def write_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(
            payload,
            handle,
            indent=2,
            ensure_ascii=False,
            default=str,
            allow_nan=False,
        )
        handle.write("\n")
    temporary_path.replace(path)


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
        na_rep="",
    )


# =============================================================================
# 7. COMPLETE EVALUATION WORKFLOW
# =============================================================================

def evaluate_run(
    run_dir: Path,
    allow_partial: bool = False,
    traits: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """
    Evaluate an existing train.py run and write all derived evaluation tables.

    No model training or data preprocessing is performed.
    """
    run_dir = Path(run_dir).expanduser().resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(
            "Run directory does not exist: {0}".format(run_dir)
        )

    manifest_path = run_dir / "run_manifest.json"
    manifest = read_json(manifest_path)

    manifest_traits = [
        str(value).upper()
        for value in manifest.get(
            "traits_requested",
            project_config.TRAITS_TO_RUN,
        )
    ]
    selected_traits = (
        manifest_traits
        if traits is None
        else [str(value).upper() for value in traits]
    )

    if not selected_traits:
        raise ValueError("No traits were selected for evaluation.")
    if len(set(selected_traits)) != len(selected_traits):
        raise ValueError("The selected trait list contains duplicates.")
    if not set(selected_traits).issubset(set(manifest_traits)):
        raise ValueError(
            "Requested traits must be a subset of run-manifest traits. "
            "Manifest traits: {0}".format(manifest_traits)
        )

    # Load predictions and check their fold keys.
    fold_metrics = load_outer_test_predictions(
        run_dir=run_dir,
        selected_traits=selected_traits,
    )
    manifest_dataset = str(
        manifest.get("dataset", project_config.DATASET_NAME)
    )
    observed_datasets = set(fold_metrics["dataset"].astype(str).unique())
    if observed_datasets != {manifest_dataset}:
        raise ValueError(
            "Prediction dataset values {0} do not match run-manifest "
            "dataset '{1}'.".format(sorted(observed_datasets), manifest_dataset)
        )

    observed_keys = set(
        tuple(row)
        for row in fold_metrics[list(FOLD_KEY_COLUMNS)].itertuples(
            index=False, name=None
        )
    )

    coverage = validate_run_coverage(
        manifest=manifest,
        observed_keys=observed_keys,
        selected_traits=selected_traits,
        allow_partial=allow_partial,
    )

    # Validate the expected test sample count in every fold.
    expected_test_n = int(project_config.EXPECTED_OUTER_TEST_N)
    wrong_test_sizes = fold_metrics.loc[
        fold_metrics["n_test_samples"] != expected_test_n
    ]
    if not wrong_test_sizes.empty:
        details = wrong_test_sizes[
            list(FOLD_KEY_COLUMNS) + ["n_test_samples"]
        ].to_dict("records")
        raise ValueError(
            "Outer-test fold sizes differ from the configured value {0}: {1}"
            .format(expected_test_n, details[:10])
        )

    # Metric summaries are based on the observed outer-test folds only.
    repeats = int(manifest["outer_repetitions"])
    folds_per_repeat = int(manifest["outer_folds_per_repetition"])
    protocol_folds_per_trait = repeats * folds_per_repeat

    metric_wide, metric_long, publication_table = (
        summarize_predictive_metrics(
            fold_metrics=fold_metrics,
            selected_traits=selected_traits,
            expected_folds_per_trait=protocol_folds_per_trait,
        )
    )

    # Load resource measurements and join by trait/repeat/seed/fold.
    resources = load_resource_records(
        run_dir=run_dir,
        selected_traits=selected_traits,
    )
    merged, resource_coverage = merge_metrics_and_resources(
        fold_metrics=fold_metrics,
        resources=resources,
    )

    if (
        resource_coverage["prediction_folds_without_resource_records"] > 0
        and not allow_partial
    ):
        raise RuntimeError(
            "Some prediction folds have no matching resource record. "
            "Use --allow-partial only if this is an interrupted run."
        )

    resource_summary = summarize_computational_efficiency(
        merged=merged,
        selected_traits=selected_traits,
    )

    # Accuracy-cost table: each fold's predictive results aligned to its
    # parameter/FLOPs/time/latency/memory record.
    accuracy_cost_columns = list(FOLD_KEY_COLUMNS) + [
        "n_test_samples",
        "PCC",
        "R2",
        "MSE",
        "MAE",
    ]
    for column in RESOURCE_SUMMARY_COLUMNS:
        if column in merged.columns and column not in accuracy_cost_columns:
            accuracy_cost_columns.append(column)

    accuracy_cost_fold = merged[accuracy_cost_columns].copy()

    accuracy_cost_trait = metric_wide.merge(
        resource_summary,
        on="trait",
        how="left",
        validate="one_to_one",
    )

    # Output files.
    predictive_dir = run_dir / "predictive_performance"
    efficiency_dir = run_dir / "computational_efficiency"
    tradeoff_dir = run_dir / "accuracy_cost_tradeoff"

    write_csv(
        fold_metrics,
        predictive_dir / "outer_test_fold_metrics.csv",
    )
    write_csv(
        metric_wide,
        predictive_dir / "trait_metrics_summary.csv",
    )
    write_csv(
        metric_long,
        predictive_dir / "trait_metrics_summary_long.csv",
    )
    write_csv(
        publication_table,
        predictive_dir / "publication_metrics_mean_sd.csv",
    )

    write_csv(
        resources,
        efficiency_dir / "fold_resources_used_for_evaluation.csv",
    )
    write_csv(
        resource_summary,
        efficiency_dir / "trait_computational_efficiency_summary.csv",
    )

    write_csv(
        accuracy_cost_fold,
        tradeoff_dir / "fold_accuracy_cost.csv",
    )
    write_csv(
        accuracy_cost_trait,
        tradeoff_dir / "trait_accuracy_cost_summary.csv",
    )

    evaluation_manifest: Dict[str, object] = {
        "project": "DVAGraph-GP",
        "dataset": manifest.get("dataset", project_config.DATASET_NAME),
        "method": manifest.get("method", project_config.METHOD_NAME),
        "source_run_name": manifest.get("run_name"),
        "source_run_status": manifest.get("status"),
        "hardware": manifest.get("hardware", {}),
        "selected_traits": selected_traits,
        "evaluation_status": (
            "complete_for_selected_traits"
            if coverage["is_complete_for_requested_traits"]
            else "partial_evaluation"
        ),
        "partial_evaluation_allowed": bool(allow_partial),
        "coverage": coverage,
        "resource_record_coverage": resource_coverage,
        "n_prediction_folds_evaluated": int(len(fold_metrics)),
        "n_resource_records_loaded": int(len(resources)),
        "outer_test_samples_per_fold": expected_test_n,
        "predictive_metrics": {
            "metrics": list(METRIC_NAMES),
            "calculation_unit": "one metric calculation per outer-test fold",
            "aggregation": "arithmetic mean and sample standard deviation (ddof=1) across fold-level values",
            "negative_r2_policy": "retain negative values; do not clip",
            "constant_target_policy": (
                "PCC and R2 are NaN when their denominators are undefined; "
                "MSE and MAE remain calculated"
            ),
            "target_scale": project_config.PHENOTYPE_TARGET_SCALE,
            "pooled_repeated_prediction_metrics": False,
        },
        "computational_measurements": {
            "parameter_count": "read from instantiated-model records generated by train.py",
            "forward_flops": "analytical prediction-path estimate generated by train.py",
            "training_time": "inner selection + outer refit + outer reference-graph construction",
            "inference_latency": "batch-1 model-only and end-to-end measurements generated by train.py",
            "gpu_memory": "peak allocated and reserved GPU memory, training and inference phases",
            "system_ram": "peak process resident set size (RSS), not total machine RAM",
            "aggregation": "mean and sample SD across matching outer folds for variable measurements",
        },
        "outputs": [
            "predictive_performance/outer_test_fold_metrics.csv",
            "predictive_performance/trait_metrics_summary.csv",
            "predictive_performance/trait_metrics_summary_long.csv",
            "predictive_performance/publication_metrics_mean_sd.csv",
            "computational_efficiency/fold_resources_used_for_evaluation.csv",
            "computational_efficiency/trait_computational_efficiency_summary.csv",
            "accuracy_cost_tradeoff/fold_accuracy_cost.csv",
            "accuracy_cost_tradeoff/trait_accuracy_cost_summary.csv",
        ],
    }

    write_json(
        predictive_dir / "evaluation_manifest.json",
        evaluation_manifest,
    )

    print("=" * 84)
    print("DVAGraph-GP | Step 06 — Outer-test evaluation")
    print("=" * 84)
    print("Run directory:", run_dir)
    print("Evaluation status:", evaluation_manifest["evaluation_status"])
    print("Traits:", ", ".join(selected_traits))
    print("Outer-test folds evaluated:", len(fold_metrics))
    print("Outer-test sample count per fold:", expected_test_n)
    print("\nPredictive performance (mean ± sample SD across folds):")
    print(publication_table.to_string(index=False))
    print("\nComputational-efficiency summary:")
    display_columns = [
        column for column in (
            "trait",
            "total_trainable_parameters",
            "inference_active_parameters",
            "gflops_per_sample",
            "total_training_time_per_outer_fold_seconds_mean",
            "model_forward_batch1_mean_ms_per_sample_mean",
            "peak_gpu_allocated_fold_gb_mean",
            "peak_process_rss_gb_mean",
        )
        if column in resource_summary.columns
    ]
    if display_columns:
        print(resource_summary[display_columns].to_string(index=False))

    print("\nSaved evaluation tables:")
    print("  ", predictive_dir)
    print("  ", efficiency_dir)
    print("  ", tradeoff_dir)

    return {
        "fold_metrics": fold_metrics,
        "metric_summary": metric_wide,
        "publication_table": publication_table,
        "resource_summary": resource_summary,
        "accuracy_cost_fold": accuracy_cost_fold,
        "accuracy_cost_trait": accuracy_cost_trait,
        "evaluation_manifest": evaluation_manifest,
    }


# =============================================================================
# 8. COMMAND-LINE INTERFACE
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate saved DVAGraph-GP outer-test predictions and aggregate "
            "computational-efficiency records."
        )
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=project_config.OUTPUT_ROOT,
        help="Training run directory containing run_manifest.json and predictions/.",
    )
    parser.add_argument(
        "--traits",
        nargs="+",
        choices=list(project_config.TRAITS_TO_RUN),
        default=None,
        help="Optional subset of traits from the training run.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help=(
            "Allow evaluation of an intentionally limited or interrupted run. "
            "Outputs will be explicitly labelled partial."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    evaluate_run(
        run_dir=args.run_dir,
        allow_partial=bool(args.allow_partial),
        traits=args.traits,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "calculate_metrics",
    "validate_run_coverage",
    "load_outer_test_predictions",
    "summarize_predictive_metrics",
    "load_resource_records",
    "merge_metrics_and_resources",
    "summarize_computational_efficiency",
    "evaluate_run",
]
