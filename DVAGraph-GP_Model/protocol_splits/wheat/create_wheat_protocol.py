

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


# =============================================================================
# 1. USER CONFIGURATION — GENERIC PUBLIC PLACEHOLDERS
# =============================================================================

DATASET_NAME = "Wheat2000"

# Generic paths requested for the public GitHub version.
GENOTYPE_PATH = Path(r"yourpath\genotype_markers.csv")
PHENOTYPE_DIR = Path(r"yourpath\data")
RESULTS_ROOT = Path(r"youroath\Results")
FINAL_PROTOCOL_DIR = Path(r"E:\youroath\protocol_splits\wheat")

# Genotype sample-ID column.
GENOTYPE_SAMPLE_ID_COLUMN = "sample"

# Set this to the exact phenotype ID column if it is known and shared by
# all six phenotype files. Leave as None to detect a common ID-column name.
PHENOTYPE_SAMPLE_ID_COLUMN: Optional[str] = None

PHENOTYPE_SAMPLE_ID_CANDIDATES = (
    "sample",
    "Sample",
    "SAMPLE",
    "sample_id",
    "Sample_ID",
    "SAMPLE_ID",
    "id",
    "ID",
    "IID",
    "accession",
    "Accession",
)

# Wheat2000 traits and source file/target-column definitions.
TRAIT_CONFIGS = {
    "TKW": {"file": "2000_1_phe.csv", "column": "tkw"},
    "TW":  {"file": "2000_2_phe.csv", "column": "testw"},
    "GL":  {"file": "2000_3_phe.csv", "column": "length"},
    "GW":  {"file": "2000_4_phe.csv", "column": "width"},
    "GH":  {"file": "2000_5_phe.csv", "column": "Hard"},
    "GP":  {"file": "2000_6_phe.csv", "column": "Prot"},
}

# Manuscript Section 3.2: fixed repeated outer-CV protocol.
OUTER_CV_SEEDS = (42, 2024, 2025)
N_OUTER_FOLDS = 10
INNER_VALIDATION_FRACTION = 0.10

# The Wheat2000 protocol is expected to contain 2,000 individuals.
# Set to None only if intentionally adapting this script to another dataset.
EXPECTED_N_SAMPLES: Optional[int] = 2000

# The supplied Wheat2000 implementation expects binary 0/1 marker coding.
# This is a validation check only; no genotype recoding is performed.
EXPECTED_GENOTYPE_VALUES = (0.0, 1.0)

PROTOCOL_VERSION = "Wheat2000_Outer3x10_InnerValidation_v1"


# =============================================================================
# 2. GENERAL HELPERS
# =============================================================================

def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 checksum of a source or generated file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_strings(values: Sequence[object]) -> str:
    """Hash an ordered sequence of strings."""
    payload = "\n".join(str(value) for value in values)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def stable_dataframe_sha256(
    frame: pd.DataFrame,
    columns: Sequence[str],
) -> str:
    """Hash a dataframe using a defined column order and row order."""
    stable = frame.loc[:, list(columns)].reset_index(drop=True)
    payload = stable.to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_json(payload: Dict[str, object], path: Path) -> None:
    """Write UTF-8 JSON with stable, human-readable formatting."""
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def normalise_sample_ids(
    values: pd.Series,
    source_name: str,
) -> np.ndarray:
    """
    Validate sample IDs and return them as strings.

    Reading ID columns as pandas string data preserves leading zeros.
    A trailing decimal part consisting only of zeros is removed to support
    files in which integer IDs were previously exported as values such as
    '123.0'. IDs such as '00123' remain '00123'.
    """
    ids = values.astype("string").str.strip()

    invalid = (
        ids.isna()
        | ids.eq("")
        | ids.str.lower().isin({"nan", "none", "null"})
    )
    if bool(invalid.any()):
        raise ValueError(
            "Missing or empty sample identifiers in {0}: {1} row(s).".format(
                source_name, int(invalid.sum())
            )
        )

    decimal_integer = ids.str.fullmatch(r"[+-]?[0-9]+\.0+")
    ids = ids.mask(
        decimal_integer,
        ids.str.replace(r"\.0+$", "", regex=True),
    )

    duplicate_mask = ids.duplicated()
    if bool(duplicate_mask.any()):
        examples = ids[duplicate_mask].head(10).tolist()
        raise ValueError(
            "Duplicate sample identifiers in {0}; examples: {1}".format(
                source_name, examples
            )
        )

    return ids.astype(str).to_numpy(dtype=object)


def detect_phenotype_id_column(
    columns: Sequence[str],
    target_column: str,
) -> Optional[str]:
    """Detect the phenotype sample-ID column, if present."""
    if PHENOTYPE_SAMPLE_ID_COLUMN is not None:
        if PHENOTYPE_SAMPLE_ID_COLUMN not in columns:
            raise ValueError(
                "Configured phenotype ID column '{0}' is absent. "
                "Available columns: {1}".format(
                    PHENOTYPE_SAMPLE_ID_COLUMN, list(columns)
                )
            )
        if PHENOTYPE_SAMPLE_ID_COLUMN == target_column:
            raise ValueError(
                "The phenotype ID column cannot be the target column."
            )
        return PHENOTYPE_SAMPLE_ID_COLUMN

    for candidate in PHENOTYPE_SAMPLE_ID_CANDIDATES:
        if candidate in columns and candidate != target_column:
            return candidate

    return None


def ensure_output_directory_is_safe(path: Path) -> None:
    """
    Refuse to write into a non-empty protocol directory.

    This protects an already generated/locked protocol from accidental
    replacement. Choose a new directory to create a new protocol version.
    """
    if path.exists() and not path.is_dir():
        raise NotADirectoryError(
            "The protocol output path exists but is not a directory: {0}".format(
                path
            )
        )

    if path.exists() and any(path.iterdir()):
        raise FileExistsError(
            "The protocol output directory is not empty: {0}. "
            "To protect an existing protocol, this script will not overwrite it. "
            "Choose a new --protocol-dir or archive the existing directory first."
            .format(path)
        )


# =============================================================================
# 3. SOURCE-DATA VALIDATION — NO PREPROCESSING
# =============================================================================

def load_and_validate_genotype(
    genotype_path: Path,
) -> Tuple[np.ndarray, List[str], Dict[str, object]]:
    """
    Read and validate genotype data without modifying the source values.

    No imputation, scaling, normalization, filtering, or feature selection
    is performed. Missing/non-numeric/non-finite marker values cause an
    explicit error because this Wheat2000 workflow expects complete input.
    """
    if not genotype_path.is_file():
        raise FileNotFoundError(
            "Genotype file not found. Check --genotype-path."
        )

    header = pd.read_csv(genotype_path, nrows=0)
    if GENOTYPE_SAMPLE_ID_COLUMN not in header.columns:
        raise ValueError(
            "Required genotype sample-ID column '{0}' is absent. "
            "Available columns: {1}".format(
                GENOTYPE_SAMPLE_ID_COLUMN, header.columns.tolist()
            )
        )

    # Read the ID as text to preserve leading zeros.
    genotype_frame = pd.read_csv(
        genotype_path,
        low_memory=False,
        dtype={GENOTYPE_SAMPLE_ID_COLUMN: "string"},
    )

    sample_ids = normalise_sample_ids(
        genotype_frame[GENOTYPE_SAMPLE_ID_COLUMN],
        "genotype column '{0}'".format(GENOTYPE_SAMPLE_ID_COLUMN),
    )

    marker_frame = genotype_frame.drop(
        columns=[GENOTYPE_SAMPLE_ID_COLUMN]
    )

    if marker_frame.shape[1] == 0:
        raise ValueError(
            "No marker columns remain after excluding the sample-ID column."
        )

    if bool(marker_frame.columns.duplicated().any()):
        duplicates = marker_frame.columns[
            marker_frame.columns.duplicated()
        ].tolist()[:10]
        raise ValueError(
            "Duplicate marker names detected; examples: {0}".format(
                duplicates
            )
        )

    # Numeric conversion is used for validation only. Values are not filled
    # or otherwise transformed.
    marker_numeric = marker_frame.apply(
        pd.to_numeric,
        errors="coerce",
    )

    missing_or_non_numeric = int(marker_numeric.isna().sum().sum())
    if missing_or_non_numeric:
        raise ValueError(
            "Genotype data contain {0} missing or non-numeric marker value(s). "
            "This script does not impute or modify genotype data.".format(
                missing_or_non_numeric
            )
        )

    X_check = marker_numeric.to_numpy(dtype=np.float64)
    if not bool(np.isfinite(X_check).all()):
        raise ValueError(
            "Genotype data contain infinite or non-finite marker values."
        )

    observed_values = np.unique(X_check)
    expected_values = np.asarray(
        EXPECTED_GENOTYPE_VALUES,
        dtype=np.float64,
    )
    unexpected_values = observed_values[
        ~np.isin(observed_values, expected_values)
    ]
    if unexpected_values.size:
        raise ValueError(
            "Expected binary genotype coding 0/1, but found other values: {0}. "
            "No recoding was performed. Verify the source genotype encoding "
            "and the dataset description before proceeding.".format(
                unexpected_values[:20].tolist()
            )
        )

    if EXPECTED_N_SAMPLES is not None:
        if len(sample_ids) != EXPECTED_N_SAMPLES:
            raise ValueError(
                "Expected {0} genotype samples but found {1}.".format(
                    EXPECTED_N_SAMPLES, len(sample_ids)
                )
            )

    if len(sample_ids) < N_OUTER_FOLDS:
        raise ValueError(
            "The number of samples must be at least the number of outer folds."
        )

    marker_names = [str(column) for column in marker_numeric.columns]

    report: Dict[str, object] = {
        "dataset": DATASET_NAME,
        "genotype_file": genotype_path.name,
        "genotype_file_sha256": sha256_file(genotype_path),
        "sample_id_column": GENOTYPE_SAMPLE_ID_COLUMN,
        "n_samples": int(len(sample_ids)),
        "n_markers": int(len(marker_names)),
        "genotype_shape": [
            int(len(sample_ids)),
            int(len(marker_names)),
        ],
        "missing_or_non_numeric_marker_values": 0,
        "non_finite_marker_values": 0,
        "marker_coding": "binary 0/1; validated but not recoded",
        "observed_marker_values": [
            float(value) for value in observed_values.tolist()
        ],
        "sample_order_sha256": sha256_strings(sample_ids.tolist()),
        "marker_order_sha256": sha256_strings(marker_names),
        "genotype_preprocessing_performed": False,
        "sample_filtering_performed": False,
    }

    return sample_ids, marker_names, report


def validate_phenotype_files(
    phenotype_dir: Path,
    genotype_sample_ids: np.ndarray,
    assume_row_order: bool,
) -> Tuple[Dict[str, Dict[str, object]], pd.DataFrame, pd.DataFrame]:
    """
    Validate six phenotype files and build genotype-to-phenotype row maps.

    If sample IDs exist, phenotype rows are mapped to the canonical genotype
    order by ID. The source phenotype files are not reordered or modified.

    If sample IDs do not exist, row-order alignment is accepted only when
    --assume-phenotype-row-order is explicitly supplied by the user.
    """
    if not phenotype_dir.is_dir():
        raise NotADirectoryError(
            "Phenotype directory not found. Check --phenotype-dir."
        )

    reports: Dict[str, Dict[str, object]] = {}
    audit_rows: List[Dict[str, object]] = []
    mapping_rows: List[Dict[str, object]] = []

    genotype_ids = genotype_sample_ids.tolist()
    genotype_id_set = set(genotype_ids)

    for trait, config in TRAIT_CONFIGS.items():
        phenotype_path = phenotype_dir / config["file"]
        target_column = config["column"]

        if not phenotype_path.is_file():
            raise FileNotFoundError(
                "Phenotype file for {0} not found: {1}".format(
                    trait, phenotype_path.name
                )
            )

        header = pd.read_csv(phenotype_path, nrows=0)
        if target_column not in header.columns:
            raise ValueError(
                "Trait {0}: target column '{1}' is absent from {2}. "
                "Available columns: {3}".format(
                    trait,
                    target_column,
                    phenotype_path.name,
                    header.columns.tolist(),
                )
            )

        phenotype_id_column = detect_phenotype_id_column(
            header.columns.tolist(),
            target_column,
        )

        dtype_map = (
            {phenotype_id_column: "string"}
            if phenotype_id_column is not None
            else None
        )
        phenotype_frame = pd.read_csv(
            phenotype_path,
            low_memory=False,
            dtype=dtype_map,
        )

        # Validate phenotype values only. Do not standardize or transform.
        target_values = pd.to_numeric(
            phenotype_frame[target_column],
            errors="coerce",
        )

        missing_or_non_numeric = int(target_values.isna().sum())
        if missing_or_non_numeric:
            raise ValueError(
                "Trait {0} contains {1} missing or non-numeric phenotype "
                "value(s). This script does not impute or modify phenotype "
                "values.".format(trait, missing_or_non_numeric)
            )

        target_array = target_values.to_numpy(dtype=np.float64)
        if not bool(np.isfinite(target_array).all()):
            raise ValueError(
                "Trait {0} contains infinite or non-finite phenotype values."
                .format(trait)
            )

        if len(phenotype_frame) != len(genotype_sample_ids):
            raise ValueError(
                "Trait {0} has {1} phenotype rows, but genotype data contain "
                "{2} samples.".format(
                    trait, len(phenotype_frame), len(genotype_sample_ids)
                )
            )

        if phenotype_id_column is not None:
            phenotype_ids = normalise_sample_ids(
                phenotype_frame[phenotype_id_column],
                "phenotype {0} ID column '{1}'".format(
                    trait, phenotype_id_column
                ),
            )

            phenotype_id_set = set(phenotype_ids.tolist())
            if phenotype_id_set != genotype_id_set:
                missing_ids = sorted(
                    genotype_id_set - phenotype_id_set
                )[:10]
                extra_ids = sorted(
                    phenotype_id_set - genotype_id_set
                )[:10]
                raise ValueError(
                    "Trait {0}: genotype/phenotype sample-ID mismatch. "
                    "Missing phenotype IDs: {1}; extra phenotype IDs: {2}."
                    .format(trait, missing_ids, extra_ids)
                )

            phenotype_row_by_id = {
                str(sample_id): int(row_index)
                for row_index, sample_id in enumerate(phenotype_ids)
            }

            phenotype_row_indices = [
                phenotype_row_by_id[str(sample_id)]
                for sample_id in genotype_ids
            ]

            source_order_matches = bool(
                np.array_equal(phenotype_ids, genotype_sample_ids)
            )
            alignment_method = (
                "explicit sample-ID mapping to canonical genotype order"
            )

        else:
            if not assume_row_order:
                raise ValueError(
                    "Trait {0} has no detectable sample-ID column. If the "
                    "original data source guarantees that phenotype row order "
                    "matches genotype row order, rerun with "
                    "--assume-phenotype-row-order.".format(trait)
                )

            phenotype_row_indices = list(range(len(genotype_sample_ids)))
            source_order_matches = True
            alignment_method = (
                "row-order alignment explicitly assumed by user; "
                "the source data must guarantee this correspondence"
            )

        # Store a row map for downstream model scripts. The phenotype source
        # file itself remains unchanged.
        for genotype_index, (sample_id, phenotype_row_index) in enumerate(
            zip(genotype_ids, phenotype_row_indices)
        ):
            mapping_rows.append(
                {
                    "dataset": DATASET_NAME,
                    "trait": trait,
                    "sample_index": int(genotype_index),
                    "sample_id": str(sample_id),
                    "phenotype_row_index": int(phenotype_row_index),
                }
            )

        reports[trait] = {
            "phenotype_file": phenotype_path.name,
            "phenotype_file_sha256": sha256_file(phenotype_path),
            "target_column": target_column,
            "phenotype_sample_id_column": phenotype_id_column,
            "n_samples": int(len(phenotype_frame)),
            "missing_or_non_numeric_target_values": 0,
            "non_finite_target_values": 0,
            "mean_as_supplied": float(np.mean(target_array)),
            "sample_sd_as_supplied": float(np.std(target_array, ddof=1)),
            "minimum_as_supplied": float(np.min(target_array)),
            "maximum_as_supplied": float(np.max(target_array)),
            "phenotype_values_transformed": False,
            "additional_phenotype_standardization_performed": False,
            "alignment_method": alignment_method,
            "source_row_order_matches_genotype": source_order_matches,
        }

        audit_rows.append(
            {
                "dataset": DATASET_NAME,
                "trait": trait,
                "phenotype_file": phenotype_path.name,
                "target_column": target_column,
                "phenotype_sample_id_column": phenotype_id_column,
                "n_genotype_samples": int(len(genotype_sample_ids)),
                "n_phenotype_rows": int(len(phenotype_frame)),
                "missing_or_non_numeric_targets": 0,
                "non_finite_targets": 0,
                "sample_ids_explicitly_validated": (
                    phenotype_id_column is not None
                ),
                "row_order_alignment_assumed": (
                    phenotype_id_column is None
                ),
                "source_row_order_matches_genotype": source_order_matches,
                "alignment_method": alignment_method,
                "phenotype_values_changed": False,
                "pass": True,
            }
        )

    alignment_audit = pd.DataFrame(audit_rows)
    alignment_map = pd.DataFrame(mapping_rows)

    return reports, alignment_audit, alignment_map


# =============================================================================
# 4. OUTER CROSS-VALIDATION CREATION AND AUDIT
# =============================================================================

OUTER_SPLIT_COLUMNS = [
    "dataset",
    "repeat",
    "cv_split_seed",
    "fold",
    "sample_index",
    "sample_id",
    "split",
]


def create_repeated_outer_splits(
    sample_ids: np.ndarray,
) -> pd.DataFrame:
    """
    Create repeated shuffled K-fold assignments at individual-genotype level.

    KFold receives only sample indices. Phenotype values are not used for
    partitioning, so there is no phenotype stratification.
    """
    indices = np.arange(len(sample_ids), dtype=int)
    rows: List[Dict[str, object]] = []

    for repeat, seed in enumerate(OUTER_CV_SEEDS, start=1):
        splitter = KFold(
            n_splits=N_OUTER_FOLDS,
            shuffle=True,
            random_state=int(seed),
        )

        for fold, (train_indices, test_indices) in enumerate(
            splitter.split(indices),
            start=1,
        ):
            for index in np.sort(train_indices):
                rows.append(
                    {
                        "dataset": DATASET_NAME,
                        "repeat": int(repeat),
                        "cv_split_seed": int(seed),
                        "fold": int(fold),
                        "sample_index": int(index),
                        "sample_id": str(sample_ids[index]),
                        "split": "outer_train",
                    }
                )

            for index in np.sort(test_indices):
                rows.append(
                    {
                        "dataset": DATASET_NAME,
                        "repeat": int(repeat),
                        "cv_split_seed": int(seed),
                        "fold": int(fold),
                        "sample_index": int(index),
                        "sample_id": str(sample_ids[index]),
                        "split": "outer_test",
                    }
                )

    return (
        pd.DataFrame(rows, columns=OUTER_SPLIT_COLUMNS)
        .sort_values(
            [
                "repeat",
                "cv_split_seed",
                "fold",
                "split",
                "sample_index",
            ]
        )
        .reset_index(drop=True)
    )


def audit_outer_splits(
    outer_splits: pd.DataFrame,
    n_samples: int,
) -> pd.DataFrame:
    """Audit coverage, fold sizes, overlap, and repeat/seed consistency."""
    expected_pairs = [
        (repeat, int(seed))
        for repeat, seed in enumerate(OUTER_CV_SEEDS, start=1)
    ]
    observed_pairs = set(
        zip(
            outer_splits["repeat"].tolist(),
            outer_splits["cv_split_seed"].tolist(),
        )
    )
    if observed_pairs != set(expected_pairs):
        raise RuntimeError(
            "Unexpected outer repeat/seed combinations. Expected {0}; got {1}."
            .format(expected_pairs, sorted(observed_pairs))
        )

    audit_rows: List[Dict[str, object]] = []

    for repeat, seed in expected_pairs:
        repeat_frame = outer_splits[
            (outer_splits["repeat"] == repeat)
            & (outer_splits["cv_split_seed"] == seed)
        ]

        test_counts = (
            repeat_frame.loc[
                repeat_frame["split"] == "outer_test",
                "sample_index",
            ]
            .value_counts()
        )

        each_sample_once_as_test = bool(
            len(test_counts) == n_samples
            and (test_counts == 1).all()
        )

        all_folds_present = (
            set(repeat_frame["fold"].unique().tolist())
            == set(range(1, N_OUTER_FOLDS + 1))
        )

        no_overlap_all_folds = True
        valid_fold_sizes = True
        all_indices_accounted_for = True
        no_duplicate_fold_assignments = True

        for fold in range(1, N_OUTER_FOLDS + 1):
            fold_frame = repeat_frame[
                repeat_frame["fold"] == fold
            ]

            train_values = fold_frame.loc[
                fold_frame["split"] == "outer_train",
                "sample_index",
            ].tolist()
            test_values = fold_frame.loc[
                fold_frame["split"] == "outer_test",
                "sample_index",
            ].tolist()

            train_indices = set(train_values)
            test_indices = set(test_values)

            no_overlap_all_folds = (
                no_overlap_all_folds
                and not bool(train_indices.intersection(test_indices))
            )
            valid_fold_sizes = (
                valid_fold_sizes
                and len(train_indices) + len(test_indices) == n_samples
                and len(train_indices) > 0
                and len(test_indices) > 0
            )
            all_indices_accounted_for = (
                all_indices_accounted_for
                and train_indices.union(test_indices)
                == set(range(n_samples))
            )
            no_duplicate_fold_assignments = (
                no_duplicate_fold_assignments
                and not fold_frame["sample_index"].duplicated().any()
            )

        passed = bool(
            each_sample_once_as_test
            and all_folds_present
            and no_overlap_all_folds
            and valid_fold_sizes
            and all_indices_accounted_for
            and no_duplicate_fold_assignments
        )

        audit_rows.append(
            {
                "dataset": DATASET_NAME,
                "repeat": int(repeat),
                "cv_split_seed": int(seed),
                "n_samples": int(n_samples),
                "n_outer_folds": int(N_OUTER_FOLDS),
                "each_sample_once_as_outer_test": each_sample_once_as_test,
                "no_outer_train_test_overlap": no_overlap_all_folds,
                "all_expected_folds_present": all_folds_present,
                "valid_outer_fold_sizes": valid_fold_sizes,
                "all_sample_indices_accounted_for": (
                    all_indices_accounted_for
                ),
                "no_duplicate_fold_assignments": (
                    no_duplicate_fold_assignments
                ),
                "pass": passed,
            }
        )

    audit = pd.DataFrame(audit_rows)

    if not bool(audit["pass"].all()):
        raise RuntimeError(
            "Outer cross-validation audit failed. "
            "No protocol files have been written."
        )

    return audit


# =============================================================================
# 5. INNER-VALIDATION CREATION AND AUDIT
# =============================================================================

def derive_inner_seed(
    repeat: int,
    outer_seed: int,
    fold: int,
) -> int:
    """
    Derive a deterministic positive 31-bit seed for each outer fold.

    The SHA-256 derivation makes the inner seed independent of Python's
    process-level hash randomization and portable across operating systems.
    """
    token = (
        "{0}|outer={1}|repeat={2}|fold={3}|inner_validation_v1".format(
            DATASET_NAME,
            int(outer_seed),
            int(repeat),
            int(fold),
        )
    )
    digest_value = int(
        hashlib.sha256(token.encode("utf-8")).hexdigest()[:16],
        16,
    )
    return int(1 + (digest_value % (2**31 - 2)))


def inner_validation_count(
    n_outer_train: int,
    validation_fraction: float,
) -> int:
    """
    Calculate the validation count using ceil(n * fraction).

    With 2,000 samples, 10-fold outer CV gives 1,800 outer-training
    observations. A 10% inner-validation fraction therefore gives 180
    inner-validation and 1,620 inner-training observations.
    """
    if n_outer_train < 2:
        raise ValueError(
            "Each outer-training set must contain at least two samples."
        )
    if not 0.0 < float(validation_fraction) < 0.5:
        raise ValueError(
            "Inner-validation fraction must be greater than 0 and less than 0.5."
        )

    n_validation = int(
        math.ceil(float(n_outer_train) * float(validation_fraction))
    )
    return max(1, min(n_validation, n_outer_train - 1))


def deterministic_inner_partition(
    outer_train_indices: np.ndarray,
    inner_seed: int,
    validation_fraction: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Partition only the outer-training indices into inner train/validation."""
    outer_train = np.sort(
        np.asarray(outer_train_indices, dtype=int)
    )

    n_validation = inner_validation_count(
        len(outer_train),
        validation_fraction,
    )

    rng = np.random.RandomState(
        int(inner_seed) % (2**32 - 1)
    )
    permutation = rng.permutation(len(outer_train))

    validation_positions = np.sort(
        permutation[:n_validation]
    )
    train_positions = np.sort(
        permutation[n_validation:]
    )

    inner_train = np.sort(outer_train[train_positions])
    inner_validation = np.sort(outer_train[validation_positions])

    return inner_train, inner_validation


def create_inner_validation_splits(
    outer_splits: pd.DataFrame,
    sample_ids: np.ndarray,
    validation_fraction: float,
) -> pd.DataFrame:
    """Create one deterministic inner holdout inside each outer-training set."""
    rows: List[Dict[str, object]] = []
    group_columns = ["repeat", "cv_split_seed", "fold"]

    for (repeat, outer_seed, fold), fold_frame in outer_splits.groupby(
        group_columns,
        sort=True,
    ):
        outer_train = np.sort(
            fold_frame.loc[
                fold_frame["split"] == "outer_train",
                "sample_index",
            ].to_numpy(dtype=int)
        )
        outer_test = np.sort(
            fold_frame.loc[
                fold_frame["split"] == "outer_test",
                "sample_index",
            ].to_numpy(dtype=int)
        )

        if outer_train.size == 0 or outer_test.size == 0:
            raise RuntimeError(
                "Empty outer train/test set in repeat={0}, seed={1}, fold={2}."
                .format(repeat, outer_seed, fold)
            )

        if set(outer_train.tolist()).intersection(
            set(outer_test.tolist())
        ):
            raise RuntimeError(
                "Outer train/test overlap in repeat={0}, seed={1}, fold={2}."
                .format(repeat, outer_seed, fold)
            )

        inner_seed = derive_inner_seed(
            int(repeat),
            int(outer_seed),
            int(fold),
        )

        inner_train, inner_validation = deterministic_inner_partition(
            outer_train,
            inner_seed,
            validation_fraction,
        )

        for index in inner_train:
            rows.append(
                {
                    "dataset": DATASET_NAME,
                    "repeat": int(repeat),
                    "cv_split_seed": int(outer_seed),
                    "fold": int(fold),
                    "inner_split_seed": int(inner_seed),
                    "sample_index": int(index),
                    "sample_id": str(sample_ids[index]),
                    "outer_split": "outer_train",
                    "inner_split": "inner_train",
                }
            )

        for index in inner_validation:
            rows.append(
                {
                    "dataset": DATASET_NAME,
                    "repeat": int(repeat),
                    "cv_split_seed": int(outer_seed),
                    "fold": int(fold),
                    "inner_split_seed": int(inner_seed),
                    "sample_index": int(index),
                    "sample_id": str(sample_ids[index]),
                    "outer_split": "outer_train",
                    "inner_split": "inner_validation",
                }
            )

    if not rows:
        raise RuntimeError(
            "No inner-validation split assignments were created."
        )

    return (
        pd.DataFrame(rows)
        .sort_values(
            [
                "repeat",
                "cv_split_seed",
                "fold",
                "inner_split",
                "sample_index",
            ]
        )
        .reset_index(drop=True)
    )


def audit_inner_validation_splits(
    outer_splits: pd.DataFrame,
    inner_splits: pd.DataFrame,
    n_samples: int,
    validation_fraction: float,
) -> pd.DataFrame:
    """Audit inner partitions against their corresponding outer-training sets."""
    group_columns = ["repeat", "cv_split_seed", "fold"]

    expected_groups = set(
        tuple(row)
        for row in outer_splits[group_columns]
        .drop_duplicates()
        .to_numpy()
    )
    observed_groups = set(
        tuple(row)
        for row in inner_splits[group_columns]
        .drop_duplicates()
        .to_numpy()
    )

    if observed_groups != expected_groups:
        raise RuntimeError(
            "Inner-validation groups do not exactly match outer-CV groups."
        )

    audit_rows: List[Dict[str, object]] = []

    for repeat, outer_seed, fold in sorted(expected_groups):
        outer_fold = outer_splits[
            (outer_splits["repeat"] == repeat)
            & (outer_splits["cv_split_seed"] == outer_seed)
            & (outer_splits["fold"] == fold)
        ]
        inner_fold = inner_splits[
            (inner_splits["repeat"] == repeat)
            & (inner_splits["cv_split_seed"] == outer_seed)
            & (inner_splits["fold"] == fold)
        ]

        outer_train = set(
            outer_fold.loc[
                outer_fold["split"] == "outer_train",
                "sample_index",
            ].tolist()
        )
        outer_test = set(
            outer_fold.loc[
                outer_fold["split"] == "outer_test",
                "sample_index",
            ].tolist()
        )
        inner_train = set(
            inner_fold.loc[
                inner_fold["inner_split"] == "inner_train",
                "sample_index",
            ].tolist()
        )
        inner_validation = set(
            inner_fold.loc[
                inner_fold["inner_split"] == "inner_validation",
                "sample_index",
            ].tolist()
        )

        expected_seed = derive_inner_seed(
            int(repeat),
            int(outer_seed),
            int(fold),
        )
        observed_seed_values = {
            int(value)
            for value in inner_fold["inner_split_seed"].tolist()
        }

        seed_correct = observed_seed_values == {expected_seed}
        seed_in_portable_range = all(
            1 <= value <= (2**31 - 2)
            for value in observed_seed_values
        )
        no_inner_overlap = not bool(
            inner_train.intersection(inner_validation)
        )
        no_outer_test_in_inner = not bool(
            (inner_train | inner_validation).intersection(outer_test)
        )
        inner_union_equals_outer_train = (
            inner_train | inner_validation
        ) == outer_train
        no_duplicate_inner_assignments = not bool(
            inner_fold.duplicated(subset=["sample_index"]).any()
        )

        expected_n_validation = inner_validation_count(
            len(outer_train),
            validation_fraction,
        )
        validation_size_correct = (
            len(inner_validation) == expected_n_validation
        )
        counts_add_up = (
            len(inner_train) + len(inner_validation)
            == len(outer_train)
        )

        expected_inner_train, expected_inner_validation = (
            deterministic_inner_partition(
                np.asarray(sorted(outer_train), dtype=int),
                expected_seed,
                validation_fraction,
            )
        )
        deterministic_reconstruction_matches = (
            inner_train == set(expected_inner_train.tolist())
            and inner_validation
            == set(expected_inner_validation.tolist())
        )

        passed = bool(
            seed_correct
            and seed_in_portable_range
            and no_inner_overlap
            and no_outer_test_in_inner
            and inner_union_equals_outer_train
            and no_duplicate_inner_assignments
            and validation_size_correct
            and counts_add_up
            and deterministic_reconstruction_matches
        )

        audit_rows.append(
            {
                "dataset": DATASET_NAME,
                "repeat": int(repeat),
                "cv_split_seed": int(outer_seed),
                "fold": int(fold),
                "n_all_samples": int(n_samples),
                "n_outer_train": int(len(outer_train)),
                "n_outer_test": int(len(outer_test)),
                "n_inner_train": int(len(inner_train)),
                "n_inner_validation": int(len(inner_validation)),
                "inner_validation_fraction": float(validation_fraction),
                "inner_split_seed": int(expected_seed),
                "inner_split_seed_correct": seed_correct,
                "inner_split_seed_within_portable_range": (
                    seed_in_portable_range
                ),
                "no_inner_train_validation_overlap": no_inner_overlap,
                "no_outer_test_in_inner_selection": no_outer_test_in_inner,
                "inner_union_equals_outer_train": (
                    inner_union_equals_outer_train
                ),
                "no_duplicate_inner_assignments": (
                    no_duplicate_inner_assignments
                ),
                "inner_validation_size_correct": validation_size_correct,
                "inner_train_plus_validation_equals_outer_train": (
                    counts_add_up
                ),
                "deterministic_reconstruction_matches": (
                    deterministic_reconstruction_matches
                ),
                "pass": passed,
            }
        )

    audit = (
        pd.DataFrame(audit_rows)
        .sort_values(["repeat", "cv_split_seed", "fold"])
        .reset_index(drop=True)
    )

    if not bool(audit["pass"].all()):
        failed = audit.loc[~audit["pass"]]
        raise RuntimeError(
            "Inner-validation audit failed. No protocol files have been "
            "written.\n{0}".format(failed.to_string(index=False))
        )

    return audit


# =============================================================================
# 6. PROTOCOL METADATA
# =============================================================================

def build_data_handling_policy() -> Dict[str, object]:
    """Document the no-preprocessing policy and leakage-control requirements."""
    return {
        "dataset": DATASET_NAME,
        "data_handling_policy": "source_values_retained_no_preprocessing_in_script_02",
        "source_provided_genotype_quality_control_and_encoding": (
            "Retained as documented for the dataset; this script validates "
            "the expected binary 0/1 coding but does not recode markers."
        ),
        "source_provided_phenotype_adjustments": (
            "Retained as supplied; this script does not re-standardize or "
            "otherwise transform phenotype values."
        ),
        "genotype_imputation_in_script_02": False,
        "genotype_normalization_or_scaling_in_script_02": False,
        "genotype_feature_selection_in_script_02": False,
        "phenotype_imputation_in_script_02": False,
        "phenotype_standardization_in_script_02": False,
        "phenotype_transformation_in_script_02": False,
        "sample_filtering_in_script_02": False,
        "data_dependent_preprocessing_for_downstream_scripts": (
            "If required, fit using only the relevant inner-training subset "
            "and apply unchanged to its inner-validation subset. Following "
            "model selection, re-estimate using the complete outer-training "
            "set and apply unchanged to the corresponding outer-test samples."
        ),
        "important": (
            "Script 02 creates split assignments only. It does not fit or "
            "apply any preprocessing parameters."
        ),
    }


def build_split_policy(
    validation_fraction: float,
) -> Dict[str, object]:
    """Create metadata describing the manuscript-aligned split protocol."""
    return {
        "protocol_version": PROTOCOL_VERSION,
        "dataset": DATASET_NAME,
        "evaluation_unit": "individual genotype",
        "outer_cross_validation": {
            "method": "repeated shuffled KFold",
            "n_repetitions": len(OUTER_CV_SEEDS),
            "n_folds_per_repetition": N_OUTER_FOLDS,
            "seeds": list(OUTER_CV_SEEDS),
            "n_outer_evaluations_per_trait": (
                len(OUTER_CV_SEEDS) * N_OUTER_FOLDS
            ),
            "phenotype_stratification": False,
            "pedigree_or_family_grouping": False,
            "uses_phenotype_values_to_assign_folds": False,
        },
        "inner_validation": {
            "method": "deterministic random holdout from outer training",
            "fraction_of_outer_training": float(validation_fraction),
            "rounding": "ceiling",
            "seed_generation": (
                "fold-specific SHA-256-derived positive 31-bit seed"
            ),
        },
        "trait_consistency": (
            "Identical sample-level outer and inner partitions are shared "
            "across all six Wheat2000 traits."
        ),
        "data_preprocessing_in_script_02": "none",
        "leakage_control": {
            "inner_validation": (
                "Reserved from the outer-training set for validation-dependent "
                "model-development decisions, where applicable."
            ),
            "outer_test": (
                "Held out from model development and used only for outer "
                "evaluation after the relevant model-development decisions."
            ),
            "additional_data_dependent_preprocessing": (
                "Fit on inner-training data and applied unchanged to inner "
                "validation. Following model selection, re-estimate on the "
                "complete outer-training data and apply unchanged to outer test."
            ),
        },
    }


# =============================================================================
# 7. ARGUMENTS
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create the manuscript-aligned Wheat2000 repeated outer/inner "
            "cross-validation protocol. No data preprocessing is performed."
        )
    )

    parser.add_argument(
        "--genotype-path",
        type=Path,
        default=GENOTYPE_PATH,
        help="Path to the genotype CSV file.",
    )
    parser.add_argument(
        "--phenotype-dir",
        type=Path,
        default=PHENOTYPE_DIR,
        help="Directory containing the six phenotype CSV files.",
    )
    parser.add_argument(
        "--protocol-dir",
        type=Path,
        default=FINAL_PROTOCOL_DIR,
        help="Directory for the generated split and audit files.",
    )
    parser.add_argument(
        "--assume-phenotype-row-order",
        action="store_true",
        help=(
            "Explicitly confirm that phenotype row order matches genotype "
            "row order when phenotype files have no sample-ID column."
        ),
    )

    return parser.parse_args()


# =============================================================================
# 8. MAIN WORKFLOW
# =============================================================================

def main() -> int:
    args = parse_args()

    genotype_path = args.genotype_path
    phenotype_dir = args.phenotype_dir
    protocol_dir = args.protocol_dir

    # Check the output directory before doing any work. No existing protocol
    # files are deleted or overwritten by this script.
    ensure_output_directory_is_safe(protocol_dir)

    print("=" * 84)
    print("DVAGraph-GP | Script 02 — Wheat2000 Cross-validation Preparation")
    print("=" * 84)
    print("Dataset: {0}".format(DATASET_NAME))
    print("Outer CV: 3 repetitions x 10 folds")
    print("Outer seeds: {0}".format(OUTER_CV_SEEDS))
    print("Inner validation: 10% of each outer-training set")
    print("Partitioning unit: individual genotype")
    print("Phenotype stratification: no")
    print("Pedigree/family grouping: no")
    print("Data preprocessing in this script: none")
    print("Source phenotype values: retained without re-standardization")
    print("-" * 84)

    # Step 1. Validate genotype data. No data values are modified.
    sample_ids, marker_names, genotype_report = (
        load_and_validate_genotype(genotype_path)
    )

    # Step 2. Validate all six phenotype files and create ID-based row maps.
    phenotype_reports, phenotype_audit, phenotype_alignment = (
        validate_phenotype_files(
            phenotype_dir=phenotype_dir,
            genotype_sample_ids=sample_ids,
            assume_row_order=args.assume_phenotype_row_order,
        )
    )

    # Step 3. Generate and audit repeated outer CV.
    outer_splits = create_repeated_outer_splits(sample_ids)
    outer_audit = audit_outer_splits(
        outer_splits,
        n_samples=len(sample_ids),
    )

    # Step 4. Generate and audit inner validation within outer training only.
    inner_splits = create_inner_validation_splits(
        outer_splits=outer_splits,
        sample_ids=sample_ids,
        validation_fraction=INNER_VALIDATION_FRACTION,
    )
    inner_audit = audit_inner_validation_splits(
        outer_splits=outer_splits,
        inner_splits=inner_splits,
        n_samples=len(sample_ids),
        validation_fraction=INNER_VALIDATION_FRACTION,
    )

    if not bool(phenotype_audit["pass"].all()):
        raise RuntimeError(
            "At least one phenotype alignment check failed. "
            "No protocol files have been written."
        )

    # All input and split audits have passed. Only now create output files.
    protocol_dir.mkdir(parents=True, exist_ok=True)

    output_paths = {
        "outer_splits": protocol_dir / "outer_splits.csv",
        "inner_splits": protocol_dir / "inner_splits.csv",
        "outer_audit": protocol_dir / "outer_cv_audit.csv",
        "inner_audit": protocol_dir / "inner_validation_audit.csv",
        "phenotype_audit": protocol_dir / "phenotype_alignment_audit.csv",
        "phenotype_alignment": protocol_dir / "phenotype_alignment_map.csv",
        "fingerprints": protocol_dir / "fingerprints.json",
        "data_handling_policy": protocol_dir / "data_handling_policy.json",
        "split_policy": protocol_dir / "split_policy.json",
        "manifest": protocol_dir / "protocol_manifest.json",
    }

    outer_splits.to_csv(
        output_paths["outer_splits"],
        index=False,
        encoding="utf-8-sig",
    )
    inner_splits.to_csv(
        output_paths["inner_splits"],
        index=False,
        encoding="utf-8-sig",
    )
    outer_audit.to_csv(
        output_paths["outer_audit"],
        index=False,
        encoding="utf-8-sig",
    )
    inner_audit.to_csv(
        output_paths["inner_audit"],
        index=False,
        encoding="utf-8-sig",
    )
    phenotype_audit.to_csv(
        output_paths["phenotype_audit"],
        index=False,
        encoding="utf-8-sig",
    )
    phenotype_alignment.to_csv(
        output_paths["phenotype_alignment"],
        index=False,
        encoding="utf-8-sig",
    )

    # Fingerprints and metadata use filenames only. Absolute local paths are
    # deliberately excluded from all generated JSON artifacts.
    outer_fingerprint = stable_dataframe_sha256(
        outer_splits,
        OUTER_SPLIT_COLUMNS,
    )
    inner_fingerprint_columns = [
        "dataset",
        "repeat",
        "cv_split_seed",
        "fold",
        "inner_split_seed",
        "sample_index",
        "sample_id",
        "outer_split",
        "inner_split",
    ]
    inner_fingerprint = stable_dataframe_sha256(
        inner_splits,
        inner_fingerprint_columns,
    )

    fingerprints: Dict[str, object] = {
        "protocol_version": PROTOCOL_VERSION,
        "dataset": DATASET_NAME,
        "genotype": genotype_report,
        "phenotypes": phenotype_reports,
        "n_samples": int(len(sample_ids)),
        "n_markers": int(len(marker_names)),
        "n_traits": int(len(TRAIT_CONFIGS)),
        "traits": list(TRAIT_CONFIGS.keys()),
        "outer_split_fingerprint_sha256": outer_fingerprint,
        "inner_split_fingerprint_sha256": inner_fingerprint,
        "outer_split_file_sha256": sha256_file(
            output_paths["outer_splits"]
        ),
        "inner_split_file_sha256": sha256_file(
            output_paths["inner_splits"]
        ),
        "phenotype_alignment_file_sha256": sha256_file(
            output_paths["phenotype_alignment"]
        ),
        "data_preprocessing_performed": False,
        "phenotype_standardization_performed": False,
        "sample_filtering_performed": False,
        "absolute_source_paths_recorded": False,
    }

    write_json(
        fingerprints,
        output_paths["fingerprints"],
    )
    write_json(
        build_data_handling_policy(),
        output_paths["data_handling_policy"],
    )
    write_json(
        build_split_policy(INNER_VALIDATION_FRACTION),
        output_paths["split_policy"],
    )

    first_inner_audit = inner_audit.iloc[0]

    manifest: Dict[str, object] = {
        "project": "DVAGraph-GP",
        "dataset": DATASET_NAME,
        "protocol_version": PROTOCOL_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_samples": int(len(sample_ids)),
        "n_markers": int(len(marker_names)),
        "n_traits": int(len(TRAIT_CONFIGS)),
        "traits": list(TRAIT_CONFIGS.keys()),
        "outer_repetitions": int(len(OUTER_CV_SEEDS)),
        "outer_folds_per_repetition": int(N_OUTER_FOLDS),
        "outer_evaluations_per_trait": int(
            len(OUTER_CV_SEEDS) * N_OUTER_FOLDS
        ),
        "outer_cv_seeds": list(OUTER_CV_SEEDS),
        "inner_validation_fraction": float(
            INNER_VALIDATION_FRACTION
        ),
        "example_fold_counts": {
            "outer_train": int(first_inner_audit["n_outer_train"]),
            "outer_test": int(first_inner_audit["n_outer_test"]),
            "inner_train": int(first_inner_audit["n_inner_train"]),
            "inner_validation": int(
                first_inner_audit["n_inner_validation"]
            ),
        },
        "all_outer_audits_pass": bool(outer_audit["pass"].all()),
        "all_inner_audits_pass": bool(inner_audit["pass"].all()),
        "all_phenotype_alignment_audits_pass": bool(
            phenotype_audit["pass"].all()
        ),
        "data_preprocessing_performed": False,
        "phenotype_values_modified": False,
        "sample_filtering_performed": False,
        "shared_splits_across_all_traits": True,
        "absolute_local_paths_in_metadata": False,
        "output_files": {
            key: path.name for key, path in output_paths.items()
        },
        "downstream_requirement": (
            "Model scripts must load these exact split files. They must align "
            "phenotype rows to genotype sample IDs using the exported "
            "phenotype_alignment_map.csv before applying sample_index. "
            "Do not regenerate or independently alter the split assignments."
        ),
    }

    write_json(manifest, output_paths["manifest"])

    print("\nSUCCESS: Wheat2000 cross-validation protocol created and audited.")
    print("-" * 84)
    print("Samples: {0}".format(len(sample_ids)))
    print("Markers: {0}".format(len(marker_names)))
    print("Traits: {0}".format(", ".join(TRAIT_CONFIGS.keys())))
    print("Outer evaluations per trait: {0}".format(
        len(OUTER_CV_SEEDS) * N_OUTER_FOLDS
    ))
    print(
        "Per outer fold: outer train={0}, outer test={1}, "
        "inner train={2}, inner validation={3}".format(
            int(first_inner_audit["n_outer_train"]),
            int(first_inner_audit["n_outer_test"]),
            int(first_inner_audit["n_inner_train"]),
            int(first_inner_audit["n_inner_validation"]),
        )
    )
    print("All outer audits passed: {0}".format(
        bool(outer_audit["pass"].all())
    ))
    print("All inner audits passed: {0}".format(
        bool(inner_audit["pass"].all())
    ))
    print("All phenotype alignment audits passed: {0}".format(
        bool(phenotype_audit["pass"].all())
    ))
    print("Genotype/phenotype preprocessing: NOT PERFORMED")
    print("Phenotype standardization: NOT PERFORMED")
    print("Sample filtering: NOT PERFORMED")
    print("\nCreated protocol files:")
    for path in output_paths.values():
        print("  - {0}".format(path.name))

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(
            "\nERROR: {0}: {1}".format(type(error).__name__, error),
            file=sys.stderr,
        )
        raise SystemExit(1)
