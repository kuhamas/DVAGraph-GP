from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import config as project_config


# =============================================================================
# 1. PUBLIC DATA CONTAINERS
# =============================================================================

@dataclass(frozen=True)
class FoldData:
    """All data arrays and indices required for one trait/outer-CV fold."""

    trait: str
    repeat: int
    cv_split_seed: int
    fold: int

    outer_train_indices: np.ndarray
    outer_test_indices: np.ndarray
    inner_train_indices: np.ndarray
    inner_validation_indices: np.ndarray

    X_inner_train: np.ndarray
    y_inner_train: np.ndarray
    X_inner_validation: np.ndarray
    y_inner_validation: np.ndarray

    X_outer_train: np.ndarray
    y_outer_train: np.ndarray
    X_outer_test: np.ndarray
    y_outer_test: np.ndarray

    inner_train_sample_ids: np.ndarray
    inner_validation_sample_ids: np.ndarray
    outer_train_sample_ids: np.ndarray
    outer_test_sample_ids: np.ndarray


# =============================================================================
# 2. VALIDATION HELPERS
# =============================================================================

def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Calculate a file's SHA-256 checksum without loading it all into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_sample_ids(
    values: Sequence[object],
    source_name: str,
) -> np.ndarray:
    """
    Apply the same sample-ID normalization used by Script 02.

    Leading zeros are preserved. A numeric identifier exported as '123.0'
    is normalized to '123', matching Script 02.
    """
    ids = pd.Series(values, dtype="string").str.strip()

    invalid = (
        ids.isna()
        | ids.eq("")
        | ids.str.lower().isin({"nan", "none", "null"})
    )
    if bool(invalid.any()):
        raise ValueError(
            "Missing or empty sample IDs in {0}: {1} row(s).".format(
                source_name, int(invalid.sum())
            )
        )

    decimal_integer = ids.str.fullmatch(r"[+-]?[0-9]+\.0+")
    ids = ids.mask(
        decimal_integer,
        ids.str.replace(r"\.0+$", "", regex=True),
    )

    result = ids.astype(str).to_numpy(dtype=object)

    if len(set(result.tolist())) != len(result):
        duplicated = pd.Series(result)[
            pd.Series(result).duplicated(keep=False)
        ].unique()[:10].tolist()
        raise ValueError(
            "Duplicate sample IDs in {0}; examples: {1}.".format(
                source_name, duplicated
            )
        )

    return result.astype(str)


def _as_integer_array(
    values: Sequence[object],
    name: str,
) -> np.ndarray:
    """Convert a sequence to int64 while rejecting missing/fractional values."""
    numeric = pd.to_numeric(pd.Series(values), errors="raise").to_numpy(
        dtype=np.float64
    )
    if not bool(np.isfinite(numeric).all()):
        raise ValueError("{0} contains non-finite indices.".format(name))
    if not bool(np.equal(numeric, np.floor(numeric)).all()):
        raise ValueError("{0} contains non-integer indices.".format(name))
    return numeric.astype(np.int64)


def align_phenotype_values(
    raw_target_values: Sequence[object],
    phenotype_row_indices: Sequence[object],
    trait: str,
    expected_n_samples: int,
) -> np.ndarray:
    """
    Reorder phenotype values in memory using Script 02's row-index mapping.

    No value transformation is performed. The returned array is float32
    because config.py specifies the model input/target dtype.
    """
    target = pd.to_numeric(
        pd.Series(raw_target_values),
        errors="coerce",
    ).to_numpy(dtype=np.float64)

    if target.ndim != 1:
        raise ValueError("Trait {0}: phenotype target must be one-dimensional.".format(trait))
    if len(target) != int(expected_n_samples):
        raise ValueError(
            "Trait {0}: expected {1} phenotype rows, found {2}.".format(
                trait, expected_n_samples, len(target)
            )
        )
    if not bool(np.isfinite(target).all()):
        bad_count = int((~np.isfinite(target)).sum())
        raise ValueError(
            "Trait {0}: found {1} missing, non-numeric or non-finite target "
            "value(s). No imputation or row deletion is permitted.".format(
                trait, bad_count
            )
        )

    row_indices = _as_integer_array(
        phenotype_row_indices,
        "phenotype_row_index for {0}".format(trait),
    )

    if len(row_indices) != int(expected_n_samples):
        raise ValueError(
            "Trait {0}: alignment map has {1} rows; expected {2}.".format(
                trait, len(row_indices), expected_n_samples
            )
        )
    if not np.array_equal(
        np.sort(row_indices),
        np.arange(expected_n_samples, dtype=np.int64),
    ):
        raise ValueError(
            "Trait {0}: phenotype row mapping must be a complete one-to-one "
            "permutation of source phenotype rows.".format(trait)
        )

    # Indexing aligns the original source values to canonical genotype order.
    # It does not standardize, scale, impute or otherwise transform them.
    aligned = target[row_indices].astype(
        np.dtype(project_config.INPUT_NUMPY_DTYPE),
        copy=True,
    )
    return aligned.reshape(-1, 1)


def validate_fold_partition(
    n_samples: int,
    outer_train_indices: Sequence[object],
    outer_test_indices: Sequence[object],
    inner_train_indices: Sequence[object],
    inner_validation_indices: Sequence[object],
    expected_outer_train: Optional[int] = None,
    expected_outer_test: Optional[int] = None,
    expected_inner_train: Optional[int] = None,
    expected_inner_validation: Optional[int] = None,
    fold_label: str = "fold",
) -> None:
    """
    Validate one nested partition without generating or changing any indices.

    This generic helper is also unit-tested with small synthetic partitions.
    """
    arrays = {
        "outer_train": _as_integer_array(outer_train_indices, "outer_train"),
        "outer_test": _as_integer_array(outer_test_indices, "outer_test"),
        "inner_train": _as_integer_array(inner_train_indices, "inner_train"),
        "inner_validation": _as_integer_array(
            inner_validation_indices, "inner_validation"
        ),
    }

    for name, indices in arrays.items():
        if len(np.unique(indices)) != len(indices):
            raise ValueError(
                "{0}: duplicate indices in {1}.".format(fold_label, name)
            )
        if np.any(indices < 0) or np.any(indices >= int(n_samples)):
            raise ValueError(
                "{0}: out-of-range indices in {1}.".format(fold_label, name)
            )

    outer_train = set(arrays["outer_train"].tolist())
    outer_test = set(arrays["outer_test"].tolist())
    inner_train = set(arrays["inner_train"].tolist())
    inner_validation = set(arrays["inner_validation"].tolist())
    all_indices = set(range(int(n_samples)))

    if outer_train.intersection(outer_test):
        raise ValueError("{0}: outer train/test overlap.".format(fold_label))
    if outer_train.union(outer_test) != all_indices:
        raise ValueError(
            "{0}: outer train and test do not cover all samples.".format(
                fold_label
            )
        )
    if inner_train.intersection(inner_validation):
        raise ValueError(
            "{0}: inner train/validation overlap.".format(fold_label)
        )
    if inner_train.union(inner_validation) != outer_train:
        raise ValueError(
            "{0}: inner partitions do not exactly cover outer training.".format(
                fold_label
            )
        )
    if inner_train.intersection(outer_test) or inner_validation.intersection(outer_test):
        raise ValueError(
            "{0}: outer-test observations entered inner model development.".format(
                fold_label
            )
        )

    expected_sizes = {
        "outer_train": expected_outer_train,
        "outer_test": expected_outer_test,
        "inner_train": expected_inner_train,
        "inner_validation": expected_inner_validation,
    }
    for name, expected in expected_sizes.items():
        if expected is not None and len(arrays[name]) != int(expected):
            raise ValueError(
                "{0}: {1} has {2} samples; expected {3}.".format(
                    fold_label, name, len(arrays[name]), expected
                )
            )


# =============================================================================
# 3. WHEAT2000 DATA MODULE
# =============================================================================

class Wheat2000DataModule:
    """
    Load Wheat2000 data and expose the exact Script 02 partitions.

    The default workflow is deliberately strict:
    - config.validate_locked_protocol() must pass;
    - source data and protocol files must match their saved fingerprints;
    - all 2,000 samples and 17,694 markers must be present;
    - all six source-prepared phenotypes must be valid;
    - all 30 outer folds and corresponding inner partitions must be valid.
    """

    def __init__(self) -> None:
        self.genotype_path = project_config.GENOTYPE_PATH
        self.phenotype_dir = project_config.PHENOTYPE_DIR
        self.protocol_dir = project_config.PROTOCOL_DIR

        self.X: Optional[np.ndarray] = None
        self.sample_ids: Optional[np.ndarray] = None
        self.marker_names: Optional[List[str]] = None
        self.phenotypes: Dict[str, np.ndarray] = {}

        self.outer_splits: Optional[pd.DataFrame] = None
        self.inner_splits: Optional[pd.DataFrame] = None
        self.phenotype_alignment_map: Optional[pd.DataFrame] = None

        self._loaded = False

    # -------------------------------------------------------------------------
    # Protocol artifact integrity
    # -------------------------------------------------------------------------

    def _validate_protocol_artifact_fingerprints(self) -> None:
        """Verify that the split and alignment files are the exact Script 02 outputs."""
        fingerprint_path = project_config.FINGERPRINT_PATH
        with fingerprint_path.open("r", encoding="utf-8") as handle:
            fingerprints = json.load(handle)

        expected_protocol_version = fingerprints.get("protocol_version")
        if expected_protocol_version != project_config.PROTOCOL_VERSION:
            raise RuntimeError(
                "Protocol version mismatch: fingerprints.json contains "
                "{0!r}, but config.py expects {1!r}.".format(
                    expected_protocol_version,
                    project_config.PROTOCOL_VERSION,
                )
            )

        expected_hashes = {
            "outer_splits.csv": (
                project_config.OUTER_SPLIT_PATH,
                fingerprints.get("outer_split_file_sha256"),
            ),
            "inner_splits.csv": (
                project_config.INNER_SPLIT_PATH,
                fingerprints.get("inner_split_file_sha256"),
            ),
            "phenotype_alignment_map.csv": (
                project_config.PHENOTYPE_ALIGNMENT_MAP_PATH,
                fingerprints.get("phenotype_alignment_file_sha256"),
            ),
        }

        for filename, (path, expected_hash) in expected_hashes.items():
            if not expected_hash:
                raise ValueError(
                    "fingerprints.json does not contain the expected hash "
                    "for {0}.".format(filename)
                )
            observed_hash = sha256_file(path)
            if observed_hash != expected_hash:
                raise RuntimeError(
                    "Locked protocol artifact has changed: {0}. "
                    "Do not edit split or alignment files manually.".format(
                        filename
                    )
                )

    # -------------------------------------------------------------------------
    # Genotype loading
    # -------------------------------------------------------------------------

    def _load_genotype(self) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Load the final marker matrix; no marker processing is performed."""
        if not self.genotype_path.is_file():
            raise FileNotFoundError(
                "Genotype file not found: {0}".format(self.genotype_path.name)
            )

        header = pd.read_csv(self.genotype_path, nrows=0)
        id_column = project_config.GENOTYPE_SAMPLE_ID_COLUMN

        if id_column not in header.columns:
            raise ValueError(
                "Genotype sample-ID column '{0}' is missing. Available columns: "
                "{1}".format(id_column, header.columns.tolist())
            )

        marker_names = [
            str(column)
            for column in header.columns
            if column != id_column
        ]

        if len(marker_names) != project_config.EXPECTED_N_MARKERS:
            raise ValueError(
                "Expected {0} final genotype markers, found {1}. "
                "This loader does not perform marker reduction.".format(
                    project_config.EXPECTED_N_MARKERS,
                    len(marker_names),
                )
            )
        if len(set(marker_names)) != len(marker_names):
            raise ValueError("Duplicate marker column names were detected.")

        dtype_map = {id_column: "string"}
        dtype_map.update(
            {
                marker: np.dtype(project_config.INPUT_NUMPY_DTYPE)
                for marker in marker_names
            }
        )

        try:
            frame = pd.read_csv(
                self.genotype_path,
                low_memory=False,
                dtype=dtype_map,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Could not read all genotype marker columns as numeric "
                "float32 values. No genotype recoding or imputation is done."
            ) from exc

        sample_ids = normalize_sample_ids(
            frame[id_column],
            "genotype sample-ID column '{0}'".format(id_column),
        )

        if len(sample_ids) != project_config.EXPECTED_N_SAMPLES:
            raise ValueError(
                "Expected {0} genotype samples, found {1}.".format(
                    project_config.EXPECTED_N_SAMPLES,
                    len(sample_ids),
                )
            )

        X = frame.loc[:, marker_names].to_numpy(
            dtype=np.dtype(project_config.INPUT_NUMPY_DTYPE),
            copy=True,
        )

        if X.shape != (
            project_config.EXPECTED_N_SAMPLES,
            project_config.EXPECTED_N_MARKERS,
        ):
            raise RuntimeError(
                "Unexpected genotype matrix shape: {0}.".format(X.shape)
            )
        if not bool(np.isfinite(X).all()):
            raise ValueError(
                "Genotype matrix contains missing or non-finite values. "
                "No imputation is permitted."
            )

        expected_values = np.asarray(
            project_config.EXPECTED_GENOTYPE_CODING,
            dtype=X.dtype,
        )
        observed_values = np.unique(X)
        unexpected = observed_values[
            ~np.isin(observed_values, expected_values)
        ]
        if unexpected.size:
            raise ValueError(
                "Expected binary genotype coding {0}; found {1}. "
                "No recoding is performed.".format(
                    expected_values.tolist(),
                    unexpected[:20].tolist(),
                )
            )

        return X, sample_ids, marker_names

    # -------------------------------------------------------------------------
    # Protocol table loading and validation
    # -------------------------------------------------------------------------

    @staticmethod
    def _read_protocol_csv(path: Path) -> pd.DataFrame:
        if not path.is_file():
            raise FileNotFoundError(
                "Required protocol file is missing: {0}".format(path.name)
            )
        frame = pd.read_csv(
            path,
            encoding="utf-8-sig",
            low_memory=False,
            dtype={"sample_id": "string"},
        )
        if frame.empty:
            raise ValueError("Protocol file is empty: {0}.".format(path.name))
        return frame

    @staticmethod
    def _validate_dataset_column(
        frame: pd.DataFrame,
        filename: str,
    ) -> None:
        if "dataset" not in frame.columns:
            raise ValueError(
                "{0} does not contain a dataset column.".format(filename)
            )
        values = set(frame["dataset"].astype(str).unique().tolist())
        if values != {project_config.DATASET_NAME}:
            raise ValueError(
                "{0} contains unexpected dataset label(s): {1}.".format(
                    filename, sorted(values)
                )
            )

    @staticmethod
    def _validate_sample_indices_and_ids(
        frame: pd.DataFrame,
        sample_ids: np.ndarray,
        filename: str,
    ) -> pd.DataFrame:
        required = {"sample_index", "sample_id"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(
                "{0} is missing required column(s): {1}.".format(
                    filename, sorted(missing)
                )
            )

        result = frame.copy()
        indices = _as_integer_array(
            result["sample_index"],
            "{0}.sample_index".format(filename),
        )

        if np.any(indices < 0) or np.any(indices >= len(sample_ids)):
            raise ValueError(
                "{0} contains sample indices outside the genotype matrix."
                .format(filename)
            )

        observed_ids = result["sample_id"].astype("string").str.strip().astype(str).to_numpy()
        expected_ids = sample_ids[indices]

        mismatch = observed_ids != expected_ids
        if bool(mismatch.any()):
            first = int(np.flatnonzero(mismatch)[0])
            raise RuntimeError(
                "{0}: sample_index/sample_id mismatch at row {1}; "
                "the protocol does not correspond to the current genotype order."
                .format(filename, first)
            )

        result["sample_index"] = indices
        result["sample_id"] = observed_ids
        return result

    def _validate_alignment_map(
        self,
        mapping: pd.DataFrame,
        sample_ids: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        required = {
            "dataset",
            "trait",
            "sample_index",
            "sample_id",
            "phenotype_row_index",
        }
        missing = required.difference(mapping.columns)
        if missing:
            raise ValueError(
                "Phenotype alignment map is missing columns: {0}.".format(
                    sorted(missing)
                )
            )

        self._validate_dataset_column(
            mapping,
            project_config.PHENOTYPE_ALIGNMENT_MAP_PATH.name,
        )

        expected_traits = set(project_config.TRAITS_TO_RUN)
        observed_traits = set(mapping["trait"].astype(str).unique().tolist())
        if observed_traits != expected_traits:
            raise ValueError(
                "Phenotype alignment map trait set differs from config.py. "
                "Expected {0}; found {1}.".format(
                    sorted(expected_traits), sorted(observed_traits)
                )
            )

        row_indices_by_trait: Dict[str, np.ndarray] = {}
        n_samples = len(sample_ids)

        for trait in project_config.TRAITS_TO_RUN:
            trait_map = mapping.loc[
                mapping["trait"].astype(str) == trait
            ].copy()

            if len(trait_map) != n_samples:
                raise ValueError(
                    "Trait {0}: alignment map has {1} rows; expected {2}."
                    .format(trait, len(trait_map), n_samples)
                )

            trait_map = self._validate_sample_indices_and_ids(
                trait_map,
                sample_ids,
                "phenotype_alignment_map[{0}]".format(trait),
            )

            if trait_map["sample_index"].duplicated().any():
                raise ValueError(
                    "Trait {0}: duplicate genotype sample indices in alignment map."
                    .format(trait)
                )

            trait_map = trait_map.sort_values(
                "sample_index"
            ).reset_index(drop=True)

            phenotype_rows = _as_integer_array(
                trait_map["phenotype_row_index"],
                "phenotype_row_index for {0}".format(trait),
            )

            if not np.array_equal(
                np.sort(phenotype_rows),
                np.arange(n_samples, dtype=np.int64),
            ):
                raise ValueError(
                    "Trait {0}: phenotype row indices must be a complete "
                    "one-to-one mapping of all source phenotype rows.".format(
                        trait
                    )
                )

            row_indices_by_trait[trait] = phenotype_rows

        return row_indices_by_trait

    def _validate_split_tables(
        self,
        outer: pd.DataFrame,
        inner: pd.DataFrame,
        sample_ids: np.ndarray,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Validate all 30 locked outer folds and their inner partitions."""
        outer_required = {
            "dataset", "repeat", "cv_split_seed", "fold",
            "sample_index", "sample_id", "split",
        }
        inner_required = {
            "dataset", "repeat", "cv_split_seed", "fold",
            "inner_split_seed", "sample_index", "sample_id",
            "outer_split", "inner_split",
        }

        for filename, frame, required in (
            ("outer_splits.csv", outer, outer_required),
            ("inner_splits.csv", inner, inner_required),
        ):
            missing = required.difference(frame.columns)
            if missing:
                raise ValueError(
                    "{0} is missing required columns: {1}.".format(
                        filename, sorted(missing)
                    )
                )
            self._validate_dataset_column(frame, filename)

        outer = self._validate_sample_indices_and_ids(
            outer, sample_ids, "outer_splits.csv"
        )
        inner = self._validate_sample_indices_and_ids(
            inner, sample_ids, "inner_splits.csv"
        )

        numeric_columns = (
            "repeat", "cv_split_seed", "fold", "sample_index"
        )
        for frame, filename in (
            (outer, "outer_splits.csv"),
            (inner, "inner_splits.csv"),
        ):
            for column in numeric_columns:
                frame[column] = _as_integer_array(
                    frame[column],
                    "{0}.{1}".format(filename, column),
                )

        inner["inner_split_seed"] = _as_integer_array(
            inner["inner_split_seed"],
            "inner_splits.csv.inner_split_seed",
        )

        outer_key = ["repeat", "cv_split_seed", "fold", "sample_index"]
        inner_key = ["repeat", "cv_split_seed", "fold", "sample_index"]

        if outer.duplicated(outer_key).any():
            raise ValueError(
                "outer_splits.csv contains duplicate sample assignments."
            )
        if inner.duplicated(inner_key).any():
            raise ValueError(
                "inner_splits.csv contains duplicate sample assignments."
            )

        expected_groups = [
            (repeat, int(seed), fold)
            for repeat, seed in enumerate(project_config.CV_SEEDS, start=1)
            for fold in range(1, project_config.N_FOLDS + 1)
        ]

        def group_keys(frame: pd.DataFrame) -> set:
            return set(
                tuple(int(value) for value in row)
                for row in frame[
                    ["repeat", "cv_split_seed", "fold"]
                ].drop_duplicates().to_numpy()
            )

        expected_group_set = set(expected_groups)
        if group_keys(outer) != expected_group_set:
            raise ValueError(
                "Outer split groups do not match the configured 3 x 10 protocol."
            )
        if group_keys(inner) != expected_group_set:
            raise ValueError(
                "Inner split groups do not match the outer protocol."
            )

        if set(outer["split"].astype(str).unique()) != {
            "outer_train", "outer_test"
        }:
            raise ValueError(
                "outer_splits.csv must contain exactly outer_train and outer_test."
            )

        if set(inner["outer_split"].astype(str).unique()) != {"outer_train"}:
            raise ValueError(
                "Inner split file contains assignments outside outer training."
            )
        if set(inner["inner_split"].astype(str).unique()) != {
            "inner_train", "inner_validation"
        }:
            raise ValueError(
                "inner_splits.csv must contain inner_train and inner_validation."
            )

        n_samples = len(sample_ids)
        all_indices = np.arange(n_samples, dtype=np.int64)

        for repeat, seed, fold in expected_groups:
            label = "repeat={0}, seed={1}, fold={2}".format(
                repeat, seed, fold
            )

            outer_fold = outer.loc[
                (outer["repeat"] == repeat)
                & (outer["cv_split_seed"] == seed)
                & (outer["fold"] == fold)
            ]
            inner_fold = inner.loc[
                (inner["repeat"] == repeat)
                & (inner["cv_split_seed"] == seed)
                & (inner["fold"] == fold)
            ]

            outer_train = outer_fold.loc[
                outer_fold["split"] == "outer_train", "sample_index"
            ].to_numpy(dtype=np.int64)
            outer_test = outer_fold.loc[
                outer_fold["split"] == "outer_test", "sample_index"
            ].to_numpy(dtype=np.int64)
            inner_train = inner_fold.loc[
                inner_fold["inner_split"] == "inner_train", "sample_index"
            ].to_numpy(dtype=np.int64)
            inner_validation = inner_fold.loc[
                inner_fold["inner_split"] == "inner_validation", "sample_index"
            ].to_numpy(dtype=np.int64)

            validate_fold_partition(
                n_samples=n_samples,
                outer_train_indices=outer_train,
                outer_test_indices=outer_test,
                inner_train_indices=inner_train,
                inner_validation_indices=inner_validation,
                expected_outer_train=project_config.EXPECTED_OUTER_TRAIN_N,
                expected_outer_test=project_config.EXPECTED_OUTER_TEST_N,
                expected_inner_train=project_config.EXPECTED_INNER_TRAIN_N,
                expected_inner_validation=(
                    project_config.EXPECTED_INNER_VALIDATION_N
                ),
                fold_label=label,
            )

            seed_values = set(
                inner_fold["inner_split_seed"].astype(int).tolist()
            )
            if len(seed_values) != 1 or next(iter(seed_values)) <= 0:
                raise ValueError(
                    "{0}: inner split seed must be one positive constant "
                    "within each fold.".format(label)
                )

        # Return canonical ordering for stable downstream access.
        outer = outer.sort_values(
            ["repeat", "cv_split_seed", "fold", "split", "sample_index"]
        ).reset_index(drop=True)
        inner = inner.sort_values(
            [
                "repeat", "cv_split_seed", "fold",
                "inner_split", "sample_index",
            ]
        ).reset_index(drop=True)

        return outer, inner

    # -------------------------------------------------------------------------
    # Public load/access API
    # -------------------------------------------------------------------------

    def load(self) -> "Wheat2000DataModule":
        """
        Validate and load the complete Wheat2000 dataset and locked protocol.

        This method must be called once before get_fold()/get_trait_arrays().
        """
        if self._loaded:
            return self

        # Checks source files, Script 02 audit reports, manifest, and source
        # genotype/phenotype fingerprints using config.py.
        project_config.validate_locked_protocol()

        # Additionally ensure that the exact split and alignment CSV files
        # have not been modified after Script 02 generated their fingerprints.
        self._validate_protocol_artifact_fingerprints()

        X, sample_ids, marker_names = self._load_genotype()

        outer = self._read_protocol_csv(project_config.OUTER_SPLIT_PATH)
        inner = self._read_protocol_csv(project_config.INNER_SPLIT_PATH)
        alignment = self._read_protocol_csv(
            project_config.PHENOTYPE_ALIGNMENT_MAP_PATH
        )

        row_indices_by_trait = self._validate_alignment_map(
            alignment,
            sample_ids,
        )
        outer, inner = self._validate_split_tables(
            outer,
            inner,
            sample_ids,
        )

        phenotypes: Dict[str, np.ndarray] = {}
        for trait in project_config.TRAITS_TO_RUN:
            trait_config = project_config.TRAIT_CONFIGS[trait]
            phenotype_path = (
                self.phenotype_dir / trait_config["file"]
            )
            target_column = trait_config["column"]

            header = pd.read_csv(phenotype_path, nrows=0)
            if target_column not in header.columns:
                raise ValueError(
                    "Trait {0}: target column '{1}' is absent from {2}."
                    .format(trait, target_column, phenotype_path.name)
                )

            # Read only the target column. Alignment is controlled exclusively
            # by phenotype_alignment_map.csv, not by incidental CSV row order.
            phenotype_frame = pd.read_csv(
                phenotype_path,
                usecols=[target_column],
                low_memory=False,
            )
            y = align_phenotype_values(
                raw_target_values=phenotype_frame[target_column],
                phenotype_row_indices=row_indices_by_trait[trait],
                trait=trait,
                expected_n_samples=project_config.EXPECTED_N_SAMPLES,
            )
            phenotypes[trait] = y

        self.X = X
        self.sample_ids = sample_ids
        self.marker_names = marker_names
        self.phenotypes = phenotypes
        self.outer_splits = outer
        self.inner_splits = inner
        self.phenotype_alignment_map = alignment
        self._loaded = True

        return self

    def _require_loaded(self) -> None:
        if not self._loaded:
            raise RuntimeError(
                "Data have not been loaded. Call Wheat2000DataModule().load() first."
            )

    def get_trait_arrays(
        self,
        trait: str,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return X, source-prepared y and canonical sample IDs for one trait."""
        self._require_loaded()

        trait = str(trait).upper()
        if trait not in self.phenotypes:
            raise KeyError(
                "Unknown trait {0}. Available traits: {1}.".format(
                    trait, list(self.phenotypes.keys())
                )
            )

        return (
            self.X.copy(),
            self.phenotypes[trait].copy(),
            self.sample_ids.copy(),
        )

    def get_fold(
        self,
        trait: str,
        repeat: int,
        cv_split_seed: int,
        fold: int,
    ) -> FoldData:
        """
        Return one complete nested-CV fold for the requested trait.

        All indices are read from Script 02 output files. No split is generated
        or changed here.
        """
        self._require_loaded()

        trait = str(trait).upper()
        if trait not in self.phenotypes:
            raise KeyError(
                "Unknown trait {0}. Available traits: {1}.".format(
                    trait, list(self.phenotypes.keys())
                )
            )

        repeat = int(repeat)
        cv_split_seed = int(cv_split_seed)
        fold = int(fold)

        outer_fold = self.outer_splits.loc[
            (self.outer_splits["repeat"] == repeat)
            & (self.outer_splits["cv_split_seed"] == cv_split_seed)
            & (self.outer_splits["fold"] == fold)
        ]
        inner_fold = self.inner_splits.loc[
            (self.inner_splits["repeat"] == repeat)
            & (self.inner_splits["cv_split_seed"] == cv_split_seed)
            & (self.inner_splits["fold"] == fold)
        ]

        if outer_fold.empty or inner_fold.empty:
            raise KeyError(
                "Requested fold is not present in the locked protocol: "
                "repeat={0}, seed={1}, fold={2}.".format(
                    repeat, cv_split_seed, fold
                )
            )

        outer_train = np.sort(
            outer_fold.loc[
                outer_fold["split"] == "outer_train", "sample_index"
            ].to_numpy(dtype=np.int64)
        )
        outer_test = np.sort(
            outer_fold.loc[
                outer_fold["split"] == "outer_test", "sample_index"
            ].to_numpy(dtype=np.int64)
        )
        inner_train = np.sort(
            inner_fold.loc[
                inner_fold["inner_split"] == "inner_train", "sample_index"
            ].to_numpy(dtype=np.int64)
        )
        inner_validation = np.sort(
            inner_fold.loc[
                inner_fold["inner_split"] == "inner_validation",
                "sample_index",
            ].to_numpy(dtype=np.int64)
        )

        validate_fold_partition(
            n_samples=len(self.sample_ids),
            outer_train_indices=outer_train,
            outer_test_indices=outer_test,
            inner_train_indices=inner_train,
            inner_validation_indices=inner_validation,
            expected_outer_train=project_config.EXPECTED_OUTER_TRAIN_N,
            expected_outer_test=project_config.EXPECTED_OUTER_TEST_N,
            expected_inner_train=project_config.EXPECTED_INNER_TRAIN_N,
            expected_inner_validation=(
                project_config.EXPECTED_INNER_VALIDATION_N
            ),
            fold_label="requested fold",
        )

        X = self.X
        y = self.phenotypes[trait]
        ids = self.sample_ids

        return FoldData(
            trait=trait,
            repeat=repeat,
            cv_split_seed=cv_split_seed,
            fold=fold,
            outer_train_indices=outer_train.copy(),
            outer_test_indices=outer_test.copy(),
            inner_train_indices=inner_train.copy(),
            inner_validation_indices=inner_validation.copy(),
            X_inner_train=X[inner_train].copy(),
            y_inner_train=y[inner_train].copy(),
            X_inner_validation=X[inner_validation].copy(),
            y_inner_validation=y[inner_validation].copy(),
            X_outer_train=X[outer_train].copy(),
            y_outer_train=y[outer_train].copy(),
            X_outer_test=X[outer_test].copy(),
            y_outer_test=y[outer_test].copy(),
            inner_train_sample_ids=ids[inner_train].copy(),
            inner_validation_sample_ids=ids[inner_validation].copy(),
            outer_train_sample_ids=ids[outer_train].copy(),
            outer_test_sample_ids=ids[outer_test].copy(),
        )

    def iter_folds(
        self,
        traits: Optional[Sequence[str]] = None,
    ) -> Iterator[FoldData]:
        """Iterate over the locked 30 folds for one or more traits."""
        self._require_loaded()

        selected_traits = (
            list(project_config.TRAITS_TO_RUN)
            if traits is None
            else [str(trait).upper() for trait in traits]
        )

        for trait in selected_traits:
            for repeat, seed in enumerate(project_config.CV_SEEDS, start=1):
                for fold in range(1, project_config.N_FOLDS + 1):
                    yield self.get_fold(
                        trait=trait,
                        repeat=repeat,
                        cv_split_seed=int(seed),
                        fold=fold,
                    )

    def summary(self) -> Dict[str, object]:
        """Return a compact description of the loaded data and protocol."""
        self._require_loaded()

        return {
            "dataset": project_config.DATASET_NAME,
            "n_samples": int(self.X.shape[0]),
            "n_markers": int(self.X.shape[1]),
            "traits": list(self.phenotypes.keys()),
            "n_outer_folds_per_trait": int(
                project_config.N_OUTER_EVALUATIONS_PER_TRAIT
            ),
            "outer_cv_seeds": list(project_config.CV_SEEDS),
            "outer_train_n": int(project_config.EXPECTED_OUTER_TRAIN_N),
            "outer_test_n": int(project_config.EXPECTED_OUTER_TEST_N),
            "inner_train_n": int(project_config.EXPECTED_INNER_TRAIN_N),
            "inner_validation_n": int(
                project_config.EXPECTED_INNER_VALIDATION_N
            ),
            "genotype_dtype": str(self.X.dtype),
            "phenotype_dtype": {
                trait: str(values.dtype)
                for trait, values in self.phenotypes.items()
            },
            "additional_preprocessing": False,
            "splits_regenerated": False,
        }


# =============================================================================
# 4. COMMAND-LINE VALIDATION
# =============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate and load Wheat2000 data using the locked Script 02 "
            "cross-validation protocol. No preprocessing or split generation."
        )
    )
    parser.add_argument(
        "--trait",
        choices=list(project_config.TRAITS_TO_RUN),
        default=None,
        help="Optionally print the dimensions for one trait's first fold.",
    )
    args = parser.parse_args()

    data = Wheat2000DataModule().load()
    summary = data.summary()

    print("=" * 78)
    print("DVAGraph-GP | Wheat2000 Data Loading Report")
    print("=" * 78)
    print(json.dumps(summary, indent=2))
    print("-" * 78)

    if args.trait:
        fold_data = data.get_fold(
            trait=args.trait,
            repeat=1,
            cv_split_seed=project_config.CV_SEEDS[0],
            fold=1,
        )
        print("Example fold: {0}, repeat=1, seed={1}, fold=1".format(
            args.trait, project_config.CV_SEEDS[0]
        ))
        print("X_inner_train:", fold_data.X_inner_train.shape)
        print("y_inner_train:", fold_data.y_inner_train.shape)
        print("X_inner_validation:", fold_data.X_inner_validation.shape)
        print("y_inner_validation:", fold_data.y_inner_validation.shape)
        print("X_outer_train:", fold_data.X_outer_train.shape)
        print("X_outer_test:", fold_data.X_outer_test.shape)

    print("-" * 78)
    print("SUCCESS: source data and locked protocol loaded and validated.")
    print("No imputation, scaling, normalization, standardization or split generation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main)


__all__ = [
    "FoldData",
    "Wheat2000DataModule",
    "normalize_sample_ids",
    "align_phenotype_values",
    "validate_fold_partition",
]
