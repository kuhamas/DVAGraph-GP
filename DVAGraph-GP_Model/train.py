from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import platform
import random
import threading
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Import config before torch: config.py sets CUBLAS_WORKSPACE_CONFIG.
import config as project_config

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data import FoldData, Wheat2000DataModule
from models.model import (
    DVAGraphGP,
    count_trainable_parameters,
    dvagraph_loss,
)


# =============================================================================
# 1. REPRODUCIBILITY AND DEVICE HELPERS
# =============================================================================

def seed_everything(seed: int) -> None:
    """Set Python, NumPy and PyTorch random seeds for a reproducible run."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if project_config.DETERMINISTIC_TORCH:
        torch.use_deterministic_algorithms(True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve auto/cpu/cuda device selection and apply configured CPU threads."""
    requested = str(requested).lower()

    if requested == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    elif requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested, but torch.cuda.is_available() is False."
            )
        device = torch.device("cuda")
    elif requested == "cpu":
        device = torch.device("cpu")
    else:
        raise ValueError("Device must be one of: auto, cpu, cuda.")

    if device.type == "cpu":
        torch.set_num_threads(
            int(project_config.CPU_NUM_THREADS_IF_NO_CUDA)
        )

    return device


def synchronize(device: torch.device) -> None:
    """Synchronize CUDA work before wall-clock measurements."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def derived_fold_seeds(cv_split_seed: int, fold: int) -> Tuple[int, int]:
    """Return the locked inner-selection and outer-refit seeds."""
    selection_seed = (
        int(cv_split_seed) * project_config.CV_SEED_MULTIPLIER
        + int(fold) * project_config.FOLD_INDEX_MULTIPLIER
        + project_config.SELECTION_SEED_OFFSET
    )
    refit_seed = (
        int(cv_split_seed) * project_config.CV_SEED_MULTIPLIER
        + int(fold) * project_config.FOLD_INDEX_MULTIPLIER
        + project_config.REFIT_SEED_OFFSET
    )
    return int(selection_seed), int(refit_seed)


# =============================================================================
# 2. DATA LOADER AND TRAINING PRIMITIVES
# =============================================================================

def make_loader(
    X: np.ndarray,
    y: np.ndarray,
    shuffle: bool,
    seed: int,
    device: torch.device,
) -> DataLoader:
    """Build a deterministic DataLoader without preprocessing the arrays."""
    X_array = np.ascontiguousarray(X, dtype=np.float32)
    y_array = np.ascontiguousarray(y, dtype=np.float32)

    if X_array.ndim != 2:
        raise ValueError("X must be a two-dimensional matrix.")
    if y_array.ndim == 1:
        y_array = y_array.reshape(-1, 1)
    if y_array.ndim != 2 or y_array.shape[1] != 1:
        raise ValueError("y must have shape [n_samples] or [n_samples, 1].")
    if X_array.shape[0] != y_array.shape[0]:
        raise ValueError("X and y contain different numbers of observations.")
    if X_array.shape[0] == 0:
        raise ValueError("Cannot create a DataLoader for an empty partition.")
    if not np.isfinite(X_array).all() or not np.isfinite(y_array).all():
        raise ValueError("X or y contains non-finite values.")

    generator = torch.Generator()
    generator.manual_seed(int(seed))

    dataset = TensorDataset(
        torch.from_numpy(X_array),
        torch.from_numpy(y_array),
    )

    return DataLoader(
        dataset,
        batch_size=int(project_config.BATCH_SIZE),
        shuffle=bool(shuffle),
        num_workers=int(project_config.NUM_WORKERS),
        pin_memory=(
            bool(project_config.PIN_MEMORY_IF_CUDA)
            and device.type == "cuda"
        ),
        drop_last=False,
        generator=generator,
    )


def train_one_epoch(
    model: DVAGraphGP,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Dict[str, float]:
    """
    Run one stochastic training epoch using sampled Z and the composite loss.

    The model's training-mode forward pass constructs a fresh graph from the
    sampled latent representation of each current mini-batch.
    """
    model.train()

    tracked = {
        "total_loss": 0.0,
        "prediction_loss": 0.0,
        "reconstruction_loss": 0.0,
        "kl_loss": 0.0,
    }
    n_observations = 0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(
            device,
            dtype=torch.float32,
            non_blocking=(device.type == "cuda"),
        )
        y_batch = y_batch.to(
            device,
            dtype=torch.float32,
            non_blocking=(device.type == "cuda"),
        )

        optimizer.zero_grad(set_to_none=True)

        output = model(x_batch)
        loss, components = dvagraph_loss(
            output,
            y_batch,
            project_config.MODEL_CONFIG,
        )

        if not bool(torch.isfinite(loss).item()):
            raise FloatingPointError(
                "Non-finite composite training loss encountered."
            )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=float(project_config.GRAD_CLIP_NORM),
            norm_type=2.0,
        )
        optimizer.step()

        batch_n = int(x_batch.shape[0])
        n_observations += batch_n

        for key in tracked:
            tracked[key] += float(components[key].detach().item()) * batch_n

    if n_observations == 0:
        raise RuntimeError("Training DataLoader produced no observations.")

    return {
        key: value / n_observations
        for key, value in tracked.items()
    }


@torch.no_grad()
def predict_array(
    model: DVAGraphGP,
    X: np.ndarray,
    device: torch.device,
    batch_size: Optional[int] = None,
) -> np.ndarray:
    """Generate deterministic predictions using an already frozen graph."""
    if not model.has_frozen_graph:
        raise RuntimeError(
            "Prediction requires a graph frozen from the relevant training "
            "partition. Validation/test samples must never build the graph."
        )

    if batch_size is None:
        batch_size = int(project_config.BATCH_SIZE)

    model.eval()
    predictions: List[np.ndarray] = []

    for start in range(0, len(X), int(batch_size)):
        x_batch = torch.as_tensor(
            np.ascontiguousarray(X[start:start + int(batch_size)]),
            dtype=torch.float32,
            device=device,
        )
        output = model(x_batch)
        prediction = output["prediction"].detach().cpu().numpy().reshape(-1)
        predictions.append(prediction)

    if not predictions:
        raise ValueError("Cannot predict an empty input array.")

    return np.concatenate(predictions).astype(np.float32, copy=False)


def validation_mae(
    model: DVAGraphGP,
    X_inner_train: np.ndarray,
    X_inner_validation: np.ndarray,
    y_inner_validation: np.ndarray,
    device: torch.device,
) -> Tuple[float, float]:
    """
    Evaluate validation MAE after freezing a graph from inner-training data.

    Returns:
        (MAE on the source-prepared phenotype scale, graph-reference-build time)
    """
    synchronize(device)
    graph_start = time.perf_counter()

    model.freeze_graph_from_training_data(
        X_inner_train,
        batch_size=256,
    )
    synchronize(device)
    graph_build_seconds = time.perf_counter() - graph_start

    validation_predictions = predict_array(
        model,
        X_inner_validation,
        device,
    )
    observed = np.asarray(
        y_inner_validation,
        dtype=np.float64,
    ).reshape(-1)
    predicted = np.asarray(
        validation_predictions,
        dtype=np.float64,
    ).reshape(-1)

    if observed.shape != predicted.shape:
        raise RuntimeError("Validation target and prediction shapes differ.")

    mae = float(np.mean(np.abs(observed - predicted)))
    if not math.isfinite(mae):
        raise FloatingPointError("Inner-validation MAE is non-finite.")

    return mae, float(graph_build_seconds)


# =============================================================================
# 3. INNER-VALIDATION EPOCH SELECTION
# =============================================================================

def select_epoch_on_inner_validation(
    model: DVAGraphGP,
    fold_data: FoldData,
    seed: int,
    device: torch.device,
    max_epochs: Optional[int] = None,
) -> Tuple[int, float, int, pd.DataFrame, float, float]:
    """
    Select the epoch using only inner-training and inner-validation samples.

    Selection criterion:
        minimum original-scale inner-validation MAE.

    The earliest epoch is retained when a later epoch does not improve MAE by
    at least EARLY_STOPPING_MIN_DELTA. The selected epoch count, rather than
    the selection model's weights, is transferred to the fresh outer refit.
    """
    if max_epochs is None:
        max_epochs = int(project_config.MAX_EPOCHS)
    if int(max_epochs) < 1:
        raise ValueError("max_epochs must be at least 1.")

    seed_everything(seed)

    loader = make_loader(
        fold_data.X_inner_train,
        fold_data.y_inner_train,
        shuffle=project_config.SHUFFLE_INNER_TRAIN,
        seed=seed,
        device=device,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(project_config.LEARNING_RATE),
        weight_decay=float(project_config.WEIGHT_DECAY),
    )

    best_validation_mae = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    total_graph_build_seconds = 0.0
    history_rows: List[Dict[str, object]] = []

    synchronize(device)
    selection_start = time.perf_counter()

    for epoch in range(1, int(max_epochs) + 1):
        synchronize(device)
        epoch_start = time.perf_counter()

        train_metrics = train_one_epoch(
            model=model,
            loader=loader,
            optimizer=optimizer,
            device=device,
        )

        val_mae, graph_build_seconds = validation_mae(
            model=model,
            X_inner_train=fold_data.X_inner_train,
            X_inner_validation=fold_data.X_inner_validation,
            y_inner_validation=fold_data.y_inner_validation,
            device=device,
        )
        total_graph_build_seconds += graph_build_seconds

        improved = (
            val_mae
            < best_validation_mae
            - float(project_config.EARLY_STOPPING_MIN_DELTA)
        )

        if improved:
            best_validation_mae = float(val_mae)
            best_epoch = int(epoch)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        synchronize(device)
        epoch_seconds = time.perf_counter() - epoch_start

        history_rows.append(
            {
                "epoch": int(epoch),
                "train_total_loss": train_metrics["total_loss"],
                "train_prediction_loss": train_metrics["prediction_loss"],
                "train_reconstruction_loss": train_metrics[
                    "reconstruction_loss"
                ],
                "train_kl_loss": train_metrics["kl_loss"],
                "inner_validation_mae": float(val_mae),
                "improved_best_mae": bool(improved),
                "epochs_without_improvement": int(
                    epochs_without_improvement
                ),
                "reference_graph_build_seconds": float(graph_build_seconds),
                "epoch_seconds": float(epoch_seconds),
                "selection_seed": int(seed),
            }
        )

        if (
            epoch >= int(project_config.MIN_EPOCHS_BEFORE_STOPPING)
            and epochs_without_improvement
            >= int(project_config.EARLY_STOPPING_PATIENCE)
        ):
            break

    synchronize(device)
    selection_seconds = time.perf_counter() - selection_start

    if best_epoch < 1 or not math.isfinite(best_validation_mae):
        raise RuntimeError(
            "Inner-validation epoch selection did not produce a valid epoch."
        )

    history = pd.DataFrame(history_rows)

    return (
        int(best_epoch),
        float(best_validation_mae),
        int(len(history_rows)),
        history,
        float(selection_seconds),
        float(total_graph_build_seconds),
    )


# =============================================================================
# 4. FRESH OUTER-TRAINING REFIT
# =============================================================================

def refit_on_outer_training(
    model: DVAGraphGP,
    fold_data: FoldData,
    selected_epoch: int,
    seed: int,
    device: torch.device,
) -> Tuple[pd.DataFrame, float]:
    """
    Train a fresh model on all outer-training samples for selected_epoch epochs.

    No outer-test labels or predictions are used for optimization or model
    selection. The model is freshly initialized using the locked refit seed.
    """
    if int(selected_epoch) < 1:
        raise ValueError("selected_epoch must be at least 1.")

    seed_everything(seed)

    loader = make_loader(
        fold_data.X_outer_train,
        fold_data.y_outer_train,
        shuffle=project_config.SHUFFLE_OUTER_TRAIN,
        seed=seed,
        device=device,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(project_config.LEARNING_RATE),
        weight_decay=float(project_config.WEIGHT_DECAY),
    )

    history_rows: List[Dict[str, object]] = []

    synchronize(device)
    refit_start = time.perf_counter()

    for epoch in range(1, int(selected_epoch) + 1):
        synchronize(device)
        epoch_start = time.perf_counter()

        train_metrics = train_one_epoch(
            model=model,
            loader=loader,
            optimizer=optimizer,
            device=device,
        )

        synchronize(device)
        epoch_seconds = time.perf_counter() - epoch_start

        history_rows.append(
            {
                "epoch": int(epoch),
                "train_total_loss": train_metrics["total_loss"],
                "train_prediction_loss": train_metrics["prediction_loss"],
                "train_reconstruction_loss": train_metrics[
                    "reconstruction_loss"
                ],
                "train_kl_loss": train_metrics["kl_loss"],
                "epoch_seconds": float(epoch_seconds),
                "refit_seed": int(seed),
            }
        )

    synchronize(device)
    refit_seconds = time.perf_counter() - refit_start

    return pd.DataFrame(history_rows), float(refit_seconds)


# =============================================================================
# 5. MODEL COMPLEXITY AND RESOURCE PROFILING
# =============================================================================

def count_inference_active_parameters(model: DVAGraphGP) -> int:
    """
    Count parameters used by deterministic prediction.

    The VAE decoder is excluded because model.eval() skips reconstruction.
    The posterior log-variance head is also excluded because inference uses mu.
    """
    excluded_modules = (
        model.vae.decoder_fc1,
        model.vae.decoder_fc2,
        model.vae.decoder_fc3,
        model.vae.fc_logvar,
    )
    excluded_ids = {
        id(parameter)
        for module in excluded_modules
        for parameter in module.parameters()
    }

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in excluded_ids
    )


def estimate_prediction_flops_per_sample() -> Dict[str, object]:
    """
    Estimate deterministic prediction-path FLOPs for batch size one.

    Convention:
        one multiply-add = two FLOPs.

    Included:
        input projection, three Conv1D branches, 1x1 fusion convolution,
        posterior-mean head, two Chebyshev matrix multiplications,
        graph projection, regression fusion and output layer.

    Excluded according to config.py:
        decoder, reconstruction/KL, graph construction and data transfer.
    Elementwise activation, LayerNorm, max-pooling and elementwise graph
    arithmetic are also excluded from this MAC-based estimate. The counting
    convention is stored with the result to prevent false precision.
    """
    cfg = project_config.MODEL_CONFIG
    input_dim = int(cfg.input_dim)
    projection_dim = int(cfg.initial_projection_dim)
    pooled_length = int(cfg.pooled_length)
    branch_channels = int(cfg.branch_channels)
    fusion_channels = int(cfg.fusion_channels)
    latent_dim = int(cfg.latent_dim)
    n_branches = len(cfg.dilation_rates)

    multiplier = int(project_config.MAC_TO_FLOP_MULTIPLIER)

    components = {
        "input_projection": (
            multiplier * input_dim * projection_dim
        ),
        "dilated_conv_branches": sum(
            multiplier
            * 1
            * branch_channels
            * int(kernel_size)
            * pooled_length
            for kernel_size in cfg.branch_kernel_sizes
        ),
        "fusion_1x1_convolution": (
            multiplier
            * n_branches
            * branch_channels
            * fusion_channels
            * pooled_length
        ),
        "posterior_mean_head": (
            multiplier
            * fusion_channels
            * pooled_length
            * latent_dim
        ),
        "chebyshev_graph_propagation": (
            multiplier * 2 * latent_dim * latent_dim
        ),
        "graph_linear_projection": (
            multiplier * latent_dim * latent_dim
        ),
        "regression_fusion": (
            multiplier
            * int(cfg.regression_input_dim)
            * int(cfg.regression_fusion_dim)
        ),
        "regression_output": (
            multiplier
            * int(cfg.regression_fusion_dim)
            * 1
        ),
    }

    total_flops = int(sum(components.values()))

    return {
        "flops_per_sample": total_flops,
        "gflops_per_sample": float(total_flops / 1e9),
        "mac_to_flop_multiplier": multiplier,
        "counting_convention": (
            "MAC-based analytical estimate; one multiply-add = two FLOPs"
        ),
        "included_components": list(components.keys()),
        "excluded_components": [
            "decoder",
            "reconstruction_loss",
            "KL_loss",
            "adaptive_graph_construction",
            "data_loading_and_transfer",
            "elementwise_activations",
            "LayerNorm",
            "max_pooling",
            "elementwise_graph_arithmetic",
        ],
        "component_flops": components,
    }


class PeakRSSMonitor:
    """Sample the current process RSS to estimate peak system-RAM use."""

    def __init__(self, interval_seconds: float) -> None:
        try:
            import psutil
        except ImportError as exc:
            raise RuntimeError(
                "psutil is required for the configured peak-RAM benchmark. "
                "Install it with: pip install psutil"
            ) from exc

        self._psutil = psutil
        self._process = psutil.Process(os.getpid())
        self._interval = float(interval_seconds)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.peak_rss_bytes = int(self._process.memory_info().rss)

    def _sample(self) -> None:
        try:
            rss = int(self._process.memory_info().rss)
            self.peak_rss_bytes = max(self.peak_rss_bytes, rss)
        except self._psutil.Error:
            pass

    def _run(self) -> None:
        while not self._stop_event.wait(self._interval):
            self._sample()

    def start(self) -> None:
        self._sample()
        self._thread = threading.Thread(
            target=self._run,
            name="dvagraph-rss-monitor",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> float:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()
        self._sample()
        return float(self.peak_rss_bytes / (1024 ** 3))


def reset_gpu_peak_memory(device: torch.device) -> None:
    if device.type == "cuda":
        synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def read_gpu_peak_memory(device: torch.device) -> Dict[str, Optional[float]]:
    """Return peak allocated and reserved CUDA memory in GiB."""
    if device.type != "cuda":
        return {
            "peak_gpu_allocated_gb": None,
            "peak_gpu_reserved_gb": None,
        }

    synchronize(device)
    return {
        "peak_gpu_allocated_gb": float(
            torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        ),
        "peak_gpu_reserved_gb": float(
            torch.cuda.max_memory_reserved(device) / (1024 ** 3)
        ),
    }


def benchmark_batch1_inference(
    model: DVAGraphGP,
    reference_sample: np.ndarray,
    device: torch.device,
) -> Dict[str, float]:
    """
    Measure model-only and end-to-end batch-1 latency after graph freezing.

    Model-only latency uses a tensor already resident on the target device.
    End-to-end latency includes NumPy-to-device conversion and prediction
    transfer back to CPU. Both are measured after warm-up.
    """
    model.eval()
    sample_np = np.ascontiguousarray(
        reference_sample.reshape(1, -1),
        dtype=np.float32,
    )
    sample_device = torch.as_tensor(
        sample_np,
        dtype=torch.float32,
        device=device,
    )

    warmups = int(project_config.BATCH1_WARMUP_REPETITIONS)
    model_repetitions = int(
        project_config.BATCH1_MODEL_FORWARD_REPETITIONS
    )
    end_to_end_repetitions = int(
        project_config.BATCH1_END_TO_END_REPETITIONS
    )

    with torch.no_grad():
        for _ in range(warmups):
            _ = model(sample_device)
        synchronize(device)

        model_times_ms: List[float] = []
        for _ in range(model_repetitions):
            synchronize(device)
            start = time.perf_counter()
            output = model(sample_device)
            synchronize(device)
            elapsed = time.perf_counter() - start
            _ = output["prediction"]
            model_times_ms.append(elapsed * 1000.0)

        end_to_end_times_ms: List[float] = []
        for _ in range(end_to_end_repetitions):
            synchronize(device)
            start = time.perf_counter()
            current = torch.as_tensor(
                sample_np,
                dtype=torch.float32,
                device=device,
            )
            output = model(current)
            _ = output["prediction"].detach().cpu().numpy()
            synchronize(device)
            elapsed = time.perf_counter() - start
            end_to_end_times_ms.append(elapsed * 1000.0)

    return {
        "model_forward_batch1_mean_ms_per_sample": float(
            np.mean(model_times_ms)
        ),
        "model_forward_batch1_median_ms_per_sample": float(
            np.median(model_times_ms)
        ),
        "model_forward_batch1_p95_ms_per_sample": float(
            np.percentile(model_times_ms, 95)
        ),
        "end_to_end_batch1_mean_ms_per_sample": float(
            np.mean(end_to_end_times_ms)
        ),
        "end_to_end_batch1_median_ms_per_sample": float(
            np.median(end_to_end_times_ms)
        ),
        "end_to_end_batch1_p95_ms_per_sample": float(
            np.percentile(end_to_end_times_ms, 95)
        ),
        "model_forward_repetitions": int(model_repetitions),
        "end_to_end_repetitions": int(end_to_end_repetitions),
        "warmup_repetitions": int(warmups),
    }


# =============================================================================
# 6. OUTPUT, LOGGING AND HARDWARE METADATA
# =============================================================================

def write_json(path: Path, payload: Dict[str, object]) -> None:
    """Write JSON atomically to avoid a partially written manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)
        handle.write("\n")
    temporary_path.replace(path)


def append_csv(path: Path, row: Dict[str, object]) -> None:
    """Append one record atomically while preserving the existing row history."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new_frame = pd.DataFrame([row])

    if path.exists():
        existing = pd.read_csv(path, encoding="utf-8-sig")
        frame = pd.concat([existing, new_frame], ignore_index=True)
    else:
        frame = new_frame

    temporary_path = path.with_suffix(path.suffix + ".tmp")
    try:
        frame.to_csv(
            temporary_path,
            index=False,
            encoding="utf-8-sig",
        )
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def make_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("dvagraph_train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(
        log_path,
        mode="a",
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)
    return logger


def hardware_metadata(device: torch.device) -> Dict[str, object]:
    """Capture hardware/software context for reproducible resource reporting."""
    metadata: Dict[str, object] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "pytorch_version": torch.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "cpu_logical_count": os.cpu_count(),
    }

    try:
        import psutil
        memory = psutil.virtual_memory()
        metadata["system_ram_total_gb"] = float(
            memory.total / (1024 ** 3)
        )
        metadata["cpu_physical_count"] = psutil.cpu_count(logical=False)
    except ImportError:
        metadata["system_ram_total_gb"] = None
        metadata["cpu_physical_count"] = None

    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        metadata["gpu_name"] = properties.name
        metadata["gpu_total_memory_gb"] = float(
            properties.total_memory / (1024 ** 3)
        )
    else:
        metadata["gpu_name"] = None
        metadata["gpu_total_memory_gb"] = None

    return metadata


def prepare_output_directories(output_root: Path) -> Dict[str, Path]:
    """Create configured output folders without silently overwriting results."""
    if output_root.exists() and any(output_root.iterdir()):
        if not project_config.OVERWRITE_EXISTING:
            raise FileExistsError(
                "The output directory already contains files: {0}. "
                "To protect previous results, this run will not overwrite them. "
                "Set a new DVAGRAPH_GP_RESULTS_ROOT or change RUN_NAME."
                .format(output_root)
            )

    output_root.mkdir(parents=True, exist_ok=True)
    directories: Dict[str, Path] = {}

    for name in project_config.RESULTS_SUBDIRECTORIES:
        path = output_root / name
        path.mkdir(parents=True, exist_ok=True)
        directories[name] = path

    return directories


def model_parameter_report(model: DVAGraphGP) -> Dict[str, object]:
    """Calculate actual parameter counts from the instantiated architecture."""
    total_parameters = int(count_trainable_parameters(model))
    inference_parameters = int(count_inference_active_parameters(model))
    reference_millions = float(
        project_config.PUBLISHED_WHEAT_PARAMETER_COUNT_MILLIONS
    )
    actual_millions = total_parameters / 1e6
    difference_millions = actual_millions - reference_millions
    difference_percent = (
        100.0 * difference_millions / reference_millions
        if reference_millions
        else None
    )

    return {
        "total_trainable_parameters": total_parameters,
        "inference_active_parameters": inference_parameters,
        "total_trainable_parameters_millions": actual_millions,
        "reference_manuscript_parameters_millions": reference_millions,
        "difference_from_reference_millions": difference_millions,
        "difference_from_reference_percent": difference_percent,
        "parameter_count_reconciliation_required": bool(
            project_config.PARAMETER_COUNT_RECONCILIATION_REQUIRED
        ),
    }


# =============================================================================
# 7. ONE OUTER FOLD
# =============================================================================

def run_one_outer_fold(
    data: Wheat2000DataModule,
    trait: str,
    repeat: int,
    cv_split_seed: int,
    fold: int,
    device: torch.device,
    directories: Dict[str, Path],
    logger: logging.Logger,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Run inner selection, fresh outer refit, and outer-test prediction export."""
    fold_wall_start = time.perf_counter()
    selection_seed, refit_seed = derived_fold_seeds(cv_split_seed, fold)

    rss_monitor = PeakRSSMonitor(
        project_config.RSS_MONITOR_INTERVAL_SECONDS
    )
    rss_monitor.start()
    try:

        if device.type == "cuda":
            reset_gpu_peak_memory(device)

        fold_data = data.get_fold(
            trait=trait,
            repeat=repeat,
            cv_split_seed=cv_split_seed,
            fold=fold,
        )

        # --------------------- Inner-training model selection ------------------
        seed_everything(selection_seed)
        selection_model = DVAGraphGP().to(device)
        parameter_report = model_parameter_report(selection_model)
        flops_report = estimate_prediction_flops_per_sample()

        if (
            project_config.PARAMETER_COUNT_RECONCILIATION_REQUIRED
            and abs(
                parameter_report["difference_from_reference_millions"]
            ) > 0.01
        ):
            logger.warning(
                "Parameter-count reconciliation required: instantiated model "
                "has %.6f M trainable parameters, whereas config.py records "
                "%.6f M in the manuscript reference. The measured count will "
                "be reported; it will not be overwritten.",
                parameter_report["total_trainable_parameters_millions"],
                parameter_report["reference_manuscript_parameters_millions"],
            )

        logger.info(
            "START | trait=%s repeat=%d seed=%d fold=%d | selection_seed=%d "
            "refit_seed=%d | device=%s",
            trait, repeat, cv_split_seed, fold,
            selection_seed, refit_seed, device,
        )

        (
            selected_epoch,
            best_inner_validation_mae,
            selection_stop_epoch,
            selection_history,
            inner_selection_seconds,
            inner_graph_build_seconds,
        ) = select_epoch_on_inner_validation(
            model=selection_model,
            fold_data=fold_data,
            seed=selection_seed,
            device=device,
        )

        selection_history_path = (
            directories["training_history"]
            / "selection_{0}_r{1}_s{2}_f{3}.csv".format(
                trait, repeat, cv_split_seed, fold
            )
        )
        selection_history.to_csv(
            selection_history_path,
            index=False,
            encoding="utf-8-sig",
        )

        del selection_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # -------------------------- Fresh outer refit ---------------------------
        seed_everything(refit_seed)
        refit_model = DVAGraphGP().to(device)

        refit_history, outer_refit_training_seconds = (
            refit_on_outer_training(
                model=refit_model,
                fold_data=fold_data,
                selected_epoch=selected_epoch,
                seed=refit_seed,
                device=device,
            )
        )

        refit_history_path = (
            directories["training_history"]
            / "refit_{0}_r{1}_s{2}_f{3}.csv".format(
                trait, repeat, cv_split_seed, fold
            )
        )
        refit_history.to_csv(
            refit_history_path,
            index=False,
            encoding="utf-8-sig",
        )

        # Build the deterministic outer graph from complete outer-training data.
        # The outer-test set is not passed to this operation.
        synchronize(device)
        outer_graph_start = time.perf_counter()
        refit_model.freeze_graph_from_training_data(
            fold_data.X_outer_train,
            batch_size=256,
        )
        synchronize(device)
        outer_graph_build_seconds = time.perf_counter() - outer_graph_start

        refit_model.eval()

        # Capture training-phase peak GPU memory before inference profiling.
        training_gpu_memory = read_gpu_peak_memory(device)

        # -------------------- Outer-test inference profiling -------------------
        inference_latency = benchmark_batch1_inference(
            model=refit_model,
            reference_sample=fold_data.X_outer_train[0],
            device=device,
        )

        if device.type == "cuda":
            reset_gpu_peak_memory(device)

        # Generate predictions only after all model-development decisions.
        # No predictive performance metric is calculated in train.py.
        outer_test_predictions = predict_array(
            model=refit_model,
            X=fold_data.X_outer_test,
            device=device,
            batch_size=int(project_config.BATCH_SIZE),
        )

        inference_gpu_memory = read_gpu_peak_memory(device)

        prediction_frame = pd.DataFrame(
            {
                "dataset": project_config.DATASET_NAME,
                "trait": trait,
                "repeat": int(repeat),
                "cv_split_seed": int(cv_split_seed),
                "fold": int(fold),
                "sample_index": fold_data.outer_test_indices.astype(np.int64),
                "sample_id": fold_data.outer_test_sample_ids.astype(str),
                "y_true": np.asarray(
                    fold_data.y_outer_test
                ).reshape(-1).astype(np.float32),
                "y_pred": outer_test_predictions.astype(np.float32),
                "selected_epoch": int(selected_epoch),
                "selection_seed": int(selection_seed),
                "refit_seed": int(refit_seed),
            }
        )

        prediction_path = (
            directories["predictions"]
            / "outer_test_{0}_r{1}_s{2}_f{3}.csv".format(
                trait, repeat, cv_split_seed, fold
            )
        )
        prediction_frame.to_csv(
            prediction_path,
            index=False,
            encoding="utf-8-sig",
        )

        # ----------------------------- Fold records ----------------------------
        total_training_seconds = (
            inner_selection_seconds
            + outer_refit_training_seconds
            + outer_graph_build_seconds
        )

        outer_fold_wall_seconds = time.perf_counter() - fold_wall_start
        peak_process_rss_gb = rss_monitor.stop()

        training_gpu_allocated = training_gpu_memory[
            "peak_gpu_allocated_gb"
        ]
        inference_gpu_allocated = inference_gpu_memory[
            "peak_gpu_allocated_gb"
        ]
        training_gpu_reserved = training_gpu_memory[
            "peak_gpu_reserved_gb"
        ]
        inference_gpu_reserved = inference_gpu_memory[
            "peak_gpu_reserved_gb"
        ]

        allocated_candidates = [
            value for value in (
                training_gpu_allocated,
                inference_gpu_allocated,
            ) if value is not None
        ]
        reserved_candidates = [
            value for value in (
                training_gpu_reserved,
                inference_gpu_reserved,
            ) if value is not None
        ]

        resource_record: Dict[str, object] = {
            "dataset": project_config.DATASET_NAME,
            "method": project_config.METHOD_NAME,
            "trait": trait,
            "repeat": int(repeat),
            "cv_split_seed": int(cv_split_seed),
            "fold": int(fold),
            "selection_seed": int(selection_seed),
            "refit_seed": int(refit_seed),
            "selected_epoch": int(selected_epoch),
            "selection_stop_epoch": int(selection_stop_epoch),
            "best_inner_validation_mae": float(best_inner_validation_mae),
            **parameter_report,
            "flops_per_sample": flops_report["flops_per_sample"],
            "gflops_per_sample": flops_report["gflops_per_sample"],
            "flops_counting_convention": flops_report[
                "counting_convention"
            ],
            "flops_component_breakdown_json": json.dumps(
                flops_report["component_flops"],
                sort_keys=True,
            ),
            "flops_excluded_components_json": json.dumps(
                flops_report["excluded_components"],
            ),
            "inner_selection_training_time_seconds": float(
                inner_selection_seconds
            ),
            "outer_refit_training_time_seconds": float(
                outer_refit_training_seconds
            ),
            "inner_reference_graph_build_time_seconds": float(
                inner_graph_build_seconds
            ),
            "outer_reference_graph_build_time_seconds": float(
                outer_graph_build_seconds
            ),
            "total_training_time_per_outer_fold_seconds": float(
                total_training_seconds
            ),
            "outer_fold_wall_time_seconds": float(
                outer_fold_wall_seconds
            ),
            **inference_latency,
            "peak_gpu_allocated_training_gb": training_gpu_allocated,
            "peak_gpu_reserved_training_gb": training_gpu_reserved,
            "peak_gpu_allocated_inference_gb": inference_gpu_allocated,
            "peak_gpu_reserved_inference_gb": inference_gpu_reserved,
            "peak_gpu_allocated_fold_gb": (
                max(allocated_candidates) if allocated_candidates else None
            ),
            "peak_gpu_reserved_fold_gb": (
                max(reserved_candidates) if reserved_candidates else None
            ),
            "peak_process_rss_gb": float(peak_process_rss_gb),
            "device": str(device),
            "outer_test_prediction_file": prediction_path.name,
            "outer_test_metrics_calculated_in_train_py": False,
        }

        fold_record: Dict[str, object] = {
            "dataset": project_config.DATASET_NAME,
            "method": project_config.METHOD_NAME,
            "trait": trait,
            "repeat": int(repeat),
            "cv_split_seed": int(cv_split_seed),
            "fold": int(fold),
            "n_inner_train": int(len(fold_data.inner_train_indices)),
            "n_inner_validation": int(
                len(fold_data.inner_validation_indices)
            ),
            "n_outer_train": int(len(fold_data.outer_train_indices)),
            "n_outer_test": int(len(fold_data.outer_test_indices)),
            "selection_seed": int(selection_seed),
            "refit_seed": int(refit_seed),
            "selected_epoch": int(selected_epoch),
            "selection_stop_epoch": int(selection_stop_epoch),
            "best_inner_validation_mae": float(best_inner_validation_mae),
            "selection_history_file": selection_history_path.name,
            "refit_history_file": refit_history_path.name,
            "outer_test_prediction_file": prediction_path.name,
            "predictive_test_metrics_deferred_to_evaluate_py": True,
            "status": "completed",
        }

        append_csv(
            directories["computational_efficiency"] / "fold_resources.csv",
            resource_record,
        )
        append_csv(
            directories["fold_records"] / "fold_training_records.csv",
            fold_record,
        )

        del refit_model
        del fold_data
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        logger.info(
            "DONE | trait=%s repeat=%d seed=%d fold=%d | best_epoch=%d "
            "val_MAE=%.6f | training=%.2fs | latency=%.4fms/sample | "
            "peak_RSS=%.3fGB",
            trait, repeat, cv_split_seed, fold,
            selected_epoch, best_inner_validation_mae,
            total_training_seconds,
            inference_latency["model_forward_batch1_mean_ms_per_sample"],
            peak_process_rss_gb,
        )

        return fold_record, resource_record

    finally:
        rss_monitor.stop()


# =============================================================================
# 8. RUN MANIFEST AND MAIN
# =============================================================================

def build_run_manifest(
    device: torch.device,
    data_summary: Dict[str, object],
    selected_traits: Sequence[str],
    planned_folds: int,
) -> Dict[str, object]:
    """Create a reproducibility manifest before any model training begins."""
    return {
        "project": "DVAGraph-GP",
        "dataset": project_config.DATASET_NAME,
        "method": project_config.METHOD_NAME,
        "run_name": project_config.RUN_NAME,
        "protocol_version": project_config.PROTOCOL_VERSION,
        "benchmark_schema_version": project_config.BENCHMARK_SCHEMA_VERSION,
        "status": "running",
        "created_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "data_summary": data_summary,
        "traits_requested": list(selected_traits),
        "planned_outer_folds": int(planned_folds),
        "completed_outer_folds": 0,
        "outer_cv_seeds": list(project_config.CV_SEEDS),
        "outer_repetitions": int(project_config.N_REPEATS),
        "outer_folds_per_repetition": int(project_config.N_FOLDS),
        "inner_validation_fraction": float(
            project_config.INNER_VALIDATION_FRACTION
        ),
        "optimizer": project_config.OPTIMIZER_NAME,
        "learning_rate": float(project_config.LEARNING_RATE),
        "weight_decay": float(project_config.WEIGHT_DECAY),
        "batch_size": int(project_config.BATCH_SIZE),
        "maximum_epochs": int(project_config.MAX_EPOCHS),
        "gradient_clip_norm": float(project_config.GRAD_CLIP_NORM),
        "lambda_prediction": float(project_config.LAMBDA_PRED),
        "lambda_reconstruction": float(project_config.LAMBDA_RECON),
        "lambda_kl": float(project_config.LAMBDA_KL),
        "early_stopping_metric": project_config.EARLY_STOPPING_METRIC,
        "early_stopping_patience": int(
            project_config.EARLY_STOPPING_PATIENCE
        ),
        "minimum_epochs_before_stopping": int(
            project_config.MIN_EPOCHS_BEFORE_STOPPING
        ),
        "early_stopping_min_delta": float(
            project_config.EARLY_STOPPING_MIN_DELTA
        ),
        "epoch_selection_tie_break": (
            project_config.EPOCH_SELECTION_TIE_BREAK
        ),
        "outer_refit": (
            "fresh initialization on complete outer-training partition "
            "for the selected inner-validation epoch count"
        ),
        "selection_seed_rule": (
            "cv_split_seed * 10000 + fold * 101 + 17"
        ),
        "refit_seed_rule": (
            "cv_split_seed * 10000 + fold * 101 + 37"
        ),
        "predictive_metrics": {
            "names": ["PCC", "R2", "MSE", "MAE"],
            "calculated_in_train_py": False,
            "calculated_in": "evaluate.py",
            "aggregation": "mean and standard deviation across 30 outer-test folds per trait",
        },
        "computational_measurements": [
            "trainable parameter count",
            "inference-active parameter count",
            "analytical forward-pass FLOPs per sample",
            "inner-selection training time",
            "outer-refit training time",
            "training time per outer fold",
            "batch-1 model-forward inference latency",
            "batch-1 end-to-end inference latency",
            "peak GPU allocated/reserved memory during training and inference",
            "peak process RSS as system-RAM consumption",
        ],
        "hardware": hardware_metadata(device),
        "data_preprocessing": "none; source-prepared inputs used as supplied",
        "splits_regenerated": False,
        "training_graph_source": project_config.GRAPH_TRAINING_LATENT_SOURCE,
        "validation_graph_reference_source": (
            project_config.GRAPH_VALIDATION_REFERENCE_SOURCE
        ),
        "outer_test_graph_reference_source": (
            project_config.GRAPH_OUTER_TEST_REFERENCE_SOURCE
        ),
        "validation_or_test_samples_used_to_build_graph": (
            project_config.GRAPH_USE_VALIDATION_OR_TEST_SAMPLES_TO_BUILD_GRAPH
        ),
        "outer_test_used_for_model_selection": False,
        "outer_test_metrics_calculated_in_train_py": False,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train DVAGraph-GP with locked Wheat2000 nested cross-validation, "
            "fresh outer-training refits and saved outer-test predictions."
        )
    )
    parser.add_argument(
        "--traits",
        nargs="+",
        choices=list(project_config.TRAITS_TO_RUN),
        default=list(project_config.TRAITS_TO_RUN),
        help="Traits to run. Default: all six Wheat2000 traits.",
    )
    parser.add_argument(
        "--max-folds",
        type=int,
        default=None,
        help=(
            "Optional cap on total outer folds, useful only for pipeline "
            "testing. Do not use a limited run as the final benchmark."
        ),
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default=project_config.DEVICE_PREFERENCE,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_config.OUTPUT_ROOT,
        help="Optional output directory override.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate/load data and protocol, then exit without training.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.max_folds is not None and int(args.max_folds) < 1:
        raise ValueError("--max-folds must be a positive integer.")

    selected_traits = [str(trait).upper() for trait in args.traits]
    if len(set(selected_traits)) != len(selected_traits):
        raise ValueError("The --traits list contains duplicate trait names.")

    device = resolve_device(args.device)

    if project_config.REQUIRE_PSUTIL_FOR_FINAL_BENCHMARK:
        try:
            import psutil  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "The final resource benchmark requires psutil. "
                "Install it using: pip install psutil"
            ) from exc

    print("=" * 84)
    print("DVAGraph-GP | Step 05 — Training and outer-test prediction export")
    print("=" * 84)
    print("Device:", device)
    print("Traits:", ", ".join(selected_traits))
    print("Outer protocol: 3 repetitions x 10 folds")
    print("Outer seeds:", project_config.CV_SEEDS)
    print("Epoch selection: minimum inner-validation MAE")
    print("Outer-test predictive metrics: deferred to evaluate.py")
    print("-" * 84)

    # This call validates the original source-data hashes, protocol manifest,
    # all audits, phenotype alignment, and locked split fingerprints.
    data = Wheat2000DataModule().load()
    data_summary = data.summary()

    print(json.dumps(data_summary, indent=2))
    if args.dry_run:
        print("DRY RUN PASS: data and locked protocol are valid. No model trained.")
        return 0

    planned_folds = (
        len(selected_traits)
        * project_config.N_REPEATS
        * project_config.N_FOLDS
    )
    if args.max_folds is not None:
        planned_folds = min(planned_folds, int(args.max_folds))

    output_root = Path(args.output_dir).expanduser().resolve()
    directories = prepare_output_directories(output_root)
    logger = make_logger(directories["logs"] / "train.log")

    manifest = build_run_manifest(
        device=device,
        data_summary=data_summary,
        selected_traits=selected_traits,
        planned_folds=planned_folds,
    )
    manifest["output_root_name"] = output_root.name
    manifest_path = output_root / "run_manifest.json"
    write_json(manifest_path, manifest)

    completed = 0
    failed = False

    try:
        for trait in selected_traits:
            for repeat, cv_seed in enumerate(
                project_config.CV_SEEDS,
                start=1,
            ):
                for fold in range(1, project_config.N_FOLDS + 1):
                    if (
                        args.max_folds is not None
                        and completed >= int(args.max_folds)
                    ):
                        break

                    run_one_outer_fold(
                        data=data,
                        trait=trait,
                        repeat=repeat,
                        cv_split_seed=int(cv_seed),
                        fold=fold,
                        device=device,
                        directories=directories,
                        logger=logger,
                    )

                    completed += 1
                    manifest["completed_outer_folds"] = int(completed)
                    write_json(manifest_path, manifest)

                if (
                    args.max_folds is not None
                    and completed >= int(args.max_folds)
                ):
                    break

        manifest["status"] = (
            "completed"
            if completed == planned_folds
            else "completed_partial_run"
        )
        manifest["completed_at_local"] = time.strftime(
            "%Y-%m-%dT%H:%M:%S%z"
        )
        manifest["completed_outer_folds"] = int(completed)
        write_json(manifest_path, manifest)

    except Exception as exc:
        failed = True
        manifest["status"] = "failed"
        manifest["failed_after_completed_outer_folds"] = int(completed)
        manifest["error_type"] = type(exc).__name__
        manifest["error_message"] = str(exc)
        write_json(manifest_path, manifest)
        logger.exception("Training stopped after %d completed folds.", completed)
        raise

    finally:
        del data
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not failed:
        logger.info(
            "RUN FINISHED | status=%s | completed folds=%d",
            manifest["status"],
            completed,
        )

    print("-" * 84)
    print("Training status:", manifest["status"])
    print("Completed outer folds:", completed)
    print("Saved outer-test predictions:", directories["predictions"])
    print("Saved computational measurements:",
          directories["computational_efficiency"] / "fold_resources.csv")
    print("Final predictive metrics will be calculated by evaluate.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "seed_everything",
    "resolve_device",
    "derived_fold_seeds",
    "make_loader",
    "train_one_epoch",
    "predict_array",
    "validation_mae",
    "select_epoch_on_inner_validation",
    "refit_on_outer_training",
    "count_inference_active_parameters",
    "estimate_prediction_flops_per_sample",
    "PeakRSSMonitor",
    "benchmark_batch1_inference",
    "model_parameter_report",
]
