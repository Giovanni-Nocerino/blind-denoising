"""Leakage-audited synthetic-to-SIDD evaluation helpers.

Router fitting uses only the frozen synthetic calibration split and noisy SIDD
pixels; SIDD ground truth enters only after model choices have been frozen.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Mapping, Sequence
import json

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial.distance import cdist
from skimage.metrics import structural_similarity

import compatibility_knn as CK
import fpcore as F
import paper_evaluation as PE
from fingerprint import NoiseFingerprint


@dataclass
class SIDDData:
    noisy: np.ndarray
    gt: np.ndarray
    metadata: pd.DataFrame
    source: str
    paper_valid: bool


def _sample_id_hash(sample_ids: Sequence[str]) -> str:
    payload = "\n".join(map(str, sample_ids)).encode("utf-8")
    return sha256(payload).hexdigest()[:12]


def _parse_small_scene(name: str) -> dict:
    parts = name.split("_")
    if len(parts) != 7:
        raise ValueError(f"Unexpected SIDD scene name: {name!r}")
    return {
        "instance": parts[0],
        "base_scene": parts[1],
        "camera": parts[2],
        "iso": int(parts[3]),
        "shutter": int(parts[4]),
        "illum_temp": int(parts[5]),
        "brightness": parts[6],
    }


def _paired_small_paths(scene_dir: Path) -> tuple[Path, Path]:
    noisy = sorted(scene_dir.glob("NOISY_SRGB_*.PNG"))
    gt = sorted(scene_dir.glob("GT_SRGB_*.PNG"))
    if len(noisy) != 1 or len(gt) != 1:
        raise FileNotFoundError(f"Expected one noisy/GT sRGB pair in {scene_dir}")
    return noisy[0], gt[0]


def load_sidd_small(
    root: Path,
    patch_size: int = 256,
    patches_per_instance: int = 2,
    seed: int = 20260826,
    max_items: int | None = None,
) -> SIDDData:
    """Deterministically sample paired patches from SIDD Small training images."""
    root = Path(root)
    scene_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    if not scene_dirs:
        raise FileNotFoundError(f"No SIDD Small scene directories found under {root}")
    rng = np.random.default_rng(seed)
    noisy_patches, gt_patches, rows = [], [], []
    for scene_dir in scene_dirs:
        if max_items is not None and len(rows) >= int(max_items):
            break
        noisy_path, gt_path = _paired_small_paths(scene_dir)
        with Image.open(noisy_path) as image:
            noisy = np.asarray(image.convert("RGB"), dtype=np.uint8)
        with Image.open(gt_path) as image:
            gt = np.asarray(image.convert("RGB"), dtype=np.uint8)
        if noisy.shape != gt.shape:
            raise ValueError(f"Shape mismatch in {scene_dir.name}: {noisy.shape} vs {gt.shape}")
        h, w = noisy.shape[:2]
        if min(h, w) < patch_size:
            raise ValueError(f"Image {scene_dir.name} is smaller than patch size {patch_size}")
        meta = _parse_small_scene(scene_dir.name)
        for patch_index in range(patches_per_instance):
            if max_items is not None and len(rows) >= int(max_items):
                break
            top = int(rng.integers(0, h - patch_size + 1))
            left = int(rng.integers(0, w - patch_size + 1))
            noisy_patches.append(noisy[top:top + patch_size, left:left + patch_size])
            gt_patches.append(gt[top:top + patch_size, left:left + patch_size])
            rows.append({
                "sample_id": f"{scene_dir.name}_p{patch_index:02d}_y{top}_x{left}",
                "source_index": len(rows),
                "patch_index": patch_index,
                "top": top,
                "left": left,
                **meta,
            })
    return SIDDData(
        noisy=np.stack(noisy_patches),
        gt=np.stack(gt_patches),
        metadata=pd.DataFrame(rows),
        source="SIDD Small sRGB training split (exploratory only)",
        paper_valid=False,
    )


def _load_mat_array(path: Path, key: str) -> np.ndarray:
    try:
        from scipy.io import loadmat
        payload = loadmat(path)
        if key not in payload:
            candidates = [k for k in payload if not k.startswith("__")]
            raise KeyError(f"{key!r} not found in {path}; found {candidates}")
        return np.asarray(payload[key])
    except NotImplementedError:
        import h5py
        with h5py.File(path, "r") as handle:
            if key not in handle:
                raise KeyError(f"{key!r} not found in {path}")
            return np.asarray(handle[key]).transpose(tuple(range(handle[key].ndim - 1, -1, -1)))


def _normalize_validation_blocks(array: np.ndarray) -> np.ndarray:
    """Normalize common SIDD MATLAB layouts to N x H x W x RGB."""
    array = np.asarray(array)
    if array.ndim == 5 and array.shape[-1] == 3:
        array = array.reshape(-1, *array.shape[-3:])
    elif array.ndim == 4 and array.shape[-1] == 3:
        pass
    elif array.ndim >= 4 and 3 in array.shape:
        channel_axis = list(array.shape).index(3)
        array = np.moveaxis(array, channel_axis, -1)
        array = array.reshape(-1, *array.shape[-3:])
    else:
        raise ValueError(f"Unsupported SIDD block shape: {array.shape}")
    if array.dtype != np.uint8:
        scale = 255.0 if float(np.nanmax(array)) <= 1.5 else 1.0
        array = np.clip(np.rint(array * scale), 0, 255).astype(np.uint8)
    return array


def load_sidd_validation(root: Path, max_items: int | None = None) -> SIDDData:
    """Load the paired held-out SIDD sRGB validation blocks."""
    root = Path(root)
    noisy_path = root / "ValidationNoisyBlocksSrgb.mat"
    gt_path = root / "ValidationGtBlocksSrgb.mat"
    noisy = _normalize_validation_blocks(
        _load_mat_array(noisy_path, "ValidationNoisyBlocksSrgb"))
    gt = _normalize_validation_blocks(
        _load_mat_array(gt_path, "ValidationGtBlocksSrgb"))
    if noisy.shape != gt.shape:
        raise ValueError(f"SIDD validation shape mismatch: {noisy.shape} vs {gt.shape}")
    if max_items is not None:
        noisy, gt = noisy[:max_items], gt[:max_items]
    n = len(noisy)
    blocks_per_image = 32 if n % 32 == 0 else 1
    rows = pd.DataFrame({
        "sample_id": [f"validation_{i // blocks_per_image:03d}_block_{i % blocks_per_image:02d}" for i in range(n)],
        "source_index": np.arange(n),
        "base_scene": [f"validation_{i // blocks_per_image:03d}" for i in range(n)],
        "instance": [f"validation_{i // blocks_per_image:03d}" for i in range(n)],
        "camera": "unknown",
        "iso": np.nan,
        "shutter": np.nan,
        "illum_temp": np.nan,
        "brightness": "unknown",
        "patch_index": np.arange(n) % blocks_per_image,
        "top": np.nan,
        "left": np.nan,
    })
    return SIDDData(
        noisy=noisy,
        gt=gt,
        metadata=rows,
        source="SIDD paired sRGB validation blocks",
        paper_valid=True,
    )


def load_sidd(
    validation_root: Path,
    small_root: Path,
    mode: str = "auto",
    patch_size: int = 256,
    patches_per_instance: int = 2,
    seed: int = 20260826,
    max_items: int | None = None,
) -> SIDDData:
    mode = str(mode).lower()
    validation_files = [
        Path(validation_root) / "ValidationNoisyBlocksSrgb.mat",
        Path(validation_root) / "ValidationGtBlocksSrgb.mat",
    ]
    validation_available = all(path.exists() for path in validation_files)
    if mode == "validation" and not validation_available:
        raise FileNotFoundError(
            "SIDD validation files are missing; place ValidationNoisyBlocksSrgb.mat "
            f"and ValidationGtBlocksSrgb.mat under {validation_root}")
    if mode in ("auto", "validation") and validation_available:
        return load_sidd_validation(validation_root, max_items=max_items)
    if mode not in ("auto", "small"):
        raise ValueError("mode must be 'auto', 'validation', or 'small'")
    return load_sidd_small(
        small_root, patch_size=patch_size,
        patches_per_instance=patches_per_instance,
        seed=seed, max_items=max_items)


def compute_x13(noisy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract exactly the X35/X13 implementation used by the synthetic benchmark."""
    extractor = NoiseFingerprint(residual_mode="fourphase")
    x35 = np.stack([
        np.nan_to_num(extractor.compute([image]), nan=0.0, posinf=0.0, neginf=0.0)
        for image in noisy
    ])
    return x35, F.descriptor13(x35)


def image_metrics(gt: np.ndarray, output: np.ndarray) -> tuple[float, float]:
    gt = np.asarray(gt, dtype=np.float64)
    output = np.clip(np.asarray(output, dtype=np.float64), 0, 255)
    mse = float(np.mean((gt - output) ** 2))
    psnr = 100.0 if mse < 1e-12 else 10.0 * np.log10(255.0 ** 2 / mse)
    ssim = structural_similarity(gt, output, channel_axis=-1, data_range=255.0)
    return psnr, float(ssim)


def _model_cache_path(cache_dir: Path, model: str, sample_ids: Sequence[str]) -> Path:
    safe = model.replace("/", "_").replace("+", "_plus_")
    return Path(cache_dir) / f"metrics_{safe}_{_sample_id_hash(sample_ids)}.npz"


def _evaluate_classical_model(fn, noisy: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    psnr, ssim = np.empty(len(noisy)), np.empty(len(noisy))
    for i, (query, target) in enumerate(zip(noisy, gt)):
        output = np.stack([fn(query[..., channel]) for channel in range(3)], axis=-1)
        psnr[i], ssim[i] = image_metrics(target, output)
    return psnr, ssim


def _evaluate_neural_model(model, sigma, scale, noisy, gt, device, batch_size):
    import torch
    psnr, ssim = np.empty(len(noisy)), np.empty(len(noisy))
    for start in range(0, len(noisy), batch_size):
        end = min(start + batch_size, len(noisy))
        tensor = torch.as_tensor(
            noisy[start:end] / 255.0, dtype=torch.float32,
            device=device).permute(0, 3, 1, 2)
        with torch.inference_mode():
            output = model(tensor, sigma / scale) if sigma is not None else model(tensor)
        output = np.clip(output.permute(0, 2, 3, 1).detach().cpu().numpy() * 255.0, 0, 255)
        for j in range(end - start):
            psnr[start + j], ssim[start + j] = image_metrics(gt[start + j], output[j])
        del tensor, output
    return psnr, ssim


def evaluate_denoisers(
    sidd: SIDDData,
    model_names: Sequence[str],
    cache_dir: Path,
    device: str = "auto",
    batch_size: int = 1,
    overwrite: bool = False,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Evaluate active models with one resumable metric cache per model."""
    import run_all
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    sample_ids = sidd.metadata.sample_id.astype(str).tolist()
    model_names = list(model_names)
    psnr = np.full((len(sidd.noisy), len(model_names)), np.nan)
    ssim = np.full_like(psnr, np.nan)
    records = []
    missing_classical = [name for name in model_names if not name.startswith(("M_", "S_"))
                         and (overwrite or not _model_cache_path(cache_dir, name, sample_ids).exists())]
    missing_neural = [name for name in model_names if name.startswith(("M_", "S_"))
                      and (overwrite or not _model_cache_path(cache_dir, name, sample_ids).exists())]
    classical_zoo = F.build_zoo(fast=True) if missing_classical else {}
    neural_zoo = {}
    if missing_neural:
        import torch
        if device == "auto":
            device = ("mps" if torch.backends.mps.is_available()
                      else "cuda" if torch.cuda.is_available() else "cpu")
        neural_zoo = run_all.build_neural(device)
        absent = sorted(set(missing_neural) - set(neural_zoo))
        if absent:
            raise RuntimeError(f"Could not load required neural denoisers: {absent}")
    for column, name in enumerate(model_names):
        path = _model_cache_path(cache_dir, name, sample_ids)
        cached = path.exists() and not overwrite
        if cached:
            payload = np.load(path, allow_pickle=False)
            values_psnr = payload["psnr"]
            values_ssim = payload["ssim"]
        elif name in classical_zoo:
            print(f"  SIDD classical {name:<22s}", flush=True)
            values_psnr, values_ssim = _evaluate_classical_model(
                classical_zoo[name], sidd.noisy, sidd.gt)
            np.savez_compressed(path, psnr=values_psnr, ssim=values_ssim)
        elif name in neural_zoo:
            print(f"  SIDD neural   {name:<22s} device={device}", flush=True)
            model, sigma, scale = neural_zoo[name]
            values_psnr, values_ssim = _evaluate_neural_model(
                model, sigma, scale, sidd.noisy, sidd.gt, device, batch_size)
            np.savez_compressed(path, psnr=values_psnr, ssim=values_ssim)
        else:
            raise KeyError(f"Model {name!r} is unavailable")
        if len(values_psnr) != len(sidd.noisy):
            raise ValueError(f"Stale cache for {name}: {len(values_psnr)} rows")
        psnr[:, column], ssim[:, column] = values_psnr, values_ssim
        records.append({
            "model": name,
            "cached": cached,
            "mean_PSNR": float(np.mean(values_psnr)),
            "mean_SSIM": float(np.mean(values_ssim)),
        })
    if not np.isfinite(psnr).all() or not np.isfinite(ssim).all():
        raise ValueError("Non-finite SIDD denoiser metrics")
    return psnr, ssim, pd.DataFrame(records)


def _hard_deployment_choices(data: PE.StudyData, x_query: np.ndarray,
                             candidate_cols: Sequence[int]):
    cols = np.asarray(candidate_cols)
    calibration = data.X[:, data.lib]
    flat = calibration.reshape(-1, calibration.shape[-1])
    mean, std = flat.mean(0), flat.std(0)
    std[std == 0] = 1.0
    references = ((calibration - mean) / std).transpose(1, 0, 2, 3).reshape(-1, data.X.shape[-1])
    reference_condition = np.repeat(np.arange(len(data.lib)), data.X.shape[0] * data.X.shape[2])
    query = (np.asarray(x_query, float) - mean) / std
    nearest = cdist(query, references, metric="sqeuclidean").argmin(axis=1)
    nearest_local_condition = reference_condition[nearest]
    performance = data.P[:, data.lib][..., cols].mean(axis=(0, 2))
    best_for_condition = performance.argmax(axis=1)
    return best_for_condition[nearest_local_condition], nearest_local_condition


def fit_and_route_sidd(
    data: PE.StudyData,
    x_sidd: np.ndarray,
    embedding: str = "calibration14+strict93",
    seed: int = 20260826,
    pca_dim: int = 8,
    inner_splits: int = 3,
    safety_z: float = 1.0,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Freeze choices using synthetic calibration and noisy SIDD fingerprints only."""
    domains = np.arange(data.P.shape[0])
    decision_frames, diagnostics, tuning_frames = [], [], []
    for group_index, (toolbox, cols) in enumerate(data.groups.items()):
        cols = np.asarray(cols)
        group_seed = seed + 1009 * group_index
        baseline_local, calibration_means = PE.calibration_best(
            data.P, domains, data.lib, cols)
        hard_local, nearest_local_condition = _hard_deployment_choices(data, x_sidd, cols)
        params, tuning = PE.tune_product_parameters(
            data.P, data.X, data.E93, domains, data.lib, cols, embedding,
            pca_dim=pca_dim, n_splits=inner_splits, seed=group_seed)
        oof = PE.inner_oof_predictions(
            data.P, data.X, data.E93, domains, data.lib, cols,
            embedding, params, pca_dim=pca_dim,
            n_splits=inner_splits, seed=group_seed)
        threshold, threshold_table = PE.select_safe_threshold(
            oof, safety_z=safety_z)
        denoiser_embedding = PE.make_embedding(
            data.P, data.E93, domains, data.lib, embedding)[cols]
        x_fit, y_fit = PE._cell_data(data.P, data.X, domains, data.lib, cols)
        scorer = CK.ProductKNN(pca_dim=pca_dim).fit(
            x_fit, denoiser_embedding, y_fit)
        predicted = scorer.predict(x_sidd, denoiser_embedding, *params)
        alternative_local = predicted.argmax(axis=1)
        predicted_advantage = (
            predicted[np.arange(len(predicted)), alternative_local]
            - predicted[:, baseline_local])
        switch = ((predicted_advantage > threshold)
                  & (alternative_local != baseline_local))
        selected_local = np.where(switch, alternative_local, baseline_local)
        frame = pd.DataFrame({
            "toolbox": toolbox,
            "sample_row": np.arange(len(x_sidd)),
            "fixed_global_idx": cols[baseline_local],
            "hard_global_idx": cols[hard_local],
            "product_knn_global_idx": cols[alternative_local],
            "selective_global_idx": cols[selected_local],
            "fixed_model": data.model_names[cols[baseline_local]],
            "hard_model": [data.model_names[cols[i]] for i in hard_local],
            "product_knn_model": [data.model_names[cols[i]] for i in alternative_local],
            "selective_model": [data.model_names[cols[i]] for i in selected_local],
            "nearest_calibration_condition": [
                data.condition_names[data.lib[i]] for i in nearest_local_condition],
            "predicted_advantage": predicted_advantage,
            "switch": switch,
            "threshold": threshold,
        })
        decision_frames.append(frame)
        diagnostics.append({
            "toolbox": toolbox,
            "embedding": embedding,
            "fixed_model": data.model_names[cols[baseline_local]],
            "k_noise": params[0],
            "k_model": params[1],
            "weighting": params[2],
            "threshold": threshold,
            "synthetic_calibration_fixed_PSNR": calibration_means[baseline_local],
            "SIDD_switch_coverage_%": 100.0 * float(switch.mean()),
        })
        tuning = tuning.copy()
        tuning["toolbox"] = toolbox
        tuning["selected"] = (
            (tuning.k_noise == params[0])
            & (tuning.k_model == params[1])
            & (tuning.weighting == params[2]))
        threshold_table = threshold_table.copy()
        threshold_table["toolbox"] = toolbox
        threshold_table["table_kind"] = "threshold"
        tuning["table_kind"] = "product_knn"
        tuning_frames.extend([tuning, threshold_table])
        if verbose:
            tau = "abstain" if np.isinf(threshold) else f"{threshold:.3f}"
            print(f"  {toolbox:<24s} fixed={data.model_names[cols[baseline_local]]:<20s} "
                  f"k={params[:2]} w={params[2]:<8s} tau={tau}", flush=True)
    return (
        pd.concat(decision_frames, ignore_index=True),
        pd.DataFrame(diagnostics),
        pd.concat(tuning_frames, ignore_index=True, sort=False),
    )


def score_frozen_decisions(
    data: PE.StudyData,
    sidd: SIDDData,
    decisions: pd.DataFrame,
    psnr: np.ndarray,
    ssim: np.ndarray,
) -> pd.DataFrame:
    """Reveal ground truth only here, after all decisions have been frozen."""
    noisy_metrics = np.array([
        image_metrics(target, query)
        for target, query in zip(sidd.gt, sidd.noisy)
    ])
    frames = []
    metadata = sidd.metadata.reset_index(drop=True)
    for toolbox, frame in decisions.groupby("toolbox", sort=False):
        frame = frame.sort_values("sample_row").reset_index(drop=True)
        cols = np.asarray(data.groups[toolbox])
        local_psnr, local_ssim = psnr[:, cols], ssim[:, cols]
        oracle_local = local_psnr.argmax(axis=1)
        hindsight_local = int(local_psnr.mean(axis=0).argmax())
        output = pd.concat([metadata, frame], axis=1)
        output["noisy_PSNR"] = noisy_metrics[:, 0]
        output["noisy_SSIM"] = noisy_metrics[:, 1]
        for metric_name, matrix in (("PSNR", psnr), ("SSIM", ssim)):
            output[f"fixed_{metric_name}"] = matrix[
                np.arange(len(matrix)), frame.fixed_global_idx]
            output[f"hard_{metric_name}"] = matrix[
                np.arange(len(matrix)), frame.hard_global_idx]
            output[f"product_knn_{metric_name}"] = matrix[
                np.arange(len(matrix)), frame.product_knn_global_idx]
            output[f"selective_{metric_name}"] = matrix[
                np.arange(len(matrix)), frame.selective_global_idx]
            output[f"oracle_{metric_name}"] = (
                local_ssim if metric_name == "SSIM" else local_psnr
            )[np.arange(len(matrix)), oracle_local]
            output[f"hindsight_fixed_{metric_name}"] = (
                local_ssim if metric_name == "SSIM" else local_psnr
            )[:, hindsight_local]
        output["oracle_global_idx"] = cols[oracle_local]
        output["oracle_model"] = [data.model_names[cols[i]] for i in oracle_local]
        output["hindsight_fixed_global_idx"] = cols[hindsight_local]
        output["hindsight_fixed_model"] = data.model_names[cols[hindsight_local]]
        frames.append(output)
    return pd.concat(frames, ignore_index=True)


def _cluster_bootstrap(delta: np.ndarray, clusters: np.ndarray,
                       n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    unique = np.unique(clusters)
    grouped = [np.asarray(delta)[clusters == cluster] for cluster in unique]
    values = np.empty(n_boot)
    for b in range(n_boot):
        sampled_clusters = rng.integers(0, len(grouped), len(grouped))
        pieces = []
        for cluster_index in sampled_clusters:
            group = grouped[cluster_index]
            pieces.append(group[rng.integers(0, len(group), len(group))])
        values[b] = np.concatenate(pieces).mean()
    return values


def summarise_sidd(rows: pd.DataFrame, n_boot: int = 5000,
                   seed: int = 20260826) -> pd.DataFrame:
    methods = ["noisy", "fixed", "hindsight_fixed", "hard", "product_knn", "selective", "oracle"]
    records = []
    for toolbox_index, (toolbox, frame) in enumerate(rows.groupby("toolbox", sort=False)):
        fixed = frame.fixed_PSNR.to_numpy()
        ceiling = float(np.mean(frame.oracle_PSNR - fixed))
        clusters = frame.base_scene.astype(str).to_numpy()
        for method_index, method in enumerate(methods):
            values = frame[f"{method}_PSNR"].to_numpy()
            gain = values - fixed
            boot = _cluster_bootstrap(
                gain, clusters, n_boot,
                seed + 1009 * toolbox_index + 37 * method_index)
            selected_index = frame.get(f"{method}_global_idx")
            records.append({
                "toolbox": toolbox,
                "method": method,
                "PSNR": float(values.mean()),
                "SSIM": float(frame[f"{method}_SSIM"].mean()),
                "gain_vs_synthetic_fixed_dB": float(gain.mean()),
                "CI_low": float(np.quantile(boot, 0.025)),
                "CI_high": float(np.quantile(boot, 0.975)),
                "bootstrap_probability_gain_gt_0": float(np.mean(boot > 0)),
                "oracle_gain_available_dB": ceiling,
                "oracle_recovered_%": 100.0 * float(gain.mean()) / ceiling if ceiling > 0 else np.nan,
                "exact_selection_%": (
                    100.0 * float((selected_index == frame.oracle_global_idx).mean())
                    if selected_index is not None else np.nan),
                "harmful_%": 100.0 * float((gain < 0).mean()),
            })
    return pd.DataFrame(records)


def summarise_contrast(rows: pd.DataFrame, reference: str = "hindsight_fixed",
                       methods=("hard", "product_knn", "selective"),
                       n_boot: int = 5000, seed: int = 20260826) -> pd.DataFrame:
    """Paired PSNR contrasts against a named reference, clustered by base scene."""
    records = []
    for toolbox_index, (toolbox, frame) in enumerate(rows.groupby("toolbox", sort=False)):
        clusters = frame.base_scene.astype(str).to_numpy()
        reference_values = frame[f"{reference}_PSNR"].to_numpy()
        for method_index, method in enumerate(methods):
            delta = frame[f"{method}_PSNR"].to_numpy() - reference_values
            boot = _cluster_bootstrap(
                delta, clusters, n_boot,
                seed + 2003 * toolbox_index + 53 * method_index)
            records.append({
                "toolbox": toolbox,
                "method": method,
                "reference": reference,
                "gain_dB": float(delta.mean()),
                "CI_low": float(np.quantile(boot, 0.025)),
                "CI_high": float(np.quantile(boot, 0.975)),
                "bootstrap_probability_gain_gt_0": float(np.mean(boot > 0)),
            })
    return pd.DataFrame(records)


def grouped_gain(rows: pd.DataFrame, group: str, method: str = "hard") -> pd.DataFrame:
    frame = rows.copy()
    frame["gain_dB"] = frame[f"{method}_PSNR"] - frame.fixed_PSNR
    return frame.groupby(["toolbox", group], dropna=False).agg(
        gain_dB=("gain_dB", "mean"),
        n=("gain_dB", "size"),
    ).reset_index()


def save_manifest(path: Path, sidd: SIDDData, configuration: Mapping,
                  model_names: Sequence[str]) -> None:
    payload = {
        "source": sidd.source,
        "paper_valid": sidd.paper_valid,
        "n_samples": len(sidd.noisy),
        "image_shape": list(sidd.noisy.shape[1:]),
        "sample_id_hash": _sample_id_hash(sidd.metadata.sample_id.astype(str)),
        "model_names": list(model_names),
        "configuration": dict(configuration),
    }
    Path(path).write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
