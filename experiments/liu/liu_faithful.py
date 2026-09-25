#!/usr/bin/env python3
"""Liu et al. single-noise classifier adapted to the frozen routing protocol.

Primary arm
-----------
* four labels: Gaussian, Poisson, speckle, salt-and-pepper;
* the 64x64 resize input used by Liu et al.;
* hard class dispatch through a type-to-denoiser table fitted on training domains only;
* evaluation on the four held-out single-noise levels;
* comparison with a like-for-like Z13 type router (log/asinh, 1-NN).

The crop input, the bicubic resize and the large data budget are declared robustness
arms. The 14-class condition CNN, probability dispatch and direct-denoiser prediction
are deliberately not part of this package.

Reviewed 18 September; see CHANGES.md. The 1x results are unchanged to the digit.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import _paths


TYPE_NAMES = ("Gaussian", "Poisson", "Speckle", "S&P")
TYPE_CONDITIONS = {
    "Gaussian": ("gaussian_15", "gaussian_25", "gaussian_50"),
    "Poisson": ("poisson_30", "poisson_10"),
    "Speckle": ("speckle_10", "speckle_20"),
    "S&P": ("sp_5pct",),
}
SINGLE_QUERIES = ("gaussian_35", "poisson_20", "speckle_15", "sp_8pct")
LIU_MIXTURES = ("G25+P30_p03", "G25+P30_p06", "G25+SP5_p03", "G25+SP5_p06")
N_BOOT = 5000
BOOTSTRAP_SEED = 20260915
BATCH = 128
# Photograph allocation, 0-indexed positions in the sorted listing of each domain folder:
#   0-29    the discrete suite (the frozen PSNR tensor describes exactly these)
#   30-59   the parametric suite v3
#   60-89   reserved for the fresh-photograph robustness test (`fresh_photos/`)
#   90+     free, and where every additional training image comes from
# The smallest domain folder holds 357 photographs, so 90 + 240 = 330 is the safe ceiling.
EXTRA_START = 90
EXTRA_COUNT_LARGE = 240          # 30 original + 240 extra = 270 per domain and condition
LARGE_BUDGET = 9                 # the realised multiple of the 1x data, named honestly


def type_of(condition: str) -> str | None:
    """The order is explicit so `sp_` is never confused with `speckle`."""
    if condition.startswith("gaussian"):
        return "Gaussian"
    if condition.startswith("poisson"):
        return "Poisson"
    if condition.startswith("speckle"):
        return "Speckle"
    if condition.startswith("sp_"):
        return "S&P"
    return None


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class LiuNet(nn.Module):
    """Table-1 classifier, with the declared SAME-padding correction."""

    def __init__(self, n_classes: int = 4):
        super().__init__()
        layers: list[nn.Module] = []
        c_in = 3
        for c_out in (32, 64, 128, 256):
            layers.extend(
                [
                    nn.Conv2d(c_in, c_out, 3, padding=1),
                    nn.LeakyReLU(0.1),
                    nn.Conv2d(c_out, c_out, 3, padding=1),
                    nn.LeakyReLU(0.1),
                    nn.MaxPool2d(2),
                    nn.BatchNorm2d(c_out),
                ]
            )
            c_in = c_out
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 1024),
            nn.LeakyReLU(0.1),
            nn.Linear(1024, 1024),
            nn.LeakyReLU(0.1),
            nn.Linear(1024, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


def load_discrete():
    import z13_analysis as analysis

    data = analysis.load(str(_paths.DISCRETE_CACHE))
    conditions = list(data["conds"])
    lib8 = [conditions.index(c) for t in TYPE_NAMES for c in TYPE_CONDITIONS[t]]
    novel = list(data["novel"])
    if [conditions[i] for i in lib8] != [c for t in TYPE_NAMES for c in TYPE_CONDITIONS[t]]:
        raise RuntimeError("the eight Liu calibration conditions are not in the declared order")
    if [c for c in SINGLE_QUERIES if c not in conditions]:
        raise RuntimeError("a declared single-noise query is absent from the frozen suite")
    return analysis, data, conditions, lib8, novel


def condition_labels(conditions: list[str], indices: list[int]) -> np.ndarray:
    labels = []
    for idx in indices:
        label = type_of(conditions[idx])
        if label is None:
            raise ValueError(f"{conditions[idx]} is outside the Liu taxonomy")
        labels.append(TYPE_NAMES.index(label))
    return np.asarray(labels, dtype=np.int64)


def _load_clean(path: Path, size: int = 256) -> np.ndarray:
    from PIL import Image

    image = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)
    h, w = image.shape[:2]
    i0, j0 = (h - size) // 2, (w - size) // 2
    crop = image[i0 : i0 + size, j0 : j0 + size]
    if crop.shape != (size, size, 3):
        raise RuntimeError(f"{path}: cannot extract a {size}x{size} RGB centre crop")
    return crop


def _domain_dir(root: Path, domain: str) -> Path:
    path = root / domain / "val"
    return path if path.is_dir() else root / domain


def _downsample(noisy: np.ndarray, variant: str) -> np.ndarray:
    """The 256x256 cell reduced to the network's input.

    `resize` is 4x4 area averaging, the most literal reading of "resized to 64x64" and the most
    destructive for noise. `resize_bicubic` is the same reduction through a standard bicubic
    resampler: it keeps more high-frequency content, so it is the fairer reading of the published
    pipeline and guards against the objection that the baseline was handicapped by our choice of
    resampler. `crop` keeps the central 128x128 at native resolution.
    """
    if variant == "resize":
        return noisy.reshape(64, 4, 64, 4, 3).mean(axis=(1, 3))
    if variant == "resize_bicubic":
        from PIL import Image

        image = Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8))
        return np.asarray(image.resize((64, 64), Image.BICUBIC), dtype=np.float64)
    return noisy[64:192, 64:192]


def _input_side(variant: str) -> int:
    return 64 if variant.startswith("resize") else 128


def _cache_domain(args):
    di, domain, conditions, condition_indices, variant, start, count = args
    _paths.use_local_images()
    import run_all
    from noisefp import bench

    root = Path(run_all.ROOT)
    files = sorted(
        p
        for p in _domain_dir(root, domain).iterdir()
        if p.is_file() and p.suffix.lower() in (".jpeg", ".jpg", ".png")
    )
    chosen = files[start : start + count]
    if len(chosen) != count:
        raise RuntimeError(
            f"{domain}: requested sorted positions {start}-{start + count - 1} (0-indexed), "
            f"but only {len(files)} files are available"
        )
    if start == 0:
        # INTEGRITY GATE. Positions 0-29 must be the benchmark's own photographs, or the frozen
        # PSNR tensor does not describe the cells this package evaluates.
        try:
            reference = run_all.load_domain(domain, n=3)
        except Exception as exc:                              # noqa: BLE001 - reported verbatim
            raise RuntimeError(
                f"{domain}: run_all.load_domain failed ({exc}). IMAGENETTE_ROOT does not match "
                "the directory the frozen suite was built from (a stray file such as .DS_Store "
                "is enough to break it)."
            ) from exc
        if not np.array_equal(np.stack([_load_clean(p) for p in chosen[:3]]), reference):
            raise RuntimeError(
                f"{domain}: the first three cached photographs are not the benchmark's. "
                "Check IMAGENETTE_ROOT for extra, missing or renamed files."
            )
    side = _input_side(variant)
    out = np.empty((len(conditions), count, side, side, 3), dtype=np.float16)
    for ii, path in enumerate(chosen):
        clean = _load_clean(path)
        global_ii = start + ii
        for local_ci, (condition, ci) in enumerate(zip(conditions, condition_indices)):
            noisy = bench.noisy(clean, condition, di, ci, global_ii)
            out[local_ci, ii] = _downsample(noisy, variant).astype(np.float16)
    return di, out


def ensure_cache(variant: str, budget: int) -> tuple[np.ndarray, np.ndarray | None]:
    """Build/load evaluation images and, for the large budget, the additional training images."""
    if variant not in ("resize", "resize_bicubic", "crop"):
        raise ValueError(variant)
    _, data, conditions, lib8, _ = load_discrete()
    domains = list(data["domains"])
    cache = _paths.cache_dir()
    eval_path = cache / f"eval_{variant}.npy"
    if not eval_path.exists():
        _build_cache(
            eval_path,
            domains,
            conditions,
            list(range(len(conditions))),
            variant,
            start=0,
            count=30,
        )
    evaluation = np.load(eval_path, mmap_mode="r")
    expected_side = _input_side(variant)
    expected = (10, 40, 30, expected_side, expected_side, 3)
    if evaluation.shape != expected:
        raise RuntimeError(f"{eval_path}: {evaluation.shape}, expected {expected}")

    extra = None
    if budget == LARGE_BUDGET:
        # The file name carries the photograph range: a cache built from a different range can
        # never be reused by accident.
        extra_path = cache / f"extra_{variant}_from{EXTRA_START}_n{EXTRA_COUNT_LARGE}.npy"
        if not extra_path.exists():
            _build_cache(
                extra_path,
                domains,
                [conditions[i] for i in lib8],
                lib8,
                variant,
                start=EXTRA_START,
                count=EXTRA_COUNT_LARGE,
            )
        extra = np.load(extra_path, mmap_mode="r")
        expected_extra = (10, 8, EXTRA_COUNT_LARGE, expected_side, expected_side, 3)
        if extra.shape != expected_extra:
            raise RuntimeError(f"{extra_path}: {extra.shape}, expected {expected_extra}")
    elif budget != 1:
        raise ValueError(f"budget must be 1 or {LARGE_BUDGET}")
    return evaluation, extra


def _build_cache(
    destination: Path,
    domains: list[str],
    conditions: list[str],
    condition_indices: list[int],
    variant: str,
    start: int,
    count: int,
) -> None:
    side = _input_side(variant)
    shape = (len(domains), len(conditions), count, side, side, 3)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    if temporary.exists():
        temporary.unlink()
    array = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float16, shape=shape)
    jobs = [
        (di, domain, conditions, condition_indices, variant, start, count)
        for di, domain in enumerate(domains)
    ]
    workers = min(int(os.environ.get("NPROC", "8")), len(domains))
    print(f"building {destination.name}: shape={shape}, workers={workers}", flush=True)
    try:
        with get_context("spawn").Pool(workers) as pool:
            for di, block in pool.imap_unordered(_cache_domain, jobs):
                array[di] = block
                array.flush()
                print(f"  cached domain {di + 1}/{len(domains)}", flush=True)
        del array
        os.replace(temporary, destination)
    except BaseException:
        del array
        raise


def _tensor(x: np.ndarray, dev: torch.device) -> torch.Tensor:
    a = np.asarray(x, dtype=np.float32) / 255.0 - 0.5
    return torch.from_numpy(a).permute(0, 3, 1, 2).contiguous().to(dev)


def _batch(x: np.ndarray, indices: np.ndarray, variant: str, rng, dev) -> torch.Tensor:
    selected = x[indices]
    if variant == "crop":
        offsets = rng.integers(0, 65, size=(len(indices), 2))
        selected = np.stack(
            [selected[i, a : a + 64, b : b + 64] for i, (a, b) in enumerate(offsets)]
        )
    flip_h = rng.random(len(indices)) < 0.5
    flip_v = rng.random(len(indices)) < 0.5
    selected = np.where(flip_h[:, None, None, None], selected[:, :, ::-1], selected)
    selected = np.where(flip_v[:, None, None, None], selected[:, ::-1], selected)
    return _tensor(selected, dev)


def _balanced_epoch(labels: np.ndarray, rng) -> np.ndarray:
    """Equal type mass per epoch; conditions remain balanced within each type."""
    groups = [np.flatnonzero(labels == i) for i in range(len(TYPE_NAMES))]
    if any(len(g) == 0 for g in groups):
        raise RuntimeError("a Liu type has no training examples")
    target = max(map(len, groups))
    sampled = []
    for group in groups:
        if len(group) == target:
            sampled.append(rng.permutation(group))
        else:
            sampled.append(rng.choice(group, size=target, replace=True))
    return rng.permutation(np.concatenate(sampled))


def schedule(budget: int, epochs: int, steps: int) -> tuple[int, int, int]:
    """Epochs to run, optimiser steps per epoch, total steps — for one fold.

    `_balanced_epoch` draws `4 x (largest type group)` samples per epoch, and the largest group is
    always Gaussian (three calibration conditions), so the schedule is known before the images are
    touched. With `--steps` the number of epochs is set so that every data budget takes the SAME
    number of optimiser steps: the ladder then measures data, not compute. Without it, 100 epochs
    at the large budget is about nine times the gradient descent of the 1x run, and any difference
    between the two confounds the two causes.
    """
    images = 30 + (EXTRA_COUNT_LARGE if budget == LARGE_BUDGET else 0)
    per_epoch = int(np.ceil(4 * 3 * 9 * images / BATCH))
    if steps:
        epochs = max(1, int(round(steps / per_epoch)))
    return epochs, per_epoch, epochs * per_epoch


def run_tag(variant: str, budget: int, epochs: int, total_steps: int) -> str:
    """File tag for one training configuration.

    The published 100-epoch runs keep their original names, so completed folds are still reused;
    any other schedule carries its step count, so two schedules at the same data budget can never
    overwrite or silently reuse each other's folds.
    """
    base = f"{variant}_b{budget}"
    return base if epochs == 100 else f"{base}_s{total_steps}"


def train_network(x, labels, variant: str, epochs: int, seed: int, dev: torch.device):
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    rng = np.random.default_rng(seed)
    net = LiuNet(len(TYPE_NAMES)).to(dev)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-4)
    y = torch.from_numpy(labels.astype(np.int64)).to(dev)
    started = time.time()
    for epoch in range(1, epochs + 1):
        net.train()
        order = _balanced_epoch(labels, rng)
        running = 0.0
        for begin in range(0, len(order), BATCH):
            idx = order[begin : begin + BATCH]
            device_idx = torch.as_tensor(idx, dtype=torch.long, device=dev)
            loss = F.cross_entropy(net(_batch(x, idx, variant, rng, dev)), y[device_idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running += float(loss.detach()) * len(idx)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"      epoch {epoch:3d}/{epochs}: loss {running / len(order):.5f} "
                f"({time.time() - started:.0f}s)",
                flush=True,
            )
    return net


@torch.no_grad()
def predict(net: nn.Module, x: np.ndarray, variant: str, dev: torch.device) -> np.ndarray:
    net.eval()
    output = []
    for begin in range(0, len(x), 256):
        batch = x[begin : begin + 256]
        if variant != "crop":
            probabilities = net(_tensor(batch, dev)).softmax(1)
        else:
            probabilities = sum(
                net(_tensor(batch[:, a : a + 64, b : b + 64], dev)).softmax(1)
                for a in (0, 64)
                for b in (0, 64)
            ) / 4.0
        output.append(probabilities.cpu().numpy())
    return np.concatenate(output)


def _atomic_npz(path: Path, **arrays) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    with open(temporary, "wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


def train_stage(
    variant: str,
    budget: int,
    epochs: int,
    only_fold: int | None,
    require_cuda: bool,
    steps: int = 0,
):
    analysis, data, conditions, lib8, novel = load_discrete()
    del analysis
    labels8 = condition_labels(conditions, lib8)
    evaluation, extra = ensure_cache(variant, budget)
    dev = device()
    if require_cuda and dev.type != "cuda":
        raise SystemExit(f"CUDA was required, but selected device is {dev}")
    epochs, per_epoch, total_steps = schedule(budget, epochs, steps)
    tag = run_tag(variant, budget, epochs, total_steps)
    images_per_condition = 30 + (EXTRA_COUNT_LARGE if budget == LARGE_BUDGET else 0)
    print(
        f"device={dev}; variant={variant}; budget={budget}x "
        f"({images_per_condition} images/domain/condition); epochs={epochs}; "
        f"{per_epoch} steps/epoch; {total_steps} optimiser steps per fold",
        flush=True,
    )
    folds_dir = _paths.RESULTS / "folds"
    folds_dir.mkdir(exist_ok=True)
    folds = range(10) if only_fold is None else [only_fold]
    for td in folds:
        if not 0 <= td < 10:
            raise ValueError("fold must be in 0..9")
        fold_path = folds_dir / f"types_{tag}_fold{td:02d}.npz"
        if fold_path.exists():
            with np.load(fold_path, allow_pickle=False) as cached:
                expected = {
                    "held_out_domain": td,
                    "variant": variant,
                    "budget": budget,
                    "epochs": epochs,
                    "images_per_condition": images_per_condition,
                }
                actual = {
                    "held_out_domain": int(cached["held_out_domain"]),
                    "variant": str(cached["variant"]),
                    "budget": int(cached["budget"]),
                    "epochs": int(cached["epochs"]),
                    # folds written before the photograph range was fixed carry no such field
                    "images_per_condition": int(cached["images_per_condition"])
                    if "images_per_condition" in cached.files
                    else 30,
                }
                if actual != expected or tuple(cached["type_names"].tolist()) != TYPE_NAMES:
                    raise RuntimeError(
                        f"{fold_path} belongs to a different run; refusing to reuse it: "
                        f"expected={expected}, actual={actual}"
                    )
            print(f"fold {td}: cached at {fold_path.name}", flush=True)
            continue
        started = time.time()
        training_domains = [d for d in range(10) if d != td]
        base = np.asarray(evaluation[training_domains][:, lib8])
        if budget == LARGE_BUDGET:
            base = np.concatenate([base, np.asarray(extra[training_domains])], axis=2)
        n_images = base.shape[2]
        x_train = base.reshape(-1, *base.shape[3:])
        y_train = np.tile(np.repeat(labels8, n_images), len(training_domains))
        counts = np.bincount(y_train, minlength=4)
        print(
            f"fold {td + 1}/10: raw training examples={len(y_train)}, "
            f"type counts={counts.tolist()}",
            flush=True,
        )
        net = train_network(x_train, y_train, variant, epochs, seed=td, dev=dev)

        seen_x = np.asarray(evaluation[td, lib8]).reshape(-1, *evaluation.shape[3:])
        seen_y = np.repeat(labels8, 30)
        seen_probs = predict(net, seen_x, variant, dev).reshape(8, 30, 4)
        seen_prediction = seen_probs.reshape(-1, 4).argmax(1)
        seen_accuracy_micro = float((seen_prediction == seen_y).mean())
        seen_accuracy = float(
            np.mean(
                [
                    (seen_prediction[seen_y == type_index] == type_index).mean()
                    for type_index in range(4)
                ]
            )
        )
        query_x = np.asarray(evaluation[td, novel]).reshape(-1, *evaluation.shape[3:])
        query_probs = predict(net, query_x, variant, dev).reshape(len(novel), 30, 4)
        _atomic_npz(
            fold_path,
            probs=query_probs.astype(np.float32),
            seen_probs=seen_probs.astype(np.float32),
            acc_seen=np.asarray(seen_accuracy),
            acc_seen_micro=np.asarray(seen_accuracy_micro),
            held_out_domain=np.asarray(td),
            variant=np.asarray(variant),
            budget=np.asarray(budget),
            epochs=np.asarray(epochs),
            steps=np.asarray(total_steps),
            images_per_condition=np.asarray(images_per_condition),
            type_names=np.asarray(TYPE_NAMES),
            novel_conditions=np.asarray([conditions[i] for i in novel]),
        )
        print(
            f"fold {td + 1}/10: seen 4-way type-macro accuracy={seen_accuracy:.4f} "
            f"(micro={seen_accuracy_micro:.4f}); "
            f"saved {fold_path.name} ({time.time() - started:.0f}s)",
            flush=True,
        )
        del net, x_train, base
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        elif dev.type == "mps":
            torch.mps.empty_cache()
    assemble_folds(variant, budget, epochs, tag)


def assemble_folds(variant: str, budget: int, epochs: int, tag: str | None = None) -> Path | None:
    tag = tag or f"{variant}_b{budget}"
    fold_paths = [
        _paths.RESULTS / "folds" / f"types_{tag}_fold{td:02d}.npz"
        for td in range(10)
    ]
    missing = [p.name for p in fold_paths if not p.exists()]
    if missing:
        print(f"not assembling {tag}; missing folds: {', '.join(missing)}", flush=True)
        return None
    probabilities, seen_probabilities, accuracies, micro_accuracies = [], [], [], []
    steps, images_per_condition = 0, 30
    for td, path in enumerate(fold_paths):
        with np.load(path, allow_pickle=False) as fold:
            if int(fold["held_out_domain"]) != td:
                raise RuntimeError(f"{path}: held-out domain metadata mismatch")
            probabilities.append(fold["probs"])
            seen_probabilities.append(fold["seen_probs"])
            accuracies.append(float(fold["acc_seen"]))
            micro_accuracies.append(float(fold["acc_seen_micro"]))
            if "steps" in fold.files:
                steps = int(fold["steps"])
            if "images_per_condition" in fold.files:
                images_per_condition = int(fold["images_per_condition"])
    output = _paths.RESULTS / f"liu_types_{tag}.npz"
    _atomic_npz(
        output,
        probs=np.stack(probabilities),
        seen_probs=np.stack(seen_probabilities),
        acc_seen=np.asarray(accuracies),
        acc_seen_micro=np.asarray(micro_accuracies),
        variant=np.asarray(variant),
        budget=np.asarray(budget),
        epochs=np.asarray(epochs),
        steps=np.asarray(steps),
        images_per_condition=np.asarray(images_per_condition),
        type_names=np.asarray(TYPE_NAMES),
    )
    print(f"assembled {output}", flush=True)
    return output


def z13_neighbours(data, reference_indices: list[int], query_indices: list[int], scale: str):
    names = list(data.get("coord_names", []))
    if names and (names[0] != "marg_var" or names[2] != "marg_kurt"):
        raise RuntimeError(f"unexpected Z13 coordinate order: {names}")
    z = np.asarray(data["Z"], dtype=float).copy()
    if scale == "log":
        z[..., 0] = np.log(z[..., 0] + 1e-6)
        z[..., 2] = np.arcsinh(z[..., 2])
    elif scale != "frozen":
        raise ValueError(scale)
    selected, distances = {}, {}
    for td in range(10):
        training_domains = [d for d in range(10) if d != td]
        references = z[training_domains][:, reference_indices].transpose(1, 0, 2, 3).reshape(-1, 13)
        reference_condition = np.repeat(np.asarray(reference_indices), len(training_domains) * 30)
        mean, std = references.mean(0), references.std(0)
        std = np.where(std < 1e-9, 1.0, std)
        rz = (references - mean) / std
        queries = (z[td, query_indices].reshape(-1, 13) - mean) / std
        d2 = (
            (queries**2).sum(1)[:, None]
            + (rz**2).sum(1)[None]
            - 2 * queries @ rz.T
        )
        nearest = d2.argmin(1)
        selected[td] = reference_condition[nearest].reshape(len(query_indices), 30)
        distances[td] = np.sqrt(np.maximum(d2[np.arange(len(nearest)), nearest], 0)).reshape(
            len(query_indices), 30
        )
    return selected, distances


def bootstrap(values: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOTSTRAP_SEED):
    """Paired bootstrap over held-out domains and image identities; conditions stay together."""
    if values.ndim != 3 or values.shape[:2] != (10, 30):
        raise ValueError(f"expected (10,30,n_conditions), got {values.shape}")
    rng = np.random.default_rng(seed)
    domains = rng.integers(0, 10, size=(n_boot, 10))
    images = rng.integers(0, 30, size=(n_boot, 30))
    draws = np.empty(n_boot, dtype=float)
    for j in range(n_boot):
        draws[j] = values[np.ix_(domains[j], images[j], np.arange(values.shape[2]))].mean()
    return float(values.mean()), draws


def interval(draws: np.ndarray) -> tuple[float, float]:
    return tuple(float(x) for x in np.percentile(draws, [2.5, 97.5]))


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def report_stage() -> None:
    analysis, data, conditions, lib8, novel = load_discrete()
    del analysis
    type_labels8 = condition_labels(conditions, lib8)
    qpos = {conditions[index]: pos for pos, index in enumerate(novel)}
    subsets = {
        "single_primary": [qpos[name] for name in SINGLE_QUERIES],
        "liu_mixtures_stress": [qpos[name] for name in LIU_MIXTURES],
    }
    subsets["outside_taxonomy"] = [
        pos
        for pos in range(len(novel))
        if pos not in subsets["single_primary"] + subsets["liu_mixtures_stress"]
    ]
    subsets["all_heldout"] = list(range(len(novel)))

    z13 = {}
    for scale in ("frozen", "log"):
        z13[("type", scale)] = z13_neighbours(data, lib8, novel, scale)
        z13[("full", scale)] = z13_neighbours(data, list(data["lib"]), novel, scale)

    result_files = sorted(_paths.RESULTS.glob("liu_types_*_b*.npz"))
    if not result_files:
        print("no completed CNN result found; writing the Z13-only report", flush=True)

    routing_rows: list[dict] = []
    difference_rows: list[dict] = []
    accuracy_rows: list[dict] = []
    confusion_rows: list[dict] = []
    support_rows: list[dict] = []
    summary: list[str] = [
        "Liu-faithful single-noise classifier adapted to denoiser routing",
        "Primary: resize, 1x, four held-out single-noise levels",
        f"Bootstrap: {N_BOOT}, paired domains x image identities, seed {BOOTSTRAP_SEED}",
        "Fixed baseline: equal-weight macro average over the four Liu types",
        "Primary comparison: direct routed-PSNR difference (CNN minus Z13 type router)",
        "",
    ]

    for result_path in result_files or [None]:
        if result_path is None:
            cnn_probs = None
            variant, budget, seen_accuracy = "none", 0, np.nan
        else:
            with np.load(result_path, allow_pickle=False) as saved:
                cnn_probs = np.asarray(saved["probs"], dtype=float)
                variant = str(saved["variant"])
                budget = int(saved["budget"])
                epochs = int(saved["epochs"])
                steps = int(saved["steps"]) if "steps" in saved.files else 0
                images_per_condition = (
                    int(saved["images_per_condition"])
                    if "images_per_condition" in saved.files
                    else 30
                )
                seen_accuracy = float(np.asarray(saved["acc_seen"]).mean())
            if cnn_probs.shape != (10, 26, 30, 4):
                raise RuntimeError(f"{result_path}: unexpected probability shape {cnn_probs.shape}")
            if budget == 1 and epochs != 100:
                raise RuntimeError(
                    f"{result_path}: the 1x protocol requires 100 epochs, found {epochs}"
                )
            if steps == 0:
                steps = schedule(budget, epochs, 0)[2]
            summary.extend(
                [
                    f"CNN {variant}, {budget}x "
                    f"({images_per_condition} images/domain/condition, "
                    f"{epochs} epochs, {steps} steps/fold)",
                    f"  seen-type accuracy: {seen_accuracy:.4f}",
                ]
            )
            budget_steps = schedule(1, 100, 0)[2]
            if budget != 1 and abs(steps - budget_steps) > 0.1 * budget_steps:
                # Not an error, but it has to be visible: a larger-budget run at more optimiser
                # steps varies data AND compute, so a difference cannot be attributed to data.
                summary.append(
                    f"  NOTE: {steps} optimiser steps per fold against {budget_steps} at 1x; "
                    "this arm varies data and compute together"
                )

        for pool in data["toolboxes"]:
            psnr = np.asarray(data["P"][pool][0], dtype=float)
            arm_psnr = {name: np.zeros((10, 30, len(novel))) for name in (
                "z13_type_frozen", "z13_type_log", "z13_full_frozen", "z13_full_log",
                "fixed", "fixed_full_library", "oracle"
            )}
            if cnn_probs is not None:
                arm_psnr["liu_cnn"] = np.zeros((10, 30, len(novel)))
            for td in range(10):
                training_domains = [d for d in range(10) if d != td]
                type_performance = np.stack(
                    [
                        psnr[training_domains][
                            :, [lib8[i] for i in np.flatnonzero(type_labels8 == type_index)]
                        ].mean(axis=(0, 1, 2))
                        for type_index in range(4)
                    ]
                )
                best_type = type_performance.argmax(1)
                fixed = int(type_performance.mean(0).argmax())
                condition_performance = psnr[training_domains][:, data["lib"]].mean(axis=(0, 2))
                best_condition = condition_performance.argmax(1)
                # The paper's own baseline: the best average candidate over all 14 calibration
                # conditions. `fixed` above is the in-scope baseline (the four Liu types only);
                # outside the primary subset only this one is comparable with the main tables.
                fixed_full = int(psnr[training_domains][:, data["lib"]].mean(axis=(0, 1, 2)).argmax())
                lib_position = {int(c): i for i, c in enumerate(data["lib"])}
                query_block = psnr[td][novel]

                for scale in ("frozen", "log"):
                    selected_type_conditions = z13[("type", scale)][0][td]
                    selected_types = np.vectorize(
                        lambda c: TYPE_NAMES.index(type_of(conditions[int(c)]))
                    )(selected_type_conditions)
                    chosen = best_type[selected_types]
                    arm_psnr[f"z13_type_{scale}"][td] = np.take_along_axis(
                        query_block, chosen[..., None], axis=-1
                    )[..., 0].T

                    selected_full = z13[("full", scale)][0][td]
                    chosen_full = np.vectorize(
                        lambda c: best_condition[lib_position[int(c)]]
                    )(selected_full)
                    arm_psnr[f"z13_full_{scale}"][td] = np.take_along_axis(
                        query_block, chosen_full[..., None], axis=-1
                    )[..., 0].T

                if cnn_probs is not None:
                    cnn_types = cnn_probs[td].argmax(-1)
                    chosen_cnn = best_type[cnn_types]
                    arm_psnr["liu_cnn"][td] = np.take_along_axis(
                        query_block, chosen_cnn[..., None], axis=-1
                    )[..., 0].T
                arm_psnr["fixed"][td] = query_block[..., fixed].T
                arm_psnr["fixed_full_library"][td] = query_block[..., fixed_full].T
                arm_psnr["oracle"][td] = query_block.max(-1).T

            for subset_name, subset_positions in subsets.items():
                for arm, values in arm_psnr.items():
                    block = values[:, :, subset_positions]
                    fixed_block = arm_psnr["fixed"][:, :, subset_positions]
                    full_fixed_block = arm_psnr["fixed_full_library"][:, :, subset_positions]
                    oracle_block = arm_psnr["oracle"][:, :, subset_positions]
                    gain_mean, gain_draws = bootstrap(block - fixed_block)
                    full_gain_mean, _ = bootstrap(block - full_fixed_block)
                    psnr_mean = float(block.mean())
                    regret_mean = float((oracle_block - block).mean())
                    low, high = interval(gain_draws)
                    routing_rows.append(
                        dict(
                            variant=variant,
                            budget=budget,
                            pool=pool,
                            subset=subset_name,
                            arm=arm,
                            mean_psnr=round(psnr_mean, 6),
                            gain_vs_type_macro_fixed=round(gain_mean, 6),
                            gain_ci_low=round(low, 6),
                            gain_ci_high=round(high, 6),
                            gain_vs_full_library_fixed=round(full_gain_mean, 6),
                            regret_to_oracle=round(regret_mean, 6),
                        )
                    )
                if cnn_probs is not None:
                    for comparator in ("z13_type_log", "z13_full_log"):
                        difference = (
                            arm_psnr["liu_cnn"][:, :, subset_positions]
                            - arm_psnr[comparator][:, :, subset_positions]
                        )
                        mean, draws = bootstrap(difference)
                        low, high = interval(draws)
                        difference_rows.append(
                            dict(
                                variant=variant,
                                budget=budget,
                                pool=pool,
                                subset=subset_name,
                                contrast=f"liu_cnn_minus_{comparator}",
                                psnr_difference=round(mean, 6),
                                ci_low=round(low, 6),
                                ci_high=round(high, 6),
                            )
                        )

            primary_positions = subsets["single_primary"]
            z13_gain, _ = bootstrap(
                arm_psnr["z13_type_log"][:, :, primary_positions]
                - arm_psnr["fixed"][:, :, primary_positions]
            )
            if cnn_probs is None:
                summary.append(f"  {pool}: Z13 type log/asinh k=1 gain {z13_gain:+.3f} dB")
            else:
                cnn_gain, _ = bootstrap(
                    arm_psnr["liu_cnn"][:, :, primary_positions]
                    - arm_psnr["fixed"][:, :, primary_positions]
                )
                direct_mean, direct_draws = bootstrap(
                    arm_psnr["liu_cnn"][:, :, primary_positions]
                    - arm_psnr["z13_type_log"][:, :, primary_positions]
                )
                direct_low, direct_high = interval(direct_draws)
                summary.append(
                    f"  {pool}: CNN gain {cnn_gain:+.3f}, Z13 type gain {z13_gain:+.3f}, "
                    f"CNN-Z13 {direct_mean:+.3f} [{direct_low:+.3f},{direct_high:+.3f}] dB"
                )

        # Type accuracy is meaningful only for the four-output arms.
        single_positions = subsets["single_primary"]
        true_types = np.asarray([TYPE_NAMES.index(type_of(conditions[novel[p]])) for p in single_positions])
        type_predictions = {}
        for scale in ("frozen", "log"):
            blocks = []
            for td in range(10):
                selected = z13[("type", scale)][0][td][single_positions]
                blocks.append(
                    np.vectorize(lambda c: TYPE_NAMES.index(type_of(conditions[int(c)])))(selected)
                )
            type_predictions[f"z13_type_{scale}"] = np.stack(blocks)
        if cnn_probs is not None:
            type_predictions["liu_cnn"] = cnn_probs[:, single_positions].argmax(-1)
        for arm, prediction in type_predictions.items():
            condition_accuracy = (prediction == true_types[None, :, None]).mean(axis=(0, 2))
            for name, value in zip(SINGLE_QUERIES, condition_accuracy):
                accuracy_rows.append(
                    dict(variant=variant, budget=budget, arm=arm, condition=name, accuracy=round(float(value), 6))
                )
            accuracy_rows.append(
                dict(
                    variant=variant,
                    budget=budget,
                    arm=arm,
                    condition="macro",
                    accuracy=round(float(condition_accuracy.mean()), 6),
                )
            )
            # Where the misses go. An error that lands on a type whose denoiser is still right is
            # harmless, and this is the table that tells the two cases apart.
            for position, name in enumerate(SINGLE_QUERIES):
                assigned = prediction[:, position, :]
                for type_index, type_name in enumerate(TYPE_NAMES):
                    confusion_rows.append(
                        dict(
                            variant=variant,
                            budget=budget,
                            arm=arm,
                            condition=name,
                            predicted_type=type_name,
                            share=round(float((assigned == type_index).mean()), 6),
                        )
                    )
        if cnn_probs is not None:
            confidence = cnn_probs.max(-1)
            for subset_name, positions in subsets.items():
                block = confidence[:, positions]
                support_rows.append(
                    dict(
                        variant=variant,
                        budget=budget,
                        score="cnn_max_softmax",
                        subset=subset_name,
                        mean=round(float(block.mean()), 6),
                        share_over_0_9=round(float((block > 0.9).mean()), 6),
                    )
                )
            for scale in ("frozen", "log"):
                distance = np.stack([z13[("full", scale)][1][td] for td in range(10)])
                for subset_name, positions in subsets.items():
                    block = distance[:, positions]
                    support_rows.append(
                        dict(
                            variant=variant,
                            budget=budget,
                            score=f"z13_full_{scale}_distance",
                            subset=subset_name,
                            mean=round(float(block.mean()), 6),
                        )
                    )
            cnn_unseen_accuracy = float(
                (cnn_probs[:, single_positions].argmax(-1) == true_types[None, :, None]).mean()
            )
            summary.append(f"  unseen-level type accuracy: CNN {cnn_unseen_accuracy:.4f}")
        z13_log_accuracy = float(
            (type_predictions["z13_type_log"] == true_types[None, :, None]).mean()
        )
        summary.append(f"  unseen-level type accuracy: Z13 log/asinh k=1 {z13_log_accuracy:.4f}")
        summary.append("")

    _write_csv(_paths.RESULTS / "routing_summary.csv", routing_rows)
    _write_csv(_paths.RESULTS / "paired_differences.csv", difference_rows)
    _write_csv(_paths.RESULTS / "type_accuracy.csv", accuracy_rows)
    _write_csv(_paths.RESULTS / "confusion_single.csv", confusion_rows)
    _write_csv(_paths.RESULTS / "support_scores.csv", support_rows)
    protocol = {
        "name": "liu_faithful_single_noise_routing",
        "primary_variant": "resize",
        "primary_budget": 1,
        "labels": list(TYPE_NAMES),
        "calibration_conditions": TYPE_CONDITIONS,
        "primary_queries": list(SINGLE_QUERIES),
        "mixture_stress_queries": list(LIU_MIXTURES),
        "z13_primary": {"scale": "log/asinh", "k": 1, "references": "eight Liu conditions"},
        "fixed": "type-macro over the four Liu types, fitted on training domains only",
        "fixed_secondary": "best average candidate over all 14 calibration conditions",
        "photograph_allocation": {
            "discrete_suite": "0-29",
            "parametric_suite": "30-59",
            "fresh_photograph_test": "60-89",
            "additional_training_images": f"{EXTRA_START}-{EXTRA_START + EXTRA_COUNT_LARGE - 1}",
            "note": "0-indexed positions in the sorted listing of each domain folder",
        },
        "large_budget": {
            "images_per_domain_and_condition": 30 + EXTRA_COUNT_LARGE,
            "multiple_of_1x": LARGE_BUDGET,
            "matched_optimiser_steps_per_fold": schedule(1, 100, 0)[2],
        },
        "bootstrap": {"replicates": N_BOOT, "seed": BOOTSTRAP_SEED, "units": ["domain", "image_identity"]},
        "cnn_dispatch": "hard argmax type then training-fold type-best denoiser",
        "declared_secondary": ["crop", "resize_bicubic", "9x data", "full Z13 router",
                               "mixtures", "outside-taxonomy support"],
    }
    with open(_paths.RESULTS / "protocol.json", "w") as handle:
        json.dump(protocol, handle, indent=2)
    (_paths.RESULTS / "summary.txt").write_text("\n".join(summary) + "\n")
    print("\n".join(summary), flush=True)
    print(f"reports written to {_paths.RESULTS}", flush=True)


def _budget(value: str) -> int:
    """Accept the old `--budget 10` spelling, but call the arm by its real size."""
    number = int(value)
    if number == 10:
        print(f"note: the large budget is {LARGE_BUDGET}x, not 10x "
              f"(30 + {EXTRA_COUNT_LARGE} photographs per domain and condition); "
              f"reading --budget 10 as --budget {LARGE_BUDGET}", flush=True)
        return LARGE_BUDGET
    return number


def main(argv=None):
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="stage", required=True)
    variants = ("resize", "resize_bicubic", "crop")
    cache_parser = subparsers.add_parser("cache")
    cache_parser.add_argument("--variant", choices=variants, required=True)
    cache_parser.add_argument("--budget", type=_budget, choices=(1, LARGE_BUDGET), default=1)
    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--variant", choices=variants, required=True)
    train_parser.add_argument("--budget", type=_budget, choices=(1, LARGE_BUDGET), default=1)
    train_parser.add_argument("--epochs", type=int, default=100)
    train_parser.add_argument(
        "--steps",
        type=int,
        default=0,
        help="optimiser steps per fold; overrides --epochs. Use it to give every data budget the "
             "same amount of gradient descent (the 1x protocol is 2600 steps).",
    )
    train_parser.add_argument("--fold", type=int)
    train_parser.add_argument("--require-cuda", action="store_true")
    subparsers.add_parser("report")
    args = parser.parse_args(argv)
    if args.stage == "cache":
        ensure_cache(args.variant, args.budget)
    elif args.stage == "train":
        train_stage(
            args.variant, args.budget, args.epochs, args.fold, args.require_cuda, args.steps
        )
        report_stage()
    elif args.stage == "report":
        report_stage()


if __name__ == "__main__":
    main()
