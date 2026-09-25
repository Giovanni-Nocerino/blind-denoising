"""
Noise transform classes for zero-shot denoiser selection experiments.

Each class wraps a numpy uint8 image (H, W) or (H, W, C) and returns
a noisy version at the same dtype/range. All transforms are stateless
given fixed parameters, so they can be reused across datasets.

Noise families covered:
  - Additive pixel-independent: Gaussian, Laplacian, Uniform
  - Signal-dependent: Poisson, Speckle (multiplicative Gaussian)
  - Impulsive: SaltAndPepper
  - Spatially structured: CorrelatedGaussian, PeriodicBanding

This covers all four fingerprint blocks from the proposal:
  Block 1 (marginal stats)   : Gaussian vs Laplacian vs Poisson vs SaltAndPepper
  Block 2 (signal dependence): Poisson, Speckle
  Block 3 (spatial corr.)    : CorrelatedGaussian, PeriodicBanding
  Block 4 (frequency content): PeriodicBanding (line at specific freq)
"""

from __future__ import annotations

import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union

from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class NoiseTransform(ABC):
    """Apply noise to a uint8 numpy image and return a noisy uint8 image."""

    @abstractmethod
    def __call__(self, image: np.ndarray) -> np.ndarray:
        ...

    def _to_float(self, image: np.ndarray) -> np.ndarray:
        return image.astype(np.float32)

    def _to_uint8(self, image: np.ndarray) -> np.ndarray:
        return np.clip(np.round(image), 0, 255).astype(np.uint8)

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v}" for k, v in self.__dict__.items())
        return f"{self.__class__.__name__}({params})"


# ---------------------------------------------------------------------------
# Additive pixel-independent noise
# ---------------------------------------------------------------------------

class GaussianNoise(NoiseTransform):
    """
    Additive white Gaussian noise: y = x + n,  n ~ N(0, sigma^2).

    Standard benchmark noise. Zero skewness, kurtosis = 3, flat power spectrum,
    no signal dependence. Use sigma in {15, 25, 50, 75} to match BSD68 protocol.
    """

    def __init__(self, sigma: float = 25.0, rng: Optional[np.random.Generator] = None):
        self.sigma = sigma
        self._rng = rng or np.random.default_rng()

    def __call__(self, image: np.ndarray) -> np.ndarray:
        noise = self._rng.normal(0.0, self.sigma, image.shape).astype(np.float32)
        return self._to_uint8(self._to_float(image) + noise)


class LaplacianNoise(NoiseTransform):
    """
    Additive Laplacian (double-exponential) noise: y = x + n,  n ~ Laplace(0, b).

    Heavier tails than Gaussian (kurtosis = 6). Distinguishable from Gaussian
    via Block 1 (kurtosis) alone. scale = sigma / sqrt(2) gives the same
    standard deviation as GaussianNoise(sigma).
    """

    def __init__(self, scale: float = 17.7, rng: Optional[np.random.Generator] = None):
        self.scale = scale  # Laplace b parameter; std = b * sqrt(2)
        self._rng = rng or np.random.default_rng()

    def __call__(self, image: np.ndarray) -> np.ndarray:
        noise = self._rng.laplace(0.0, self.scale, image.shape).astype(np.float32)
        return self._to_uint8(self._to_float(image) + noise)


class UniformNoise(NoiseTransform):
    """
    Additive uniform noise: y = x + n,  n ~ Uniform(-half_range, half_range).

    Bounded support, negative excess kurtosis (-1.2). Distinguishable from
    Gaussian by light tails in Block 1. std = half_range / sqrt(3).
    """

    def __init__(self, half_range: float = 43.3, rng: Optional[np.random.Generator] = None):
        self.half_range = half_range  # std = half_range / sqrt(3)
        self._rng = rng or np.random.default_rng()

    def __call__(self, image: np.ndarray) -> np.ndarray:
        noise = self._rng.uniform(
            -self.half_range, self.half_range, image.shape
        ).astype(np.float32)
        return self._to_uint8(self._to_float(image) + noise)


# ---------------------------------------------------------------------------
# Signal-dependent noise
# ---------------------------------------------------------------------------

class PoissonNoise(NoiseTransform):
    """
    Poisson shot noise: y ~ Poisson(x * peak) / peak.

    Signal-dependent variance: Var(y) = mean(x) / peak. Models photon counting
    in microscopy, astronomy, and low-dose CT. Detected by Block 2 (variance
    linear in signal) and by positive skewness in Block 1. peak controls
    noise level — lower peak = more noise.
    """

    def __init__(self, peak: float = 30.0, rng: Optional[np.random.Generator] = None):
        self.peak = peak  # effective photon count at pixel value 255
        self._rng = rng or np.random.default_rng()

    def __call__(self, image: np.ndarray) -> np.ndarray:
        img_float = self._to_float(image) / 255.0 * self.peak
        # Ensure non-negative before Poisson sampling
        img_float = np.maximum(img_float, 0.0)
        noisy = self._rng.poisson(img_float).astype(np.float32) / self.peak * 255.0
        return self._to_uint8(noisy)


class SpeckleNoise(NoiseTransform):
    """
    Multiplicative (speckle) noise: y = x * (1 + n),  n ~ N(0, sigma^2).

    Signal-dependent variance: Var(y | x) = x^2 * sigma^2. Models coherent
    imaging noise in ultrasound and SAR. Detected by Block 2 (variance
    quadratic in signal). Differs from Poisson in the quadratic rather than
    linear signal dependence.
    """

    def __init__(self, sigma: float = 0.1, rng: Optional[np.random.Generator] = None):
        self.sigma = sigma  # relative standard deviation
        self._rng = rng or np.random.default_rng()

    def __call__(self, image: np.ndarray) -> np.ndarray:
        img_float = self._to_float(image)
        noise = self._rng.normal(0.0, self.sigma, image.shape).astype(np.float32)
        return self._to_uint8(img_float + img_float * noise)


# ---------------------------------------------------------------------------
# Impulsive noise
# ---------------------------------------------------------------------------

class SaltAndPepperNoise(NoiseTransform):
    """
    Salt-and-pepper (impulse) noise: random pixels set to 0 or 255.

    Extreme outliers dominate the marginal distribution (Block 1: very high
    kurtosis). No spatial correlation. No signal dependence. prob is the
    total fraction of corrupted pixels (half salt, half pepper).
    """

    def __init__(self, prob: float = 0.05, rng: Optional[np.random.Generator] = None):
        self.prob = prob
        self._rng = rng or np.random.default_rng()

    def __call__(self, image: np.ndarray) -> np.ndarray:
        noisy = image.copy()
        h, w = image.shape[:2]
        mask = self._rng.random((h, w))
        salt = mask < self.prob / 2
        pepper = mask >= (1 - self.prob / 2)
        if image.ndim == 3:
            noisy[salt] = 255
            noisy[pepper] = 0
        else:
            noisy[salt] = 255
            noisy[pepper] = 0
        return noisy


# ---------------------------------------------------------------------------
# Spatially structured noise
# ---------------------------------------------------------------------------

class CorrelatedGaussianNoise(NoiseTransform):
    """
    Spatially correlated Gaussian noise: white Gaussian smoothed by a Gaussian kernel.

    Non-zero spatial autocorrelation at short lags (Block 3). Non-flat power
    spectrum concentrated at low frequencies (Block 4). Models sensor readout
    noise with spatial coupling and some diffuse structured artifacts.
    correlation_length is the Gaussian blur sigma in pixels.
    """

    def __init__(
        self,
        sigma_noise: float = 25.0,
        correlation_length: float = 3.0,
        rng: Optional[np.random.Generator] = None,
    ):
        self.sigma_noise = sigma_noise
        self.correlation_length = correlation_length
        self._rng = rng or np.random.default_rng()

    def __call__(self, image: np.ndarray) -> np.ndarray:
        white = self._rng.normal(0.0, self.sigma_noise, image.shape).astype(np.float32)
        correlated = gaussian_filter(white, sigma=self.correlation_length)
        # Rescale so effective std matches sigma_noise
        std = correlated.std()
        if std > 1e-8:
            correlated = correlated * (self.sigma_noise / std)
        return self._to_uint8(self._to_float(image) + correlated)


class PeriodicBandingNoise(NoiseTransform):
    """
    Periodic additive noise along one spatial axis (row or column banding).

    Nonzero autocorrelation at fixed lag (Block 3). Power spectrum has a
    sharp peak at frequency = 1 / period (Block 4). Models CT ring noise,
    CCD column defects, and demosaicing cross-talk.
    axis=0 → horizontal stripes; axis=1 → vertical stripes.
    """

    def __init__(
        self,
        amplitude: float = 20.0,
        period: float = 10.0,
        axis: int = 0,
        phase: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ):
        self.amplitude = amplitude
        self.period = period
        self.axis = axis  # 0 = row banding, 1 = column banding
        self.phase = phase
        self._rng = rng or np.random.default_rng()

    def __call__(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        n = h if self.axis == 0 else w
        t = np.arange(n, dtype=np.float32)
        stripe = self.amplitude * np.sin(2 * np.pi * t / self.period + self.phase)

        if self.axis == 0:
            # Each row gets a constant offset -> horizontal stripes
            noise = np.broadcast_to(stripe[:, np.newaxis], (h, w))
        else:
            # Each column gets a constant offset -> vertical stripes
            noise = np.broadcast_to(stripe[np.newaxis, :], (h, w))

        if image.ndim == 3:
            noise = noise[:, :, np.newaxis]

        return self._to_uint8(self._to_float(image) + noise)


class AnisotropicNoise(NoiseTransform):
    """
    Correlated Gaussian noise with independent correlation lengths along x and y:
    white noise blurred by a separable Gaussian with sigma_x=corr_x, sigma_y=corr_y.

    corr_x >> corr_y produces horizontal streaking; corr_y >> corr_x produces
    vertical streaking -- both common in real sensors (row/column readout noise,
    column fixed-pattern noise). Detected by Block 3 (spatial autocorrelation,
    asymmetric between axes) and Block 4 (freq, elongated low-frequency blob
    along one axis) -- distinguishable from CorrelatedGaussianNoise's isotropic
    blob by that asymmetry.
    """

    def __init__(
        self,
        sigma: float = 25.0,
        corr_x: float = 5.0,
        corr_y: float = 5.0,
        rng: Optional[np.random.Generator] = None,
    ):
        self.sigma = sigma
        self.corr_x = corr_x
        self.corr_y = corr_y
        self._rng = rng or np.random.default_rng()

    def __call__(self, image: np.ndarray) -> np.ndarray:
        white = self._rng.normal(0.0, self.sigma, image.shape[:2]).astype(np.float32)
        blurred = gaussian_filter1d(white, sigma=self.corr_x, axis=1)
        blurred = gaussian_filter1d(blurred, sigma=self.corr_y, axis=0)

        std = blurred.std()
        if std > 1e-8:
            blurred = blurred * (self.sigma / std)

        return self._to_uint8(self._to_float(image) + blurred)


class AnnularBandpassNoise(NoiseTransform):
    """
    Frequency-ring (annular band-pass) noise: white Gaussian noise filtered to an
    isotropic ring in 2D Fourier space, centered at radius `center_freq` with
    width `bandwidth` (both in cycles per pixel).

    Produces texture-like noise with a characteristic spatial scale but no
    preferred orientation -- energy sits on an annulus at |f| ~ center_freq,
    unlike AnisotropicNoise's elongated blob or PeriodicBandingNoise's single
    spike. Detected by Block 4 (freq) as a ring of elevated energy at a fixed
    radius rather than a low-pass falloff or a single spike.
    """

    def __init__(
        self,
        sigma: float = 25.0,
        center_freq: float = 0.25,
        bandwidth: float = 0.05,
        rng: Optional[np.random.Generator] = None,
    ):
        self.sigma = sigma
        self.center_freq = center_freq
        self.bandwidth = bandwidth
        self._rng = rng or np.random.default_rng()

    def __call__(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        white = self._rng.normal(0.0, self.sigma, (h, w)).astype(np.float32)

        yy, xx = np.indices((h, w))
        cy, cx = h // 2, w // 2
        radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        m = min(h, w)
        target, width = self.center_freq * m, self.bandwidth * m
        mask = np.exp(-0.5 * ((radius - target) / width) ** 2)

        F = np.fft.fftshift(np.fft.fft2(white))
        filtered = np.fft.ifft2(np.fft.ifftshift(F * mask)).real

        std = filtered.std()
        if std > 1e-8:
            filtered = filtered * (self.sigma / std)

        return self._to_uint8(self._to_float(image) + filtered)


# ---------------------------------------------------------------------------
# Dataset wrapper
# ---------------------------------------------------------------------------

class NoisyDataset(Dataset):
    """
    Wraps an image folder (or list of paths) and applies a noise transform on the fly.

    Returns (clean_tensor, noisy_tensor) pairs as float32 tensors in [0, 1].
    Images are loaded as RGB unless grayscale=True.

    Args:
        root:        Path to folder containing images (jpg/png/tif).
        noise:       A NoiseTransform instance to apply.
        transform:   Optional torchvision transform applied to both images after
                     noise (e.g. CenterCrop, Resize).
        grayscale:   If True, convert images to grayscale before adding noise.
        paths:       Optional explicit list of Path objects; overrides root scan.
    """

    EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

    def __init__(
        self,
        root: Optional[Union[str, Path]] = None,
        noise: Optional[NoiseTransform] = None,
        transform=None,
        grayscale: bool = False,
        paths: Optional[List[Path]] = None,
    ):
        if paths is not None:
            self.paths = paths
        elif root is not None:
            root = Path(root)
            self.paths = sorted(
                p for p in root.rglob("*") if p.suffix.lower() in self.EXTENSIONS
            )
        else:
            raise ValueError("Provide either root or paths.")

        self.noise = noise
        self.transform = transform
        self.grayscale = grayscale

        if not self.paths:
            raise FileNotFoundError(f"No images found under {root}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        import torch

        img = Image.open(self.paths[idx])
        if self.grayscale:
            img = img.convert("L")
        else:
            img = img.convert("RGB")

        clean_np = np.array(img)

        if self.noise is not None:
            noisy_np = self.noise(clean_np)
        else:
            noisy_np = clean_np.copy()

        clean_t = _to_tensor(clean_np)
        noisy_t = _to_tensor(noisy_np)

        if self.transform is not None:
            clean_t = self.transform(clean_t)
            noisy_t = self.transform(noisy_t)

        return clean_t, noisy_t

    def get_path(self, idx: int) -> Path:
        return self.paths[idx]


def _to_tensor(arr: np.ndarray):
    """Convert HxW or HxWxC uint8 numpy array to float32 tensor in [0, 1]."""
    import torch

    if arr.ndim == 2:
        arr = arr[:, :, np.newaxis]  # HxWx1
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).float() / 255.0
    return tensor


# ---------------------------------------------------------------------------
# Convenience registry: noise configs used across pilots
# ---------------------------------------------------------------------------

PILOT_NOISE_CONFIGS = {
    # AWGN at four standard sigma levels (matches BSD68 protocol)
    "gaussian_15":  GaussianNoise(sigma=15),
    "gaussian_25":  GaussianNoise(sigma=25),
    "gaussian_50":  GaussianNoise(sigma=50),
    "gaussian_75":  GaussianNoise(sigma=75),
    # Laplacian: same std as gaussian_25 (scale = 25/sqrt(2))
    "laplacian_25": LaplacianNoise(scale=17.7),
    # Uniform: same std as gaussian_25 (half_range = 25*sqrt(3))
    "uniform_25":   UniformNoise(half_range=43.3),
    # Poisson at low/medium/high photon counts
    "poisson_high": PoissonNoise(peak=100),   # low noise (many photons)
    "poisson_med":  PoissonNoise(peak=30),    # medium noise
    "poisson_low":  PoissonNoise(peak=10),    # high noise (few photons)
    # Speckle (multiplicative Gaussian)
    "speckle_low":  SpeckleNoise(sigma=0.05),
    "speckle_med":  SpeckleNoise(sigma=0.10),
    "speckle_high": SpeckleNoise(sigma=0.20),
    # Salt-and-pepper
    "sp_1pct":  SaltAndPepperNoise(prob=0.01),
    "sp_5pct":  SaltAndPepperNoise(prob=0.05),
    "sp_10pct": SaltAndPepperNoise(prob=0.10),
    # Correlated Gaussian (low-frequency noise)
    "corr_gauss_25_r3": CorrelatedGaussianNoise(sigma_noise=25, correlation_length=3),
    "corr_gauss_25_r7": CorrelatedGaussianNoise(sigma_noise=25, correlation_length=7),
    # Periodic banding (horizontal stripes, matching 10-pixel period)
    "banding_h_10px":  PeriodicBandingNoise(amplitude=20, period=10, axis=0),
    "banding_v_10px":  PeriodicBandingNoise(amplitude=20, period=10, axis=1),
}
