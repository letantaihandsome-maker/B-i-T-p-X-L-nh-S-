"""Frequency-domain DFT and smoothing (low-pass) filters.

Implements centered 2D Discrete Fourier Transform (DFT + fftshift) and the
three standard smoothing filters from Digital Image Processing:
- Ideal Low-Pass Filter (ILPF)
- Butterworth Low-Pass Filter (BLPF, order n = 2, 4, ...)
- Gaussian Low-Pass Filter (GLPF)
"""

from __future__ import annotations

import numpy as np


def compute_centered_dft(image: np.ndarray) -> np.ndarray:
    """Compute the 2D DFT of a grayscale image and shift DC to the center.

    Args:
        image: 2D grayscale image array of shape (M, N).

    Returns:
        Complex 2D numpy array (float64/complex128) with zero frequency at (M // 2, N // 2).
    """
    if image.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image, got shape {image.shape}.")
    f = image.astype(np.float64)
    dft = np.fft.fft2(f)
    return np.fft.fftshift(dft)


def compute_magnitude_spectrum(shifted_dft: np.ndarray) -> np.ndarray:
    """Compute log-scaled magnitude spectrum in [0, 255] uint8 for visualization."""
    magnitude = np.log1p(np.abs(shifted_dft))
    max_val = magnitude.max()
    if max_val > 0:
        magnitude = (magnitude / max_val) * 255.0
    return np.clip(magnitude, 0, 255).astype(np.uint8)


def inverse_centered_dft(shifted_spectrum: np.ndarray) -> np.ndarray:
    """Shift spectrum back and compute the real spatial-domain uint8 image."""
    unshifted = np.fft.ifftshift(shifted_spectrum)
    spatial = np.fft.ifft2(unshifted)
    spatial_real = np.real(spatial)
    return np.clip(np.rint(spatial_real), 0, 255).astype(np.uint8)


def distance_matrix(shape: tuple[int, int]) -> np.ndarray:
    """Compute Euclidean distance D(u, v) from the centered frequency origin."""
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    u = np.arange(rows, dtype=np.float64)[:, None]
    v = np.arange(cols, dtype=np.float64)[None, :]
    return np.sqrt((u - crow) ** 2 + (v - ccol) ** 2)


def ideal_lowpass_filter(shape: tuple[int, int], d0: float) -> np.ndarray:
    """Create an Ideal Low-Pass Filter (ILPF) transfer function H(u, v)."""
    if d0 <= 0:
        raise ValueError(f"Cutoff frequency d0 must be positive, got {d0}.")
    d = distance_matrix(shape)
    return (d <= d0).astype(np.float64)


def butterworth_lowpass_filter(
    shape: tuple[int, int], d0: float, n: int = 2
) -> np.ndarray:
    """Create a Butterworth Low-Pass Filter (BLPF) of order n."""
    if d0 <= 0:
        raise ValueError(f"Cutoff frequency d0 must be positive, got {d0}.")
    if n < 1:
        raise ValueError(f"Butterworth order n must be >= 1, got {n}.")
    d = distance_matrix(shape)
    return 1.0 / (1.0 + np.power(d / float(d0), 2 * n))


def gaussian_lowpass_filter(shape: tuple[int, int], d0: float) -> np.ndarray:
    """Create a Gaussian Low-Pass Filter (GLPF) transfer function H(u, v)."""
    if d0 <= 0:
        raise ValueError(f"Cutoff frequency d0 must be positive, got {d0}.")
    d = distance_matrix(shape)
    return np.exp(-(d ** 2) / (2.0 * (float(d0) ** 2)))


def apply_frequency_filter(
    image: np.ndarray, filter_kernel: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply a frequency-domain filter H(u, v) to a 2D grayscale image.

    Returns:
        (filtered_image_uint8, shifted_dft, filtered_shifted_spectrum)
    """
    if image.shape != filter_kernel.shape:
        raise ValueError(
            f"Image shape {image.shape} does not match filter shape {filter_kernel.shape}."
        )
    shifted_dft = compute_centered_dft(image)
    filtered_spectrum = shifted_dft * filter_kernel
    filtered_image = inverse_centered_dft(filtered_spectrum)
    return filtered_image, shifted_dft, filtered_spectrum
