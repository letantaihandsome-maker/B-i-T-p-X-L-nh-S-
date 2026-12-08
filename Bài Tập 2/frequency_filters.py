"""Frequency-domain DFT and sharpening (high-pass, Laplacian, unsharp, highboost, homomorphic) filters.

Implements centered 2D Discrete Fourier Transform (DFT + fftshift) and the
frequency-domain sharpening filters from Digital Image Processing:
- Ideal High-Pass Filter (IHPF)
- Butterworth High-Pass Filter (BHPF, order n = 1, 2, ...)
- Gaussian High-Pass Filter (GHPF)
- Frequency-Domain Laplacian Filter: H(u, v) = -4 * pi^2 * D(u, v)^2
- Unsharp Masking (Gaussian mask, k = 1.0)
- Highboost Filtering (Gaussian mask, k > 1.0)
- Homomorphic Filtering (illumination-reflectance log-domain filtering)
"""

from __future__ import annotations

import numpy as np


def compute_centered_dft(image: np.ndarray) -> np.ndarray:
    """Compute the 2D DFT of a grayscale image and shift DC to the center.

    Args:
        image: 2D grayscale image array of shape (M, N).

    Returns:
        Complex 2D numpy array with zero frequency (DC) at (M // 2, N // 2).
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


def inverse_centered_dft_float(shifted_spectrum: np.ndarray) -> np.ndarray:
    """Shift spectrum back and compute the real spatial-domain float64 image."""
    unshifted = np.fft.ifftshift(shifted_spectrum)
    spatial = np.fft.ifft2(unshifted)
    return np.real(spatial)


def inverse_centered_dft(shifted_spectrum: np.ndarray) -> np.ndarray:
    """Shift spectrum back and compute the clipped spatial-domain uint8 image."""
    spatial_real = inverse_centered_dft_float(shifted_spectrum)
    return np.clip(np.rint(spatial_real), 0, 255).astype(np.uint8)


def distance_matrix(shape: tuple[int, int]) -> np.ndarray:
    """Compute Euclidean distance D(u, v) from the centered frequency origin."""
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    u = np.arange(rows, dtype=np.float64)[:, None]
    v = np.arange(cols, dtype=np.float64)[None, :]
    return np.sqrt((u - crow) ** 2 + (v - ccol) ** 2)


def ideal_highpass_filter(shape: tuple[int, int], d0: float) -> np.ndarray:
    """Create an Ideal High-Pass Filter (IHPF) transfer function H(u, v)."""
    if d0 <= 0:
        raise ValueError(f"Cutoff frequency d0 must be positive, got {d0}.")
    d = distance_matrix(shape)
    return (d > d0).astype(np.float64)


def butterworth_highpass_filter(
    shape: tuple[int, int], d0: float, n: int = 1
) -> np.ndarray:
    """Create a Butterworth High-Pass Filter (BHPF) of order n."""
    if d0 <= 0:
        raise ValueError(f"Cutoff frequency d0 must be positive, got {d0}.")
    if n < 1:
        raise ValueError(f"Butterworth order n must be >= 1, got {n}.")
    d = distance_matrix(shape)
    # Using 1 - BLPF avoids division by zero at DC (D = 0) and gives exact H(0,0) = 0.
    return 1.0 - 1.0 / (1.0 + np.power(d / float(d0), 2 * n))


def gaussian_highpass_filter(shape: tuple[int, int], d0: float) -> np.ndarray:
    """Create a Gaussian High-Pass Filter (GHPF) transfer function H(u, v)."""
    if d0 <= 0:
        raise ValueError(f"Cutoff frequency d0 must be positive, got {d0}.")
    d = distance_matrix(shape)
    return 1.0 - np.exp(-(d ** 2) / (2.0 * (float(d0) ** 2)))


def laplacian_frequency_filter(shape: tuple[int, int]) -> np.ndarray:
    """Create the frequency-domain Laplacian transfer function H(u, v) = -4 * pi^2 * D^2."""
    d = distance_matrix(shape)
    return -4.0 * (np.pi ** 2) * (d ** 2)


def sharpen_with_highpass(
    image: np.ndarray,
    hp_kernel: np.ndarray,
    boost: float = 1.0,
    shifted_dft: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sharpen a 2D grayscale image using high-frequency emphasis: H_sharp = 1 + boost * H_hp.

    Equivalent in the spatial domain to: g(x, y) = f(x, y) + boost * f_hp(x, y).

    Returns:
        (sharpened_uint8, highpass_response_float, sharpened_shifted_spectrum)
    """
    if image.shape != hp_kernel.shape:
        raise ValueError(
            f"Image shape {image.shape} does not match filter shape {hp_kernel.shape}."
        )
    if boost < 0:
        raise ValueError(f"Sharpening boost must be non-negative, got {boost}.")
    if shifted_dft is None:
        shifted_dft = compute_centered_dft(image)

    hp_spectrum = shifted_dft * hp_kernel
    hp_spatial = inverse_centered_dft_float(hp_spectrum)

    sharpen_kernel = 1.0 + float(boost) * hp_kernel
    sharpened_spectrum = shifted_dft * sharpen_kernel
    sharpened_img = inverse_centered_dft(sharpened_spectrum)
    return sharpened_img, hp_spatial, sharpened_spectrum


def sharpen_with_laplacian(
    image: np.ndarray,
    laplacian_kernel: np.ndarray | None = None,
    c: float = 1.0,
    shifted_dft_norm: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sharpen a 2D grayscale image with the frequency-domain Laplacian (Gonzalez & Woods).

    Computes del^2 f(x, y) = IDFT{ -4*pi^2*D^2(u, v) * F(u, v) } on f in [0, 1],
    normalizes del^2 f by max(|del^2 f|), and computes:
        g(x, y) = f(x, y) - c * (del^2 f / max|del^2 f|)

    Returns:
        (sharpened_uint8, normalized_laplacian_float, laplacian_shifted_spectrum)
    """
    if image.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image, got shape {image.shape}.")
    if laplacian_kernel is None:
        laplacian_kernel = laplacian_frequency_filter(image.shape)
    if image.shape != laplacian_kernel.shape:
        raise ValueError(
            f"Image shape {image.shape} does not match filter shape {laplacian_kernel.shape}."
        )
    if c < 0:
        raise ValueError(f"Laplacian sharpening weight c must be non-negative, got {c}.")

    f_norm = image.astype(np.float64) / 255.0
    if shifted_dft_norm is None:
        shifted_dft_norm = compute_centered_dft(f_norm)

    lap_spectrum = shifted_dft_norm * laplacian_kernel
    lap_spatial = inverse_centered_dft_float(lap_spectrum)
    max_abs = float(np.max(np.abs(lap_spatial)))
    lap_norm = lap_spatial / max_abs if max_abs > 0.0 else lap_spatial

    sharpened_norm = f_norm - float(c) * lap_norm
    sharpened_img = np.clip(np.rint(sharpened_norm * 255.0), 0, 255).astype(np.uint8)
    return sharpened_img, lap_norm, lap_spectrum


def unsharp_masking_filter(shape: tuple[int, int], d0: float) -> np.ndarray:
    """Create a frequency-domain Unsharp Masking transfer function H(u, v) = 1 + H_GHP(u, v)."""
    return 1.0 + gaussian_highpass_filter(shape, d0)


def highboost_filter(
    shape: tuple[int, int], d0: float, k: float = 2.0
) -> np.ndarray:
    """Create a frequency-domain Highboost transfer function H(u, v) = 1 + k * H_GHP(u, v)."""
    if k <= 1.0:
        raise ValueError(f"Highboost factor k must be > 1.0, got {k}.")
    return 1.0 + float(k) * gaussian_highpass_filter(shape, d0)


def homomorphic_filter(
    shape: tuple[int, int],
    d0: float,
    gamma_l: float = 0.5,
    gamma_h: float = 2.0,
    c: float = 1.0,
) -> np.ndarray:
    """Create a Homomorphic filter transfer function H(u, v).

    H(u, v) = (gamma_h - gamma_l) * [1 - exp(-c * D^2(u, v) / D0^2)] + gamma_l
    """
    if d0 <= 0:
        raise ValueError(f"Cutoff frequency d0 must be positive, got {d0}.")
    if gamma_l <= 0 or gamma_h <= gamma_l:
        raise ValueError(
            f"Expected 0 < gamma_l < gamma_h, got gamma_l={gamma_l}, gamma_h={gamma_h}."
        )
    if c <= 0:
        raise ValueError(f"Slope constant c must be positive, got {c}.")
    d = distance_matrix(shape)
    return (float(gamma_h) - float(gamma_l)) * (
        1.0 - np.exp(-float(c) * (d ** 2) / (float(d0) ** 2))
    ) + float(gamma_l)


def apply_unsharp_masking(
    image: np.ndarray,
    d0: float,
    shifted_dft: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sharpen a 2D grayscale image via frequency-domain Unsharp Masking (k = 1.0)."""
    hp_kernel = gaussian_highpass_filter(image.shape, d0)
    return sharpen_with_highpass(image, hp_kernel, boost=1.0, shifted_dft=shifted_dft)


def apply_highboost_filtering(
    image: np.ndarray,
    d0: float,
    k: float = 2.0,
    shifted_dft: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sharpen a 2D grayscale image via frequency-domain Highboost Filtering (k > 1.0)."""
    if k <= 1.0:
        raise ValueError(f"Highboost factor k must be > 1.0, got {k}.")
    hp_kernel = gaussian_highpass_filter(image.shape, d0)
    return sharpen_with_highpass(image, hp_kernel, boost=k, shifted_dft=shifted_dft)


def apply_homomorphic_filtering(
    image: np.ndarray,
    d0: float,
    gamma_l: float = 0.5,
    gamma_h: float = 2.0,
    c: float = 1.0,
    homo_kernel: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply Homomorphic Filtering in the log-frequency domain.

    Computes z = ln(1 + f) on f in [0, 255], filters Z(u, v) by H_homo(u, v),
    restores the global DC mean offset in log space so overall brightness is
    preserved, and maps back via expm1(s).

    Returns:
        (filtered_uint8, log_filtered_float, filtered_shifted_spectrum)
    """
    if image.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image, got shape {image.shape}.")
    if homo_kernel is None:
        homo_kernel = homomorphic_filter(
            image.shape, d0, gamma_l=gamma_l, gamma_h=gamma_h, c=c
        )
    if image.shape != homo_kernel.shape:
        raise ValueError(
            f"Image shape {image.shape} does not match filter shape {homo_kernel.shape}."
        )

    z = np.log1p(image.astype(np.float64))
    z_dft = compute_centered_dft(z)
    filtered_spectrum = z_dft * homo_kernel
    s = inverse_centered_dft_float(filtered_spectrum)

    # Preserve global log-luminance DC so gamma_l < 1 compresses spatial
    # illumination gradients without darkening the entire image.
    s_adjusted = s + (1.0 - float(gamma_l)) * float(np.mean(z))
    g_spatial = np.expm1(np.clip(s_adjusted, -10.0, 10.0))
    filtered_img = np.clip(np.rint(g_spatial), 0, 255).astype(np.uint8)
    return filtered_img, s_adjusted, filtered_spectrum
