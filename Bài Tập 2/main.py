"""Main pipeline for Exercise 2: Sharpening Filters in the Frequency Domain.

Steps implemented:
1. Create/load the 10-image lightly blurred mini dataset in `mini_dataset/`.
2. Compute 2D DFT and shift DC to the center (`fft2` + `fftshift`).
3. Build and apply:
   - Ideal High-Pass Filter (IHPF) with D0 in {10, 30, 60}
   - Butterworth High-Pass Filter (BHPF, n = 1, 2) with D0 in {10, 30, 60}
   - Gaussian High-Pass Filter (GHPF) with D0 in {10, 30, 60}
   - Frequency-Domain Laplacian Filter H(u, v) = -4 * pi^2 * D(u, v)^2
     with sharpening weights c in {0.5, 1.0, 1.5}
   - Unsharp Masking (Gaussian mask, k = 1.0) with D0 in {10, 30, 60}
   - Highboost Filtering (Gaussian mask, k = 2.0) with D0 in {10, 30, 60}
   - Homomorphic Filtering (gamma_L = 0.5, gamma_H = 2.0, c = 1.0) with D0 in {10, 30, 60}
4. Save sharpened outputs into 7 filter folders under `filtered_dataset/` and
   generate visual comparisons, transfer function plots, and `metrics_summary.csv`
   in `visualizations/`.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from create_dataset import generate_mini_dataset
from frequency_filters import (
    apply_homomorphic_filtering,
    butterworth_highpass_filter,
    compute_centered_dft,
    compute_magnitude_spectrum,
    gaussian_highpass_filter,
    homomorphic_filter,
    ideal_highpass_filter,
    laplacian_frequency_filter,
    sharpen_with_highpass,
    sharpen_with_laplacian,
)

D0_VALUES: tuple[int, ...] = (10, 30, 60)
BUTTERWORTH_ORDERS: tuple[int, ...] = (1, 2)
LAPLACIAN_WEIGHTS: tuple[float, ...] = (0.5, 1.0, 1.5)
HIGHPASS_BOOST: float = 1.0
HIGHBOOST_K: float = 2.0
HOMO_GAMMA_L: float = 0.5
HOMO_GAMMA_H: float = 2.0
HOMO_C: float = 1.0
SUPPORTED_EXTENSIONS: set[str] = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
FILTER_FOLDERS: tuple[str, ...] = (
    "Ideal_Highpass",
    "Butterworth_Highpass",
    "Gaussian_Highpass",
    "Laplace_Frequency",
    "Unsharp_Masking",
    "Highboost_Filtering",
    "Homomorphic_Filtering",
)


@dataclass(frozen=True)
class FilterVariant:
    """Single sharpening filter configuration applied to each image."""

    folder_name: str
    variant_label: str
    file_tag: str
    kind: str  # "highpass", "laplace", or "homomorphic"
    kernel_fn: Callable[[tuple[int, int]], np.ndarray]
    param_value: float
    d0_value: float = 0.0


def build_filter_variants(
    d0_values: tuple[int, ...] = D0_VALUES,
    butterworth_orders: tuple[int, ...] = BUTTERWORTH_ORDERS,
    laplacian_weights: tuple[float, ...] = LAPLACIAN_WEIGHTS,
    boost: float = HIGHPASS_BOOST,
) -> list[FilterVariant]:
    """Build the ordered list of all frequency-domain sharpening configurations."""
    variants: list[FilterVariant] = []
    for d0 in d0_values:
        variants.append(
            FilterVariant(
                folder_name="Ideal_Highpass",
                variant_label=f"Ideal HP (D0={d0})",
                file_tag=f"IHPF_D0_{d0}",
                kind="highpass",
                kernel_fn=lambda shape, cutoff=d0: ideal_highpass_filter(shape, cutoff),
                param_value=boost,
            )
        )
    for n in butterworth_orders:
        for d0 in d0_values:
            variants.append(
                FilterVariant(
                    folder_name="Butterworth_Highpass",
                    variant_label=f"Butterworth HP n={n} (D0={d0})",
                    file_tag=f"BHPF_n{n}_D0_{d0}",
                    kind="highpass",
                    kernel_fn=lambda shape, cutoff=d0, order=n: butterworth_highpass_filter(
                        shape, cutoff, n=order
                    ),
                    param_value=boost,
                )
            )
    for d0 in d0_values:
        variants.append(
            FilterVariant(
                folder_name="Gaussian_Highpass",
                variant_label=f"Gaussian HP (D0={d0})",
                file_tag=f"GHPF_D0_{d0}",
                kind="highpass",
                kernel_fn=lambda shape, cutoff=d0: gaussian_highpass_filter(shape, cutoff),
                param_value=boost,
            )
        )
    for c in laplacian_weights:
        c_tag = str(c).replace(".", "_")
        variants.append(
            FilterVariant(
                folder_name="Laplace_Frequency",
                variant_label=f"Laplace Freq (c={c:g})",
                file_tag=f"Laplace_c_{c_tag}",
                kind="laplace",
                kernel_fn=laplacian_frequency_filter,
                param_value=c,
            )
        )
    for d0 in d0_values:
        variants.append(
            FilterVariant(
                folder_name="Unsharp_Masking",
                variant_label=f"Unsharp Masking k=1 (D0={d0})",
                file_tag=f"UM_D0_{d0}",
                kind="highpass",
                kernel_fn=lambda shape, cutoff=d0: gaussian_highpass_filter(shape, cutoff),
                param_value=1.0,
                d0_value=float(d0),
            )
        )
    hb_tag = str(HIGHBOOST_K).replace(".", "_")
    for d0 in d0_values:
        variants.append(
            FilterVariant(
                folder_name="Highboost_Filtering",
                variant_label=f"Highboost k={HIGHBOOST_K:g} (D0={d0})",
                file_tag=f"HB_k{hb_tag}_D0_{d0}",
                kind="highpass",
                kernel_fn=lambda shape, cutoff=d0: gaussian_highpass_filter(shape, cutoff),
                param_value=HIGHBOOST_K,
                d0_value=float(d0),
            )
        )
    for d0 in d0_values:
        variants.append(
            FilterVariant(
                folder_name="Homomorphic_Filtering",
                variant_label=f"Homomorphic (D0={d0})",
                file_tag=f"Homo_D0_{d0}",
                kind="homomorphic",
                kernel_fn=lambda shape, cutoff=d0: homomorphic_filter(
                    shape, cutoff, gamma_l=HOMO_GAMMA_L, gamma_h=HOMO_GAMMA_H, c=HOMO_C
                ),
                param_value=HOMO_C,
                d0_value=float(d0),
            )
        )
    return variants


def load_grayscale_image(path: Path) -> np.ndarray:
    """Read an image from disk as a 2D uint8 grayscale array (Unicode-safe)."""
    with Image.open(path) as img:
        return np.asarray(img.convert("L"), dtype=np.uint8)


def save_grayscale_image(path: Path, image: np.ndarray) -> None:
    """Write a 2D uint8 grayscale array to disk (Unicode-safe)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image, mode="L").save(path)


def compute_sharpness_metrics(
    blurred_input: np.ndarray, sharpened: np.ndarray
) -> tuple[float, float, float, float]:
    """Compute Laplacian variance, Tenengrad, Tenengrad gain, and PSNR vs input."""
    lap_var = float(cv2.Laplacian(sharpened, cv2.CV_64F).var())

    gx_in = cv2.Sobel(blurred_input, cv2.CV_64F, 1, 0, ksize=3)
    gy_in = cv2.Sobel(blurred_input, cv2.CV_64F, 0, 1, ksize=3)
    ten_in = float(np.mean(gx_in ** 2 + gy_in ** 2))

    gx_out = cv2.Sobel(sharpened, cv2.CV_64F, 1, 0, ksize=3)
    gy_out = cv2.Sobel(sharpened, cv2.CV_64F, 0, 1, ksize=3)
    ten_out = float(np.mean(gx_out ** 2 + gy_out ** 2))

    gain = ten_out / ten_in if ten_in > 0.0 else 1.0

    diff = blurred_input.astype(np.float64) - sharpened.astype(np.float64)
    mse = float(np.mean(diff ** 2))
    psnr = float("inf") if mse == 0.0 else float(10.0 * np.log10((255.0 ** 2) / mse))
    return lap_var, ten_out, gain, psnr


def list_dataset_images(dataset_dir: Path) -> list[Path]:
    """Return sorted image file paths inside `dataset_dir`."""
    if not dataset_dir.exists():
        return []
    return sorted(
        p
        for p in dataset_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def save_mini_dataset_overview(image_paths: list[Path], out_path: Path) -> None:
    """Plot all 10 blurred dataset images in a 2x5 overview figure."""
    cols = 5
    rows = int(np.ceil(len(image_paths) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3.1 * rows))
    axes_flat = np.atleast_1d(axes).ravel()
    for idx, ax in enumerate(axes_flat):
        if idx < len(image_paths):
            img = load_grayscale_image(image_paths[idx])
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.set_title(image_paths[idx].stem, fontsize=9)
        ax.axis("off")
    fig.suptitle(
        "Mini Dataset (10 Lightly Blurred Grayscale Images)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_filter_transfer_plot(shape: tuple[int, int], out_path: Path) -> None:
    """Plot 2D transfer functions for all frequency-domain sharpening filters."""
    fig, axes = plt.subplots(7, 3, figsize=(11, 22))
    rows_spec = [
        ("Ideal HPF", lambda d0: ideal_highpass_filter(shape, d0), 0.0, 1.0, "viridis"),
        ("Butterworth HPF (n=1)", lambda d0: butterworth_highpass_filter(shape, d0, n=1), 0.0, 1.0, "viridis"),
        ("Butterworth HPF (n=2)", lambda d0: butterworth_highpass_filter(shape, d0, n=2), 0.0, 1.0, "viridis"),
        ("Gaussian HPF", lambda d0: gaussian_highpass_filter(shape, d0), 0.0, 1.0, "viridis"),
        (
            f"Highboost (1 + {HIGHBOOST_K:g}*GHPF)",
            lambda d0: 1.0 + HIGHBOOST_K * gaussian_highpass_filter(shape, d0),
            1.0,
            1.0 + HIGHBOOST_K,
            "plasma",
        ),
        (
            f"Homomorphic (gL={HOMO_GAMMA_L}, gH={HOMO_GAMMA_H})",
            lambda d0: homomorphic_filter(
                shape, d0, gamma_l=HOMO_GAMMA_L, gamma_h=HOMO_GAMMA_H, c=HOMO_C
            ),
            HOMO_GAMMA_L,
            HOMO_GAMMA_H,
            "magma",
        ),
    ]
    for r, (label, fn, vmin, vmax, cmap) in enumerate(rows_spec):
        for c, d0 in enumerate(D0_VALUES):
            kernel = fn(d0)
            ax = axes[r, c]
            ax.imshow(kernel, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(f"{label}\nD0 = {d0}", fontsize=9)
            ax.axis("off")

    # Row 6: Frequency-Domain Laplacian magnitude & 1D radial profile comparisons
    lap_mag = np.abs(laplacian_frequency_filter(shape))
    lap_norm = lap_mag / lap_mag.max() if lap_mag.max() > 0 else lap_mag
    axes[6, 0].imshow(lap_norm, cmap="inferno", vmin=0.0, vmax=1.0)
    axes[6, 0].set_title("Laplacian |H(u,v)| = 4*pi^2*D^2\n(Normalized)", fontsize=9)
    axes[6, 0].axis("off")

    d_max = shape[1] // 2
    r_axis = np.arange(d_max, dtype=np.float64)
    d0_ref = 30.0
    ghp_1d = 1.0 - np.exp(-(r_axis ** 2) / (2.0 * d0_ref ** 2))
    axes[6, 1].plot(r_axis, (r_axis > d0_ref).astype(float), label="Ideal HP")
    axes[6, 1].plot(r_axis, 1.0 - 1.0 / (1.0 + (r_axis / d0_ref) ** 2), label="Butterworth n=1")
    axes[6, 1].plot(r_axis, 1.0 - 1.0 / (1.0 + (r_axis / d0_ref) ** 4), label="Butterworth n=2")
    axes[6, 1].plot(r_axis, ghp_1d, label="Gaussian HP")
    axes[6, 1].set_title("1D High-Pass Profile (D0=30)", fontsize=9)
    axes[6, 1].set_xlabel("D(u, v)")
    axes[6, 1].set_ylabel("H(u, v)")
    axes[6, 1].legend(fontsize=7, loc="lower right")
    axes[6, 1].grid(alpha=0.3)

    homo_1d = (HOMO_GAMMA_H - HOMO_GAMMA_L) * (
        1.0 - np.exp(-HOMO_C * (r_axis ** 2) / (d0_ref ** 2))
    ) + HOMO_GAMMA_L
    axes[6, 2].plot(r_axis, 1.0 + ghp_1d, label="Unsharp (k=1)")
    axes[6, 2].plot(r_axis, 1.0 + HIGHBOOST_K * ghp_1d, label=f"Highboost (k={HIGHBOOST_K:g})")
    axes[6, 2].plot(r_axis, homo_1d, label="Homomorphic")
    axes[6, 2].set_title("1D Sharpening & Homomorphic (D0=30)", fontsize=9)
    axes[6, 2].set_xlabel("D(u, v)")
    axes[6, 2].set_ylabel("H(u, v)")
    axes[6, 2].legend(fontsize=7, loc="lower right")
    axes[6, 2].grid(alpha=0.3)

    fig.suptitle(
        "Frequency-Domain Sharpening & Homomorphic Transfer Functions H(u, v)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_image_comparison(
    stem: str,
    blurred_input: np.ndarray,
    spectrum_vis: np.ndarray,
    lap_response_vis: np.ndarray,
    sharpened_results: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Save a visual grid comparing blurred input, spectrum, Laplacian, and all 24 sharpened outputs."""
    hb_tag = str(HIGHBOOST_K).replace(".", "_")
    row_specs = [
        ("Ideal HP", ["IHPF_D0_10", "IHPF_D0_30", "IHPF_D0_60"], [f"D0={d}" for d in D0_VALUES]),
        (
            "Butterworth n=1",
            ["BHPF_n1_D0_10", "BHPF_n1_D0_30", "BHPF_n1_D0_60"],
            [f"D0={d}" for d in D0_VALUES],
        ),
        (
            "Butterworth n=2",
            ["BHPF_n2_D0_10", "BHPF_n2_D0_30", "BHPF_n2_D0_60"],
            [f"D0={d}" for d in D0_VALUES],
        ),
        ("Gaussian HP", ["GHPF_D0_10", "GHPF_D0_30", "GHPF_D0_60"], [f"D0={d}" for d in D0_VALUES]),
        (
            "Laplace Freq",
            [f"Laplace_c_{str(c).replace('.', '_')}" for c in LAPLACIAN_WEIGHTS],
            [f"c={c:g}" for c in LAPLACIAN_WEIGHTS],
        ),
        (
            "Unsharp Mask (k=1)",
            ["UM_D0_10", "UM_D0_30", "UM_D0_60"],
            [f"D0={d}" for d in D0_VALUES],
        ),
        (
            f"Highboost (k={HIGHBOOST_K:g})",
            [f"HB_k{hb_tag}_D0_{d}" for d in D0_VALUES],
            [f"D0={d}" for d in D0_VALUES],
        ),
        (
            "Homomorphic",
            ["Homo_D0_10", "Homo_D0_30", "Homo_D0_60"],
            [f"D0={d}" for d in D0_VALUES],
        ),
    ]

    fig, axes = plt.subplots(9, 3, figsize=(10.5, 28))
    axes[0, 0].imshow(blurred_input, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("Blurred Input", fontsize=9, fontweight="bold")
    axes[0, 1].imshow(spectrum_vis, cmap="gray", vmin=0, vmax=255)
    axes[0, 1].set_title("Centered DFT Spectrum\nlog(1 + |F(u,v)|)", fontsize=9, fontweight="bold")
    axes[0, 2].imshow(lap_response_vis, cmap="gray", vmin=0, vmax=255)
    axes[0, 2].set_title("Laplacian Response\n|del^2 f| (Scaled)", fontsize=9, fontweight="bold")

    for r_idx, (title_prefix, tags, param_labels) in enumerate(row_specs, start=1):
        for c_idx, (tag, p_label) in enumerate(zip(tags, param_labels)):
            ax = axes[r_idx, c_idx]
            ax.imshow(sharpened_results[tag], cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"{title_prefix} | {p_label}", fontsize=9)

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(f"Frequency-Domain Sharpening: {stem}", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.98))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def run_pipeline(
    dataset_dir: Path,
    output_dir: Path,
    vis_dir: Path,
    regenerate_dataset: bool = False,
) -> dict[str, int]:
    """Execute the full frequency-domain sharpening workflow."""
    if regenerate_dataset or len(list_dataset_images(dataset_dir)) < 10:
        generate_mini_dataset(dataset_dir)

    image_paths = list_dataset_images(dataset_dir)
    if not image_paths:
        raise FileNotFoundError(f"No images found in {dataset_dir}.")

    variants = build_filter_variants()
    for folder in FILTER_FOLDERS:
        (output_dir / folder).mkdir(parents=True, exist_ok=True)

    kernel_cache: dict[tuple[tuple[int, int], str], np.ndarray] = {}
    metrics_rows: list[list[str]] = []
    counts_by_folder: dict[str, int] = {folder: 0 for folder in FILTER_FOLDERS}

    first_shape: tuple[int, int] | None = None
    for img_path in image_paths:
        img = load_grayscale_image(img_path)
        if first_shape is None:
            first_shape = img.shape

        shifted_dft = compute_centered_dft(img)
        shifted_dft_norm = compute_centered_dft(img.astype(np.float64) / 255.0)
        spectrum_vis = compute_magnitude_spectrum(shifted_dft)
        sharpened_results: dict[str, np.ndarray] = {}
        lap_vis: np.ndarray | None = None

        for variant in variants:
            if variant.kind == "laplace":
                cache_key = (img.shape, "Laplace")
            elif variant.kind == "homomorphic":
                cache_key = (img.shape, f"Homomorphic_{int(variant.d0_value)}")
            elif variant.folder_name in ("Unsharp_Masking", "Highboost_Filtering"):
                cache_key = (img.shape, f"GHPF_D0_{int(variant.d0_value)}")
            else:
                cache_key = (img.shape, variant.file_tag)
            if cache_key not in kernel_cache:
                kernel_cache[cache_key] = variant.kernel_fn(img.shape)
            kernel = kernel_cache[cache_key]

            if variant.kind == "highpass":
                sharpened_img, _, _ = sharpen_with_highpass(
                    img,
                    kernel,
                    boost=variant.param_value,
                    shifted_dft=shifted_dft,
                )
            elif variant.kind == "homomorphic":
                sharpened_img, _, _ = apply_homomorphic_filtering(
                    img,
                    d0=variant.d0_value,
                    gamma_l=HOMO_GAMMA_L,
                    gamma_h=HOMO_GAMMA_H,
                    c=HOMO_C,
                    homo_kernel=kernel,
                )
            else:
                sharpened_img, lap_norm, _ = sharpen_with_laplacian(
                    img,
                    laplacian_kernel=kernel,
                    c=variant.param_value,
                    shifted_dft_norm=shifted_dft_norm,
                )
                if lap_vis is None:
                    lap_abs = np.abs(lap_norm)
                    max_lap = lap_abs.max()
                    scaled = (lap_abs / max_lap * 255.0) if max_lap > 0 else lap_abs
                    lap_vis = np.clip(np.rint(scaled), 0, 255).astype(np.uint8)

            sharpened_results[variant.file_tag] = sharpened_img

            out_file = (
                output_dir / variant.folder_name / f"{img_path.stem}_{variant.file_tag}.png"
            )
            save_grayscale_image(out_file, sharpened_img)
            counts_by_folder[variant.folder_name] += 1

            lap_var, tenengrad, gain, psnr = compute_sharpness_metrics(img, sharpened_img)
            metrics_rows.append(
                [
                    img_path.name,
                    variant.folder_name,
                    variant.variant_label,
                    f"{lap_var:.2f}",
                    f"{tenengrad:.2f}",
                    f"{gain:.2f}x",
                    f"{psnr:.2f}",
                ]
            )

        save_image_comparison(
            img_path.stem,
            img,
            spectrum_vis,
            lap_vis if lap_vis is not None else np.zeros_like(img),
            sharpened_results,
            vis_dir / "comparisons" / f"{img_path.stem}_comparison.png",
        )

    save_mini_dataset_overview(image_paths, vis_dir / "00_mini_dataset_overview.png")
    if first_shape is not None:
        save_filter_transfer_plot(first_shape, vis_dir / "01_filter_transfer_functions.png")

    metrics_csv = vis_dir / "metrics_summary.csv"
    metrics_csv.parent.mkdir(parents=True, exist_ok=True)
    with metrics_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "image",
                "filter_folder",
                "filter_variant",
                "laplacian_var",
                "tenengrad",
                "sharpness_gain",
                "psnr_vs_input_db",
            ]
        )
        writer.writerows(metrics_rows)

    return counts_by_folder


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bai Tap 2 - Loc lam net trong mien tan so (IHPF, BHPF n=1,2, GHPF, Laplace)."
    )
    base_dir = Path(__file__).resolve().parent
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=base_dir / "mini_dataset",
        help="Thu muc chua 10 anh mo nhe (mac dinh: ./mini_dataset).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=base_dir / "filtered_dataset",
        help="Thu muc luu dataset moi voi 4 thu muc bo loc (mac dinh: ./filtered_dataset).",
    )
    parser.add_argument(
        "--vis-dir",
        type=Path,
        default=base_dir / "visualizations",
        help="Thu muc luu hinh minh hoa va bang so lieu (mac dinh: ./visualizations).",
    )
    parser.add_argument(
        "--regenerate-dataset",
        action="store_true",
        help="Tao lai 10 anh trong mini_dataset ngay ca khi da ton tai.",
    )
    args = parser.parse_args()

    counts = run_pipeline(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        vis_dir=args.vis_dir,
        regenerate_dataset=args.regenerate_dataset,
    )
    total = sum(counts.values())
    print("Hoan thanh loc lam net trong mien tan so!")
    print(f"- Mini dataset: {len(list_dataset_images(args.dataset_dir))} anh")
    for folder, count in counts.items():
        print(f"- {args.output_dir / folder}: {count} anh")
    print(f"- Tong so anh da tao trong dataset moi: {total}")
    print(f"- Hinh minh hoa & CSV: {args.vis_dir}")


if __name__ == "__main__":
    main()
