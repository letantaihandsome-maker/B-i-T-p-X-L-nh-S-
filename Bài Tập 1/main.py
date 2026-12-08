"""Main pipeline for Exercise 1: Smoothing Filters in the Frequency Domain.

Steps implemented:
1. Create/load the 15-image mini dataset in `mini_dataset/`.
2. Compute 2D DFT and shift DC to the center (`fft2` + `fftshift`).
3. Build Ideal, Butterworth (n = 2, 4), and Gaussian low-pass filters.
4. Apply each filter with D0 in {10, 30, 60}.
5. Save outputs into 3 filter folders under `filtered_dataset/` and generate
   visual comparisons and metrics in `visualizations/`.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from create_dataset import generate_mini_dataset
from frequency_filters import (
    butterworth_lowpass_filter,
    compute_centered_dft,
    compute_magnitude_spectrum,
    gaussian_lowpass_filter,
    ideal_lowpass_filter,
    inverse_centered_dft,
)

D0_VALUES: tuple[int, ...] = (10, 30, 60)
BUTTERWORTH_ORDERS: tuple[int, ...] = (2, 4)
SUPPORTED_EXTENSIONS: set[str] = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class FilterVariant:
    """Single filter configuration applied to each image."""

    folder_name: str
    variant_label: str
    file_tag: str
    kernel_fn: Callable[[tuple[int, int]], np.ndarray]


def build_filter_variants(
    d0_values: tuple[int, ...] = D0_VALUES,
    butterworth_orders: tuple[int, ...] = BUTTERWORTH_ORDERS,
) -> list[FilterVariant]:
    """Build the ordered list of all smoothing filter configurations."""
    variants: list[FilterVariant] = []
    for d0 in d0_values:
        variants.append(
            FilterVariant(
                folder_name="Ideal_Lowpass",
                variant_label=f"Ideal (D0={d0})",
                file_tag=f"ILPF_D0_{d0}",
                kernel_fn=lambda shape, cutoff=d0: ideal_lowpass_filter(shape, cutoff),
            )
        )
    for n in butterworth_orders:
        for d0 in d0_values:
            variants.append(
                FilterVariant(
                    folder_name="Butterworth_Lowpass",
                    variant_label=f"Butterworth n={n} (D0={d0})",
                    file_tag=f"BLPF_n{n}_D0_{d0}",
                    kernel_fn=lambda shape, cutoff=d0, order=n: butterworth_lowpass_filter(
                        shape, cutoff, n=order
                    ),
                )
            )
    for d0 in d0_values:
        variants.append(
            FilterVariant(
                folder_name="Gaussian_Lowpass",
                variant_label=f"Gaussian (D0={d0})",
                file_tag=f"GLPF_D0_{d0}",
                kernel_fn=lambda shape, cutoff=d0: gaussian_lowpass_filter(shape, cutoff),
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


def compute_mse_psnr(original: np.ndarray, processed: np.ndarray) -> tuple[float, float]:
    """Compute MSE and PSNR (dB) between two uint8 grayscale images."""
    diff = original.astype(np.float64) - processed.astype(np.float64)
    mse = float(np.mean(diff ** 2))
    if mse == 0.0:
        return 0.0, float("inf")
    psnr = float(10.0 * np.log10((255.0 ** 2) / mse))
    return mse, psnr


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
    """Plot all 15 dataset images in a 3x5 overview figure."""
    cols = 5
    rows = int(np.ceil(len(image_paths) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3 * rows))
    axes_flat = np.atleast_1d(axes).ravel()
    for idx, ax in enumerate(axes_flat):
        if idx < len(image_paths):
            img = load_grayscale_image(image_paths[idx])
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.set_title(image_paths[idx].stem, fontsize=9)
        ax.axis("off")
    fig.suptitle("Mini Dataset (15 Original Grayscale Images)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_filter_transfer_plot(shape: tuple[int, int], out_path: Path) -> None:
    """Plot 2D transfer functions and 1D radial cross-sections for all filters."""
    fig, axes = plt.subplots(4, 3, figsize=(11, 13))
    rows_spec = [
        ("Ideal LPF", lambda d0: ideal_lowpass_filter(shape, d0)),
        ("Butterworth LPF (n=2)", lambda d0: butterworth_lowpass_filter(shape, d0, n=2)),
        ("Butterworth LPF (n=4)", lambda d0: butterworth_lowpass_filter(shape, d0, n=4)),
        ("Gaussian LPF", lambda d0: gaussian_lowpass_filter(shape, d0)),
    ]
    for r, (label, fn) in enumerate(rows_spec):
        for c, d0 in enumerate(D0_VALUES):
            kernel = fn(d0)
            ax = axes[r, c]
            ax.imshow(kernel, cmap="viridis", vmin=0.0, vmax=1.0)
            ax.set_title(f"{label}\nD0 = {d0}", fontsize=9)
            ax.axis("off")
    fig.suptitle("Low-Pass Filter Transfer Functions H(u, v)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_image_comparison(
    stem: str,
    original: np.ndarray,
    spectrum_vis: np.ndarray,
    filtered_results: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Save a visual grid comparing original, spectrum, and all 12 filtered outputs."""
    row_keys = [
        ("Ideal", ["ILPF_D0_10", "ILPF_D0_30", "ILPF_D0_60"]),
        ("Butterworth n=2", ["BLPF_n2_D0_10", "BLPF_n2_D0_30", "BLPF_n2_D0_60"]),
        ("Butterworth n=4", ["BLPF_n4_D0_10", "BLPF_n4_D0_30", "BLPF_n4_D0_60"]),
        ("Gaussian", ["GLPF_D0_10", "GLPF_D0_30", "GLPF_D0_60"]),
    ]

    fig, axes = plt.subplots(5, 3, figsize=(10.5, 16))
    axes[0, 0].imshow(original, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("Original Image", fontsize=9, fontweight="bold")
    axes[0, 1].imshow(spectrum_vis, cmap="gray", vmin=0, vmax=255)
    axes[0, 1].set_title("Centered DFT Spectrum\nlog(1 + |F(u,v)|)", fontsize=9, fontweight="bold")
    axes[0, 2].axis("off")

    for r_idx, (title_prefix, tags) in enumerate(row_keys, start=1):
        for c_idx, tag in enumerate(tags):
            d0 = D0_VALUES[c_idx]
            ax = axes[r_idx, c_idx]
            ax.imshow(filtered_results[tag], cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"{title_prefix} | D0={d0}", fontsize=9)

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(f"Frequency-Domain Smoothing: {stem}", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def run_pipeline(
    dataset_dir: Path,
    output_dir: Path,
    vis_dir: Path,
    regenerate_dataset: bool = False,
) -> dict[str, int]:
    """Execute the full frequency-domain smoothing workflow."""
    if regenerate_dataset or len(list_dataset_images(dataset_dir)) < 15:
        generate_mini_dataset(dataset_dir)

    image_paths = list_dataset_images(dataset_dir)
    if not image_paths:
        raise FileNotFoundError(f"No images found in {dataset_dir}.")

    variants = build_filter_variants()
    # Create the 3 output filter folders
    for folder in ("Ideal_Lowpass", "Butterworth_Lowpass", "Gaussian_Lowpass"):
        (output_dir / folder).mkdir(parents=True, exist_ok=True)

    # Cache filter kernels by (image_shape, file_tag) so identically sized images reuse kernels
    kernel_cache: dict[tuple[tuple[int, int], str], np.ndarray] = {}
    metrics_rows: list[list[str]] = []
    counts_by_folder: dict[str, int] = {
        "Ideal_Lowpass": 0,
        "Butterworth_Lowpass": 0,
        "Gaussian_Lowpass": 0,
    }

    first_shape: tuple[int, int] | None = None
    for img_path in image_paths:
        img = load_grayscale_image(img_path)
        if first_shape is None:
            first_shape = img.shape

        shifted_dft = compute_centered_dft(img)
        spectrum_vis = compute_magnitude_spectrum(shifted_dft)
        filtered_results: dict[str, np.ndarray] = {}

        for variant in variants:
            cache_key = (img.shape, variant.file_tag)
            if cache_key not in kernel_cache:
                kernel_cache[cache_key] = variant.kernel_fn(img.shape)
            kernel = kernel_cache[cache_key]

            filtered_spectrum = shifted_dft * kernel
            filtered_img = inverse_centered_dft(filtered_spectrum)
            filtered_results[variant.file_tag] = filtered_img

            out_file = (
                output_dir / variant.folder_name / f"{img_path.stem}_{variant.file_tag}.png"
            )
            save_grayscale_image(out_file, filtered_img)
            counts_by_folder[variant.folder_name] += 1

            mse, psnr = compute_mse_psnr(img, filtered_img)
            metrics_rows.append(
                [
                    img_path.name,
                    variant.folder_name,
                    variant.variant_label,
                    f"{mse:.2f}",
                    f"{psnr:.2f}",
                ]
            )

        save_image_comparison(
            img_path.stem,
            img,
            spectrum_vis,
            filtered_results,
            vis_dir / "comparisons" / f"{img_path.stem}_comparison.png",
        )

    save_mini_dataset_overview(image_paths, vis_dir / "00_mini_dataset_overview.png")
    if first_shape is not None:
        save_filter_transfer_plot(first_shape, vis_dir / "01_filter_transfer_functions.png")

    metrics_csv = vis_dir / "metrics_summary.csv"
    metrics_csv.parent.mkdir(parents=True, exist_ok=True)
    with metrics_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "filter_folder", "filter_variant", "mse", "psnr_db"])
        writer.writerows(metrics_rows)

    return counts_by_folder


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bai Tap 1 - Loc lam min trong mien tan so (ILPF, BLPF n=2,4, GLPF)."
    )
    base_dir = Path(__file__).resolve().parent
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=base_dir / "mini_dataset",
        help="Thu muc chua 15 anh goc (mac dinh: ./mini_dataset).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=base_dir / "filtered_dataset",
        help="Thu muc luu dataset moi voi 3 thu muc bo loc (mac dinh: ./filtered_dataset).",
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
        help="Tao lai 15 anh trong mini_dataset ngay ca khi da ton tai.",
    )
    args = parser.parse_args()

    counts = run_pipeline(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        vis_dir=args.vis_dir,
        regenerate_dataset=args.regenerate_dataset,
    )
    total = sum(counts.values())
    print("Hoan thanh loc lam min trong mien tan so!")
    print(f"- Mini dataset: {len(list_dataset_images(args.dataset_dir))} anh")
    for folder, count in counts.items():
        print(f"- {args.output_dir / folder}: {count} anh")
    print(f"- Tong so anh da tao trong dataset moi: {total}")
    print(f"- Hinh minh hoa & CSV: {args.vis_dir}")


if __name__ == "__main__":
    main()
