"""Unit and integration tests for frequency-domain sharpening filters."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from create_dataset import generate_mini_dataset
from frequency_filters import (
    apply_highboost_filtering,
    apply_homomorphic_filtering,
    apply_unsharp_masking,
    butterworth_highpass_filter,
    compute_centered_dft,
    gaussian_highpass_filter,
    highboost_filter,
    homomorphic_filter,
    ideal_highpass_filter,
    inverse_centered_dft,
    laplacian_frequency_filter,
    sharpen_with_highpass,
    sharpen_with_laplacian,
    unsharp_masking_filter,
)
from main import list_dataset_images, run_pipeline


class TestSharpeningFilters(unittest.TestCase):
    def test_dft_roundtrip_exact(self) -> None:
        rng = np.random.default_rng(7)
        img = rng.integers(0, 256, size=(64, 65), dtype=np.uint8)
        shifted = compute_centered_dft(img)
        reconstructed = inverse_centered_dft(shifted)
        np.testing.assert_array_equal(img, reconstructed)

    def test_highpass_dc_blocking_and_bounds(self) -> None:
        shape = (64, 64)
        for kernel in (
            ideal_highpass_filter(shape, 10),
            butterworth_highpass_filter(shape, 10, n=1),
            butterworth_highpass_filter(shape, 10, n=2),
            gaussian_highpass_filter(shape, 10),
        ):
            self.assertAlmostEqual(float(kernel[32, 32]), 0.0, places=12)
            self.assertTrue(np.all((kernel >= 0.0) & (kernel <= 1.0)))

    def test_ideal_highpass_cutoff_boundary(self) -> None:
        kernel = ideal_highpass_filter((64, 64), d0=10)
        # Center (32, 32): distance 10 -> blocked (0.0), distance 11 -> passed (1.0)
        self.assertEqual(kernel[32, 42], 0.0)
        self.assertEqual(kernel[32, 43], 1.0)

    def test_butterworth_highpass_half_power_and_order_rolloff(self) -> None:
        b1 = butterworth_highpass_filter((100, 100), d0=20, n=1)
        b2 = butterworth_highpass_filter((100, 100), d0=20, n=2)
        # At D = D0 (offset 20 from center (50, 50)), H = 0.5
        self.assertAlmostEqual(float(b1[50, 70]), 0.5, places=12)
        self.assertAlmostEqual(float(b2[50, 70]), 0.5, places=12)
        # Inside stopband (D=10 < D0), n=2 attenuates more strongly than n=1
        self.assertLess(float(b2[50, 60]), float(b1[50, 60]))
        # Inside passband (D=40 > D0), n=2 passes more energy than n=1
        self.assertGreater(float(b2[50, 90]), float(b1[50, 90]))

    def test_gaussian_highpass_cutoff_value(self) -> None:
        g = gaussian_highpass_filter((100, 100), d0=20)
        self.assertAlmostEqual(float(g[50, 70]), float(1.0 - np.exp(-0.5)), places=12)

    def test_laplacian_frequency_transfer_function(self) -> None:
        lap = laplacian_frequency_filter((64, 64))
        self.assertAlmostEqual(float(lap[32, 32]), 0.0, places=12)
        self.assertTrue(np.all(lap <= 0.0))
        # At distance d=5 from center, H = -4 * pi^2 * 25
        expected = -4.0 * (np.pi ** 2) * 25.0
        self.assertAlmostEqual(float(lap[32, 37]), expected, places=9)

    def test_sharpening_increases_gradient_on_blurred_image(self) -> None:
        sharp = np.full((128, 128), 40, dtype=np.uint8)
        cv2.rectangle(sharp, (32, 32), (96, 96), 210, -1)
        blurred = cv2.GaussianBlur(sharp, (7, 7), sigmaX=1.8)

        def grad_energy(arr: np.ndarray) -> float:
            gx = cv2.Sobel(arr, cv2.CV_64F, 1, 0, ksize=3)
            gy = cv2.Sobel(arr, cv2.CV_64F, 0, 1, ksize=3)
            return float(np.mean(gx ** 2 + gy ** 2))

        base_energy = grad_energy(blurred)
        for kernel in (
            ideal_highpass_filter(blurred.shape, 20),
            butterworth_highpass_filter(blurred.shape, 20, n=1),
            butterworth_highpass_filter(blurred.shape, 20, n=2),
            gaussian_highpass_filter(blurred.shape, 20),
        ):
            out, _, _ = sharpen_with_highpass(blurred, kernel, boost=1.0)
            self.assertGreater(grad_energy(out), base_energy)

        lap_out, _, _ = sharpen_with_laplacian(blurred, c=1.0)
        self.assertGreater(grad_energy(lap_out), base_energy)

        um_out, _, _ = apply_unsharp_masking(blurred, d0=20)
        hb_out, _, _ = apply_highboost_filtering(blurred, d0=20, k=2.0)
        self.assertGreater(grad_energy(um_out), base_energy)
        self.assertGreater(grad_energy(hb_out), grad_energy(um_out))

    def test_homomorphic_sharpens_details_under_uneven_illumination(self) -> None:
        _, x = np.indices((128, 128), dtype=np.float64)
        illum = 0.35 + 0.65 * (x / 127.0)
        refl = np.full((128, 128), 180, dtype=np.uint8)
        cv2.putText(refl, "DIP", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 30, 3)
        img = np.clip(
            np.rint(cv2.GaussianBlur(illum * refl.astype(np.float64), (5, 5), 1.2)),
            0,
            255,
        ).astype(np.uint8)

        lap_in = float(cv2.Laplacian(img, cv2.CV_64F).var())
        homo_out, _, _ = apply_homomorphic_filtering(img, d0=15, gamma_l=0.5, gamma_h=2.0)
        lap_out = float(cv2.Laplacian(homo_out, cv2.CV_64F).var())
        self.assertGreater(lap_out, lap_in)

    def test_unsharp_highboost_and_homomorphic_transfer_functions(self) -> None:
        shape = (64, 64)
        um = unsharp_masking_filter(shape, d0=15)
        hb = highboost_filter(shape, d0=15, k=2.0)
        self.assertAlmostEqual(float(um[32, 32]), 1.0, places=12)
        self.assertAlmostEqual(float(hb[32, 32]), 1.0, places=12)
        self.assertTrue(np.all((um >= 1.0) & (um <= 2.0)))
        self.assertTrue(np.all((hb >= 1.0) & (hb <= 3.0)))
        self.assertGreater(float(hb[0, 0]), float(um[0, 0]))

        homo = homomorphic_filter(shape, d0=15, gamma_l=0.5, gamma_h=2.0, c=1.0)
        self.assertAlmostEqual(float(homo[32, 32]), 0.5, places=12)
        self.assertTrue(np.all((homo >= 0.5) & (homo <= 2.0)))
        self.assertGreater(float(homo[0, 0]), 1.9)

    def test_end_to_end_pipeline_creates_expected_folders_and_counts(self) -> None:
        tmp_root = Path(tempfile.mkdtemp(prefix="dip_ex2_"))
        try:
            dataset_dir = tmp_root / "mini_dataset"
            output_dir = tmp_root / "filtered_dataset"
            vis_dir = tmp_root / "visualizations"

            created = generate_mini_dataset(dataset_dir, size=128)
            self.assertEqual(len(created), 10)

            counts = run_pipeline(dataset_dir, output_dir, vis_dir)
            self.assertEqual(counts["Ideal_Highpass"], 30)
            self.assertEqual(counts["Butterworth_Highpass"], 60)
            self.assertEqual(counts["Gaussian_Highpass"], 30)
            self.assertEqual(counts["Laplace_Frequency"], 30)
            self.assertEqual(counts["Unsharp_Masking"], 30)
            self.assertEqual(counts["Highboost_Filtering"], 30)
            self.assertEqual(counts["Homomorphic_Filtering"], 30)

            self.assertEqual(len(list_dataset_images(output_dir / "Ideal_Highpass")), 30)
            self.assertEqual(len(list_dataset_images(output_dir / "Butterworth_Highpass")), 60)
            self.assertEqual(len(list_dataset_images(output_dir / "Gaussian_Highpass")), 30)
            self.assertEqual(len(list_dataset_images(output_dir / "Laplace_Frequency")), 30)
            self.assertEqual(len(list_dataset_images(output_dir / "Unsharp_Masking")), 30)
            self.assertEqual(len(list_dataset_images(output_dir / "Highboost_Filtering")), 30)
            self.assertEqual(len(list_dataset_images(output_dir / "Homomorphic_Filtering")), 30)
            self.assertTrue((vis_dir / "metrics_summary.csv").is_file())
            self.assertTrue((vis_dir / "00_mini_dataset_overview.png").is_file())
            self.assertTrue((vis_dir / "01_filter_transfer_functions.png").is_file())
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
