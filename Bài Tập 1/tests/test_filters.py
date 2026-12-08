"""Unit and integration tests for frequency-domain smoothing filters."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from create_dataset import generate_mini_dataset
from frequency_filters import (
    apply_frequency_filter,
    butterworth_lowpass_filter,
    compute_centered_dft,
    gaussian_lowpass_filter,
    ideal_lowpass_filter,
    inverse_centered_dft,
)
from main import list_dataset_images, run_pipeline


class TestFrequencyFilters(unittest.TestCase):
    def test_dft_roundtrip_exact(self) -> None:
        rng = np.random.default_rng(7)
        img = rng.integers(0, 256, size=(64, 65), dtype=np.uint8)
        shifted = compute_centered_dft(img)
        reconstructed = inverse_centered_dft(shifted)
        np.testing.assert_array_equal(img, reconstructed)

    def test_dc_centering_and_dc_gain(self) -> None:
        shape = (64, 64)
        for kernel in (
            ideal_lowpass_filter(shape, 10),
            butterworth_lowpass_filter(shape, 10, n=2),
            butterworth_lowpass_filter(shape, 10, n=4),
            gaussian_lowpass_filter(shape, 10),
        ):
            self.assertAlmostEqual(float(kernel[32, 32]), 1.0, places=12)
            self.assertTrue(np.all((kernel >= 0.0) & (kernel <= 1.0)))

    def test_ideal_filter_cutoff_boundary(self) -> None:
        kernel = ideal_lowpass_filter((64, 64), d0=10)
        # Center is (32, 32): distance 10 -> inside, distance 11 -> outside
        self.assertEqual(kernel[32, 42], 1.0)
        self.assertEqual(kernel[32, 43], 0.0)

    def test_butterworth_half_power_at_d0_and_order_rolloff(self) -> None:
        b2 = butterworth_lowpass_filter((100, 100), d0=20, n=2)
        b4 = butterworth_lowpass_filter((100, 100), d0=20, n=4)
        # At D = D0 (offset 20 from center (50, 50)), H = 0.5
        self.assertAlmostEqual(float(b2[50, 70]), 0.5, places=12)
        self.assertAlmostEqual(float(b4[50, 70]), 0.5, places=12)
        # Inside passband (D=10 < D0), n=4 retains more energy than n=2
        self.assertGreater(float(b4[50, 60]), float(b2[50, 60]))
        # Outside passband (D=40 > D0), n=4 attenuates more strongly than n=2
        self.assertLess(float(b4[50, 90]), float(b2[50, 90]))

    def test_gaussian_cutoff_value(self) -> None:
        g = gaussian_lowpass_filter((100, 100), d0=20)
        self.assertAlmostEqual(float(g[50, 70]), float(np.exp(-0.5)), places=12)

    def test_smoothing_reduces_high_frequency_variance(self) -> None:
        rng = np.random.default_rng(123)
        noisy = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
        for d0 in (10, 30, 60):
            kernel = gaussian_lowpass_filter(noisy.shape, d0)
            filtered, _, _ = apply_frequency_filter(noisy, kernel)
            self.assertLess(float(np.var(filtered)), float(np.var(noisy)))

    def test_end_to_end_pipeline_creates_expected_folders_and_counts(self) -> None:
        tmp_root = Path(tempfile.mkdtemp(prefix="dip_ex1_"))
        try:
            dataset_dir = tmp_root / "mini_dataset"
            output_dir = tmp_root / "filtered_dataset"
            vis_dir = tmp_root / "visualizations"

            created = generate_mini_dataset(dataset_dir, size=128)
            self.assertEqual(len(created), 15)

            counts = run_pipeline(dataset_dir, output_dir, vis_dir)
            self.assertEqual(counts["Ideal_Lowpass"], 45)
            self.assertEqual(counts["Butterworth_Lowpass"], 90)
            self.assertEqual(counts["Gaussian_Lowpass"], 45)

            self.assertEqual(len(list_dataset_images(output_dir / "Ideal_Lowpass")), 45)
            self.assertEqual(len(list_dataset_images(output_dir / "Butterworth_Lowpass")), 90)
            self.assertEqual(len(list_dataset_images(output_dir / "Gaussian_Lowpass")), 45)
            self.assertTrue((vis_dir / "metrics_summary.csv").is_file())
            self.assertTrue((vis_dir / "00_mini_dataset_overview.png").is_file())
            self.assertTrue((vis_dir / "01_filter_transfer_functions.png").is_file())
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
