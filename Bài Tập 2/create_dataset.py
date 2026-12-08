"""Generate a reproducible mini dataset of 10 lightly blurred grayscale images (256x256).

Each image starts from a clean, high-detail synthetic scene (text, building facade,
circuit board, checkerboard, concentric rings, fingerprint ridges, Siemens star,
brick texture, barcode/QR matrix, and landscape silhouette) and is lightly blurred
with a mild Gaussian kernel so frequency-domain sharpening filters (Ideal,
Butterworth n=1,2, Gaussian High-Pass, and Frequency-Domain Laplacian) produce
clearly visible edge and detail restoration.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IMAGE_SIZE = 256
BLUR_KERNEL_SIZE = (5, 5)
BLUR_SIGMA = 1.35


def _save_gray(path: Path, img: np.ndarray) -> None:
    """Save a uint8 grayscale array safely on Unicode Windows paths."""
    clipped = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    Image.fromarray(clipped, mode="L").save(path)


def _apply_mild_blur(
    img: np.ndarray,
    ksize: tuple[int, int] = BLUR_KERNEL_SIZE,
    sigma: float = BLUR_SIGMA,
) -> np.ndarray:
    """Apply mild Gaussian blur to simulate a slightly out-of-focus image."""
    blurred = cv2.GaussianBlur(img.astype(np.float64), ksize, sigmaX=sigma, sigmaY=sigma)
    return np.clip(np.rint(blurred), 0, 255).astype(np.uint8)


def _make_text_document(size: int) -> np.ndarray:
    img = np.full((size, size), 245, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "HCM-UTE", (18, 44), font, 1.15, 15, 3, cv2.LINE_AA)
    cv2.putText(img, "DIP CHAPTER 4", (18, 86), font, 0.72, 25, 2, cv2.LINE_AA)
    cv2.putText(img, "Ideal High-Pass", (18, 126), font, 0.62, 30, 2, cv2.LINE_AA)
    cv2.putText(img, "Butterworth n=1,2", (18, 164), font, 0.56, 30, 1, cv2.LINE_AA)
    cv2.putText(img, "Gaussian High-Pass", (18, 198), font, 0.52, 20, 1, cv2.LINE_AA)
    cv2.putText(img, "Laplacian Sharpening", (18, 234), font, 0.50, 25, 1, cv2.LINE_AA)
    return img


def _make_building_facade(size: int) -> np.ndarray:
    img = np.full((size, size), 218, dtype=np.uint8)
    cv2.rectangle(img, (40, 75), (216, 240), 140, -1)
    roof = np.array([[30, 75], [128, 22], [226, 75]], dtype=np.int32)
    cv2.fillPoly(img, [roof], 72)
    for row in range(3):
        for col in range(4):
            x1 = 56 + col * 38
            y1 = 92 + row * 46
            cv2.rectangle(img, (x1, y1), (x1 + 26, y1 + 32), 32, -1)
            cv2.line(img, (x1 + 13, y1), (x1 + 13, y1 + 32), 210, 1)
            cv2.line(img, (x1, y1 + 16), (x1 + 26, y1 + 16), 210, 1)
    cv2.rectangle(img, (110, 212), (146, 240), 40, -1)
    return img


def _make_circuit_board(size: int) -> np.ndarray:
    img = np.full((size, size), 30, dtype=np.uint8)
    cv2.rectangle(img, (88, 88), (168, 168), 110, -1)
    cv2.rectangle(img, (88, 88), (168, 168), 238, 2)
    for k in range(5):
        pos = 96 + k * 16
        cv2.line(img, (pos, 88), (pos, 32), 220, 2)
        cv2.circle(img, (pos, 32), 5, 248, -1)
        cv2.line(img, (pos, 168), (pos, 224), 220, 2)
        cv2.circle(img, (pos, 224), 5, 248, -1)
        cv2.line(img, (88, pos), (28, pos), 205, 2)
        cv2.circle(img, (28, pos), 4, 248, -1)
        cv2.line(img, (168, pos), (228, pos), 205, 2)
        cv2.circle(img, (228, pos), 4, 248, -1)
    return img


def _make_checkerboard(size: int) -> np.ndarray:
    y, x = np.indices((size, size))
    block = 16
    board = ((x // block) + (y // block)) % 2
    return (board * 215 + 20).astype(np.uint8)


def _make_concentric_rings(size: int) -> np.ndarray:
    c = size / 2.0
    y, x = np.indices((size, size), dtype=np.float64)
    r = np.hypot(x - c, y - c)
    rings = ((r // 10) % 2) * 205 + 25
    return rings.astype(np.uint8)


def _make_fingerprint_ridges(size: int) -> np.ndarray:
    y, x = np.indices((size, size), dtype=np.float64)
    nx = (x - size / 2.0) / (size / 2.0)
    ny = (y - size / 2.0) / (size / 2.0)
    r = np.hypot(nx * 1.15, ny * 0.85)
    warp = 0.25 * np.sin(3.0 * nx) * np.cos(2.0 * ny)
    ridges = 127.5 * (1.0 + np.cos(40.0 * (r + warp)))
    envelope = np.exp(-((nx / 0.85) ** 2 + (ny / 0.9) ** 2))
    out = 230.0 - envelope * (230.0 - ridges)
    return np.clip(out, 0, 255).astype(np.uint8)


def _make_siemens_star(size: int) -> np.ndarray:
    c = size / 2.0
    y, x = np.indices((size, size), dtype=np.float64)
    theta = np.arctan2(y - c, x - c)
    r = np.hypot(x - c, y - c)
    star = 127.5 * (1.0 + np.sign(np.sin(14.0 * theta)))
    star = np.where((r >= 10) & (r <= size * 0.46), star, 128.0)
    return star.astype(np.uint8)


def _make_brick_wall(size: int, rng: np.random.Generator) -> np.ndarray:
    img = np.full((size, size), 200.0, dtype=np.float64)
    brick_h, brick_w = 24, 48
    for row_idx, y in enumerate(range(0, size, brick_h)):
        offset = (brick_w // 2) if (row_idx % 2 == 1) else 0
        for x in range(-brick_w, size + brick_w, brick_w):
            x0 = max(0, x + offset + 2)
            y0 = max(0, y + 2)
            x1 = min(size, x + offset + brick_w - 2)
            y1 = min(size, y + brick_h - 2)
            if x1 > x0 and y1 > y0:
                val = rng.integers(75, 140)
                img[y0:y1, x0:x1] = float(val)
    return np.clip(img, 0, 255).astype(np.uint8)


def _make_barcode_matrix(size: int, rng: np.random.Generator) -> np.ndarray:
    img = np.full((size, size), 240, dtype=np.uint8)
    cell = 8
    grid_n = 16
    start_x, start_y = 64, 20
    bits = rng.integers(0, 2, size=(grid_n, grid_n))
    for r in range(grid_n):
        for c in range(grid_n):
            if bits[r, c]:
                y0 = start_y + r * cell
                x0 = start_x + c * cell
                img[y0 : y0 + cell, x0 : x0 + cell] = 15
    for fx, fy in [(64, 20), (168, 20), (64, 124)]:
        cv2.rectangle(img, (fx, fy), (fx + 24, fy + 24), 15, 3)
        cv2.rectangle(img, (fx + 8, fy + 8), (fx + 16, fy + 16), 15, -1)
    x = 28
    while x < 228:
        w = int(rng.integers(3, 7))
        if rng.random() > 0.45:
            cv2.rectangle(img, (x, 174), (min(228, x + w), 232), 15, -1)
        x += w + int(rng.integers(2, 5))
    return img


def _make_landscape_silhouette(size: int) -> np.ndarray:
    y, _ = np.indices((size, size), dtype=np.float64)
    sky = 235.0 - (y / size) * 115.0
    img = np.clip(sky, 0, 255).astype(np.uint8)
    cv2.circle(img, (196, 56), 22, 252, -1)
    m1 = np.array(
        [[0, 200], [65, 115], [135, 195], [190, 128], [256, 190], [256, 256], [0, 256]],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [m1], 85)
    m2 = np.array(
        [[0, 225], [48, 175], [115, 220], [180, 165], [256, 215], [256, 256], [0, 256]],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [m2], 35)
    for tx in range(18, 245, 24):
        pts = np.array([[tx, 185], [tx - 9, 225], [tx + 9, 225]], dtype=np.int32)
        cv2.fillPoly(img, [pts], 15)
    return img


def generate_mini_dataset(
    output_dir: Path,
    size: int = IMAGE_SIZE,
    sigma: float = BLUR_SIGMA,
) -> list[Path]:
    """Create the 10-image lightly blurred mini dataset in `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    sharp_images: list[tuple[str, np.ndarray]] = [
        ("01_text_document.png", _make_text_document(size)),
        ("02_building_facade.png", _make_building_facade(size)),
        ("03_circuit_board.png", _make_circuit_board(size)),
        ("04_checkerboard.png", _make_checkerboard(size)),
        ("05_concentric_rings.png", _make_concentric_rings(size)),
        ("06_fingerprint_ridges.png", _make_fingerprint_ridges(size)),
        ("07_siemens_star.png", _make_siemens_star(size)),
        ("08_brick_wall.png", _make_brick_wall(size, rng)),
        ("09_barcode_matrix.png", _make_barcode_matrix(size, rng)),
        ("10_landscape_silhouette.png", _make_landscape_silhouette(size)),
    ]

    paths: list[Path] = []
    for filename, sharp_img in sharp_images:
        blurred = _apply_mild_blur(sharp_img, sigma=sigma)
        out_path = output_dir / filename
        _save_gray(out_path, blurred)
        paths.append(out_path)
    return paths


if __name__ == "__main__":
    base = Path(__file__).resolve().parent / "mini_dataset"
    created = generate_mini_dataset(base)
    print(f"Da tao {len(created)} anh bi mo nhe trong: {base}")
