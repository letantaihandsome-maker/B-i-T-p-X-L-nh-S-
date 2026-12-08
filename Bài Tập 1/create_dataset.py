"""Generate a reproducible mini dataset of 15 grayscale test images (256x256).

Each image highlights different spatial-frequency characteristics (sharp edges,
chirps, text, periodic textures, noise, fine lines, and smooth gradients) so
the effects of Ideal, Butterworth (n=2, 4), and Gaussian low-pass filters at
D0 = 10, 30, 60 are clearly visible.
"""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
from PIL import Image

IMAGE_SIZE = 256


def _save_gray(path: Path, img: np.ndarray) -> None:
    """Save a uint8 grayscale array safely on Unicode Windows paths."""
    clipped = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    Image.fromarray(clipped, mode="L").save(path)


def _make_checkerboard(size: int) -> np.ndarray:
    y, x = np.indices((size, size))
    block = 16
    board = ((x // block) + (y // block)) % 2
    return (board * 220 + 20).astype(np.uint8)


def _make_zone_plate(size: int) -> np.ndarray:
    c = size / 2.0
    y, x = np.indices((size, size), dtype=np.float64)
    r2 = (x - c) ** 2 + (y - c) ** 2
    rmax = (size / 2.0) ** 2
    plate = 127.5 * (1.0 + np.cos(np.pi * r2 / (size * 0.85)))
    mask = r2 <= rmax * 1.15
    out = np.where(mask, plate, 30.0)
    return np.clip(out, 0, 255).astype(np.uint8)


def _make_geometric_shapes(size: int) -> np.ndarray:
    img = np.full((size, size), 25, dtype=np.uint8)
    cv2.rectangle(img, (24, 24), (104, 104), 220, -1)
    cv2.circle(img, (186, 68), 42, 180, -1)
    pts = np.array([[64, 138], [22, 228], [110, 228]], dtype=np.int32)
    cv2.fillPoly(img, [pts], 245)
    cv2.rectangle(img, (134, 134), (232, 232), 140, 3)
    cv2.line(img, (134, 134), (232, 232), 235, 2)
    cv2.line(img, (232, 134), (134, 232), 235, 2)
    return img


def _make_text_characters(size: int) -> np.ndarray:
    img = np.full((size, size), 245, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "HCM-UTE", (18, 42), font, 1.15, 15, 3, cv2.LINE_AA)
    cv2.putText(img, "DIP CHAPTER 4", (18, 86), font, 0.72, 25, 2, cv2.LINE_AA)
    cv2.putText(img, "Ideal Low-Pass", (18, 126), font, 0.62, 30, 2, cv2.LINE_AA)
    cv2.putText(img, "Butterworth n=2,4", (18, 164), font, 0.56, 30, 1, cv2.LINE_AA)
    cv2.putText(img, "Gaussian D0=10,30,60", (18, 198), font, 0.48, 20, 1, cv2.LINE_AA)
    cv2.putText(img, "0123456789 ABCDEF", (18, 232), font, 0.50, 40, 1, cv2.LINE_AA)
    return img


def _make_siemens_star(size: int) -> np.ndarray:
    c = size / 2.0
    y, x = np.indices((size, size), dtype=np.float64)
    theta = np.arctan2(y - c, x - c)
    r = np.hypot(x - c, y - c)
    star = 127.5 * (1.0 + np.sign(np.sin(16.0 * theta)))
    star = np.where((r >= 10) & (r <= size * 0.46), star, 128.0)
    return star.astype(np.uint8)


def _make_noisy_shapes(size: int, rng: np.random.Generator) -> np.ndarray:
    base = np.full((size, size), 50.0, dtype=np.float64)
    cv2.circle(base, (90, 100), 55, 200.0, -1)
    cv2.rectangle(base, (135, 115), (225, 215), 160.0, -1)
    noise = rng.normal(0.0, 24.0, size=(size, size))
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def _make_impulse_noise_portrait(size: int, rng: np.random.Generator) -> np.ndarray:
    img = np.full((size, size), 70, dtype=np.uint8)
    cv2.circle(img, (128, 112), 68, 195, -1)
    cv2.circle(img, (103, 98), 11, 35, -1)
    cv2.circle(img, (153, 98), 11, 35, -1)
    cv2.ellipse(img, (128, 134), (28, 14), 0, 15, 165, 40, 4)
    cv2.rectangle(img, (72, 186), (184, 245), 150, -1)
    probs = rng.random((size, size))
    img[probs < 0.03] = 255
    img[(probs >= 0.03) & (probs < 0.06)] = 0
    return img


def _make_concentric_rings(size: int) -> np.ndarray:
    c = size / 2.0
    y, x = np.indices((size, size), dtype=np.float64)
    r = np.hypot(x - c, y - c)
    rings = ((r // 12) % 2) * 210 + 20
    return rings.astype(np.uint8)


def _make_periodic_gratings(size: int) -> np.ndarray:
    half = size // 2
    y, x = np.indices((size, size), dtype=np.float64)
    q1 = 127.5 * (1.0 + np.sin(2.0 * np.pi * x / 10.0))
    q2 = 127.5 * (1.0 + np.sin(2.0 * np.pi * y / 16.0))
    q3 = 127.5 * (1.0 + np.sin(2.0 * np.pi * (x + y) / 14.0))
    q4 = 127.5 * (1.0 + np.sin(2.0 * np.pi * x / 8.0) * np.sin(2.0 * np.pi * y / 8.0))
    out = np.zeros((size, size), dtype=np.float64)
    out[:half, :half] = q1[:half, :half]
    out[:half, half:] = q2[:half, half:]
    out[half:, :half] = q3[half:, :half]
    out[half:, half:] = q4[half:, half:]
    return np.clip(out, 0, 255).astype(np.uint8)


def _make_fingerprint_ridges(size: int) -> np.ndarray:
    y, x = np.indices((size, size), dtype=np.float64)
    nx = (x - size / 2.0) / (size / 2.0)
    ny = (y - size / 2.0) / (size / 2.0)
    r = np.hypot(nx * 1.15, ny * 0.85)
    warp = 0.25 * np.sin(3.0 * nx) * np.cos(2.0 * ny)
    ridges = 127.5 * (1.0 + np.cos(42.0 * (r + warp)))
    envelope = np.exp(-((nx / 0.85) ** 2 + (ny / 0.9) ** 2))
    out = 230.0 - envelope * (230.0 - ridges)
    return np.clip(out, 0, 255).astype(np.uint8)


def _make_building_facade(size: int) -> np.ndarray:
    img = np.full((size, size), 215, dtype=np.uint8)
    # Building body
    cv2.rectangle(img, (40, 75), (216, 240), 140, -1)
    # Roof triangle
    roof = np.array([[30, 75], [128, 22], [226, 75]], dtype=np.int32)
    cv2.fillPoly(img, [roof], 75)
    # Windows grid
    for row in range(3):
        for col in range(4):
            x1 = 56 + col * 38
            y1 = 92 + row * 46
            cv2.rectangle(img, (x1, y1), (x1 + 26, y1 + 32), 35, -1)
            cv2.line(img, (x1 + 13, y1), (x1 + 13, y1 + 32), 205, 1)
            cv2.line(img, (x1, y1 + 16), (x1 + 26, y1 + 16), 205, 1)
    # Door
    cv2.rectangle(img, (110, 212), (146, 240), 45, -1)
    return img


def _make_circuit_board(size: int) -> np.ndarray:
    img = np.full((size, size), 30, dtype=np.uint8)
    # Center IC package
    cv2.rectangle(img, (88, 88), (168, 168), 110, -1)
    cv2.rectangle(img, (88, 88), (168, 168), 235, 2)
    for k in range(5):
        pos = 96 + k * 16
        # Top and bottom pins + traces
        cv2.line(img, (pos, 88), (pos, 32), 220, 2)
        cv2.circle(img, (pos, 32), 5, 245, -1)
        cv2.line(img, (pos, 168), (pos, 224), 220, 2)
        cv2.circle(img, (pos, 224), 5, 245, -1)
        # Left and right traces
        cv2.line(img, (88, pos), (28, pos), 200, 2)
        cv2.circle(img, (28, pos), 4, 245, -1)
        cv2.line(img, (168, pos), (228, pos), 200, 2)
        cv2.circle(img, (228, pos), 4, 245, -1)
    return img


def _make_brick_texture(size: int, rng: np.random.Generator) -> np.ndarray:
    img = np.full((size, size), 195.0, dtype=np.float64)
    brick_h, brick_w = 24, 48
    for row_idx, y in enumerate(range(0, size, brick_h)):
        offset = (brick_w // 2) if (row_idx % 2 == 1) else 0
        for x in range(-brick_w, size + brick_w, brick_w):
            x0 = max(0, x + offset + 2)
            y0 = max(0, y + 2)
            x1 = min(size, x + offset + brick_w - 2)
            y1 = min(size, y + brick_h - 2)
            if x1 > x0 and y1 > y0:
                val = rng.integers(85, 145)
                img[y0:y1, x0:x1] = float(val)
    texture = rng.normal(0.0, 8.0, size=(size, size))
    return np.clip(img + texture, 0, 255).astype(np.uint8)


def _make_landscape_silhouette(size: int) -> np.ndarray:
    y, x = np.indices((size, size), dtype=np.float64)
    sky = 235.0 - (y / size) * 115.0
    img = np.clip(sky, 0, 255).astype(np.uint8)
    # Sun
    cv2.circle(img, (196, 56), 22, 252, -1)
    # Mountains
    m1 = np.array([[0, 200], [65, 115], [135, 195], [190, 128], [256, 190], [256, 256], [0, 256]], dtype=np.int32)
    cv2.fillPoly(img, [m1], 85)
    m2 = np.array([[0, 225], [48, 175], [115, 220], [180, 165], [256, 215], [256, 256], [0, 256]], dtype=np.int32)
    cv2.fillPoly(img, [m2], 35)
    # Fine pine tree silhouettes
    for tx in range(18, 245, 24):
        pts = np.array([[tx, 185], [tx - 9, 225], [tx + 9, 225]], dtype=np.int32)
        cv2.fillPoly(img, [pts], 15)
    return img


def _make_barcode_matrix(size: int, rng: np.random.Generator) -> np.ndarray:
    img = np.full((size, size), 240, dtype=np.uint8)
    # Upper 2D QR-like binary matrix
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
    # Finder squares
    for fx, fy in [(64, 20), (168, 20), (64, 124)]:
        cv2.rectangle(img, (fx, fy), (fx + 24, fy + 24), 15, 3)
        cv2.rectangle(img, (fx + 8, fy + 8), (fx + 16, fy + 16), 15, -1)
    # Lower 1D barcode
    x = 28
    while x < 228:
        w = int(rng.integers(2, 7))
        if rng.random() > 0.45:
            cv2.rectangle(img, (x, 174), (min(228, x + w), 232), 15, -1)
        x += w + int(rng.integers(2, 5))
    return img


def generate_mini_dataset(output_dir: Path, size: int = IMAGE_SIZE) -> list[Path]:
    """Create the 15-image mini dataset in `output_dir` and return file paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    generators: list[tuple[str, np.ndarray]] = [
        ("01_checkerboard.png", _make_checkerboard(size)),
        ("02_zone_plate.png", _make_zone_plate(size)),
        ("03_geometric_shapes.png", _make_geometric_shapes(size)),
        ("04_text_characters.png", _make_text_characters(size)),
        ("05_siemens_star.png", _make_siemens_star(size)),
        ("06_noisy_shapes.png", _make_noisy_shapes(size, rng)),
        ("07_impulse_portrait.png", _make_impulse_noise_portrait(size, rng)),
        ("08_concentric_rings.png", _make_concentric_rings(size)),
        ("09_periodic_gratings.png", _make_periodic_gratings(size)),
        ("10_fingerprint_ridges.png", _make_fingerprint_ridges(size)),
        ("11_building_facade.png", _make_building_facade(size)),
        ("12_circuit_board.png", _make_circuit_board(size)),
        ("13_brick_texture.png", _make_brick_texture(size, rng)),
        ("14_landscape_silhouette.png", _make_landscape_silhouette(size)),
        ("15_barcode_matrix.png", _make_barcode_matrix(size, rng)),
    ]

    paths: list[Path] = []
    for filename, image in generators:
        out_path = output_dir / filename
        _save_gray(out_path, image)
        paths.append(out_path)
    return paths


if __name__ == "__main__":
    base = Path(__file__).resolve().parent / "mini_dataset"
    created = generate_mini_dataset(base)
    print(f"Da tao {len(created)} anh trong: {base}")
