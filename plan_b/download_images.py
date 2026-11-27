"""
Download / generate standard test images for multi-threshold segmentation.

Strategy (in priority order):
  1. Load built-in images from scikit-image (Cameraman, Coins, etc.)
  2. Download classic test images from reliable URLs
  3. Use images already present in plan_b/test_images/
  4. As last resort, generate procedural test images

Target: 5-8 grayscale test images of reasonable quality.

Usage:
    python plan_b/download_images.py
"""

import os
import sys
import urllib.request
from pathlib import Path
import numpy as np

_IMG_DIR = Path(__file__).parent / "test_images"

DOWNLOAD_IMAGES = {
    "Lena": [
        "https://www.hlevkin.com/hlevkin/TestImages/lena_gray.bmp",
        "https://eeweb.engineering.nyu.edu/~yao/EL5123/image/lena_gray.bmp",
    ],
    "Baboon": [
        "https://www.hlevkin.com/hlevkin/TestImages/baboon.bmp",
    ],
    "Peppers": [
        "https://www.hlevkin.com/hlevkin/TestImages/peppers.bmp",
    ],
    "Airplane": [
        "https://www.hlevkin.com/hlevkin/TestImages/airplane.bmp",
    ],
    "Lake": [
        "https://www.hlevkin.com/hlevkin/TestImages/lake.bmp",
    ],
    "Livingroom": [
        "https://www.hlevkin.com/hlevkin/TestImages/livingroom.bmp",
    ],
}


def _try_download(name, urls):
    """Try downloading from a list of URLs. Returns True on success."""
    try:
        from PIL import Image
    except ImportError:
        print("  PIL not found, installing Pillow...")
        os.system(f"{sys.executable} -m pip install Pillow")
        from PIL import Image

    path = _IMG_DIR / f"{name}.png"
    if path.exists():
        print(f"  Already exists: {path}")
        return True

    for url in urls:
        try:
            print(f"  Downloading {name} from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            response = urllib.request.urlopen(req, timeout=20)
            data = response.read()
            temp_path = _IMG_DIR / f"{name}_temp"
            with open(temp_path, "wb") as f:
                f.write(data)
            img = Image.open(temp_path).convert("L")
            img.save(path)
            os.remove(temp_path)
            print(f"  Saved: {path} ({img.size})")
            return True
        except Exception as e:
            print(f"  Failed ({url}): {e}")
    return False


def _save_skimage_builtins():
    """Save scikit-image built-in images as PNG files."""
    try:
        from PIL import Image as PILImage
    except ImportError:
        os.system(f"{sys.executable} -m pip install Pillow")
        from PIL import Image as PILImage

    saved = 0
    try:
        from skimage import data as skdata
        from skimage.color import rgb2gray

        builtin = {
            "Cameraman": skdata.camera,
            "Coins": lambda: skdata.coins(),
            "Astronaut": lambda: (rgb2gray(skdata.astronaut()) * 255).astype(np.uint8),
            "Coffee": lambda: (rgb2gray(skdata.coffee()) * 255).astype(np.uint8),
            "Chelsea": lambda: (rgb2gray(skdata.chelsea()) * 255).astype(np.uint8),
        }

        for name, loader in builtin.items():
            path = _IMG_DIR / f"{name}.png"
            if path.exists():
                print(f"  Already exists: {path}")
                saved += 1
                continue
            try:
                img_arr = loader()
                if img_arr.ndim == 3:
                    img_arr = (rgb2gray(img_arr) * 255).astype(np.uint8)
                PILImage.fromarray(img_arr).save(path)
                print(f"  Saved from skimage: {path}")
                saved += 1
            except Exception as e:
                print(f"  Failed to load {name} from skimage: {e}")
    except ImportError:
        print("  scikit-image not installed, skipping built-in images")

    return saved


def _generate_procedural(names_needed=3):
    """Generate procedural test images as last resort."""
    try:
        from PIL import Image as PILImage
    except ImportError:
        return

    rng = np.random.default_rng(42)
    generators = {
        "Gradient": lambda: np.tile(
            np.linspace(0, 255, 256, dtype=np.uint8), (256, 1)
        ),
        "Circles": lambda: _make_circles(256),
        "Multimodal": lambda: _make_multimodal(256, rng),
    }

    count = 0
    for name, gen in generators.items():
        if count >= names_needed:
            break
        path = _IMG_DIR / f"{name}.png"
        if path.exists():
            continue
        img_arr = gen()
        PILImage.fromarray(img_arr, mode="L").save(path)
        print(f"  Generated: {path}")
        count += 1


def _make_circles(size):
    y, x = np.ogrid[:size, :size]
    center = size // 2
    dist = np.sqrt((x - center) ** 2 + (y - center) ** 2)
    img = np.zeros((size, size), dtype=np.uint8)
    for r, lev in zip([20, 40, 60, 80, 100], [30, 80, 130, 180, 230]):
        img[dist < r] = lev
    return img


def _make_multimodal(size, rng):
    img = np.zeros((size, size), dtype=np.float64)
    means = [40, 90, 140, 180, 210, 240]
    region_h = size // len(means)
    for i, m in enumerate(means):
        y0 = i * region_h
        y1 = (i + 1) * region_h if i < len(means) - 1 else size
        img[y0:y1, :] = rng.normal(m, 15, (y1 - y0, size))
    return np.clip(img, 0, 255).astype(np.uint8)


def main():
    _IMG_DIR.mkdir(parents=True, exist_ok=True)
    print("Preparing test images for multi-threshold segmentation...")
    print(f"Target directory: {_IMG_DIR}\n")

    print("Step 1: scikit-image built-in images")
    n_skimage = _save_skimage_builtins()

    print("\nStep 2: Downloading classic test images")
    n_downloaded = 0
    for name, urls in DOWNLOAD_IMAGES.items():
        if _try_download(name, urls):
            n_downloaded += 1

    existing = list(_IMG_DIR.glob("*.png")) + list(_IMG_DIR.glob("*.bmp"))
    n_total = len(existing)
    print(f"\nCurrently have {n_total} images.")

    if n_total < 5:
        print(f"\nStep 3: Generating procedural images ({5 - n_total} needed)")
        _generate_procedural(5 - n_total)

    print("\n" + "=" * 50)
    print("Final image inventory:")
    try:
        from PIL import Image as PILImage
        for f in sorted(_IMG_DIR.glob("*")):
            if f.suffix.lower() in (".png", ".bmp", ".jpg"):
                img = PILImage.open(f)
                print(f"  {f.name}: {img.size}, mode={img.mode}")
    except ImportError:
        for f in sorted(_IMG_DIR.glob("*")):
            print(f"  {f.name}")

    print("=" * 50)


if __name__ == "__main__":
    main()
