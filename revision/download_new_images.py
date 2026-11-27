"""
Download 3 new test images for revised experiments:
  1. BrainMRI   - from scikit-image brain() dataset (T1-weighted MRI)
  2. Ultrasound - from public medical dataset (or fallback to retina)
  3. Satellite   - from SIPI database (aerial/remote sensing)

Usage:
    python plan_b/download_new_images.py
"""

import os
import sys
import urllib.request
import numpy as np
from pathlib import Path

_IMG_DIR = Path(__file__).parent / "test_images"


def _ensure_pil():
    try:
        from PIL import Image
        return Image
    except ImportError:
        os.system(f"{sys.executable} -m pip install Pillow")
        from PIL import Image
        return Image


def prepare_brain_mri():
    """Extract a representative 2D slice from scikit-image's brain MRI volume."""
    path = _IMG_DIR / "BrainMRI.png"
    if path.exists():
        print(f"  Already exists: {path}")
        return True

    PILImage = _ensure_pil()
    try:
        from skimage import data as skdata
        vol = skdata.brain()  # shape: (10, 256, 256), uint16
        # Slice 1 has good anatomical detail (cortex, ventricles visible)
        sl = vol[1].astype(np.float64)
        # Normalize uint16 -> uint8
        sl = (sl - sl.min()) / (sl.max() - sl.min()) * 255
        img = sl.astype(np.uint8)
        PILImage.fromarray(img, mode="L").save(path)
        print(f"  Saved BrainMRI: {path} ({img.shape})")
        return True
    except Exception as e:
        print(f"  Failed to prepare BrainMRI: {e}")
        return False


def prepare_satellite():
    """Download an aerial/satellite image from SIPI or other public source."""
    path = _IMG_DIR / "Satellite.png"
    if path.exists():
        print(f"  Already exists: {path}")
        return True

    PILImage = _ensure_pil()

    urls = [
        # SIPI Aerial 256x256 grayscale
        ("https://sipi.usc.edu/database/download.php?vol=misc&img=5.1.10", "tiff"),
        # SIPI Aerial 512x512 grayscale
        ("https://sipi.usc.edu/database/download.php?vol=misc&img=5.2.09", "tiff"),
    ]

    for url, fmt in urls:
        try:
            print(f"  Downloading Satellite from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            response = urllib.request.urlopen(req, timeout=30)
            data = response.read()
            temp = _IMG_DIR / f"satellite_temp.{fmt}"
            with open(temp, "wb") as f:
                f.write(data)
            img = PILImage.open(temp).convert("L")
            img.save(path)
            os.remove(temp)
            arr = np.array(img)
            print(f"  Saved Satellite: {path} ({arr.shape})")
            return True
        except Exception as e:
            print(f"  Failed ({url}): {e}")

    print("  [FALLBACK] Could not download satellite image.")
    print("  Please manually download an aerial/satellite grayscale image")
    print(f"  and save it as: {path}")
    return False


def prepare_ultrasound():
    """
    Try to download a public ultrasound image.
    Fallback: use scikit-image retina (medical fundus image).
    """
    path = _IMG_DIR / "Ultrasound.png"
    if path.exists():
        print(f"  Already exists: {path}")
        return True

    PILImage = _ensure_pil()

    # Attempt 1: Try downloading from public ultrasound sources
    us_urls = [
        # Breast ultrasound sample from BUSI dataset mirror
        "https://raw.githubusercontent.com/aryashah2k/Breast-Ultrasound-Images-Dataset/main/Dataset_BUSI_with_GT/benign/benign%20(1).png",
        "https://raw.githubusercontent.com/aryashah2k/Breast-Ultrasound-Images-Dataset/main/Dataset_BUSI_with_GT/benign/benign%20(10).png",
    ]

    for url in us_urls:
        try:
            print(f"  Downloading Ultrasound from {url[:80]}...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            response = urllib.request.urlopen(req, timeout=30)
            data = response.read()
            temp = _IMG_DIR / "us_temp.png"
            with open(temp, "wb") as f:
                f.write(data)
            img = PILImage.open(temp).convert("L")
            # Resize to reasonable size if too large
            if max(img.size) > 512:
                ratio = 512 / max(img.size)
                new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
                img = img.resize(new_size, PILImage.Resampling.LANCZOS)
            img.save(path)
            os.remove(temp)
            arr = np.array(img)
            print(f"  Saved Ultrasound: {path} ({arr.shape})")
            return True
        except Exception as e:
            print(f"  Failed: {e}")

    # Attempt 2: Fallback to scikit-image retina (still medical)
    print("  [FALLBACK] Using scikit-image retina (medical fundus image)...")
    try:
        from skimage import data as skdata
        from skimage.color import rgb2gray
        retina = skdata.retina()
        gray = (rgb2gray(retina) * 255).astype(np.uint8)
        # Crop to central square region
        h, w = gray.shape
        s = min(h, w)
        y0 = (h - s) // 2
        x0 = (w - s) // 2
        crop = gray[y0:y0+s, x0:x0+s]
        # Resize to 512x512
        pil_img = PILImage.fromarray(crop, mode="L")
        pil_img = pil_img.resize((512, 512), PILImage.Resampling.LANCZOS)
        pil_img.save(path)
        arr = np.array(pil_img)
        print(f"  Saved Ultrasound (retina fallback): {path} ({arr.shape})")
        print("  NOTE: This is a retinal fundus image. For a real ultrasound,")
        print(f"  manually replace: {path}")
        return True
    except Exception as e:
        print(f"  Retina fallback also failed: {e}")

    print(f"  Please manually download an ultrasound image and save as: {path}")
    return False


def main():
    _IMG_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print("Preparing 3 new test images for revised experiments")
    print(f"Target directory: {_IMG_DIR}")
    print("=" * 60)

    print("\n[1/3] Brain MRI (scikit-image)")
    ok1 = prepare_brain_mri()

    print("\n[2/3] Ultrasound (public dataset)")
    ok2 = prepare_ultrasound()

    print("\n[3/3] Satellite / Aerial (SIPI database)")
    ok3 = prepare_satellite()

    print("\n" + "=" * 60)
    print("Summary:")
    print(f"  BrainMRI:   {'OK' if ok1 else 'FAILED'}")
    print(f"  Ultrasound: {'OK' if ok2 else 'FAILED'}")
    print(f"  Satellite:  {'OK' if ok3 else 'FAILED'}")

    # Show all images in directory
    print(f"\nAll images in {_IMG_DIR}:")
    PILImage = _ensure_pil()
    for f in sorted(_IMG_DIR.glob("*")):
        if f.suffix.lower() in (".png", ".bmp", ".jpg", ".tif"):
            try:
                img = PILImage.open(f)
                arr = np.array(img)
                print(f"  {f.name}: {arr.shape}, range=[{arr.min()}-{arr.max()}]")
            except Exception:
                print(f"  {f.name}: (could not read)")
    print("=" * 60)


if __name__ == "__main__":
    main()
