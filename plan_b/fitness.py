"""
Kapur's entropy-based fitness functions for multi-threshold image segmentation.

Provides both 1D and 2D formulations:

1D Kapur entropy:
  Uses a 256-bin gray-level histogram. Simple but the fitness landscape
  is relatively smooth with few local optima.

2D Kapur entropy:
  Uses a 256x256 gray-level / neighborhood-average joint histogram.
  Captures spatial relationships between pixels, producing a much more
  complex (multimodal) fitness landscape and better segmentation quality.

References:
  [1] Kapur J N, Sahoo P K, Wong A K C. "A new method for gray-level
      picture thresholding using the entropy of the histogram." CVGIP, 1985.
  [2] Abutaleb A S. "Automatic thresholding of gray-level pictures using
      two-dimensional entropy." CVGIP, 1989.
"""

import numpy as np
from scipy.ndimage import uniform_filter


def compute_histogram(image: np.ndarray) -> np.ndarray:
    """Compute normalized 256-bin histogram of a grayscale image."""
    hist = np.zeros(256, dtype=np.float64)
    for val in image.ravel():
        hist[int(val)] += 1
    hist /= hist.sum()
    return hist


def kapur_entropy(thresholds: np.ndarray, histogram: np.ndarray) -> float:
    """
    Compute Kapur's entropy for a set of thresholds.

    Parameters
    ----------
    thresholds : 1D array of ints
        K threshold values in [0, 255], will be sorted internally.
    histogram : 1D array of length 256
        Normalized histogram (probabilities summing to 1).

    Returns
    -------
    float
        Negative total entropy (for minimization-based optimizers).
        More negative = better segmentation.
    """
    thresholds = np.sort(np.round(thresholds).astype(int))
    thresholds = np.clip(thresholds, 0, 255)

    boundaries = np.concatenate(([0], thresholds, [256]))
    total_entropy = 0.0

    for i in range(len(boundaries) - 1):
        lo = boundaries[i]
        hi = boundaries[i + 1]
        segment = histogram[lo:hi]
        segment_sum = segment.sum()

        if segment_sum < 1e-12:
            continue

        probs = segment / segment_sum
        probs = probs[probs > 1e-12]
        total_entropy -= np.sum(probs * np.log(probs))

    return -total_entropy


def make_kapur_fitness(histogram: np.ndarray):
    """
    Create a fitness function (callable) for a given image histogram.

    The returned function takes a 1D array of K threshold values
    and returns a scalar to be *minimized* (negative Kapur entropy).

    Parameters
    ----------
    histogram : 1D array of length 256
        Normalized histogram.

    Returns
    -------
    callable
        fitness(thresholds) -> float  (lower is better)
    """
    def fitness(x):
        return kapur_entropy(x, histogram)
    return fitness


def compute_2d_histogram(image: np.ndarray, neighbor_size: int = 3) -> np.ndarray:
    """
    Compute normalized 2D joint histogram of (pixel gray level, neighborhood average).

    The 2D histogram H[i,j] represents the probability that a pixel has
    gray level i and its local neighborhood has average gray level j.
    """
    img = image.astype(np.float64)
    avg = uniform_filter(img, size=neighbor_size, mode='reflect')
    avg = np.clip(np.round(avg), 0, 255).astype(int)

    hist_2d = np.zeros((256, 256), dtype=np.float64)
    np.add.at(hist_2d, (image.ravel().astype(int), avg.ravel()), 1)
    total = hist_2d.sum()
    if total > 0:
        hist_2d /= total
    return hist_2d


def kapur_entropy_2d(thresholds: np.ndarray, histogram_2d: np.ndarray) -> float:
    """
    Compute 2D Kapur's entropy for a set of thresholds.

    Partitions the 2D histogram into diagonal blocks where both the pixel
    gray level and its neighborhood average fall within the same threshold
    range. These diagonal blocks represent homogeneous regions.

    Returns negative total entropy (for minimization).
    """
    thresholds = np.sort(np.round(thresholds).astype(int))
    thresholds = np.clip(thresholds, 0, 255)

    boundaries = np.concatenate(([0], thresholds, [256]))
    total_entropy = 0.0

    for i in range(len(boundaries) - 1):
        lo = boundaries[i]
        hi = boundaries[i + 1]
        block = histogram_2d[lo:hi, lo:hi]
        block_sum = block.sum()

        if block_sum < 1e-12:
            continue

        probs = block / block_sum
        probs = probs[probs > 1e-12]
        total_entropy -= np.sum(probs * np.log(probs))

    return -total_entropy


def make_kapur_fitness_2d(histogram_2d: np.ndarray):
    """
    Create a 2D Kapur entropy fitness function for a given 2D histogram.

    Returns a callable: fitness(thresholds) -> float (lower is better).
    """
    def fitness(x):
        return kapur_entropy_2d(x, histogram_2d)
    return fitness


def segment_image(image: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """
    Apply thresholds to segment a grayscale image.

    Each segment is assigned the mean gray level of pixels in that segment.
    """
    thresholds = np.sort(np.round(thresholds).astype(int))
    thresholds = np.clip(thresholds, 0, 255)

    boundaries = np.concatenate(([0], thresholds, [256]))
    result = np.zeros_like(image, dtype=np.uint8)

    for i in range(len(boundaries) - 1):
        lo = boundaries[i]
        hi = boundaries[i + 1]
        mask = (image >= lo) & (image < hi)
        if mask.any():
            result[mask] = int(np.mean(image[mask]))

    return result


def compute_psnr(original: np.ndarray, segmented: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio between original and segmented images."""
    mse = np.mean((original.astype(float) - segmented.astype(float)) ** 2)
    if mse < 1e-10:
        return float('inf')
    return 10.0 * np.log10(255.0 ** 2 / mse)


def compute_ssim(original: np.ndarray, segmented: np.ndarray) -> float:
    """Simplified SSIM (structural similarity) between two images."""
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2

    mu_x = float(np.mean(original))
    mu_y = float(np.mean(segmented))
    sigma_x = float(np.std(original))
    sigma_y = float(np.std(segmented))
    sigma_xy = float(np.mean((original - mu_x) * (segmented - mu_y)))

    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x ** 2 + sigma_y ** 2 + c2)

    return numerator / denominator
