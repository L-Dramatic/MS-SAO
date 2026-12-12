"""Paired initialization only. Usage: python -B experiment.py pilot|formal"""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import sys
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parent
ARCHIVE = Path("E:/paper2/MS-SAO-publish")
AUDIT = ROOT.parent / "01_前期复核"
PROTOCOL = ROOT.parent / "02_比较规则/研究一_直方图引导初始化的比较方案.md"
sys.path.insert(0, str(ARCHIVE))
from plan_b.enhanced_optimizer import EnhancedMSSAO
from plan_b.experiment import _load_test_images
from plan_b.fitness import compute_2d_histogram, compute_histogram, kapur_entropy_2d

PILOT = {"Satellite": 5, "HubbleDF": 10, "Chelsea": 20}
SEEDS = list(range(42, 52))
KS = [5, 10, 15, 20, 25]
ARMS = ["guided", "uniform"]
SLOTS = np.arange(90)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, data):
    temp = path.with_suffix(".writing")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def real_positions(hist):
    smooth = gaussian_filter1d(hist, sigma=5)
    indices = np.arange(3, 253)
    peaks = indices[(smooth[indices] > smooth[indices - 1]) &
                    (smooth[indices] > smooth[indices + 1]) &
                    (smooth[indices] > 0.005 * smooth.max())]
    valleys = indices[(smooth[indices] < smooth[indices - 1]) &
                      (smooth[indices] < smooth[indices + 1])]
    return np.union1d(valleys, (peaks[:-1] + peaks[1:]) // 2)


def select(scores, priorities):
    chosen = np.zeros(len(scores), dtype=bool)
    chosen[np.lexsort((priorities, scores))[:30]] = True
    return chosen


def make_pair(hist, joint, k, seed, image_id, is_pilot):
    # Image IDs follow the alphabetical order of the verified image list.
    streams = np.random.SeedSequence([seed, image_id, k]).spawn(4)
    common = EnhancedMSSAO(None, k, 0, 255, seed=streams[0])
    tent = np.array([common._repair(255 * row) for row in common._tent_map(30, k)])
    factor = common.rng.uniform(0, 1, (30, k))
    quasi = np.array([common._repair(row) for row in 127.5 + factor * (127.5 - tent)])
    shared = np.vstack([tent, quasi])
    if is_pilot:
        captured = []
        def capture(row):
            captured.append(row.copy())
            return 0.0
        original = EnhancedMSSAO(capture, k, 0, 255, seed=streams[0], use_hist_init=False)
        original._init_population()
        np.testing.assert_array_equal(shared, captured)
    algorithm = EnhancedMSSAO(None, k, 0, 255, seed=streams[1], histogram_1d=hist)
    real = real_positions(hist)
    expected = real if len(real) else np.linspace(20, 235, 15).astype(int)
    np.testing.assert_array_equal(algorithm.candidates, expected)
    guided = np.array([algorithm._sample_from_candidates() for _ in range(30)])
    uniform = np.sort(np.random.default_rng(streams[2]).uniform(0, 255, (30, k)), axis=1)
    vectors = np.stack([np.vstack([shared, guided]), np.vstack([shared, uniform])])
    priorities = np.random.default_rng(streams[3]).permutation(90)
    scores = np.array([[kapur_entropy_2d(row, joint) for row in group] for group in vectors])
    selected = np.array([select(group, priorities) for group in scores])
    assert np.isfinite(scores).all() and np.all(selected.sum(axis=1) == 30)
    np.testing.assert_array_equal(scores[0, :60], scores[1, :60])
    used = min(len(expected), k)
    counts = [min(k, len(real)), used if not len(real) else 0, k-used]
    assert sum(counts) == k
    if is_pilot:
        # Force a tie at the selection boundary, test identity and storage-order invariance.
        tie = np.ones(90)
        perm = np.arange(89, -1, -1)
        np.testing.assert_array_equal(np.sort(perm[select(tie[perm], priorities[perm])]),
                                      np.flatnonzero(select(tie, priorities)))
        control = np.array([kapur_entropy_2d(row, joint) for row in vectors[0].copy()])
        control_chosen = select(control, priorities)
        np.testing.assert_array_equal(control_chosen, selected[0])
        assert np.median(control[control_chosen]) == np.median(scores[0, selected[0]])
    return vectors, scores, selected, priorities, counts


def main(mode):
    out = ROOT / mode
    out.mkdir(exist_ok=True)
    images = _load_test_images()
    records = pd.read_csv(AUDIT / "输入图像核对.csv").set_index("图像")
    assert sorted(images) == sorted(records.index)
    pixels = {name:sha(arr.tobytes()) for name, arr in images.items()}
    assert pixels == records["加载像素_SHA256"].to_dict()
    source_hashes = json.loads((AUDIT / "运行与来源.json").read_text(encoding="utf8"))["sources_sha256"]
    dependencies = {s:sha((ARCHIVE/s).read_bytes()) for s in
                    ["plan_b/experiment.py","plan_b/fitness.py","plan_b/enhanced_optimizer.py"]}
    assert all(source_hashes[s] == h for s,h in dependencies.items())
    lock = {"protocol":sha(PROTOCOL.read_bytes()), "generator":sha(Path(__file__).read_bytes()),
            "archive":dependencies, "pixels":pixels, "python":platform.python_version(),
            "packages":{n:version(n) for n in ["numpy","scipy","scikit-image","pandas","Pillow"]},
            "groups":ARMS,"seeds":SEEDS,"K":KS,"images":sorted(images)}
    if mode == "formal":
        passed = json.loads((ROOT / "pilot/verified.json").read_text(encoding="utf8"))
        assert passed["pairs"] == 3 and passed["lock"] == lock
    write_json(out / "protocol.json", lock)
    t = time.perf_counter()
    manifest = {}
    for image_id, name in enumerate(sorted(images)):
        if mode == "pilot" and name not in PILOT:
            continue
        histogram = compute_histogram(images[name])
        joint = compute_2d_histogram(images[name])
        for k in ([PILOT[name]] if mode == "pilot" else KS):
            seeds = [142] if mode == "pilot" else SEEDS
            pairs = [make_pair(histogram, joint, k, seed, image_id, mode == "pilot") for seed in seeds]
            vectors, scores, selected, priorities, counts = map(np.stack, zip(*pairs))
            path = out / f"{name}_K{k:02}.npz"
            temp = path.with_suffix(".writing")
            with temp.open("wb") as stream:
                np.savez_compressed(stream, vectors=vectors, scores=scores, selected=selected,
                                    priorities=priorities, guided_coordinate_counts=counts,
                                    slots=SLOTS, sources=np.array(["Tent"]*30+["QOBL"]*30+["third"]*30),
                                    real_positions=real_positions(histogram), image=name, k=k,
                                    seeds=seeds, arms=ARMS, pixel_sha256=pixels[name])
            temp.replace(path)
            manifest[path.name] = sha(path.read_bytes())
        print(name, "saved", flush=True)
    write_json(out / "manifest.json", {"files":manifest,"elapsed_seconds":time.perf_counter()-t})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["pilot","formal"])
    main(parser.parse_args().mode)

