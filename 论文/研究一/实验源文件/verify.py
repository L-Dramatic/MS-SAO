"""Rebuild all tables from saved candidates, using the archived objective."""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path("E:/paper2/MS-SAO-publish")))
from plan_b.experiment import _load_test_images
from plan_b.fitness import compute_2d_histogram, kapur_entropy_2d


def table(frame, path):
    frame.to_csv(path, encoding="utf-8-sig", index=False, float_format="%.12g")


def quarter_range(series):
    return series.quantile(.75) - series.quantile(.25)


def inspect(path, image, joint, seeds_expected, real_count):
    rows = []
    with np.load(path, allow_pickle=False) as data:
        name = str(data["image"])
        k = int(data["k"])
        assert path.stem == f"{name}_K{k:02}"
        assert str(data["pixel_sha256"]) == hashlib.sha256(image.tobytes()).hexdigest()
        np.testing.assert_array_equal(data["seeds"], seeds_expected)
        np.testing.assert_array_equal(data["slots"], range(90))
        np.testing.assert_array_equal(data["arms"], ["guided", "uniform"])
        np.testing.assert_array_equal(data["sources"], ["Tent"]*30 + ["QOBL"]*30 + ["third"]*30)
        n_real = len(data["real_positions"])
        assert n_real == real_count
        options = n_real or 15
        expected_counts = [min(n_real,k), min(15,k) if not n_real else 0, max(0,k-options)]
        vectors, scores, flags = (data[key] for key in ["vectors","scores","selected"])
        assert vectors.shape == (len(seeds_expected),2,90,k)
        assert scores.shape == flags.shape == vectors.shape[:3]
        assert np.all(np.diff(vectors,axis=-1)>=0) and vectors.min()>=0 and vectors.max()<=255
        for idx,seed in enumerate(seeds_expected):
            priorities = data["priorities"][idx]
            np.testing.assert_array_equal(sorted(priorities), range(90))
            np.testing.assert_array_equal(vectors[idx,0,:60], vectors[idx,1,:60])
            np.testing.assert_array_equal(scores[idx,0,:60], scores[idx,1,:60])
            np.testing.assert_array_equal(data["guided_coordinate_counts"][idx],expected_counts)
            record = dict(image=name,k=k,seed=seed,real_positions=n_real,
                          coverage=min(n_real,k)/k, fallback=int(n_real==0),
                          real_coordinates=expected_counts[0],fallback_coordinates=expected_counts[1],
                          fill_coordinates=expected_counts[2])
            for arm, group in enumerate(["guided","uniform"]):
                rebuilt = [kapur_entropy_2d(row,joint) for row in vectors[idx,arm]]
                np.testing.assert_array_equal(rebuilt, scores[idx,arm])
                ids = sorted(range(90),key=lambda i:(rebuilt[i],priorities[i]))[:30]
                np.testing.assert_array_equal(sorted(ids), np.flatnonzero(flags[idx,arm]))
                vals = np.asarray(rebuilt)[ids]
                coords = np.rint(vectors[idx,arm,ids]).astype(np.int64)
                record.update({group+"_median":float((vals[14]+vals[15])/2),
                               group+"_best":float(vals[0]),
                               group+"_spread":float(pdist(coords,metric="cityblock").mean()/k)})
                for pos,src in enumerate(["tent","qobl","third"]):
                    record[group+"_"+src] = sum(i//30 == pos for i in ids)/30
            for field in ["median","best"]:
                record["delta_"+field] = record["uniform_"+field] - record["guided_"+field]
            record["delta_spread"] = record["guided_spread"] - record["uniform_spread"]
            rows.append(record)
    return rows


def main(mode):
    t = perf_counter()
    out = HERE / mode
    lock = json.loads((out/"protocol.json").read_text(encoding="utf8"))
    manifest = json.loads((out/"manifest.json").read_text(encoding="utf8"))["files"]
    images = _load_test_images()
    expected = list(itertools.product(sorted(images),[5,10,15,20,25]))
    seeds = list(range(42,52))
    if mode == "pilot":
        expected = [("Satellite",5),("HubbleDF",10),("Chelsea",20)]
        seeds = [142]
    assert set(manifest) == {f"{n}_K{k:02}.npz" for n,k in expected}
    previous = pd.read_csv(HERE.parent/"01_前期复核/输入图像核对.csv").set_index("图像")
    records = []
    for name in sorted({n for n,k in expected}):
        joint = compute_2d_histogram(images[name])
        real = 0 if name == "Chelsea" else int(previous.loc[name,"默认候选位置数含后备"])
        for n,k in expected:
            if n != name:
                continue
            path = out / f"{name}_K{k:02}.npz"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest[path.name]
            records.extend(inspect(path, images[name], joint, seeds, real))
    pairs = pd.DataFrame(records)
    assert len(pairs) == len(expected)*len(seeds) and not pairs.duplicated(["image","k","seed"]).any()
    table(pairs,out/"配对结果.csv")
    grouped = pairs.groupby(["image","k"])
    means = grouped.mean(numeric_only=True).drop(columns="seed")
    means["delta_median_iqr"] = grouped.delta_median.agg(quarter_range)
    means["n_positive_seeds"] = grouped.delta_median.agg(lambda x:(x>0).sum())
    means["n_zero_seeds"] = grouped.delta_median.agg(lambda x:(x==0).sum())
    table(means.reset_index(),out/"逐图结果.csv")
    by_k = means.groupby("k")
    summary = by_k.mean().drop(columns=["n_positive_seeds","n_zero_seeds","delta_median_iqr"])
    summary["images_positive"] = by_k.delta_median.agg(lambda x:(x>0).sum())
    summary["images_negative"] = by_k.delta_median.agg(lambda x:(x<0).sum())
    summary["images_zero"] = by_k.delta_median.agg(lambda x:(x==0).sum())
    table(summary.reset_index(),out/"分K结果.csv")
    result = dict(lock=lock,pairs=len(pairs),scenes=len(expected), rescored=len(pairs)*180,
                  scores_exact=True, selection_exact=True, shared_exact=True,
                  audit_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  elapsed_seconds=perf_counter()-t)
    (out/"verified.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    print(summary[["delta_median","delta_best","delta_spread","images_positive","images_negative","images_zero"]].to_string())


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["pilot","formal"])
    main(parser.parse_args().mode)

