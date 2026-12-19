"""在仓库副本中运行 python -B 论文/联读核验.py。只读取归档，不调用优化器。"""
import csv
import gzip
import hashlib
import io
import json
import math
import statistics
from pathlib import Path
from zipfile import ZipFile

import numpy as np

if not __debug__:
    raise SystemExit("核验需要启用断言，请去掉 -O 并关闭 PYTHONOPTIMIZE。")
home = Path(__file__).resolve().parent
chapter = home / "第四章实验与分析"
formal = chapter / "正式"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def group_sizes():
    for total, expected in [(300, [230, 240, 250, 260, 270, 280]), (500, [400, 450])]:
        different = []
        for t in range(1, total + 1):
            exact = max(1, 30 * (total - t) // total)
            original = max(1, int(30 * (1 - t / total)))
            if original != exact:
                assert original == exact - 1
                different.append(t)
        assert different == expected
        print(f"T={total} 探索人数少一人的轮次", different)


def initial_pools():
    count = ties = 0
    with ZipFile(home / "研究一/数据/正式候选.zip") as pack:
        names = [n for n in pack.namelist() if n.endswith(".npz")]
        assert len(names) == len(set(names)) == 65
        for name in names:
            with np.load(io.BytesIO(pack.read(name)), allow_pickle=False) as data:
                scores, selected = data["scores"], data["selected"]
                assert scores.shape == (10, 2, 90)
                vectors = data["vectors"]
                assert np.array_equal(vectors[:, 0, :60], vectors[:, 1, :60])
                assert np.array_equal(scores[:, 0, :60], scores[:, 1, :60])
                for pair, choices, order in zip(scores, selected, data["priorities"]):
                    assert sorted(order) == list(range(90))
                    for values, choice in zip(pair, choices):
                        idx = np.lexsort((order, values))
                        ties += int(values[idx[29]] == values[idx[30]])
                        assert np.array_equal(np.sort(idx[:30]), np.flatnonzero(choice))
                        count += 1
    assert (count, ties) == (1300, 0)
    print("初筛入选集合一致的候选池数及录取边界同分数", count, ties)


def escapes():
    def sample(name, arm):
        return [v for v in rows(chapter / name)
                if (v["image"], v["k"], v["seed"], v["arm"]) == ("Astronaut", "25", "47", arm)]
    for arm in ["on", "off"]:
        history = sample("逐轮回放.csv", arm)
        assert [int(v["t"]) for v in history] == list(range(1, 301))
        improved = [int(v["t"]) for v in history[:37]
                    if abs(float(v["start"]) - float(v["after_local"])) >= 1e-15]
        assert improved[-1] == 6 and not any(int(v["escapes"]) for v in history[:37])
        ev = sample("逃逸事件.csv", arm)
        first = ev[0]
        assert (first["t"], first["slot"]) == ("38", "14")
        assert (first["action"], first["accepted"], first["winner"]) == (
            ("DE", "1", "0") if arm == "on" else ("Levy", "0", "0"))
        jumps = [v for v in ev if v["action"] == "Valley"]
        if arm == "on":
            assert len(jumps) == 192 and not any(int(v["accepted"]) for v in jumps)
            assert sum(int(v["t"]) == 39 for v in jumps) == 2 and jumps[0]["t"] == "39"
        else:
            assert not jumps
    print("Astronaut，K=25，种子47。第38轮分支不同，第39轮首次跳跃。")


def trajectories():
    def key(v):
        return (v["image"], int(v["k"]), int(v["seed"]), int(v["on"]))
    index = {key(v): v["sha256"] for v in rows(formal / "日志索引.csv")}
    snapshots = {(*key(v), int(v["FE"])): v for v in rows(formal / "检查点.csv")}
    assert len(index) == 1300 and len(snapshots) == 2600
    ref = json.loads((formal / "参照.json").read_text(encoding="utf-8-sig"))
    frozen = hashlib.sha256((formal / "冻结.json").read_bytes()).hexdigest()
    initials, first_hits = {}, {}
    n_rounds = 0
    for path in sorted((formal / "按图归档").glob("*.zip")):
        with ZipFile(path) as archive:
            for entry in archive.infolist():
                raw = archive.read(entry)
                v = json.loads(gzip.decompress(raw))["data"]
                slug = v["name"], int(v["k"]), int(v["seed"]), int(v["on"])
                image, k, seed, on = slug
                assert v["stamp"] == frozen and v["version"] == "FE-v2.1B"
                assert hashlib.sha256(raw).hexdigest() == index.pop(slug)
                values = np.array(v["values"])
                assert values.shape == (15000,) and np.isfinite(values).all()
                initials[slug] = v["initial"], values[:150].tobytes()
                prefix = np.minimum.accumulate(values)
                optimum = float(ref[image][str(k)]["value"])
                improvements = np.flatnonzero(np.r_[True, np.diff(prefix) < 0]) + 1
                starts = list(range(120, 15000, 30 + 4 * k * on))
                assert starts == [q["e"] for q in v["rounds"]]
                last = improvements[np.searchsorted(improvements, starts, side="right") - 1]
                for q, j in zip(v["rounds"], last):
                    e = q["e"]
                    clock = e - max(120, int(j))
                    assert q["s"] == clock and q["p"] == min(0.5, max(0, (clock - 1500) / 1500))
                    assert q["n"] == max(1, 30 * (15000 - e) // 15000)
                    assert q["r"] == e / 15000 and abs(q["decay"] - math.exp(-e / 15000)) < 1e-14
                    n_rounds += 1
                for fe in (5000, 15000):
                    cp = snapshots.pop((*slug, fe))
                    assert prefix[fe - 1] == float(cp["best"])
                    assert abs(prefix[fe - 1] - optimum - float(cp["gap"])) < 1e-12
                    for field, tolerance in [("hit_1e3", 0.001), ("hit_1e4", 0.0001)]:
                        hits = np.flatnonzero(prefix[:fe] - optimum <= tolerance * abs(optimum))
                        first = int(hits[0] + 1) if hits.size else None
                        assert first == (int(cp[field]) if cp[field] else None)
                        if k == 5 and fe == 15000 and field == "hit_1e3":
                            first_hits[slug] = first
    assert not index and not snapshots and len(initials) == 1300
    for tag, sample in initials.items():
        assert sample == initials[(*tag[:3], 1 - tag[3])]
    print("前150次评分与初始化摘要相同的配对", len(initials) // 2, "轮初记录", n_rounds)
    for fe, expected in [(1000, [16, 112]), (15000, [128, 125])]:
        counts = [sum(x is not None and x <= fe for tag, x in first_hits.items() if tag[3] == arm)
                  for arm in [0, 1]]
        assert counts == expected
        print(f"K=5，第{fe}次评价，达标次数（关闭、开启）", counts)
    deltas = []
    for (image, k, seed, on), x in first_hits.items():
        y = first_hits[image, k, seed, 1]
        if not on and x is not None and y is not None:
            deltas.append(x - y)
    out = len(deltas), sum(x > 0 for x in deltas), statistics.median(deltas)
    assert out == (123, 116, 895)
    print("双方达标、开启先达标、首次达标次数之差中位数（关减开）", out)


if __name__ == "__main__":
    group_sizes()
    initial_pools()
    escapes()
    trajectories()
