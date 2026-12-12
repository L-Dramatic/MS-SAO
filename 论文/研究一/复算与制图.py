"""从归档候选生成研究一的分析表和图。可加 --rescore 逐向量调用原目标函数。"""
import argparse
import hashlib
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import pdist

HERE = Path(__file__).resolve().parent
DATA = HERE / "数据"
OUT = None
FIG = None
sys.path.insert(0, str(HERE.parents[1]))
from plan_b.experiment import _load_test_images
from plan_b.fitness import compute_histogram, compute_2d_histogram, kapur_entropy_2d

KS = [5, 10, 15, 20, 25]
CASES = ["Satellite", "Chelsea", "Cameraman"]
BLUE, RED = "#216786", "#a64d39"
font = Path("C:/Windows/Fonts/msyh.ttc")
if font.exists():
    font_manager.fontManager.addfont(str(font))
    family = font_manager.FontProperties(fname=font).get_name()
else:
    candidates = ["Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC",
                  "Microsoft YaHei", "SimHei", "Noto Sans CJK JP"]
    available = {face.name for face in font_manager.fontManager.ttflist}
    family = next((name for name in candidates if name in available), None)
    if family is None:
        raise RuntimeError("没有找到可用的中文字体，请安装思源黑体或配置适用的中文字体。")
plt.rcParams.update({"font.family": family, "font.size": 10, "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 185})


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def csv(frame, name):
    frame.to_csv(OUT / name, index=False, encoding="utf-8-sig", float_format="%.12g")


def read_pairs(images, rescore, strict=False):
    n_diff, err_max = 0, 0.0
    rows, pools = [], {}
    lock = json.loads((DATA / "protocol.json").read_text(encoding="utf8"))
    joints = {}
    for name in lock["images"]:
        assert hashlib.sha256(images[name].tobytes()).hexdigest() == lock["pixels"][name]
        if rescore:
            joints[name] = compute_2d_histogram(images[name])
    with ZipFile(DATA / "正式候选.zip") as archive:
        files = json.loads(archive.read("manifest.json"))["files"]
        assert len(files) == 65
        for file, digest in files.items():
            raw = archive.read(file)
            assert hashlib.sha256(raw).hexdigest() == digest
            with np.load(io.BytesIO(raw), allow_pickle=False) as d:
                name, k = str(d["image"]), int(d["k"])
                pools[name] = d["real_positions"]
                vectors, scores, flags = (d[key] for key in ["vectors", "scores", "selected"])
                np.testing.assert_array_equal(d["arms"], ["guided", "uniform"])
                np.testing.assert_array_equal(d["seeds"], np.arange(42, 52))
                np.testing.assert_array_equal(vectors[:, 0, :60], vectors[:, 1, :60])
                for i, seed in enumerate(d["seeds"]):
                    row = {"image": name, "k": k, "seed": seed}
                    for arm, label in enumerate(d["arms"]):
                        vals = scores[i, arm]
                        if rescore:
                            predicted = np.asarray([kapur_entropy_2d(v, joints[name]) for v in vectors[i, arm]])
                            if not (np.isfinite(predicted).all() and np.isfinite(vals).all()):
                                raise ValueError(f"非有限得分 {name}, K={k}, seed={seed}, {label}")
                            err = np.abs(predicted - vals)
                            n_diff += int(np.count_nonzero(err))
                            err_max = max(err_max, float(err.max()))
                            np.testing.assert_allclose(predicted, vals, rtol=0,
                                                       atol=0 if strict else 1e-12, equal_nan=False,
                                                       err_msg=f"{name} K={k} seed={seed} {label}")
                            # 同分时共用原优先号，严格比较前 30 个槽位的完整顺序。
                            pri = d["priorities"][i]
                            np.testing.assert_array_equal(np.lexsort((pri, predicted))[:30],
                                                          np.lexsort((pri, vals))[:30])
                            vals = predicted
                        sel = np.lexsort((d["priorities"][i], vals))[:30]
                        np.testing.assert_array_equal(np.sort(sel), np.flatnonzero(flags[i, arm]))
                        coords = np.rint(vectors[i, arm, sel]).astype(int)
                        row.update({label+"_median": np.median(vals[sel]), label+"_best": min(vals[sel]),
                                    label+"_third": np.mean(sel >= 60),
                                    label+"_spread": pdist(coords, "cityblock").mean() / k})
                    for metric in ["best", "median", "spread"]:
                        delta = row["uniform_"+metric] - row["guided_"+metric]
                        row["delta_"+metric] = -delta if metric == "spread" else delta
                    rows.append(row)
    pairs = pd.DataFrame(rows).sort_values(["image", "k", "seed"])
    assert len(pairs) == 650 and not pairs.duplicated(["image", "k", "seed"]).any()
    if rescore:
        print(f"重评分逐位差异 {n_diff} 条，最大绝对差 {err_max:.4g}，严格模式 {strict}")
        archived = pd.read_csv(DATA / "逐次配对.csv").set_index(["image", "k", "seed"]).sort_index()
        current = pairs.set_index(["image", "k", "seed"]).sort_index()
        pd.testing.assert_index_equal(current.index, archived.index)
        for key in ["delta_median", "delta_best", "delta_spread"]:
            np.testing.assert_array_equal(np.sign(current[key]), np.sign(archived[key]))
    return pairs, pools


def analyze(pairs):
    scene = pairs.drop(columns="seed").groupby(["image", "k"]).mean()
    ref = pd.read_csv(DATA / "逐图结果.csv").set_index(["image", "k"]).sort_index()
    pd.testing.assert_index_equal(ref.index, scene.index)
    np.testing.assert_allclose(scene, ref[scene.columns], atol=1e-9, rtol=0)
    for key in ["delta_median", "delta_best", "delta_spread"]:
        np.testing.assert_array_equal(np.sign(scene[key]), np.sign(ref[key]))
    scene = scene.reset_index()
    ks = scene.groupby("k").mean(numeric_only=True)
    for metric in ["median", "best"]:
        ks[metric+"_positive"] = scene.groupby("k")["delta_"+metric].agg(lambda s: (s > 0).sum())
    cross = pd.crosstab(np.sign(scene.delta_median), np.sign(scene.delta_best)).reindex(
        index=[1, 0, -1], columns=[1, 0, -1], fill_value=0)
    cross.index = pd.Index(["改善", "持平", "变差"], name="中位得分")
    cross.columns = ["最好改善", "最好持平", "最好变差"]
    loo = []
    for image in sorted(scene.image.unique()):
        remain = scene[scene.image != image]
        for k, group in remain.groupby("k"):
            loo.append(dict(omit=image, k=k, n=len(group), median=group.delta_median.mean(),
                            best=group.delta_best.mean(), spread=group.delta_spread.mean(),
                            median_positive=(group.delta_median > 0).sum()))
    csv(pairs, "逐次配对.csv")
    csv(ks.reset_index(), "分K.csv")
    csv(cross.reset_index(), "交叉统计.csv")
    csv(pd.DataFrame(loo), "逐图留一.csv")
    return scene


def method_figures(images, pools):
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 2.6), width_ratios=[1, 2.3], layout="constrained")
    im = images["Satellite"]
    ax[0].imshow(im, cmap="gray", vmin=0, vmax=255)
    ax[0].axis("off")
    ax[0].set_title("Satellite 灰度输入")
    h = compute_histogram(im)
    smooth = gaussian_filter1d(h, 5)
    ax[1].fill_between(range(256), h, color="#cbd6da", label="原始频率")
    ax[1].plot(smooth, color=BLUE, label="平滑曲线")
    pos = pools["Satellite"]
    ax[1].scatter(pos, smooth[pos], color=RED, s=27, label="候选位置", zorder=3)
    ax[1].set(xlabel="灰度级", ylabel="像素比例", xlim=(0, 255))
    ax[1].legend(frameon=False, fontsize=8)
    save(fig, "01_位置.png")
    fig, ax = plt.subplots(figsize=(8.1, 2.65), layout="constrained")
    for y, (name, k) in enumerate([("Chelsea", 20), ("HubbleDF", 5), ("Satellite", 5)]):
        m = len(pools[name])
        parts = (min(m,k), 0 if m else min(15,k), max(0,k-(m or 15)))
        left = 0
        for width, color in zip(parts, [BLUE, "#8a6652", "#d9e1e5"]):
            if width:
                ax.barh(y, width, left=left, height=.48, color=color)
                ax.text(left+width/2, y, str(width), ha="center", va="center",
                        color="#172636" if color=="#d9e1e5" else "white")
            left += width
    ax.set(yticks=[0,1,2], yticklabels=["Chelsea · K=20", "HubbleDF · K=5", "Satellite · K=5"],
           xlabel="每个引导向量的坐标数（加扰动前）", xticks=range(0,21,5))
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=c, label=l) for c,l in
                       zip([BLUE,"#8a6652","#d9e1e5"], ["图像检出","等距后备","均匀补足"])],
              loc="upper right", frameon=False, ncol=3, fontsize=9)
    save(fig, "02_坐标来源.png")
    fig, ax = plt.subplots(figsize=(9.6, 2.7), layout="constrained")
    ax.set(xlim=(0,10), ylim=(0,3))
    ax.axis("off")
    def box(x,y,w,h,label):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.03",ec=BLUE,fc="#f1f5f6"))
        ax.text(x+w/2,y+h/2,label,ha="center",va="center",fontsize=9)
    def arrow(p,q):
        ax.annotate("",q,p,arrowprops=dict(arrowstyle="->",color=BLUE))
    box(.05,1,1.95,.95,"同批 60 个浮点向量\n复制给两组")
    for y,label in [(1.93,"加入引导向量 30 个"),(.32,"加入均匀向量 30 个")]:
        arrow((2.05,1.46),(2.77,y+.3))
        box(2.8,y,1.75,.62,label)
        arrow((4.59,y+.31),(5.18,y+.31))
        box(5.2,y,2.0,.62,"负熵由低到高取 30 个")
        arrow((7.25,y+.31),(7.92,1.48))
    box(7.95,1,1.95,.95,"首次迭代前停止\n配对计算质量与距离差")
    ax.text(5.2,1.43,"同分共用优先号",color=BLUE,fontsize=9)
    save(fig,"03_配对.png")


def result_figures(scene, pairs):
    grid = scene.pivot(index="image",columns="k",values="delta_median")
    limit = np.abs(grid.to_numpy()).max()
    fig,ax = plt.subplots(figsize=(6.7,5.35),layout="constrained")
    plot = ax.imshow(grid,aspect="auto",cmap="RdBu",norm=TwoSlopeNorm(0,-limit,limit))
    ax.set(xticks=range(5),xticklabels=KS,yticks=range(13),yticklabels=grid.index,xlabel="阈值数 K")
    for (i,j),v in np.ndenumerate(grid.to_numpy()):
        ax.text(j,i,f"{v:+.2f}",ha="center",va="center",fontsize=10,color="white" if abs(v)>.56*limit else "#19272f")
    fig.colorbar(plot,ax=ax,label="中位得分改善量",shrink=.78)
    save(fig,"04_逐场景.png")
    fig,ax = plt.subplots(figsize=(7.3,4.4),layout="constrained")
    for k,mark in zip(KS,["o","s","^","D","v"]):
        g = scene[scene.k==k]
        ax.scatter(g.delta_median,g.delta_best,s=34,alpha=.78,marker=mark,label=f"K={k}",edgecolors="white",linewidths=.35)
    ax.axhline(0,color="#45535a",lw=.8)
    ax.axvline(0,color="#45535a",lw=.8)
    for name,offset in zip(CASES,[(12,-17),(-85,9),(-40,21)]):
        row=scene[(scene.k==15)&(scene.image==name)].iloc[0]
        ax.annotate(name,(row.delta_median,row.delta_best),xytext=offset,textcoords="offset points",
                    fontsize=8,arrowprops=dict(arrowstyle="-",lw=.7))
    ax.set(xlabel="入选种群中位得分改善量",ylabel="最好个体得分改善量")
    ax.legend(frameon=False,ncol=3,fontsize=8)
    save(fig,"05_指标对照.png")
    fig,axes=plt.subplots(2,3,figsize=(8.6,4.2),layout="constrained")
    for j,name in enumerate(CASES):
        group=pairs[(pairs.k==15)&(pairs.image==name)]
        for i,field in enumerate(["median","spread"]):
            ax=axes[i,j]
            vals=group[["uniform_"+field,"guided_"+field]].to_numpy()
            ax.plot([0,1],vals.T,color="#839ba8",alpha=.68,lw=.8,marker="o",ms=2)
            ax.plot([0,1],vals.mean(axis=0),color=RED,lw=2,marker="o",ms=4)
            ax.set(xticks=[0,1],xticklabels=["均匀","引导"],xlim=(-.2,1.2))
            if j==0: ax.set_ylabel(["种群中位负熵","个体间距离（灰度级）"][i])
            if i==0: ax.set_title(name)
    save(fig,"06_案例.png")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--rescore",action="store_true")
    parser.add_argument("--out", type=Path, required=True, help="新建或空的复算目录")
    parser.add_argument("--strict", action="store_true", help="重评分要求数值完全相等，自动启用 --rescore")
    args=parser.parse_args()
    if args.strict:
        args.rescore = True
    OUT=args.out.resolve()
    OUT.mkdir(parents=True,exist_ok=True)
    if any(OUT.iterdir()): parser.error("请指定空目录")
    FIG=OUT/"图"
    FIG.mkdir()
    images=_load_test_images()
    pairs,pools=read_pairs(images,args.rescore,args.strict)
    scene=analyze(pairs)
    method_figures(images,pools)
    result_figures(scene,pairs)
    print(f"{len(pairs)} pairs, {len(scene)} scenes, 6 figures; rescore={args.rescore}")
