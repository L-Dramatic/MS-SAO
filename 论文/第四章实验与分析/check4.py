"""只读检查第四章的历史表。用 python -B check4.py <仓库根目录> 运行。"""
import csv
import json
import sys
from decimal import Decimal as D
from itertools import product
from pathlib import Path
from statistics import mean

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
d1 = root / "论文/研究一/数据"
protocol = json.loads((d1 / "protocol.json").read_text(encoding="utf-8-sig"))
imgs, ks, seeds = (sorted(protocol[k]) for k in ("images", "K", "seeds"))
if len(set(imgs)) != 13 or ks != [5, 10, 15, 20, 25] or seeds != list(range(42, 52)):
    raise ValueError("请核实本地研究一协议是否已变更")
scenes = list(product(imgs, ks))
full = "E-MSSAO"

def load_table(path, key, expected):
    with path.open(encoding="utf-8-sig", newline="") as f:
        table = {}
        for row in csv.DictReader(f):
            idx = key(row)
            if idx in table:
                raise ValueError(f"{path} 重复键 {idx}")
            table[idx] = row
    target = set(expected)
    if table.keys() != target:
        raise ValueError(f"{path} 缺少 {len(target-table.keys())}，额外 {len(table.keys()-target)}")
    print(path.name, len(table), "行，键集合正确")
    return table

def history(path, algs, n):
    def key(r):
        return (r["Image"], int(r["K"]), r["Algorithm"], int(r["Run"]))
    rows = load_table(root / path, key, product(imgs, ks, algs, range(1, n+1)))
    scores = {}
    for idx, row in rows.items():
        v = D(row["Fitness"]) * 10**8
        if not v.is_finite() or v != v.to_integral_value():
            raise ValueError(f"请确认分数精度 {idx}")
        scores[idx] = int(v)
    return rows, scores

algs = ["PSO", "GWO", "WOA", "SSA", "HHO", "EO", "RIME", "SAO", "MS-SAO", full]
main, scores = history("revision/results/merged_per_run.csv", algs, 30)
totals = {(i,k,a): sum(scores[i,k,a,r] for r in range(1,31))
          for i,k in scenes for a in algs}
def rank(i,k,a):
    values = [totals[i,k,x] for x in algs]
    s = totals[i,k,a]
    return 1 + sum(x < s for x in values) + (values.count(s)-1)/2

print("4.2 总平均秩", {a: round(mean(rank(i,k,a) for i,k in scenes),3) for a in algs})
print("K，E 优于 RIME 的图数，RIME 减 E 的平均负熵差，E 与 RIME 的平均 SSIM")
for k in ks:
    diff = [totals[i,k,"RIME"]-totals[i,k,full] for i in imgs]
    ss = [mean(D(main[i,k,a,r]["SSIM"]) for i in imgs for r in range(1,31))
          for a in (full, "RIME")]
    print(k, sum(x > 0 for x in diff), round(mean(diff)/3e9, 6), *[round(x,6) for x in ss])

pairs = load_table(d1 / "逐次配对.csv", lambda r:(r["image"],int(r["k"]),int(r["seed"])),
                   product(imgs, ks, seeds))
def delta(i,k,s):
    p = pairs[i,k,s]
    return D(p["delta_median"]), D(p["delta_best"])
changes = {(i,k):[delta(i,k,s) for s in seeds] for i,k in scenes}
sums = {key:(sum(a for a,b in g),sum(b for a,b in g)) for key,g in changes.items()}
rev = [key for key,(a,b) in sums.items() if a>0 and b<0]
print("4.3 中位好、最好好、中位好但最好差、其中未在单对同时出现、逐次最好持平")
print(sum(a>0 for a,b in sums.values()), sum(b>0 for a,b in sums.values()), len(rev),
      sum(not any(a>0 and b<0 for a,b in changes[key]) for key in rev),
      sum(D(p["delta_best"])==0 for p in pairs.values()))

ablations = ["MS-SAO","w/o HistInit","w/o Valley","w/o Sort","w/o LocalRef",full]
_, hist = history("experiments/results/ablation_per_run_13img.csv", ablations, 10)
def iqr4(v):
    # n=10，线性分位数。四倍四分位距用整数比较，避免浮点误判。
    x = sorted(v)
    return x[6]+3*x[7]-3*x[2]-x[3]

for alt in ("w/o Valley","w/o Sort","w/o LocalRef"):
    agg = []
    for i,k in scenes:
        on, off = ([hist[i,k,a,r] for r in range(1,11)] for a in (full,alt))
        d = [x-y for x,y in zip(off,on)]
        win, tie = sum(v>0 for v in d), sum(v==0 for v in d)
        tight = iqr4(on) < iqr4(off)
        agg.append((k,sum(d),win,tie,tight))
        if alt == "w/o Sort" and k==25 and i in ("Chelsea","Baboon"):
            print(i, k, "平均收益、胜/平/负、IQR 关→开", sum(d)/1e9,win,tie,10-win-tie,
                  iqr4(off)/4e8,iqr4(on)/4e8)
    print(alt, "同轮数。K、平均收益、均值好、多数胜、IQR缩小、均值好且缩小、均值差却缩小、多数胜且缩小、胜/平/负")
    for k in ks+[None]:
        z = [row for row in agg if k is None or row[0]==k]
        _, vals, wins, ties, tighter = zip(*z)
        print(k or "合计",round(mean(vals)/1e9,6),sum(v>0 for v in vals),
              sum(w>=6 for w in wins),sum(tighter),sum(b and v>0 for v,b in zip(vals,tighter)),
              sum(b and v<0 for v,b in zip(vals,tighter)),sum(b and w>=6 for w,b in zip(wins,tighter)),
              sum(wins),sum(ties),len(z)*10-sum(wins)-sum(ties))
