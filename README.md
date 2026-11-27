# E-MSSAO · 灰度图像多阈值分割

本仓库归档李星烁（Xingshuo Li）的 ICIC 2026 论文 *E-MSSAO: Enhanced Multi-Strategy Snow Ablation Optimizer for Multi-Level Threshold Image Segmentation Using 2D Kapur Entropy*，作为后续本科毕业设计的研究起点。

给定灰度图像和阈值数 (K)，算法寻找一组有序阈值，把灰度划分成 (K+1) 个区间。二维 Kapur 熵利用像素灰度与邻域均值的联合直方图评价候选阈值。MS-SAO 在雪消融优化器上增加初始化、停滞逃逸和算子选择机制。E-MSSAO 进一步加入直方图引导初始化、谷值跳跃、阈值排序修复和贪心局部精修。

## 从哪个文件开始

| 想了解什么 | 推荐入口 |
|---|---|
| 已发表工作的研究问题、方法与结论 | [论文定稿 PDF](final/最终版/Final_Paper.pdf) · [可编辑的 Word 定稿](final/最终版/Final_Paper.docx) |
| 方便 ChatGPT 读取的分章正文与公式 | [LaTeX 主文件](paper/mine/overleaf/main.tex) · [方法](paper/mine/overleaf/sections/method.tex) · [实验](paper/mine/overleaf/sections/experiments.tex) · [参考文献](paper/mine/overleaf/refs.bib)。LaTeX 和[中文稿](paper/mine/paper_draft.md)为写作阶段材料，引用以定稿为准。 |
| 从基础算法追到图像分割实现 | [基础 MS-SAO](src/algorithms/ms_sao.py) → [分割优化器 E-MSSAO](plan_b/enhanced_optimizer.py) · [目标函数与评价指标](plan_b/fitness.py) · [算法伪代码](paper/mine/algorithm1_pseudocode.md) |
| 主实验怎么跑、用了哪些图片 | [主实验入口](plan_b/experiment.py) · [图像来源、加载方式和文件校验值](plan_b/test_images/README.md) |
| 从原始数据复核定稿 | [合并逐次结果](revision/results/merged_per_run.csv) · [场景汇总](revision/results/merged_results.csv) · [汇总与统计代码](revision/merge_and_analyze.py) |
| 比较算法排名 | [Friedman 总排名](revision/results/merged_friedman.json) · [各阈值数排名](revision/results/friedman_by_K.json) · [Nemenyi 检验](revision/results/merged_nemenyi.csv) · [逐阈值数胜平负](revision/results/win_tie_loss_by_K.json) |
| 哪个组件起作用、快慢如何权衡 | [13 图消融逐次结果](experiments/results/ablation_per_run_13img.csv) · [消融入口](plan_b/ablation_experiment.py) · [局部精修的时间与收益](revision/results/efficiency_tradeoff.csv) · [参数敏感性](revision/results/sensitivity_grouped.csv) |
| 复用图表和写作材料 | [实验图](experiments/figures/) · [返修图表和统计结果](revision/results/) · [论文图表源文件](paper/mine/overleaf/figures/) |

## 如何区分两批实验

| 记录 | 图像数 | 阈值数设置 | 每个场景 | 逐次记录数 |
|---|---:|---|---|---:|
| [原始主实验](experiments/results/segmentation_per_run.csv) | 10 | 5、10、15、20、25 | 10 个算法，各 30 次 | 15,000 |
| [返修补充实验](revision/results/new_images_per_run.csv) | 3 | 同上 | 同上 | 4,500 |
| [定稿合并数据](revision/results/merged_per_run.csv) | 13 | 同上 | 同上 | 19,500 |

合并表已经包含前两批记录。每行由 `Image,K,Algorithm,Run` 标识，后三列为 `Fitness,PSNR,SSIM`。Fitness 是取负的熵，数值越小表示该目标越好。PSNR 和 SSIM 衡量分割后灰度图与原图的接近程度。仓库没有提供逐像素语义标签，不能据此计算对真实物体边界的识别准确率。

13 图汇总中，RIME 平均排名 1.854，E-MSSAO 为 2.408，两者差距小于 Nemenyi 临界差 1.7319。单独看阈值数，E-MSSAO 在 (K=20) 和 (K=25) 两组的平均排名均为第一。65 个场景分别和 9 个对手进行 Wilcoxon 秩和检验，共 399 胜、171 次无显著差异、15 负。一次比较对应一个场景和一个对手。

## 运行与复核

在仓库根目录安装依赖后，可先查看入口支持的参数。

```sh
python -m pip install -r requirements.txt
python plan_b/experiment.py --help
```

要实际运行，可在单独的工作副本执行 `python plan_b/experiment.py --quick`。快速模式也会写入 `experiments/results/` 和 `experiments/figures/` 的固定文件名。加载器会发现当前图像目录中的补充图，重建原始 10 图结果时请按[图像清单](plan_b/test_images/README.md)限定输入。另一个入口 [src/benchmark_exp.py](src/benchmark_exp.py) 跑连续函数基准，单独依赖 PyTorch。

本次归档保留了历史实验数值。脚本副本修正了旧机器的路径和主实验末尾绘图代码的缩进，并补充了运行依赖。历史脚本可用于继续开发，仓库中的统计值来自论文原实验。
