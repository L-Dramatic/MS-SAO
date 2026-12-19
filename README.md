# 本科毕业论文项目 · 基于改进雪消融优化算法的灰度图像多阈值分割方法研究

[第三、四章合稿](论文/第三四章合稿/README.md) · [Word](论文/第三四章合稿/第三四章合稿.docx) · [PDF](论文/第三四章合稿/第三四章合稿.pdf)

[第三、四章联读核验](论文/第三四章联读核验.md) · [第三章 PDF](论文/第三章方法初稿/第三章_E-MSSAO方法_正式初稿.pdf) · [第四章 PDF](论文/第四章实验与分析/第四章_实验设计与结果分析.pdf) · [归档复核脚本](论文/联读核验.py)

实验章：[第四章完整稿与实验档案](论文/第四章实验与分析/) · [Word](论文/第四章实验与分析/第四章_实验设计与结果分析.docx) · [PDF](论文/第四章实验与分析/第四章_实验设计与结果分析.pdf) · [正式实验分档表](论文/第四章实验与分析/正式/分档.csv)。

方法章：[第三章方法正式初稿（正文、Word、PDF 与复核材料）](论文/第三章方法初稿/)。

本仓库用于李星烁的本科毕业论文。前期 ICIC 2026 论文 *E-MSSAO: Enhanced Multi-Strategy Snow Ablation Optimizer for Multi-Level Threshold Image Segmentation Using 2D Kapur Entropy* 提供算法实现、灰度图像与原始逐次实验。毕业论文在此基础上研究四个问题：直方图引导能否改善初始种群，谷点跳跃在哪些条件下有益，排序修复如何影响终值和波动，以及相同评价预算下局部细化的收益。

前期论文的可复现基准固定在[归档提交 397613a](https://github.com/L-Dramatic/MS-SAO/tree/397613a56027bf8f4f420078c2ec48681fa1535e)。下表中的论文、代码与历史结果均可沿该版本追溯。

给定灰度图像和阈值数 (K)，算法寻找一组有序阈值，把灰度划分成 (K+1) 个区间。二维 Kapur 熵利用像素灰度与邻域均值的联合直方图评价候选阈值。MS-SAO 在雪消融优化器上增加初始化、停滞逃逸和算子选择机制。E-MSSAO 进一步加入直方图引导初始化、谷值跳跃、阈值排序修复和贪心局部精修。

## 从哪个文件开始

了解毕业论文当前进度，请先读[项目进度与关键结果](对话记录/项目进度.md)，再从[按日期整理的协作对话](对话记录/README.md)查阅最新讨论。实验数字可追溯到[逐图结果与案例回放表](对话记录/关键结果/)。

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
