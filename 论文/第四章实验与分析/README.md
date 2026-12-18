# 第四章实验设计与结果分析　首轮 A

[阅读正文](第四章.md) · [Word](第四章_4.1-4.5.docx) · [同版 PDF](第四章_4.1-4.5.pdf) · [预算试跑与正式协议草案](研究四试跑报告.md) · [24 条检查点](试跑/检查点.csv)

正文覆盖 4.1–4.5。4.6 和 4.7 留待正式预算实验完成。阶段 A 以 004a95d 为起点，原研究档案对应 397613a。模型代码和历史数据只读。五章稿取自本地早期版本，图 4-3 从该稿保留原论文图 2；本目录自带插图。正式实验未运行。

## 数字追溯与复算

以下在本目录执行，脚本用 Python 3.14，依赖版本见试跑/环境.json，另需 pandas、Pillow、matplotlib、python-docx、PyMuPDF。所有表均先算后舍入。命令中的根目录相对路径为 ../..。

|位置|原始数据与条件|计算、输出与定位|复算入口|
|---|---|---|---|
|表4-1、图4-1|plan_b/experiment.py 的加载函数及 test_images/README.md|像素.csv 全13行，三幅样例的 bincount 除以像素数|analysis.py、plots.py|
|表4-2|revision/results/merged_per_run.csv，原10图与补3图已合并|30次按八位小数求和后并列平均秩，各场景名次.csv 的65行，平均秩.csv 的10行|analysis.py、check4.py ../..|
|图4-2、表4-3|同表按 K、算法取390行；逐图各30次|对RIME.csv 按 Image 与 K，整体指标.csv 按 K 与算法筛选。K＝15 重点查 Moon 和 BrainMRI|analysis.py|
|图4-3|final/最终版/Final_Paper.pdf 图2|K＝15，图示沿用原稿，运行编号、阈值无逐项映射|图/3.png|
|图4-4、4-5，表4-4|论文/研究一/数据/正式候选.zip，13图×5档×10种子，两臂各90候选|重评分/场景复算.csv 按图、K，原研究数据/分K.csv 全5行。中位及最低收益取均匀减引导。起点统计/02 文件列出332对持平来源|研究一的 check.py 和 derive.py|
|4.3.2–3、表4-5|研究一/数据/逐次配对.csv，Baboon K10 种子42–51；三例 K15|起点统计/01 查 opposed 和 joint_count；03 查 K5 分层；逐图留一.csv 每档13行极值，分散度取435对解码向量坐标绝对差均值|同上|
|表4-6、图4-6|experiments/results/ablation_per_run_13img.csv，完整与 w/o Valley|跳跃逐次、逐图、分档，按 K、图、seed 查；配对为关减开。Astronaut K25 种子47的移除结果查 drop_best|analysis.py|
|表4-7|对话记录/关键结果/研究二_案例回放.csv 的4行，种子42|回放.csv 对照两组最终得分、试探事件和成功次数。初次案例选择来自既存回放|回放.py|
|4.5.1、表4-8|plan_b/enhanced_optimizer.py，Satellite，K15，种子42|排列.csv 的末2行对应图3-3。初筛追踪.csv 按 sort 与 slot 对齐，0–29 引导、30–59 Tent、60–89 准反向。rank>0 的槽位交集24，decoded 去重交集17|analysis.py、verify.py|
|表4-9、图4-7|消融同表，完整与 w/o Sort，每场景10次|排序逐次.csv 650行，排序逐图.csv 65行，排序分档.csv 5行。均值正、胜≥6、关减开IQR为正分别判定。双改善为前者与第三项交集。leave_min/max 为每次去掉一幅图的跨图均值极值|analysis.py、check4.py ../..|
|图4-8、表4-10|同表取 Chelsea 和 Baboon，K25|排序逐图.csv 的两行、排序逐次.csv 对应20行。drop_best 为剔除最大收益一对后余九对均值|analysis.py|
|预算核查|消融同表 w/o LocalRef 与完整版本，K25；另用 seed 52 独立试跑|等轮细化分档.csv 最后一行与试跑/检查点.csv 分开。试跑的 first 为首次命中当前最好值的时刻，严格刷新下亦为最近刷新时刻，s 为轮初停滞，clock 为检查点停滞|budget.py、audit.py|

- 运行 `python -B check4.py ../..` 作独立十进制交叉复算。随后 `python -B analysis.py` 先用研究二已有逐图表回归，再用同一逻辑处理研究三。Run 从 1 起，两份消融入口均使用 41＋Run。脚本预期 65 个场景完整。核验前保留归档目录，建议在工作副本运行。
- 研究一用 `python -B ../研究一/补充复核/check.py ../.. 新重评分` 和 `python -B ../研究一/补充复核/derive.py ../.. 新统计`，输出目录须为空。复算保留原来 52、36、14 的结论，补入 Baboon 场景与运行层级差异。研究二用 `python -B 回放.py`，本轮重放已有两对，未扩充样本。
- `python -B plots.py` 重画统计图。图 4-3、4-4 使用随附原图，后者源于研究一。其余图另附可编辑 SVG。运行 `python word.py` 读取 Markdown 和图，Word 原生表可修改，正文采用第三章的黑体标题与宋体段落。用 Word 导出同名 PDF 后运行 `python -B verify.py`。
- `python -B budget.py` 运行回归和独立试跑，`python -B audit.py` 复核。相同代码可读回完整日志。为跨平台保持脚本字节摘要，请保留 budget.py 原始换行。全量实验另见协议。

## 写作依据

开题学院模板整合定稿 2.1、2.2 和 12 月 3 日第 0931 条确定问题与预算约束。12 月 11 日研究三比较方案、12 月 13 日方法章、12 月 19 日 v2 用来区分阶段。卢嘉霖范文第 4 章只借鉴先交代设置再分问题列证据的组织方式。第三章式（3-11）是整轮核算，试跑按逐次前缀读数。前期原文表 2 和图 2 只支持原设置。

[Demšar 第3节](https://www.jmlr.org/papers/v7/demsar06a.html)用于平均秩；[优化评测综述第4–6节](https://arxiv.org/pdf/2007.03488)用于区分固定开销与达标成本；[Yoon 等](https://doi.org/10.1016/j.tcs.2011.08.015)用于解释多种表示映射到同一解。另查[灰狼算法第3.2节](https://www.mdpi.com/2313-7673/9/11/700)、[区间优化](https://doi.org/10.1007/978-3-319-25751-8_42)及[方差准则下的稳定性比较](https://doi.org/10.1016/j.knosys.2023.110587)，只作背景定位。具体得分、窗口、阈值边界和递推均以本项目实现及穷举核验为据。
