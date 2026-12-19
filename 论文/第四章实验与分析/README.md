# 第四章　实验设计与结果分析

[完整正文](第四章.md) · [Word](第四章_实验设计与结果分析.docx) · [同版 PDF](第四章_实验设计与结果分析.pdf) · [预检与异常记录](验收记录.md) · [固定协议](正式/规则.md) · [正式分档表](正式/分档.csv)

与第三章联读修订后共 20 页（含本章参考文献），含 10 幅图、14 张表和 4 个 Word 原生公式。[验收记录](验收记录.md)中的 19 页对应 B 轮原稿。主实验只比较相同轮数下的归档实现。4.3 使用前一阶段新增的初始化对照。4.4、4.5 重分析历史消融并核验具体路径。4.6 使用 B 轮的 650 对等评价预算轨迹。本次修订从原始日志复算早期达标次数和逐图留一结果，未重跑搜索。

**审阅重点**　表 4-12 中，开启细化的平均差距在两个检查点、五档 K 上均更大。图 4-9 展示早期变化，图 4-10 给出 K＝25 的 130 对结果。原稿和试跑仍可从[首轮 A](https://github.com/L-Dramatic/MS-SAO/tree/73ae4c2d77f81295b7d4dba0a4494ce34c07363d/论文/第四章实验与分析/)读取。本次与[第三章](../第三章方法初稿/第三章正文.md)同步修订，历史实验与试跑文件保持原样。参见[联读核验与复现说明](../第三四章联读核验.md)。

## 数字追溯与复算

以下在本目录执行，脚本用 Python 3.14，正式运行环境见正式/预检.json，另需 pandas、Pillow、matplotlib、python-docx、PyMuPDF。所有表均先算后舍入。命令中的根目录相对路径为 ../..。

|位置|原始数据与条件|计算、输出与定位|复算入口|
|---|---|---|---|
|表4-1、图4-1|plan_b/experiment.py 的加载函数及 test_images/README.md|像素.csv 全13行，三幅样例的 bincount 除以像素数|analysis.py、plots.py|
|表4-2|revision/results/merged_per_run.csv，原10图与补3图已合并|30次按八位小数求和后并列平均秩，各场景名次.csv 的65行，平均秩.csv 的10行|analysis.py、check4.py ../..|
|图4-2、表4-3|同表按 K、算法取390行；逐图各30次|对RIME.csv 按 Image 与 K，整体指标.csv 按 K 与算法筛选。K＝15 重点查 Moon 和 BrainMRI|analysis.py|
|图4-3|final/最终版/Final_Paper.pdf 图2|K＝15，图示沿用原稿，运行编号、阈值无逐项映射|图/3.png|
|图4-4、4-5，表4-4|论文/研究一/数据/正式候选.zip，13图×5档×10种子，两臂各90候选|重评分/场景复算.csv 按图、K，原研究数据/分K.csv 全5行。中位及最低收益取均匀减引导。表 4-5 的补充批为各自增加的 30 个向量。起点统计/02 文件列出332对持平来源|研究一的 check.py 和 derive.py|
|4.3.2–3、表4-5|研究一/数据/逐次配对.csv，Baboon K10 种子42–51；三例 K15|起点统计/01 查 opposed 和 joint_count；03 查 K5 分层；逐图留一.csv 每档13行极值，分散度取435对解码向量坐标绝对差均值|同上|
|表4-6、图4-6|experiments/results/ablation_per_run_13img.csv，完整与 w/o Valley|跳跃逐次、逐图、分档，按 K、图、seed 查；配对为关减开。Astronaut K25 种子47的移除结果查 drop_best|analysis.py|
|4.2.1 实现限制|src/algorithms/rime.py、plan_b/fitness.py 及同一合并表|RIME回放.csv，Baboon 与 Satellite，K 为 5、25，Run＝1。原优化器随机数只取一次，用调用位置记录阈值及比较结果|回放.py|
|表4-7|原消融表按图、K、算法、Run 唯一取值，Run＝seed−41|回放.csv 八行，逐轮回放.csv 2,400 行，逃逸事件.csv 8,887 行。t 从 1 起，slot 从 0 起，父代按更新后状态与严格改善量还原。winner 要求优于轮初且达到群体更新后的最好值|回放.py|
|4.5.1、表4-8|plan_b/enhanced_optimizer.py，Satellite，K15，种子42|排列.csv 的末2行对应图3-3。初筛追踪.csv 按 sort 与 slot 对齐，0–29 引导、30–59 Tent、60–89 准反向。rank>0 的槽位交集24，decoded 去重交集17|analysis.py、verify.py|
|表4-9、图4-7|消融同表，完整与 w/o Sort，每场景10次|排序逐次.csv 650行，排序逐图.csv 65行，排序分档.csv 5行。均值正、胜≥6、关减开IQR为正分别判定。双改善为前者与第三项交集。leave_min/max 为每次去掉一幅图的跨图均值极值|analysis.py、check4.py ../..|
|图4-8、表4-10|同表取 Chelsea 和 Baboon，K25|排序逐图.csv 的两行、排序逐次.csv 对应20行。drop_best 为剔除最大收益一对后余九对均值|analysis.py|
|预算核查|消融同表 w/o LocalRef 与完整版本，K25；另用 seed 52 独立试跑|等轮细化分档.csv 最后一行与试跑/检查点.csv 分开。试跑的 first 为首次命中当前最好值的时刻，严格刷新下亦为最近刷新时刻，s 为轮初停滞，clock 为检查点停滞|budget.py、audit.py|
|4.5.4 尾部收益|排序逐次.csv，Satellite K＝15，十对均保留|按 seed＝51 筛选单次值，其余九对 d 求均值仅作敏感性检查|analysis.py、verify.py|
|4.6.1，表4-11|正式/冻结.json 与 正式/检查点.csv，按 FE、K、开关|预算分配.csv 含 20 行，群体和局部各计入末轮已评价部分，另计 120 次启动|allocation.py|
|4.6.2，式4-2、4-3|原评分器、正式/参照.json，按图和 K|x 为回溯分界，value 为 F*，rescore 为重评值，reverse 为反向递推值，65 组|formal.py preflight|
|表4-12、图4-9|正式/轨迹下 1,300 个日志，按图、K、种子、开关和版本定位|逐对.csv 的 d 为关闭减开启，逐图.csv 每行十对，分档.csv 每行 13 幅图，lo/hi 为逐图留一极值。容差.csv 列三种判平规则。前缀曲线.csv 按 K、开关、FE 汇总，每点取 130 次的平均有符号差距|accept.py、crosscheck.py、plots.py|
|图4-10 与波动|逐对.csv 取 FE＝15000、K＝25，对 d 正值与负值分别求均值|逐图.csv 查 Astronaut 与 Chelsea 及分组 IQR，方向变化.csv 按行列查中期到末期的胜负变动。分档表的 improved 与 tighter 用 10⁻⁹ 区分近零值|accept.py、allocation.py|
|表4-13|检查点.csv 的 hit_1e3 与 hit_1e4|达标.csv 取 FE＝15000、tol＝0.001，两组各 130 次，未达标留空，另列 0.0001 及中期读数|accept.py、crosscheck.py|
|4.6.3–4.6.4 事后读数|正式/按图归档、参照.json、检查点.csv|[复算表](../../对话记录/关键结果/研究四_B轮事后复核.csv)含逐次平均收益的区间极值、变号位置、累计达标数和逐图留一范围。区间只概括全样本，两个预定检查点不变|[研究四_B轮事后复核.py](../../对话记录/关键结果/研究四_B轮事后复核.py)|
|表4-14|日志索引.csv 的 prep_s、init_s、search_s、record_s、total_s|耗时.csv 每组各 130 次，score_s 包含在启动与搜索中，不另加。参照.json 每图仅取 K＝25 的 setup 和 recursion_and_trace 一次|accept.py|

## 复核本轮数据

在本目录执行 `python -X utf8 -B ../../对话记录/关键结果/研究四_B轮事后复核.py` 可从压缩包直接复算补充数据，结果输出到终端。K＝5 时双方均达标的 123 对中，开启组先达标 116 对，配对差中位数为 895 次评价。K＝10 和 20 分别有三次领先变化，去掉个别图像后第 3,000 次之后也有短时反向。两个预定检查点的平均收益在逐图留一后均保持为负。

从 GitHub 下载本目录及项目原始代码，保留目录层级。正式日志在[按图归档](正式/按图归档/)中，每个 ZIP 内有 100 个独立 gzip 文件。原始日志与本地展开件逐字节相同。运行下列命令无需重新搜索。若只阅读数据，直接查看 [2,600 条检查点](正式/检查点.csv)、[1,300 行配对差](正式/逐对.csv)、[130 行场景汇总](正式/逐图.csv)及[达标表](正式/达标.csv)。

```powershell
python -X utf8 -B pack.py check
python -X utf8 -B pack.py unpack
python -X utf8 -B crosscheck.py
python -X utf8 -B accept.py
python -X utf8 -B allocation.py
python -X utf8 -B verify.py
```

crosscheck.py 仅使用标准库，从 gzip 原始评分重建统计。accept.py 还重评严格刷新向量并生成汇总表，宜在复核副本中运行。重做搜索须另建项目副本，保留 A 轮全部试跑文件与正式/规则.md，将正式目录下其余产物留在原目录。按顺序运行 `python -X utf8 -B formal.py preflight`、`python -X utf8 -B precheck.py`、`python -X utf8 -B formal.py freeze 8`、`python -X utf8 -B formal.py run`，通过后运行 accept.py、allocation.py、crosscheck.py、pack.py pack。恢复同一批数据仅重复 run，不能重新冻结。源文件换行和依赖版本均参与摘要，[冻结输入](正式/冻结输入.zip)保留原始字节。不要混合不同冻结批次的日志。

## 前期记录与排版复现

- 运行 `python -B check4.py ../..` 作独立十进制交叉复算。随后 `python -B analysis.py` 先用研究二已有逐图表回归，再用同一逻辑处理研究三。Run 从 1 起，两份消融入口均使用 41＋Run。脚本预期 65 个场景完整。核验前保留归档目录，建议在工作副本运行。
- 研究一用 `python -B ../研究一/补充复核/check.py ../.. 新重评分` 和 `python -B ../研究一/补充复核/derive.py ../.. 新统计`，输出目录须为空。复算保留原来 52、36、14 的结论，补入 Baboon 场景与运行层级差异。研究二用 `python -B 回放.py`，本轮回放四对，其中两对为新增事后案例，未扩充终值样本。
- `python -B plots.py` 重画统计图。图 4-3、4-4 使用随附原图，后者源于研究一。其余图另附可编辑 SVG。运行 `python word.py` 读取 Markdown 和图，Word 原生表可修改，正文采用第三章的黑体标题与宋体段落。用 Word 导出同名 PDF 后运行 `python -B verify.py`。
- `python -B budget.py` 运行回归和独立试跑，`python -B audit.py` 复核。相同代码可读回完整日志。本目录的 .gitattributes 对 budget.py 及正式目录下的冻结、预检、参照三个 JSON 文件逐项关闭换行转换。新检出保留归档字节，现有工作区已转换的换行不会自动恢复。全量实验仅使用 formal.py。

## 写作依据

开题学院模板整合定稿 2.1、2.2 和 12 月 3 日第 0931 条确定问题与预算约束。12 月 11 日研究三比较方案、12 月 13 日方法章、12 月 19 日 v2 用来区分阶段。卢嘉霖范文第 4 章只借鉴先交代设置再分问题列证据的组织方式。第三章式（3-11）是整轮核算，试跑按逐次前缀读数。前期原文表 2、表 3 和图 2 只支持原设置。

[Demšar 第3节](https://www.jmlr.org/papers/v7/demsar06a.html)用于平均秩；[优化评测综述第4–6节](https://arxiv.org/pdf/2007.03488)用于区分固定开销与达标成本；[Yoon 等](https://doi.org/10.1016/j.tcs.2011.08.015)用于解释多种表示映射到同一解。另查[灰狼算法第3.2节](https://www.mdpi.com/2313-7673/9/11/700)、[区间优化](https://doi.org/10.1007/978-3-319-25751-8_42)及[方差准则下的稳定性比较](https://doi.org/10.1016/j.knosys.2023.110587)，只作背景定位。具体得分、窗口、阈值边界和递推均以本项目实现及穷举核验为据。
