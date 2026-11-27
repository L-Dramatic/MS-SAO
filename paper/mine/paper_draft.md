# E-MSSAO：基于二维Kapur熵的增强型多策略雪消融优化器用于多阈值图像分割

**李星烁 (Xingshuo Li)**

同济大学，上海，中国

2351877@tongji.edu.cn

---

## 摘要

多阈值图像分割需要确定 $K$ 个最优阈值将图像划分为 $K+1$ 个同质区域。随着 $K$ 增大，搜索空间呈指数增长，元启发式优化不可或缺；然而现有方法大多将其视为通用优化问题，未能利用图像直方图中固有的结构信息。本文首先提出 MS-SAO（多策略雪消融优化器），作为 SAO 的通用增强版本，引入 Tent-QOBL 初始化、停滞触发自适应逃逸和基于信用的算子选择；在此基础上进一步提出 E-MSSAO（增强型 MS-SAO），集成四种领域感知策略——直方图引导初始化、谷点跳跃逃逸、排序阈值修复和贪心局部精炼——专门面向二维 Kapur 熵，通过像素—邻域联合直方图纳入空间上下文信息。在涵盖标准、医学和遥感三类共 13 张测试图像、$K \in \{5,10,15,20,25\}$ 上与 9 种算法全面对比，E-MSSAO 与 RIME 构成第一统计组（Nemenyi $p > 0.05$），E-MSSAO 在 $K \geq 20$ 时取得最优 Friedman 排名和最优绝对适应度，表明领域特定策略在最具挑战性的实例上提供了最大优势。Wilcoxon 秩和检验在 585 次对比中取得 399 胜、171 平、仅 15 负。消融实验与敏感性分析确认各组件的协同贡献和对超参数选择在不同图像类型间的鲁棒性。

**关键词：** 图像分割 · 多阈值分割 · 二维 Kapur 熵 · 雪消融优化器 · 元启发式优化

---

## 1. 引言

图像分割是计算机视觉中的一项基本预处理步骤，其目的是将图像划分为具有同质特征的非重叠区域 [1, 2]。在众多分割策略中，基于阈值的方法因其简洁性、计算效率和可解释性而被广泛采用 [2]。多阈值分割将经典的二值方法扩展为确定 $K$ 个阈值，从而将图像划分为 $K+1$ 个不同区域，这对于分析包含多个目标或光照变化的复杂场景至关重要 [3, 4]。

最优阈值选择的两个主要准则是 Otsu 的类间方差最大化 [3] 和 Kapur 的熵最大化 [4]。虽然二者对于较小的 $K$ 值均有效，但其计算成本随阈值数量呈指数增长。对于灰度级为 $L$、阈值数为 $K$ 的图像，穷举搜索需要 $O(L^K)$ 次评估，当 $K$ 超过 4 或 5 时变得不可行。这一可扩展性瓶颈推动了元启发式优化算法在多阈值分割中的应用。

在过去十年中，大量元启发式算法已被应用于该问题并取得了令人鼓舞的成果。粒子群优化（PSO）[5] 和灰狼优化器（GWO）[6] 是最早用于阈值优化的群体智能方法。随后，鲸鱼优化算法（WOA）[7] 和樽海鞘群算法（SSA）[8] 在寻找近最优阈值组合方面展现出了竞争力。近年来，Harris Hawks 优化（HHO）[9]、均衡优化器（EO）[10] 和 RIME [11] 以其在各类优化任务上的先进性能而备受关注，它们在图像分割中的应用也日益增多 [12, 13, 14]。这些元启发式方法将阈值选择形式化为连续优化问题，以阈值准则（如 Kapur 熵）作为适应度函数来引导搜索。

然而，现有方法大多依赖一维（1D）直方图熵，仅考虑灰度级的边缘分布，而忽略了像素间的空间关系。这一局限使得 1D 方法对噪声敏感，容易产生碎片化的分割边界。二维（2D）熵方法 [15, 16] 通过构建像素灰度值与其邻域均值的联合直方图，将空间上下文信息纳入阈值处理过程，从而解决了这一不足。尽管 2D 方法能产生更鲁棒的分割结果，但它们引入了更复杂的适应度景观，对优化器提出了更高的挑战。

雪消融优化器（SAO）[17] 是一种物理启发的元启发式算法，模拟雪的融化和升华过程。SAO 采用双种群搜索机制并动态调整子种群规模，在基准函数和工程问题上取得了有竞争力的性能。此后已提出多种增强变体：Xiao 等人 [18] 提出一种增强型 SAO，采用良点集初始化、贪心选择、差分进化和动态透镜反向学习用于基准优化；Zhong 等人 [19] 提出改进 SAO，引入异步更新策略并应用于图像分割。

尽管如此，现有的 SAO 方法均将图像分割视为通用优化任务，未能利用图像直方图中固有的领域特定知识。据我们所知，目前尚无工作将图像直方图的结构信息（如峰/谷分布和阈值排序约束）作为领域知识引入元启发式优化，以指导基于二维 Kapur 熵的多阈值分割。

本文首先提出 MS-SAO（多策略雪消融优化器），作为 SAO 的通用增强版本，引入三项机制：Tent 混沌映射结合准反向学习（QOBL）的多样化初始化、停滞触发的自适应逃逸（Lévy 飞行和 DE 变异）、以及滑动窗口信用分配的算子选择。在 MS-SAO 基础上，进一步提出 E-MSSAO（增强型 MS-SAO），专门为基于 2D Kapur 熵的多阈值图像分割定制。与通用方法不同，E-MSSAO 集成了四种利用图像直方图结构特性的领域感知策略：

1. **直方图引导初始化**在直方图谷点和峰值中点处生成初始阈值候选，使种群从结构上有意义的位置出发，而非随机灰度级。
2. **谷点跳跃逃逸算子**利用直方图谷点信息帮助停滞个体逃离局部最优，将其重定向至自然的分割边界。
3. **排序阈值修复**在每次位置更新后强制执行升序约束（$t_1 < t_2 < \cdots < t_K$），确保每个候选解都代表一个有效的分割方案。
4. **贪心局部精炼**对当前最优解进行细粒度扰动（±1、±2 灰度级），这在高维场景（$K \geq 20$）中尤为有效，因为此时适应度景观中存在大量近最优平台。

所提方法在涵盖标准、医学和遥感三类共 13 张测试图像上进行了全面评估，$K \in \{5, 10, 15, 20, 25\}$，与 9 种算法进行了对比，涵盖经典优化器（PSO、GWO、WOA、SSA）、近年先进方法（HHO、EO、RIME）以及基础算法（SAO、MS-SAO）。通过 Wilcoxon 秩和检验、Friedman 检验和 Nemenyi 事后检验的统计验证表明，E-MSSAO 位列第一统计组（Friedman 排名 2.41），与排名最优的 RIME（1.85）无显著差异，并显著优于排名第四及以下的所有算法。消融实验量化了各组件的贡献，参数敏感性分析按图像类型分组，证明了该方法在不同领域图像间的超参数鲁棒性。

本文其余部分组织如下：第 2 节建立多阈值分割问题和二维 Kapur 熵目标函数；第 3 节详述所提 E-MSSAO 算法及其四种领域特定增强；第 4 节报告实验结果，包括含视觉示例的主实验对比、消融实验和参数敏感性分析；第 5 节给出结论并讨论局限与未来方向。

---

## 2. 问题建模

### 2.1 多阈值图像分割

给定灰度级数 $L = 256$ 的灰度图像 $I$，多阈值分割寻找 $K$ 个阈值 $\boldsymbol{t} = (t_1, t_2, \ldots, t_K)$，$0 < t_1 < t_2 < \cdots < t_K < L$，将像素划分为 $K + 1$ 个不相交类别：

$$C_0 = [0, t_1), \quad C_1 = [t_1, t_2), \quad \ldots, \quad C_K = [t_K, L)$$

本文采用 Kapur 熵 [4] 而非 Otsu 类间方差 [3] 作为阈值选择准则，因其在保留结构细节方面更为有效。标准一维 Kapur 熵仅考虑灰度级边缘分布，易受噪声影响 [15]，故我们采用下述二维公式。

### 2.2 二维 Kapur 熵

二维公式 [15] 基于像素灰度级 $g(x,y)$ 与其 $3 \times 3$ 邻域均值 $\bar{g}(x,y)$ 的联合直方图。$H_{2D}(i,j)$ 记录归一化共现频率，形成 $L \times L$ 矩阵。给定 $\boldsymbol{t}$，直方图被划分为 $K+1$ 个对角块 $B_k = \{(i,j) : i \in C_k, j \in C_k\}$。二维 Kapur 熵为：

$$H_{\text{2D}}(\boldsymbol{t}) = \sum_{k=0}^{K} H_k^{(2D)}, \quad H_k^{(2D)} = -\sum_{(i,j) \in B_k} \frac{H_{2D}(i,j)}{P_k^{(2D)}} \ln \frac{H_{2D}(i,j)}{P_k^{(2D)}}$$

其中 $P_k^{(2D)} = \sum_{(i,j) \in B_k} H_{2D}(i,j)$ 是块 $B_k$ 内的概率质量。

### 2.3 优化建模

将适应度函数定义为负二维 Kapur 熵（最小化约定）：

$$\min_{\boldsymbol{t}} \quad f(\boldsymbol{t}) = -H_{\text{2D}}(\boldsymbol{t}), \quad \text{s.t.} \quad 0 \leq t_k \leq 255, \quad k = 1, \ldots, K$$

其中升序约束 $t_1 < t_2 < \cdots < t_K$ 由排序修复算子（第 3.4 节）强制执行。搜索空间随 $K$ 呈指数增长，且二维熵景观高度多峰，驱动了下一节所提方法的开发。

---

## 3. 所提 E-MSSAO 算法

### 3.1 背景与动机

SAO [17] 是一种物理启发的元启发式算法，模拟雪的升华与融化过程，将种群动态划分为探索和开发两个子群，探索比例随迭代线性递减。本文首先提出 MS-SAO 作为 SAO 的通用增强版本，引入三项机制：（1）Tent 混沌映射结合准反向学习（QOBL）提高初始化多样性；（2）停滞触发的自适应逃逸（Lévy 飞行和 DE 变异）；（3）滑动窗口信用分配的算子选择。MS-SAO 保留 SAO 原始算子，仅在停滞期间激活逃逸策略。

将 MS-SAO 应用于二维 Kapur 熵多阈值分割时，面临三个领域特定挑战：**（C1）盲目初始化** — 随机初始化忽略直方图结构，而谷点指示自然类别边界。**（C2）排列冗余** — $K!$ 个等价排列膨胀搜索空间。**（C3）近最优平台** — 高 $K$（$\geq 20$）时解仅相差 1–2 灰度级，全局算子难以精确导航。

E-MSSAO 通过将四种问题特定策略集成到 MS-SAO 中解决 C1–C3，如算法 1 和图 1 所示。设计原则是将直方图领域知识注入初始化、逃逸、约束处理和局部搜索，同时不修改核心 SAO 算子。

**算法 1：E-MSSAO**

```
输入：适应度 f，维度 K，边界 [0,255]^K，种群大小 N，最大迭代 T_max，直方图 h
输出：最优阈值向量 t*，最优适应度 f*

 1: 分析 h → 候选集 C（谷点 + 峰值中点）                   [3.2 节]
 2: 初始池：P_hist(N, 从C) ∪ P_tent(N) ∪ P_qobl(N)       [3.2 节]
 3: 评估 3N 个体；选最优 N 个 → X；应用排序修复             [3.4 节]
 4: for t = 1 to T_max do
 5:    N_1 ← ⌊N·(1-t/T_max)⌋；根据停滞计算 p_esc
 6:    for i = 1 to N_1 do  // 探索
 7:       if rand < p_esc: 选择逃逸 ∈ {Lévy,DE,谷点跳跃}   [3.3 节]
 8:       else: 应用 SAO 探索算子
 9:    for i = N_1+1 to N do  // 开发
10:       应用 SAO 开发算子
11:    对所有 x_i' 排序修复；评估；贪心更新                  [3.4 节]
12:    更新逃逸信用分和停滞计数器
13:    x_best ← 贪心局部精炼(x_best)                       [3.5 节]
14: end for
15: return t* = x_best, f*
```

### 3.2 直方图引导初始化

图像一维直方图经高斯核（$\sigma = 5$）平滑后，识别其谷点和峰值。谷点为阈值直接候选，相邻峰值中点为补充候选。组合候选集为：

$$\mathcal{C} = \{v_1, v_2, \ldots\} \cup \left\{\left\lfloor \frac{p_i + p_{i+1}}{2} \right\rfloor : i = 1, \ldots, n_p - 1 \right\}$$

其中 $\{v_j\}$ 为谷点，$\{p_i\}$ 为峰值。从 $\mathcal{C}$ 中抽样 $K$ 个候选并添加高斯扰动 $\mathcal{N}(0, \sigma_{\text{init}})$（$\sigma_{\text{init}} = 3.0$）生成 $N$ 个个体，与 $N$ 个 Tent 混沌个体和 $N$ 个 QOBL 个体合并，从 $3N$ 池中选最优 $N$ 个构成初始种群。

### 3.3 谷点跳跃逃逸算子

E-MSSAO 在 Lévy 飞行和 DE 变异之外引入第三个逃逸算子 — **谷点跳跃**。对个体 $\boldsymbol{x}_i$ 随机选择 $\lceil K/3 \rceil$ 个维度，重定向至 $\mathcal{C}$ 中的候选位置并施加高斯扰动：

$$\boldsymbol{x}_{i,d}' = c_{\text{rand}} + \mathcal{N}(0, \sigma_{\text{esc}}), \quad c_{\text{rand}} \sim \text{Uniform}(\mathcal{C})$$

其中 $\sigma_{\text{esc}} = 2.0$。其余维度保持不变，在注入直方图知识多样性的同时保留有用信息。三个逃逸算子在信用分配系统下竞争，自适应选择最有效的机制。

### 3.4 排序阈值修复

有效分割要求 $t_1 < t_2 < \cdots < t_K$；否则搜索空间包含 $K!$ 个等价排列。E-MSSAO 在每次位置更新后应用确定性修复：

$$\boldsymbol{x}_i \leftarrow \text{sort}(\text{clip}(\boldsymbol{x}_i, 0, 255))$$

完全消除排列冗余，消融实验（第 4.3 节）证实其对收敛速度有显著影响。

### 3.5 贪心局部精炼

为应对 C3，E-MSSAO 在每次迭代末对 $\boldsymbol{x}_{\text{best}}$ 进行贪心局部搜索，依次对每个维度施加 $\delta \in \{-2, -1, +1, +2\}$ 灰度级偏移：

$$\tilde{\boldsymbol{x}}_d = \boldsymbol{x}_{\text{best},d} + \delta, \quad \tilde{\boldsymbol{x}} = \text{repair}(\boldsymbol{x}_{\text{best},1}, \ldots, \tilde{\boldsymbol{x}}_d, \ldots, \boldsymbol{x}_{\text{best},K})$$

改善立即贪心接受，每迭代最多需 $4K$ 次额外评估。总评估数 $\text{FE} = 3N + T_{\max} \cdot (N + 4K)$，每迭代开销比 $K{=}5$ 时 $1.7\times$、$K{=}25$ 时 $4.3\times$（$N{=}30$）；效率与质量权衡见第 4 节。

---

## 4. 实验

### 4.1 实验设置

**测试图像。** 实验采用涵盖三个领域的 13 张测试图像：（i）*标准测试图像* — 来自 scikit-image 的 8 张（Astronaut、Brick、Cameraman、Chelsea、Coffee、Coins、HubbleDeepField、Moon）和 2 张经典基准（Airplane、Baboon）；（ii）*医学图像* — Brain MRI（T1 加权轴位切片）和 Retina（眼底照片）；（iii）*遥感图像* — Satellite。医学和遥感图像具有低对比度、微妙结构边界和噪声特性，比标准测试图像更具挑战性，为算法鲁棒性提供了严格的评估。彩色图像在分割前转换为灰度图。对每张图像测试五个阈值数 $K \in \{5, 10, 15, 20, 25\}$，共产生 65 个测试场景。

**对比算法。** E-MSSAO 与九种算法对比，分三类：（i）经典元启发式——PSO [5]、GWO [6]、WOA [7]、SSA [8]；（ii）近年先进方法——HHO [9]、EO [10]、RIME [11]；（iii）基础算法——SAO [17] 和本文提出的 MS-SAO（作为不含领域特定策略的通用基线）。表 1 列出各算法参数。公共设置：种群大小 $N = 30$，最大迭代 $T_{max} = 500$，每场景 30 次独立运行。以 $3 \times 3$ 邻域的二维 Kapur 熵为适应度函数。

**表 1.** 对比算法及参数设置。

| 算法 | 年份 | 关键参数 |
|------|------|----------|
| PSO [5] | 1995 | $w = 0.7$, $c_1 = c_2 = 1.5$ |
| GWO [6] | 2014 | $a$: 2 → 0（线性衰减） |
| WOA [7] | 2016 | $a$: 2 → 0, $b = 1$ |
| SSA [8] | 2017 | — |
| HHO [9] | 2019 | $\beta = 1.5$（Lévy 飞行） |
| EO [10] | 2020 | $a_1 = 2$, $a_2 = 1$, $GP = 0.5$ |
| RIME [11] | 2023 | $w = 5$ |
| SAO [17] | 2023 | — |
| MS-SAO（所提方法） | — | Tent-QOBL 初始化，自适应逃逸，信用分配 |
| E-MSSAO（所提方法） | — | MS-SAO + $\sigma = 5$, $\sigma_{init} = 3.0$, $\sigma_{esc} = 2.0$ |

**评估指标。**（1）负二维 Kapur 熵 $f(\boldsymbol{t}) = -H_{\text{2D}}(\boldsymbol{t})$（越低越好）；（2）PSNR 和 SSIM [20]；（3）Wilcoxon 秩和检验（$\alpha = 0.05$）、Friedman 检验和 Nemenyi 事后检验。所有实验基于 Python 3.11（NumPy + scikit-image）实现，在 AMD Ryzen 9 7940HX CPU（16 核 32 线程）、32 GB RAM 环境下运行。

### 4.2 主实验对比结果

**适应度对比。** 表 2 展示了各算法在 13 张图像上按 $K$ 分组的平均适应度。$K = 5$ 时所有算法适应度几乎相同（范围 ≤ 0.07）。随 $K$ 增大，E-MSSAO 和 RIME 逐渐拉开差距：$K = 25$ 时 E-MSSAO（$-97.11 \pm 0.62$）领先第三名 PSO（$-95.97 \pm 1.29$）超过 1.1。**E-MSSAO 在 $K \geq 20$ 时超越 RIME**（$K = 20$：$-86.17$ vs $-86.11$；$K = 25$：$-97.11$ vs $-96.96$），确认领域特定策略在高维场景下产生了切实的质量提升。该模式在所有三类图像域上均成立，包括更具挑战性的医学和遥感图像。图 2 提供了 $K = 15$ 的视觉示例。

**表 2.** 13 张图像的平均适应度（mean±std）。每列最优**加粗**，次优*斜体*。Avg Rank = 全部 65 个场景的 Friedman 平均排名。

| 算法 | K=5 | K=10 | K=15 | K=20 | K=25 | Avg Rank |
|------|-----|------|------|------|------|----------|
| PSO | −35.39±0.03 | −56.13±0.18 | −72.47±0.46 | −85.57±0.86 | −95.97±1.29 | 3.81 |
| GWO | −35.38±0.03 | −56.02±0.34 | −71.64±1.23 | −83.71±1.81 | −93.39±2.07 | 7.62 |
| WOA | −35.34±0.13 | −55.92±0.33 | −71.64±1.06 | −84.03±1.41 | −93.28±1.94 | 7.55 |
| SSA | −35.34±0.08 | −55.88±0.34 | −72.00±0.68 | −84.39±0.97 | −93.23±1.55 | 6.25 |
| HHO | −35.33±0.14 | −55.94±0.27 | −72.02±0.74 | −84.90±0.92 | −95.05±1.22 | 6.69 |
| EO | −35.40±0.02 | −56.13±0.10 | −72.32±0.33 | −85.20±0.68 | −95.39±1.03 | 5.76 |
| RIME | **−35.41±0.01** | **−56.22±0.05** | **−72.70±0.15** | *−86.11±0.29* | *−96.96±0.49* | **1.85** |
| SAO | −35.40±0.02 | −56.10±0.16 | −72.15±0.54 | −84.82±1.06 | −94.87±1.48 | 6.35 |
| MS-SAO | −35.40±0.02 | −56.09±0.14 | −72.16±0.56 | −84.98±0.91 | −94.86±1.36 | 6.70 |
| E-MSSAO | *−35.41±0.01* | *−56.17±0.09* | *−72.68±0.23* | **−86.17±0.39** | **−97.11±0.62** | *2.41* |

**统计检验与按 $K$ 分组排名。** Friedman 检验得 $\chi^2 = 275.06$（$p < 10^{-6}$）。Nemenyi 临界差 $\text{CD} = 1.73$（$\alpha = 0.05$），E-MSSAO（排名 2.41）与 RIME（1.85）同属第一统计组（差距 0.56 $<$ CD），均显著优于排名第四及以下的所有算法。CD 图（图 3）展示了分组关系。关键地，E-MSSAO 的优势随 $K$ 增长：RIME 在 $K \leq 10$ 领先，但 **E-MSSAO 在 $K \geq 20$ 成为排名第一**（$K=20$: 1.31 vs 1.77；$K=25$: 1.23 vs 1.92），验证了领域特定策略在最困难实例上收益最大。

**逐对手 Wilcoxon 比较。** 表 3 给出逐对手统计对比。

**表 3.** E-MSSAO 的逐对手统计对比。$\Delta$：Friedman 排名差；Sig.：Nemenyi 在 $\alpha = 0.05$ 下是否显著。

| 对手 | 排名 | $\Delta$ | Sig. | W | T | L |
|------|------|----------|------|---|---|---|
| RIME | 1.85 | 0.56 | 否 | 17 | 41 | 7 |
| PSO | 3.81 | 1.40 | 否 | 28 | 35 | 2 |
| EO | 5.76 | 3.35 | 是 | 51 | 13 | 1 |
| SSA | 6.25 | 3.85 | 是 | 52 | 9 | 4 |
| SAO | 6.35 | 3.94 | 是 | 48 | 17 | 0 |
| MS-SAO | 6.70 | 4.29 | 是 | 49 | 16 | 0 |
| HHO | 6.69 | 4.28 | 是 | 55 | 10 | 0 |
| WOA | 7.55 | 5.15 | 是 | 51 | 14 | 0 |
| GWO | 7.62 | 5.21 | 是 | 48 | 16 | 1 |
| **合计** | | | | **399** | **171** | **15** |

E-MSSAO 在 585 次对比中取得 **399 胜 / 171 平 / 15 负**（胜率 68.2%），对 SAO、MS-SAO、HHO、WOA 零负。$K \geq 15$ 时 309W / 40T / 2L（99.4% 非负率）。

**收敛与计算时间。** 图 4 展示 $K = 15$ 和 $K = 25$ 的收敛曲线。E-MSSAO 呈三阶段模式：直方图初始化快速起步（1–50 迭代），谷点跳跃带来跳降（50–200），贪心精炼在 200 后持续改善——此时竞争者已停滞。PSNR/SSIM 与适应度趋势一致：$K = 25$ 时 E-MSSAO 达 40.88 dB / 0.9974，与 RIME（40.87 dB / 0.9976）相当。额外开销源自贪心精炼，但 $K=25$ 适应度差距为 0.15，且 E-MSSAO 在 $K \geq 20$ 时 Friedman 排名超越 RIME（1.31 vs 1.77）——质变而非边际改善。绝对时间不超过 2 分钟。"去除 LocalRef"变体以约 24% 时间保留约 97% 质量。

### 4.3 消融实验

比较六个配置：完整 E-MSSAO、四个单组件消融和 MS-SAO 基线。消融实验在全部 13 张测试图像的 65 个场景上运行，每场景 10 次（$T_{max} = 300$）。表 4 报告了平均适应度、Friedman 排名及 Wilcoxon 对比。

**表 4.** 消融实验结果。$\Delta$Fit：相对完整 E-MSSAO 的绝对适应度退化。

| 变体 | 平均适应度 | $\Delta$Fit | 排名 | W/T/L vs 完整版 |
|------|-----------|-------------|------|-----------------|
| E-MSSAO（完整） | **−69.44** | — | **2.23** | — |
| 去除 HistInit | −69.44 | 0.00 | 2.45 | 1W / 63T / 1L |
| 去除 LocalRef | −69.18 | 0.26 | 3.08 | 18W / 45T / 2L |
| 去除 Valley | −69.00 | 0.44 | 3.63 | 10W / 55T / 0L |
| 去除 Sort | −69.25 | 0.19 | 4.08 | 11W / 54T / 0L |
| MS-SAO（基线） | −68.48 | 0.97 | 5.54 | 47W / 18T / 0L |

**排序修复**对排名影响最大（$2.23 \to 4.08$），确认消除 $K!$ 冗余至关重要。**谷点跳跃**导致最大适应度下降（$\Delta = 0.44$），在医学和遥感图像上效应尤为显著（$K=25$ 时单图 $\Delta$ 达 1.14–2.85），证实其对细微直方图结构图像价值突出。**贪心精炼**贡献 $\Delta = 0.26$，高 $K$ 时最显著。**直方图初始化**单独贡献可忽略（$\Delta \approx 0$），因 Tent-QOBL 已提供充分多样性。完整模型取得最佳排名，确认各组件协同。

### 4.4 参数敏感性分析

三个超参数分别变化：$\sigma \in \{1,3,5,7,10\}$，$\sigma_{\text{init}} \in \{0.5,1.0,3.0,5.0,10.0\}$，$\sigma_{\text{esc}} \in \{0.5,1.0,2.0,4.0,8.0\}$（65 场景，10 次运行，$T_{\max} = 300$）。图像按视觉特征分三组：*高对比度*（5 张）、*低对比度*（5 张）、*高纹理*（3 张）。如图 5 所示，所有曲线几乎完全平坦：最大适应度变化仅 0.20（0.28%），默认值与各组最优偏差最大 0.13（0.19%），无需领域特定调参。

---

## 5. 结论

本文提出 E-MSSAO，SAO 的两层增强框架，面向基于二维 Kapur 熵的多阈值图像分割。65 个场景（13 张图像 $\times$ 5 阈值数）上与 9 种算法的实验表明，E-MSSAO 与 RIME 同属第一统计组，且在 $K \geq 20$ 时成为排名第一算法（总体 Wilcoxon 胜率 68.2%）。消融确认四项领域特定组件均有非冗余贡献，适应度在所有超参数设置和图像类型下变化不超过 0.3%。局限包括贪心精炼的计算开销（"去除 LocalRef"变体以约 24% 时间保留约 97% 质量）及仅评估二维 Kapur 熵。未来工作将探索自适应精炼调度、多熵目标及彩色图像分割扩展。

---

## 参考文献（已全部验证）

[1] M. Amiriebrahimabadi, Z. Rouhi, N. Mansouri, "A comprehensive survey of multi-level thresholding segmentation methods for image processing," *Archives of Computational Methods in Engineering*, vol. 31, pp. 3647–3697, 2024.

[2] L. Abualigah, K.H. Almotairi, "Multilevel thresholding image segmentation using meta-heuristic optimization algorithms: comparative analysis, open challenges and new trends," *Applied Intelligence*, vol. 53, pp. 11654–11704, 2023.

[3] N. Otsu, "A threshold selection method from gray-level histograms," *IEEE Transactions on Systems, Man, and Cybernetics*, vol. 9, no. 1, pp. 62–66, 1979.

[4] J.N. Kapur, P.K. Sahoo, A.K.C. Wong, "A new method for gray-level picture thresholding using the entropy of the histogram," *Computer Vision, Graphics, and Image Processing*, vol. 29, no. 3, pp. 273–285, 1985.

[5] J. Kennedy, R. Eberhart, "Particle swarm optimization," in *Proceedings of IEEE International Conference on Neural Networks (ICNN)*, pp. 1942–1948, 1995.

[6] S. Mirjalili, S.M. Mirjalili, A. Lewis, "Grey wolf optimizer," *Advances in Engineering Software*, vol. 69, pp. 46–61, 2014.

[7] S. Mirjalili, A. Lewis, "The whale optimization algorithm," *Advances in Engineering Software*, vol. 95, pp. 51–67, 2016.

[8] S. Mirjalili, A.H. Gandomi, S.Z. Mirjalili, S. Saremi, H. Faris, S.M. Mirjalili, "Salp swarm algorithm: a bio-inspired optimizer for engineering design problems," *Advances in Engineering Software*, vol. 114, pp. 163–191, 2017.

[9] A.A. Heidari, S. Mirjalili, H. Faris, I. Aljarah, M. Mafarja, H. Chen, "Harris hawks optimization: algorithm and applications," *Future Generation Computer Systems*, vol. 97, pp. 849–872, 2019.

[10] A. Faramarzi, M. Heidarinejad, B. Stephens, S. Mirjalili, "Equilibrium optimizer: a novel optimization algorithm," *Knowledge-Based Systems*, vol. 191, 105190, 2020.

[11] H. Su, D. Zhao, A.A. Heidari, L. Liu, X. Zhang, M. Mafarja, H. Chen, "RIME: a physics-based optimization," *Neurocomputing*, vol. 532, pp. 183–214, 2023.

[12] X. Yang, X. Ye, D. Zhao, A.A. Heidari, Z. Xu, H. Chen, Y. Li, "Multi-threshold image segmentation for melanoma based on Kapur's entropy using enhanced ant colony optimization," *Frontiers in Neuroinformatics*, vol. 16, 1041799, 2022.

[13] P. Hu, Y. Han, Z. Zhang, S.C. Chu, J.S. Pan, "A multi-level thresholding image segmentation algorithm based on equilibrium optimizer," *Scientific Reports*, vol. 14, 29728, 2024.

[14] S. Singh, H. Singh, S.J. Mousavirad, D. Oliva, A.G. Hussien, L. Abualigah, "Improved COOT optimization: An approach to multilevel thresholding in image segmentation," *Scientific Reports*, vol. 15, 2025.

[15] A.S. Abutaleb, "Automatic thresholding of grey-level pictures using two-dimensional entropy," *Computer Vision, Graphics, and Image Processing*, vol. 47, no. 1, pp. 22–32, 1989.

[16] P.K. Sahoo, G. Arora, "A thresholding method based on two-dimensional Renyi's entropy," *Pattern Recognition*, vol. 37, no. 6, pp. 1149–1161, 2004.

[17] L. Deng, S. Liu, "Snow ablation optimizer: a novel metaheuristic technique for numerical optimization and engineering design," *Expert Systems with Applications*, vol. 225, 120069, 2023.

[18] Y. Xiao, H. Cui, A.G. Hussien, F.A. Hashim, "MSAO: a multi-strategy boosted snow ablation optimizer for global optimization and real-world engineering applications," *Advanced Engineering Informatics*, vol. 61, 102464, 2024.

[19] R. Zhong, C. Zhang, J. Yu, "Improved snow ablation optimization for multilevel threshold image segmentation," *Cluster Computing*, vol. 28, no. 1, 16, 2025.

[20] Z. Wang, A.C. Bovik, H.R. Sheikh, E.P. Simoncelli, "Image quality assessment: from error visibility to structural similarity," *IEEE Transactions on Image Processing*, vol. 13, no. 4, pp. 600–612, 2004.
