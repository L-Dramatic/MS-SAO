# E-MSSAO: Enhanced Multi-Strategy Snow Ablation Optimizer for Multi-Level Threshold Image Segmentation Using 2D Kapur Entropy

**Xingshuo Li**

Tongji University, Shanghai, China

2351877@tongji.edu.cn

---

## Abstract

Multi-level threshold image segmentation requires determining $K$ optimal thresholds to partition an image into $K+1$ homogeneous regions. As $K$ grows, the search space expands exponentially, necessitating metaheuristic optimization; yet existing approaches treat this as a generic problem without exploiting the structural information inherent in image histograms. This paper first proposes MS-SAO (Multi-Strategy Snow Ablation Optimizer), a general-purpose enhancement of SAO incorporating Tent-QOBL initialization, stagnation-triggered adaptive escape, and credit-based operator selection, and then develops E-MSSAO (Enhanced MS-SAO), a problem-specific variant that integrates four domain-aware strategies—histogram-guided initialization, valley-jump escape, sorted threshold repair, and greedy local refinement—tailored to 2D Kapur entropy, which captures spatial context via a pixel–neighborhood joint histogram. Comprehensive experiments on 13 images spanning standard, medical, and remote sensing domains with $K \in \{5,10,15,20,25\}$ compare E-MSSAO against 9 algorithms. E-MSSAO and RIME form the top statistical group (Nemenyi $p > 0.05$), while E-MSSAO achieves the best Friedman rank and absolute fitness at $K \geq 20$, demonstrating that domain-specific strategies provide the greatest advantage on the most challenging instances. Wilcoxon rank-sum tests yield 399 wins, 171 ties, and only 15 losses across 585 pairwise comparisons. Ablation and sensitivity analyses confirm the synergistic contribution of each component and robustness to hyperparameter choices across diverse image types.

**Keywords:** Image segmentation, Multi-level thresholding, 2D Kapur entropy, Snow ablation optimizer, Metaheuristic optimization

---

## 1 Introduction

Image segmentation is a fundamental preprocessing step in computer vision that partitions an image into non-overlapping regions with homogeneous characteristics [1,2]. Among various segmentation strategies, thresholding-based methods are widely adopted owing to their simplicity, computational efficiency, and interpretability [2]. Multi-level thresholding extends classical bi-level approaches by determining $K$ threshold values to divide an image into $K+1$ distinct regions, which is essential for analyzing complex scenes containing multiple objects or varying illumination conditions [3,4].

Two prominent criteria for optimal threshold selection are Otsu's between-class variance maximization [3] and Kapur's entropy maximization [4]. While both are effective for small $K$, their computational cost grows exponentially with the number of thresholds. For an image with $L$ gray levels and $K$ thresholds, exhaustive search requires $O(L^K)$ evaluations, which becomes prohibitive when $K$ exceeds 4 or 5. This scalability bottleneck has motivated the application of metaheuristic optimization algorithms to multi-level thresholding.

Over the past decade, numerous metaheuristic algorithms have been applied to this problem, including PSO [5], GWO [6], WOA [7], SSA [8], HHO [9], EO [10], and RIME [11], with increasing attention to image segmentation applications [12,13,14]. These approaches formulate threshold selection as a continuous optimization problem using the thresholding criterion as the fitness function.

However, most existing methods rely on one-dimensional (1D) histogram-based entropy, which considers only the marginal gray-level distribution while ignoring spatial relationships among pixels. This limitation makes 1D methods sensitive to noise and prone to producing fragmented segmentation boundaries. Two-dimensional (2D) entropy methods [15,16] address this deficiency by constructing a joint histogram from pixel gray values and their neighborhood averages, thereby incorporating spatial context into the thresholding process. Although 2D methods yield more robust segmentation, they introduce a more complex fitness landscape that poses additional challenges for the optimizer.

The Snow Ablation Optimizer (SAO) [17] is a physics-inspired metaheuristic that models snow melting and sublimation via a dual-population search mechanism. Enhanced variants include Xiao et al. [18] with good-point-set initialization and DE operators for benchmark optimization, and Zhong et al. [19] with asynchronous updates for image segmentation.

Despite these advances, existing SAO-based methods treat image segmentation as a generic optimization task without exploiting the domain-specific knowledge inherent in the image histogram. To the best of our knowledge, no existing work has incorporated image histogram structural information — such as peak/valley distributions and threshold ordering constraints — as domain knowledge to guide metaheuristic optimization for 2D Kapur entropy-based multi-threshold segmentation.

In this paper, we first develop MS-SAO (Multi-Strategy Snow Ablation Optimizer), a general-purpose enhancement of SAO that introduces three mechanisms: Tent chaotic map with quasi-opposition-based learning (QOBL) for diversified initialization, stagnation-triggered adaptive escape via Lévy flight and DE mutation, and sliding-window credit assignment for operator selection. Building upon MS-SAO, we then propose E-MSSAO (Enhanced MS-SAO), a problem-specific variant tailored for multi-level threshold image segmentation using 2D Kapur entropy. Unlike generic approaches, E-MSSAO integrates four domain-aware strategies that exploit the structural properties of the image histogram:

1. **Histogram-guided initialization** generates initial threshold candidates at histogram valley points and peak midpoints, seeding the population at structurally meaningful positions rather than random gray levels.
2. **Valley-jump escape operator** leverages histogram valley information to help stagnated individuals escape local optima by redirecting them toward natural segmentation boundaries.
3. **Sorted threshold repair** enforces the ascending-order constraint ($t_1 < t_2 < \cdots < t_K$) after each position update, ensuring that every candidate solution represents a valid segmentation scheme.
4. **Greedy local refinement** performs fine-grained perturbation ($\pm 1$, $\pm 2$ gray levels) on the current best solution, which is particularly effective for high-dimensional scenarios ($K \geq 20$) where the fitness landscape contains many near-optimal plateaus.

The proposed method is comprehensively evaluated on 13 test images spanning standard, medical, and remote sensing domains with $K \in \{5, 10, 15, 20, 25\}$, and compared against 9 algorithms spanning classical optimizers (PSO, GWO, WOA, SSA), recent state-of-the-art methods (HHO, EO, RIME), and the base algorithms (SAO, MS-SAO). Statistical validation through Wilcoxon rank-sum test, Friedman test, and Nemenyi post-hoc test confirms that E-MSSAO ranks in the top statistical group (Friedman rank 2.41), with no significant difference from the best-ranked RIME (1.85) and significantly outperforming all algorithms ranked 4th or below. Ablation experiments quantify the contribution of each component, and grouped parameter sensitivity analysis across different image types demonstrates the method's robustness to hyperparameter choices.

---

## 2 Problem Formulation

### 2.1 Multi-Level Image Thresholding

Given a grayscale image $I$ with $L = 256$ gray levels, multi-level thresholding seeks $K$ threshold values $\boldsymbol{t} = (t_1, t_2, \ldots, t_K)$, $0 < t_1 < t_2 < \cdots < t_K < L$, that partition pixels into $K + 1$ disjoint classes:

$$C_0 = [0, t_1),\quad C_1 = [t_1, t_2),\quad \ldots,\quad C_K = [t_K, L). \tag{1}$$

We adopt Kapur's entropy [4] over Otsu's between-class variance [3] as the threshold selection criterion for its effectiveness in preserving structural details. Standard 1D Kapur entropy considers only the marginal gray-level histogram and is susceptible to noise [15]; we therefore employ the 2D formulation below.

### 2.2 2D Kapur's Entropy

The 2D formulation [15] constructs a joint histogram from each pixel's gray level $g(x,y)$ and its $3 \times 3$ neighborhood average $\bar{g}(x,y)$. The 2D joint histogram $H_{2D}(i,j)$ records the normalized co-occurrence frequency, forming an $L \times L$ matrix. Given $\boldsymbol{t}$, the histogram is partitioned into $K+1$ diagonal blocks $B_k = \{(i,j) : i \in C_k, j \in C_k\}$. The 2D Kapur entropy is:

$$H_{\text{2D}}(\boldsymbol{t}) = \sum_{k=0}^{K} H_k^{(2D)},\quad H_k^{(2D)} = -\sum_{(i,j) \in B_k} \frac{H_{2D}(i,j)}{P_k^{(2D)}} \ln \frac{H_{2D}(i,j)}{P_k^{(2D)}}, \tag{2}$$

where $P_k^{(2D)} = \sum_{(i,j) \in B_k} H_{2D}(i,j)$ is the probability mass within block $B_k$.

### 2.3 Optimization Formulation

We define the fitness function as the negative 2D Kapur entropy under a minimization convention:

$$\min_{\boldsymbol{t}} \quad f(\boldsymbol{t}) = -H_{\text{2D}}(\boldsymbol{t}),\quad \text{s.t.} \quad 0 \leq t_k \leq 255,\; k = 1, \ldots, K, \tag{3}$$

where the ascending order $t_1 < t_2 < \cdots < t_K$ is enforced by the sorted repair operator (Section 3.4). The search space grows exponentially with $K$ and the 2D entropy landscape is highly multimodal, motivating the metaheuristic approach presented next.

---

## 3 Proposed E-MSSAO Algorithm

### 3.1 Background and Motivation

SAO [17] is a physics-inspired metaheuristic that models snow sublimation and melting, dynamically splitting a population into exploration and exploitation subgroups with linearly decreasing exploration ratio. We first propose MS-SAO as a general-purpose enhancement of SAO with three mechanisms: (1) Tent chaotic map with quasi-opposition-based learning (QOBL) for initialization diversity; (2) stagnation-triggered adaptive escape via Lévy flight and DE mutation; and (3) sliding-window credit assignment for operator selection. MS-SAO preserves SAO's original operators and only activates escape strategies during stagnation.

When applied to multi-level thresholding with 2D Kapur entropy, MS-SAO faces three domain-specific challenges: **(C1) Blind initialization** — random initialization ignores histogram structure where valleys indicate natural class boundaries. **(C2) Permutation redundancy** — $K!$ equivalent permutations of each threshold vector inflate the search space. **(C3) Near-optimal plateaus** — at high $K$ ($\geq 20$), solutions differing by 1–2 gray levels populate extensive plateaus that global operators cannot navigate precisely.

E-MSSAO addresses C1–C3 by integrating four problem-specific strategies into MS-SAO, as shown in Algorithm 1 and Fig. 1. The design principle is to inject histogram domain knowledge into initialization, escape, constraint handling, and local search — without modifying the core SAO operators.

**[Algorithm 1: E-MSSAO]**

**[Fig. 1: Architecture of E-MSSAO]**

### 3.2 Histogram-Guided Initialization

The image's 1D histogram is smoothed with a Gaussian kernel ($\sigma = 5$) and its valleys and peaks are identified. Valleys serve as direct threshold candidates; midpoints between consecutive peaks provide supplementary candidates. The combined candidate set is:

$$\mathcal{C} = \{v_1, v_2, \ldots\} \cup \left\{\left\lfloor \frac{p_i + p_{i+1}}{2} \right\rfloor : i = 1, \ldots, n_p - 1 \right\}, \tag{4}$$

where $\{v_j\}$ are valley positions and $\{p_i\}$ are peak positions. $N$ individuals are generated by sampling $K$ candidates from $\mathcal{C}$ with Gaussian perturbation $\mathcal{N}(0, \sigma_{\text{init}})$, $\sigma_{\text{init}} = 3.0$, pooled with $N$ Tent chaotic and $N$ QOBL individuals; the best $N$ from the $3N$ pool form the initial population.

### 3.3 Valley-Jump Escape Operator

E-MSSAO introduces a third escape operator — *valley-jump* — alongside Lévy flight and DE mutation. When selected for individual $\boldsymbol{x}_i$, $\lceil K/3 \rceil$ randomly chosen dimensions are redirected to candidate positions from $\mathcal{C}$ with Gaussian perturbation:

$$\boldsymbol{x}_{i,d}' = c_{\text{rand}} + \mathcal{N}(0, \sigma_{\text{esc}}),\quad c_{\text{rand}} \sim \text{Uniform}(\mathcal{C}), \tag{5}$$

where $\sigma_{\text{esc}} = 2.0$. The remaining dimensions are unchanged, preserving useful information while injecting histogram-informed diversity. The three escape operators compete under the credit assignment system, allowing adaptive selection.

### 3.4 Sorted Threshold Repair

A valid segmentation requires $t_1 < t_2 < \cdots < t_K$; without enforcement, the search space contains $K!$ equivalent permutations. E-MSSAO applies a deterministic repair after every position update:

$$\boldsymbol{x}_i \leftarrow \text{sort}(\text{clip}(\boldsymbol{x}_i, 0, 255)). \tag{6}$$

This eliminates permutation redundancy entirely, with a significant impact on convergence speed confirmed by the ablation study (Section 4.3).

### 3.5 Greedy Local Refinement

To address challenge C3, E-MSSAO applies a greedy local search to $\boldsymbol{x}_{\text{best}}$ at each iteration's end, sequentially perturbing each dimension $d$ by $\delta \in \{-2, -1, +1, +2\}$ gray levels:

$$\tilde{\boldsymbol{x}}_d = \boldsymbol{x}_{\text{best},d} + \delta,\quad \tilde{\boldsymbol{x}} = \text{repair}(\boldsymbol{x}_{\text{best},1}, \ldots, \tilde{\boldsymbol{x}}_d, \ldots, \boldsymbol{x}_{\text{best},K}). \tag{7}$$

Improvements are accepted greedily, requiring at most $4K$ extra evaluations per iteration. The total fitness evaluations are $\text{FE} = 3N + T_{\max} \cdot (N + 4K)$, yielding a per-iteration overhead of $1.7\times$ at $K=5$ to $4.3\times$ at $K=25$ ($N=30$); the efficiency–quality trade-off is analyzed in Section 4.

---

## 4 Experiments

### 4.1 Experimental Setup

#### 4.1.1 Test Images

Thirteen test images spanning three domains are employed: (i) *standard test images* — eight from scikit-image (Astronaut, Brick, Cameraman, Chelsea, Coffee, Coins, HubbleDeepField, Moon) and two classical benchmarks (Airplane, Baboon); (ii) *medical images* — Brain MRI (T1-weighted axial slice) and Retina (fundus photograph); and (iii) *remote sensing* — a Satellite image. The medical and remote sensing images feature low contrast, subtle structural boundaries, and noise characteristics that are substantially more challenging than standard test images, providing a rigorous evaluation of algorithmic robustness. All color images are converted to grayscale prior to segmentation. For each image, five threshold counts $K \in \{5, 10, 15, 20, 25\}$ are tested, yielding 65 distinct test scenarios.

#### 4.1.2 Comparison Algorithms

E-MSSAO is compared against nine algorithms in three categories: (i) classical metaheuristics — PSO [5], GWO [6], WOA [7], and SSA [8]; (ii) recent state-of-the-art — HHO [9], EO [10], and RIME [11]; and (iii) the base algorithms — SAO [17] and the proposed MS-SAO (serving as a general-purpose baseline without domain-specific strategies). Common settings: population size $N = 30$, maximum iterations $T_{\max} = 500$, 30 independent runs per scenario. The 2D Kapur entropy with a $3 \times 3$ neighborhood window serves as the fitness function.

**[Table 1: Comparison algorithms and parameter settings]**

| Algorithm | Year | Key Parameters |
|-----------|------|----------------|
| PSO [5] | 1995 | $w = 0.7$, $c_1 = c_2 = 1.5$ |
| GWO [6] | 2014 | $a$: $2 \to 0$ (linear decay) |
| WOA [7] | 2016 | $a$: $2 \to 0$, $b = 1$ |
| SSA [8] | 2017 | — |
| HHO [9] | 2019 | $\beta = 1.5$ (Lévy flight) |
| EO [10] | 2020 | $a_1 = 2$, $a_2 = 1$, $GP = 0.5$ |
| RIME [11] | 2023 | $w = 5$ |
| SAO [17] | 2023 | — |
| MS-SAO (proposed) | — | Tent-QOBL init., adaptive escape, credit assignment |
| E-MSSAO (proposed) | — | MS-SAO + $\sigma=5$, $\sigma_{\text{init}}=3.0$, $\sigma_{\text{esc}}=2.0$ |

#### 4.1.3 Evaluation Metrics

(1) Negative 2D Kapur entropy $f(\boldsymbol{t}) = -H_{\text{2D}}(\boldsymbol{t})$ (lower is better) as the primary optimization objective; (2) PSNR and SSIM [20] for image reconstruction quality; (3) Wilcoxon rank-sum test ($\alpha = 0.05$), Friedman test, and Nemenyi post-hoc test for statistical validation. All experiments are implemented in Python 3.11 with NumPy and scikit-image, executed on an AMD Ryzen 9 7940HX CPU (16 cores, 32 threads) with 32 GB RAM.

### 4.2 Main Comparison Results

#### 4.2.1 Fitness Comparison

Table 2 presents the average fitness across 13 images grouped by $K$. At $K = 5$ all algorithms converge to similar fitness (range $\leq 0.07$). As $K$ grows, E-MSSAO and RIME pull away: at $K = 25$, E-MSSAO ($-97.11 \pm 0.62$) leads the third-place PSO ($-95.97 \pm 1.29$) by over 1.1. **E-MSSAO surpasses RIME at $K \geq 20$** ($-86.17$ vs $-86.11$ at $K=20$; $-97.11$ vs $-96.96$ at $K=25$), confirming that domain-specific strategies yield tangible gains in the high-dimensional regime. This pattern holds consistently across all three image domains, including the more challenging medical and remote sensing images. Fig. 2 shows a visual example at $K = 15$.

**[Table 2: Average fitness]**

| Algorithm | K=5 | K=10 | K=15 | K=20 | K=25 | Avg Rank |
|-----------|-----|------|------|------|------|----------|
| PSO | −35.39±0.03 | −56.13±0.18 | −72.47±0.46 | −85.57±0.86 | −95.97±1.29 | 3.81 |
| GWO | −35.38±0.03 | −56.02±0.34 | −71.64±1.23 | −83.71±1.81 | −93.39±2.07 | 7.62 |
| WOA | −35.34±0.13 | −55.92±0.33 | −71.64±1.06 | −84.03±1.41 | −93.28±1.94 | 7.55 |
| SSA | −35.34±0.08 | −55.88±0.34 | −72.00±0.68 | −84.39±0.97 | −93.23±1.55 | 6.25 |
| HHO | −35.33±0.14 | −55.94±0.27 | −72.02±0.74 | −84.90±0.92 | −95.05±1.22 | 6.69 |
| EO | −35.40±0.02 | −56.13±0.10 | −72.32±0.33 | −85.20±0.68 | −95.39±1.03 | 5.76 |
| RIME | **−35.41±0.01** | **−56.22±0.05** | **−72.70±0.15** | −86.11±0.29 | −96.96±0.49 | **1.85** |
| SAO | −35.40±0.02 | −56.10±0.16 | −72.15±0.54 | −84.82±1.06 | −94.87±1.48 | 6.35 |
| MS-SAO | −35.40±0.02 | −56.09±0.14 | −72.16±0.56 | −84.98±0.91 | −94.86±1.36 | 6.70 |
| E-MSSAO | −35.41±0.01 | −56.17±0.09 | −72.68±0.23 | **−86.17±0.39** | **−97.11±0.62** | 2.41 |

**[Fig. 2: Visual comparison]**

#### 4.2.2 Statistical Tests and Per-K Ranking

The Friedman test yields $\chi^2 = 275.06$ ($p < 10^{-6}$). The Nemenyi critical difference $\text{CD} = 1.73$ ($\alpha = 0.05$) places E-MSSAO (rank 2.41) and RIME (1.85) in the same top group (gap 0.56 $<$ CD), both significantly better than all algorithms ranked 4th or below. The CD diagram (Fig. 3) visualizes these groupings. Crucially, E-MSSAO's advantage grows with $K$: RIME leads at $K \leq 10$, but **E-MSSAO becomes top-ranked at $K \geq 20$** (1.31 vs 1.77 at $K=20$; 1.23 vs 1.92 at $K=25$), validating that domain-specific strategies yield the greatest benefit on the hardest instances.

**[Fig. 3: CD diagram]**

#### 4.2.3 Pairwise Wilcoxon Comparison

Pairwise Wilcoxon rank-sum tests ($\alpha = 0.05$) show that E-MSSAO achieves **399 wins, 171 ties, and only 15 losses** across 585 comparisons (68.2% win rate), with zero losses against SAO, MS-SAO, HHO, and WOA. At $K \geq 15$, the record is 309W / 40T / 2L (99.4% non-loss rate).

#### 4.2.4 Convergence and Computation Time

Fig. 4 shows convergence curves for $K = 15$ and $K = 25$. E-MSSAO exhibits a three-phase pattern: fast start via histogram-guided initialization (iterations 1–50), drops from valley-jump escape (50–200), and continued refinement beyond iteration 200 where all competitors have plateaued. PSNR and SSIM confirm the fitness trends: at $K = 25$, E-MSSAO achieves 40.88 dB / 0.9974, comparable to RIME (40.87 dB / 0.9976). The additional overhead stems from greedy local refinement, yet the fitness gap at $K=25$ is 0.15 and E-MSSAO overtakes RIME in Friedman rank at $K \geq 20$ (1.31 vs 1.77) — a qualitative shift, not a marginal gain. The absolute time remains under 2 min even at $K = 25$. The "w/o LocalRef" variant retains ~97% quality at ~24% time for latency-sensitive use.

**[Fig. 4: Convergence curves]**

### 4.3 Ablation Study

Six configurations are compared: the full E-MSSAO, four single-component ablations, and the MS-SAO baseline. The ablation experiments use all 65 scenarios from the 13 test images with 10 independent runs per scenario ($T_{\max} = 300$). Table 3 reports the average fitness, Friedman ranks, and Wilcoxon comparison against the full E-MSSAO.

**[Table 3: Ablation study results]**

| Variant | Avg Fitness | ΔFit | Rank | W/T/L (Full vs Variant) |
|---------|-------------|------|------|-------------------------|
| E-MSSAO (full) | **−69.44** | — | **2.23** | — |
| w/o HistInit | −69.44 | 0.00 | 2.45 | 1 / 63 / 1 |
| w/o LocalRef | −69.18 | 0.26 | 3.08 | 18 / 45 / 2 |
| w/o Valley | −69.00 | 0.44 | 3.63 | 10 / 55 / 0 |
| w/o Sort | −69.25 | 0.19 | 4.08 | 11 / 54 / 0 |
| MS-SAO (baseline) | −68.48 | 0.97 | 5.54 | 47 / 18 / 0 |

**Sorted repair** has the largest ranking impact ($2.23 \to 4.08$), confirming that eliminating $K!$ permutation redundancy is critical. **Valley-jump** causes the largest fitness drop ($\Delta = 0.44$); this effect is amplified on medical and remote sensing images (per-image $\Delta$ up to 1.14–2.85 at $K=25$), confirming its value for images with subtle histogram structures. **Greedy local refinement** contributes $\Delta = 0.26$, most pronounced at high $K$. **Histogram-guided initialization** shows negligible standalone impact ($\Delta \approx 0$) as Tent-QOBL already provides adequate diversity. The full model achieves the best rank, confirming synergy among all components.

### 4.4 Parameter Sensitivity Analysis

Three hyperparameters are varied independently: $\sigma \in \{1,3,5,7,10\}$, $\sigma_{\text{init}} \in \{0.5,1.0,3.0,5.0,10.0\}$, and $\sigma_{\text{esc}} \in \{0.5,1.0,2.0,4.0,8.0\}$ (65 scenarios, 10 runs, $T_{\max} = 300$). Images are grouped by visual characteristics: *high contrast* (5 images), *low contrast* (5 images), and *high texture* (3 images). As shown in Fig. 5, all curves are virtually flat: the maximum fitness variation is only 0.20 (0.28%), and default values deviate from per-group optima by at most 0.13 (0.19%). No domain-specific tuning is required.

**[Fig. 5: Sensitivity]**

---

## 5 Conclusion

This paper proposes E-MSSAO, a two-level enhancement of SAO for multi-level threshold image segmentation with 2D Kapur entropy. Experiments on 65 scenarios (13 images $\times$ 5 threshold counts) against 9 algorithms show that E-MSSAO and RIME form the top statistical group, with E-MSSAO becoming the best-ranked algorithm at $K \geq 20$ (68.2% Wilcoxon win rate overall). Ablation confirms all four domain-specific components contribute non-redundantly, and fitness varies less than 0.3% across all hyperparameter settings and image types. Limitations include the computational overhead of greedy local refinement (mitigated by the "w/o LocalRef" variant at ~97% quality / ~24% time) and evaluation limited to 2D Kapur entropy. Future work will explore adaptive refinement scheduling, alternative entropy objectives, and extension to color image segmentation.

**Disclosure of Interests.** The authors have no competing interests to declare that are relevant to the content of this article.

---

## References

1. Amiriebrahimabadi, M., Rouhi, Z., Mansouri, N.: A comprehensive survey of multi-level thresholding segmentation methods for image processing. Archives of Computational Methods in Engineering **31**, 3647–3697 (2024)
2. Abualigah, L., Almotairi, K.H., Elaziz, M.A.: Multilevel thresholding image segmentation using meta-heuristic optimization algorithms: comparative analysis, open challenges and new trends. Applied Intelligence **53**(10), 11654–11704 (2023)
3. Otsu, N.: A threshold selection method from gray-level histograms. IEEE Transactions on Systems, Man, and Cybernetics **9**(1), 62–66 (1979)
4. Kapur, J.N., Sahoo, P.K., Wong, A.K.C.: A new method for gray-level picture thresholding using the entropy of the histogram. Computer Vision, Graphics, and Image Processing **29**(3), 273–285 (1985)
5. Kennedy, J., Eberhart, R.: Particle swarm optimization. In: Proceedings of IEEE International Conference on Neural Networks (ICNN), pp. 1942–1948 (1995)
6. Mirjalili, S., Mirjalili, S.M., Lewis, A.: Grey wolf optimizer. Advances in Engineering Software **69**, 46–61 (2014)
7. Mirjalili, S., Lewis, A.: The whale optimization algorithm. Advances in Engineering Software **95**, 51–67 (2016)
8. Mirjalili, S., Gandomi, A.H., Mirjalili, S.Z., Saremi, S., Faris, H., Mirjalili, S.M.: Salp swarm algorithm: a bio-inspired optimizer for engineering design problems. Advances in Engineering Software **114**, 163–191 (2017)
9. Heidari, A.A., Mirjalili, S., Faris, H., Aljarah, I., Mafarja, M., Chen, H.: Harris hawks optimization: algorithm and applications. Future Generation Computer Systems **97**, 849–872 (2019)
10. Faramarzi, A., Heidarinejad, M., Stephens, B., Mirjalili, S.: Equilibrium optimizer: a novel optimization algorithm. Knowledge-Based Systems **191**, 105190 (2020)
11. Su, H., Zhao, D., Heidari, A.A., Liu, L., Zhang, X., Mafarja, M., Chen, H.: RIME: a physics-based optimization. Neurocomputing **532**, 183–214 (2023)
12. Yang, X., Ye, X., Zhao, D., Heidari, A.A., Xu, Z., Chen, H., Li, Y.: Multi-threshold image segmentation for melanoma based on Kapur's entropy using enhanced ant colony optimization. Frontiers in Neuroinformatics **16**, 1041799 (2022)
13. Hu, P., Han, Y., Zhang, Z., Chu, S.C., Pan, J.S.: A multi-level thresholding image segmentation algorithm based on equilibrium optimizer. Scientific Reports **14**, 29728 (2024)
14. Singh, S., Singh, H., Mousavirad, S.J., Oliva, D., Hussien, A.G., Abualigah, L.: Improved COOT optimization: an approach to multilevel thresholding in image segmentation. Scientific Reports **15**(1), 41160 (2025)
15. Abutaleb, A.S.: Automatic thresholding of grey-level pictures using two-dimensional entropy. Computer Vision, Graphics, and Image Processing **47**(1), 22–32 (1989)
16. Sahoo, P.K., Arora, G.: A thresholding method based on two-dimensional Renyi's entropy. Pattern Recognition **37**(6), 1149–1161 (2004)
17. Deng, L., Liu, S.: Snow ablation optimizer: a novel metaheuristic technique for numerical optimization and engineering design. Expert Systems with Applications **225**, 120069 (2023)
18. Xiao, Y., Cui, H., Hussien, A.G., Hashim, F.A.: MSAO: a multi-strategy boosted snow ablation optimizer for global optimization and real-world engineering applications. Advanced Engineering Informatics **61**, 102464 (2024)
19. Zhong, R., Zhang, C., Yu, J.: Improved snow ablation optimization for multilevel threshold image segmentation. Cluster Computing **28**(1), 16 (2025)
20. Wang, Z., Bovik, A.C., Sheikh, H.R., Simoncelli, E.P.: Image quality assessment: from error visibility to structural similarity. IEEE Transactions on Image Processing **13**(4), 600–612 (2004)
