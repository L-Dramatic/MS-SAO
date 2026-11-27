# Algorithm 1 E-MSSAO

---

**Require:** fitness $f$, dimension $K$, bounds $[0,255]^K$, pop size $N$, max iter $T_{\max}$, histogram $h$

**Ensure:** best threshold vector $t^*$, best fitness $f^*$

 1: Analyze $h$ → candidate set $\mathcal{C}$ (valleys + peak midpoints)

 2: Init pool: $P_{\text{hist}}(N, \mathcal{C})$ ∪ $P_{\text{tent}}(N)$ ∪ $P_{\text{qobl}}(N)$

 3: Evaluate $3N$ individuals; select best $N$ → $X$; apply sorted repair

 4: **for** $t = 1$ **to** $T_{\max}$ **do**

 5: &emsp; $N_1$ ← $\lfloor N \cdot (1 - t/T_{\max}) \rfloor$; compute $p_{\text{esc}}$ from stagnation

 6: &emsp; **for** $i = 1$ **to** $N_1$ **do** &emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp; ▷ exploration

 7: &emsp;&emsp; **if** rand < $p_{\text{esc}}$ **then**

 8: &emsp;&emsp;&emsp; Select escape ∈ {Lévy, DE, Valley-jump}

 9: &emsp;&emsp; **else**

10: &emsp;&emsp;&emsp; Apply SAO exploration operator

11: &emsp;&emsp; **end if**

12: &emsp; **end for**

13: &emsp; **for** $i = N_1 + 1$ **to** $N$ **do** &emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp; ▷ exploitation

14: &emsp;&emsp; Apply SAO exploitation operator

15: &emsp; **end for**

16: &emsp; Apply sorted repair to all $x'_i$; evaluate; greedy update

17: &emsp; Update escape credits and stagnation counter

18: &emsp; $x_{\text{best}}$ ← GreedyLocalRefine($x_{\text{best}}$)

19: **end for**

20: **return** $t^* = x_{\text{best}}$, $f^*$

---
