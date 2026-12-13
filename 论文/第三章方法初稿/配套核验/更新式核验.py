from pathlib import Path
import sys
import numpy as np
p=Path(__file__).resolve().parent;sys.path.insert(0,str(p.parents[2]))
from plan_b.enhanced_optimizer import EnhancedMSSAO,_EscapeTracker
pop=np.array([[22.,106.,177.],[65.,125.,190.],[56.,95.,145.]])
x=pop[1];best=pop[0]; k=3;t=100;T=300
seen=set()
for seed in range(16):
    a=EnhancedMSSAO(lambda x:0.,k,0,255,seed=seed,max_iter=T)
    r=np.random.default_rng(seed);xr=pop[r.integers(len(pop))];z=r.normal(0,1,k);z0=r.normal(0,1)
    if r.random()<.5:
        guess=x+z*(z0*(x-xr));seen.add(1)
    else:
        guess=x+r.normal(0,1,k)*(best-x*r.random());seen.add(2)
    assert np.array_equal(guess,a._sao_explore(x,pop,best))
    alpha=r.uniform(-1,1); dt=np.exp(-t/T)
    if r.random()<.5:
        guess=best+alpha*dt*(x-best);seen.add(3)
    else:
        guess=x+dt*r.normal(0,1,k)*(best-x);seen.add(4)
    assert np.array_equal(guess,a._sao_exploit(x,best,t))
assert seen=={1,2,3,4}
credit=_EscapeTracker(3,100)
for i,x in [(0,1.),(1,0.),(2,0.)]:credit.record(i,x)
assert np.allclose(credit.get_probs(),np.array([1,.05,.05])/1.1)
print('每条常规更新分支均已重算；信用截底后的概率为',credit.get_probs())
