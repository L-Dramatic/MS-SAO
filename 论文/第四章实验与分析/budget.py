"""FE-v2.1，独立试跑及正式入口。"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import sys,time,json,hashlib,platform,itertools,gzip
import numpy as np
import scipy
import skimage
from PIL import Image
here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path.insert(0,str(root))
from plan_b.experiment import _load_test_images
from plan_b.fitness import compute_histogram,compute_2d_histogram,make_kapur_fitness_2d
from plan_b.enhanced_optimizer import EnhancedMSSAO
B,H=15000,1500
Ks=[5,10,15,20,25]
hashof=lambda a:hashlib.sha256(a).hexdigest()
def reference(P,ks):
    start=time.perf_counter()
    L=len(P)
    h=np.zeros((L,L+1))
    for b in range(1,L+1):
        for a in range(b):
            block=P[a:b,a:b]
            mass=block.sum()
            if mass>=1e-12:
                q=block/mass
                q=q[q>1e-12]
                h[a,b]=-np.sum(q*np.log(q))
    setup=time.perf_counter()-start
    trace=[]
    dp=np.full(L,-np.inf)
    dp[0]=0
    out={}
    for j in range(1,max(ks)+1):
        opts=dp[:,None]+h[:,:L]
        opts[np.tril_indices(L,-1)]=-np.inf
        trace.append(opts.argmax(axis=0))
        dp=opts.max(axis=0)
        if j in ks:
            end=dp+h[:,L]
            b=int(end.argmax())
            v=[]
            for back in reversed(trace):
                v.append(b)
                b=int(back[b])
            out[j]=dict(value=-float(end.max()),x=v[::-1],setup=setup,recursion_and_trace=time.perf_counter()-start-setup)
    return out

def schedule(e,last):
    s=e-max(120,last)
    return dict(e=e,r=e/B,n=max(1,30*(B-e)//B),decay=np.exp(-e/B),s=s,p=min(.5,max(0,(s-H)/H)))
class Stop(Exception): pass
class Trial(EnhancedMSSAO):
    def __init__(self,image,k,seed,on):
        self.scorer=make_kapur_fitness_2d(compute_2d_histogram(image))
        super().__init__(self.observe,k,0,255,pop_size=30,max_iter=B,seed=seed,histogram_1d=compute_histogram(image),use_local_refine=on)
        self.values=[]
        self.initial=[]
        self.rounds=[]
        self.records=[]
        self.best=np.inf
        self.last=0
        self.snap=[]
    def observe(self,x):
        f=float(self.scorer(x))
        self.values.append(f)
        e=len(self.values)
        if e<=120:self.initial.append(x.copy())
        if f<self.best:
            self.last=e
            self.best=f
            self.vector=x.copy()
            self.records.append([e,f,x.tolist()])
        if e in (5000,B):
            r=self.rounds[-1]
            offset=e-r['e']
            self.snap.append(dict(**r,FE=e,completed=len(self.rounds)-int(offset<30+4*self.dim*self.use_local_refine),
                phase='group' if offset<=30 else 'refine',index=offset if offset<=30 else offset-30,
                best=f if self.last==e else self.best,first=self.last,clock=e-max(120,self.last),
                vector=self.vector.tolist(),decoded=np.sort(np.rint(self.vector)).astype(int).tolist(),elapsed=time.perf_counter()-self.start))
        if e==B:raise Stop
        return f
    def run(self):
        self.start=time.perf_counter()
        pop=self._init_population()
        fit=np.array([self.observe(x) for x in pop])
        self.init_hash=hashof(np.array(self.initial).tobytes()+fit.tobytes()+repr(self.rng.bit_generator.state).encode())
        b=pop[fit.argmin()].copy()
        val=min(fit)
        while len(self.values)<B:
            state=schedule(len(self.values),self.last)
            self.rounds.append(state)
            order=np.argsort(fit)
            pop,fit=pop[order],fit[order]
            trials=pop.copy()
            probs=self.escape_tracker.get_probs()
            actions={}
            for i,x in enumerate(pop):
                if i>=state['n']:
                    a=self.rng.uniform(-1,1)
                    d=state['decay']
                    if self.rng.random()<.5:trials[i]=b+a*d*(x-b)
                    else:trials[i]=x+d*self.rng.normal(0,1,self.dim)*(b-x)
                elif state['p']>0 and self.rng.random()<state['p']:
                    actions[i]=int(self.rng.choice(3,p=probs))
                    trials[i]=self._apply_escape(actions[i],x,pop,b)
                else: trials[i]=self._sao_explore(x,pop,b)
            state['escapes_proposed']=len(actions)
            trials=np.array([self._repair(x) for x in trials])
            scores=np.array([self.observe(x) for x in trials])
            for i,op in actions.items():self.escape_tracker.record(op,max(0,float(fit[i]-scores[i])))
            better=scores<fit
            pop[better],fit[better]=trials[better],scores[better]
            i=fit.argmin()
            if fit[i]<val:b,val=pop[i].copy(),fit[i]
            if self.use_local_refine:
                b,val=self._local_refine(b,val)
                if val<fit[i]:pop[i],fit[i]=b,val
            assert val==self.best
def validate(t,ref):
    a=np.array(t['values'])
    assert len(a)==B and np.isfinite(a).all() and a.min()>=ref-1e-9
    m=np.minimum.accumulate(a)
    hits=np.flatnonzero(np.r_[True,np.diff(m)<0])+1
    assert [v[0] for v in t['records']]==hits.tolist()
    cost=30+4*t['k']*t['on']
    assert list(range(120,B,cost))==[r['e'] for r in t['rounds']]
    for r in t['rounds']:
        e=r['e']
        s=e-max(120,int(hits[hits<=e][-1]))
        assert r['s']==s and r['n']==max(1,30-((e+499)//500))
        assert r['p']==min(.5,max(0,(s-1500)/1500)) and r['r']==e/B and r['decay']==np.exp(-e/B)
    assert [q['FE'] for q in t['snap']]==[5000,B]
    for q in t['snap']:
        e=q['FE']
        assert q['best']==m[e-1] and q['first']==a[:e].argmin()+1
        assert q['completed']==(e-120)//cost and q['e']==120+(e-121)//cost*cost
        assert q['gap']>=-1e-9
def tests():
    assert schedule(150,123)['s']==27 and schedule(170,170)['s']==0
    assert schedule(1620,10)['p']==0 and schedule(1621,120)['p']==1/H
    assert schedule(12000,120)['n']==6 and schedule(13500,120)['n']==3
    rng=np.random.default_rng(100)
    errors=[]
    for i in range(9):
        a=rng.integers(0,6,(8,8)).astype(float)
        if i==0:a=np.diag([1]+[0]*6+[1])
        if i==1:a=np.eye(8)
        if i==2:a[:5]=0
        a=a/a.sum()
        for k,out in reference(a,[1,2,3]).items():
            f=make_kapur_fitness_2d(np.pad(a,((0,248),(0,248))))
            optimum=min(f(x) for x in itertools.combinations_with_replacement(range(8),k))
            errors.append(max(abs(optimum-out['value']),abs(f(out['x'])-optimum)))
    assert max(errors)<1e-9
    a=np.zeros((256,256));a[0,0]=a[-1,-1]=.5
    assert reference(a,[1])[1]['x']==[0]
    print('27 exhaustive',max(errors))
    image=_load_test_images()['Satellite']
    f=make_kapur_fitness_2d(compute_2d_histogram(image))
    values=[]
    def logged(x):
        values.append(f(x))
        return values[-1]
    def original(fn):
        return EnhancedMSSAO(fn,5,0,255,pop_size=30,max_iter=300,seed=42,histogram_1d=compute_histogram(image)).optimize()
    path=original(logged)[2]
    assert path==original(f)[2]==np.minimum.accumulate(values)[119::50].tolist()
    assert len(values)==15120
    print('Satellite 300',path[:2],len(values))
    for last in [3,0]:
        t=Trial(image,5,52,True)
        t.scorer=lambda x:x[0]
        for i in range(1,171):
            t.observe(np.array([-1 if i==170 else 0 if i==1 else .5 if i==149 else .1 if i==148 else 0 if i==147 else -.5 if i==120+last and last else 1]))
            if i==150:assert i-max(t.last,120)==(27 if last else 30)
        assert t.last==170
def run(formal=False):
    ims=_load_test_images()
    target=here/('正式' if formal else '试跑')
    target.mkdir(exist_ok=True)
    version=hashof(Path(__file__).read_bytes())
    rows=[]
    for name in (sorted(ims) if formal else ['Satellite','Chelsea','Baboon']):
        im=ims[name]
        sha=hashof(im.tobytes())
        assert sha==json.loads((here.parent/'研究一/数据/protocol.json').read_text(encoding='utf8'))['pixels'][name]
        P=compute_2d_histogram(im)
        refs=reference(P,Ks)
        f=make_kapur_fitness_2d(P)
        for k,ref in refs.items():
            ref['error']=abs(float(f(ref['x']))-ref['value'])
            assert ref['error']<=1e-9 and (k==5 or ref['value']<=refs[k-5]['value']+1e-9)
        (target/(name+'.json')).write_text(json.dumps(refs,indent=2))
        for k,seed in itertools.product(Ks if formal else [5,25],range(42,52) if formal else [52]):
            pair=[]
            for on in ([True,False] if (seed+k//5+list(sorted(ims)).index(name))%2 else [False,True]):
                file=target/f'{name}_{k}_{seed}_{int(on)}.json.gz'
                if not file.exists():
                    engine=Trial(im,k,seed,on)
                    try:engine.run()
                    except Stop:pass
                    data=dict(name=name,k=k,seed=seed,on=on,sha=sha,version=version,initial=engine.init_hash,values=engine.values,rounds=engine.rounds,records=engine.records,snap=engine.snap)
                    for q in data['snap']:
                        q.update(ref=refs[k]['value'],gap=q['best']-refs[k]['value'])
                    validate(data,refs[k]['value'])
                    temp=file.with_suffix('.tmp')
                    with gzip.open(temp,'wt') as stream:json.dump(data,stream)
                    temp.replace(file)
                with gzip.open(file,'rt') as stream:data=json.load(stream)
                assert (data['name'],data['k'],data['seed'],data['on'],data['version'],data['sha'])==(name,k,seed,on,version,sha)
                validate(data,refs[k]['value'])
                for q in data['snap']:
                    assert f(q['vector'])==q['best']
                    rows.append(dict(image=name,k=k,seed=seed,on=on,sha=sha,initial=data['initial'],B=B,H=H,**q))
                pair.append(data)
            assert pair[0]['initial']==pair[1]['initial'] and pair[0]['values'][:150]==pair[1]['values'][:150]
            print(name,k,seed,'ok',flush=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(target/'检查点.csv',index=False)
    (target/'环境.json').write_text(json.dumps(dict(python=platform.python_version(),cpu=platform.processor(),system=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,skimage=skimage.__version__,threads=1,version=version),indent=2))
if __name__=='__main__':
    tests()
    run('--formal' in sys.argv)


