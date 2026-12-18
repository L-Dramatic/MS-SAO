"""Independent raw-log acceptance. Does not call formal.py or reuse budget.validate."""
import json,gzip,hashlib,itertools,math,sys,os,csv
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
import numpy as np
import pandas as pd
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from plan_b.experiment import _load_test_images
from plan_b.fitness import compute_2d_histogram,kapur_entropy_2d
if not __debug__: raise RuntimeError()
D=here/'正式'
L=D/'轨迹'
sha=lambda b: hashlib.sha256(b).hexdigest()
def read(p):return json.loads((D/p).read_bytes())
def sign(x,eps):return int(x>eps)-int(x< -eps)
def counts(v,eps):
    a=[sign(float(x),eps) for x in v]
    return [a.count(k) for k in (1,0,-1)]
def scan():
    pre=read('预检.json')
    lock=read('冻结.json')
    stamp=sha((D/'冻结.json').read_bytes())
    assert lock['pre_sha']==sha((D/'预检.json').read_bytes())
    assert pre['ref_sha']==sha((D/'参照.json').read_bytes())
    refs=read('参照.json')
    names=pd.read_csv(here/'像素.csv').set_index('image',verify_integrity=True)
    ims=_load_test_images()
    assert len(names)==13 and set(ims)==set(names.index)==set(refs)
    assert lock['version']=='FE-v2.1B' and lock['primary']==15000 and lock['tie']==1e-9
    assert lock['targets']==[.001,.0001] and lock['sensitivity']==[0,1e-8] and lock['FE']==[5000,15000]
    jobs=list(map(tuple,lock['jobs']))
    expected=set(itertools.product(ims,range(5,26,5),range(42,52),[True,False],[lock['version']]))
    assert len(jobs)==1300 and set(jobs)==expected
    paths=list(L.iterdir())
    assert len(paths)==1300 and all(p.name.endswith('.json.gz') for p in paths)
    seen=set()
    checks,summary,firsts,grid=[],[],{},[]
    ticks=np.array([120,150,200,300,400,*range(500,15001,250)])
    P={n:compute_2d_histogram(a) for n,a in ims.items()}
    for i,(n,k,s,on,v) in enumerate(jobs):
        ident=(n,k,s,on,v)
        path=L/f'{v}_{n}_{k}_{s}_{int(on)}.json.gz'
        payload=path.read_bytes()
        r=json.loads(gzip.decompress(payload))
        z=r['data']
        assert sha(json.dumps(z,sort_keys=True,separators=(',',':'),allow_nan=False).encode())==r['sha256']
        assert (z['name'],z['k'],z['seed'],z['on'],z['version'])==ident and ident not in seen
        seen.add(ident)
        assert z['stamp']==stamp and z['sha']==names.loc[n,'sha256']==sha(ims[n].tobytes())
        a=np.asarray(z['values'])
        ref=refs[n][str(k)]
        target=ref['value']
        assert abs(kapur_entropy_2d(ref['x'],P[n])-target)<=1e-9
        assert a.shape==(15000,) and np.isfinite(a).all() and a.min()>=target-1e-9 and a.max()<=0
        assert sorted(a[:90])[:30]==list(a[90:120])
        pair=(n,k,s)
        if i%2==0:
            assert pair not in firsts
            firsts[pair]=(z['initial'],a[:150].tobytes(),z['end'])
        else:
            assert firsts[pair][:2]==(z['initial'],a[:150].tobytes())
            assert z['start']>=firsts[pair][2]
        prefix=np.minimum.accumulate(a)
        changed=1+np.where(prefix<np.r_[np.inf,prefix[:-1]])[0]
        assert [c[0] for c in z['records']]==changed.tolist()
        for idx,value,x in z['records']:
            assert len(x)==k and np.isfinite(x).all() and 0<=min(x)<=max(x)<=255
            assert value==a[idx-1] and abs(kapur_entropy_2d(x,P[n])-value)<1e-9
        cost=30+int(on)*4*k
        states=z['rounds']
        assert len(states)==math.ceil(14880/cost)
        for j,b in enumerate(states):
            e=120+j*cost
            elapsed=e-max(120,changed[changed.searchsorted(e,side='right')-1])
            assert b['e']==e and b['s']==elapsed and b['r']==e/15000
            assert b['n']==max(1,30-math.ceil(e/500)) and abs(b['decay']-math.exp(-e/15000))<1e-14
            assert b['p']==max(0,min(.5,(elapsed-1500)/1500)) and 0<=b['escapes_proposed']<=b['n']
        keys=dict(image=n,k=k,seed=s,on=int(on),version=v)
        assert [q['FE'] for q in z['snap']]==[5000,15000]
        assert z['snap'][1]['best']<=z['snap'][0]['best']
        for q in z['snap']:
            fe=q['FE']
            j,offset=divmod(fe-121,cost)
            offset+=1
            assert all(q[key]==val for key,val in states[j].items())
            assert q['completed']==(fe-120)//cost and q['phase']==('group' if offset<=30 else 'refine')
            assert q['index']==(offset if offset<=30 else offset-30)
            assert q['first']==a[:fe].argmin()+1 and q['clock']==fe-max(120,q['first'])
            assert q['best']==prefix[fe-1] and q['ref']==target and q['gap']==prefix[fe-1]-target
            assert q['vector']==next(x for idx,val,x in z['records'] if idx==q['first'])
            assert q['decoded']==sorted(round(x) for x in q['vector'])
            assert abs(kapur_entropy_2d(q['decoded'],P[n])-q['best'])<1e-9
            times={}
            for tol,field in [(.001,'hit_1e3'),(.0001,'hit_1e4')]:
                ok=np.flatnonzero(a[:fe]-target<=abs(target)*tol)
                times[field]=int(ok[0])+1 if len(ok) else None
                assert bool(len(ok))==(q['gap']<=tol*abs(target))
            checks.append(dict(**keys,sha=z['sha'],initial=z['initial'],B=15000,H=1500,**q,**times))
        for fe in ticks:
            grid.append((k,int(on),fe,prefix[fe-1]-target))
        ts={f:z[f] for f in ('start','end','prep_s','init_s','search_s','record_s','score_s','total_s')}
        assert abs(ts['total_s']-ts['init_s']-ts['search_s']-ts['record_s'])<1e-8
        assert all(t>0 and math.isfinite(t) for u,t in ts.items() if u.endswith('_s'))
        summary.append(dict(**keys,order=i+1,sha256=sha(payload),FE=len(a),refresh=len(changed),states=len(states),**ts))
        if (i+1)%200==0:print(i+1,'validated',flush=True)
    assert seen==expected and len(firsts)==650
    run=pd.DataFrame(summary)
    assert run.FE.sum()==19500000
    run.to_csv(D/'日志索引.csv',index=False)
    raw=pd.DataFrame(checks)
    assert len(raw)==2600 and not raw.duplicated(['image','k','seed','on','version','FE']).any()
    for col in ['hit_1e3','hit_1e4']:raw[col]=raw[col].astype('Int64')
    raw.to_csv(D/'检查点.csv',index=False)
    grid=pd.DataFrame(grid,columns=['k','on','FE','gap'])
    assert grid.groupby(['k','on','FE']).size().eq(130).all()
    grid.groupby(['k','on','FE']).gap.mean().to_csv(D/'前缀曲线.csv')
    run.groupby(['k','on'])[['prep_s','init_s','search_s','record_s','total_s','score_s']].mean().to_csv(D/'耗时.csv')
    print('FE, refresh, round starts',run[['FE','refresh','states']].sum().to_dict(),'time span',run.start.min(),run.end.max())
    return raw
def tables(raw):
    idx=['image','k','seed','version','FE']
    a,b=[raw.loc[raw.on==x].set_index(idx).sort_index() for x in [0,1]]
    assert a.index.equals(b.index) and (a.ref==b.ref).all()
    pairs=pd.DataFrame(dict(off=a.gap,on=b.gap,d=a.gap-b.gap,ref=a.ref))
    assert len(pairs)==1300 and np.allclose(pairs.d,a.best-b.best,rtol=0,atol=1e-14)
    pairs['result']=pairs.d.map(lambda x:sign(x,1e-9))
    pairs=pairs.reset_index()
    pairs.to_csv(D/'逐对.csv',index=False)
    groups=[]
    for (fe,k,n),g in pairs.groupby(['FE','k','image']):
        assert len(g)==10
        off,on=[np.diff(np.percentile(g[c],[25,75]))[0] for c in ['off','on']]
        w,t,l=counts(g.d,1e-9)
        groups.append(dict(FE=fe,k=k,image=n,off=g.off.mean(),on=g.on.mean(),mean=g.d.mean(),
            median=g.d.median(),off_iqr=off,on_iqr=on,tight=off-on,w=w,t=t,l=l))
    scene=pd.DataFrame(groups)
    assert len(scene)==130
    scene.to_csv(D/'逐图.csv',index=False)
    overall,hits,sensitivity=[],[],[]
    for (fe,k),g in scene.groupby(['FE','k']):
        x=pairs.query('FE==@fe and k==@k')
        assert len(g)==13 and len(x)==130 and (g.w+g.t+g.l).eq(10).all()
        loo=[g['mean'].drop(i).mean() for i in g.index]
        overall.append(dict(FE=fe,k=k,off=g.off.mean(),on=g.on.mean(),delta=g['mean'].mean(),median=x.d.median(),
              wins=g.w.sum(),ties=g.t.sum(),losses=g.l.sum(),lo=min(loo),hi=max(loo),
              improved=sum(g['mean']>1e-9),majority=sum(g.w>=6),off_iqr=g.off_iqr.mean(),on_iqr=g.on_iqr.mean(),tighter=sum(g.tight>1e-9)))
        for eps in (0,1e-9,1e-8):
            w,t,l=counts(x.d,eps)
            sensitivity.append(dict(FE=fe,k=k,eps=eps,w=w,t=t,l=l))
        for on in (0,1):
            r=raw.query('FE==@fe and k==@k and on==@on')
            for tol,col in [(.001,'hit_1e3'),(.0001,'hit_1e4')]:
                h=r[col].dropna()
                hits.append(dict(FE=fe,k=k,on=on,tol=tol,n=len(r),hit=len(h),miss=len(r)-len(h),rate=len(h)/len(r),median=h.median() if len(h) else None))
    assert len(overall)==10
    for file,rows in [('分档',overall),('达标',hits),('容差',sensitivity)]:
        tab=pd.DataFrame(rows)
        tab.to_csv(D/(file+'.csv'),index=False)
    print(pd.DataFrame(overall).to_string(index=False))
if __name__=='__main__':tables(scan())
