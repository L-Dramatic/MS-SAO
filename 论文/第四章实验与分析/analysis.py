from budget import *
from budget import _load_test_images
from decimal import Decimal
import pandas as pd

os.chdir(here)
def save(df,name):
    df.to_csv(name+'.csv',index=False,encoding='utf-8-sig',float_format='%.12g')
images=_load_test_images()
keys=['Image','K','Run']
for path,n in [('revision/results/merged_per_run.csv',30),('experiments/results/ablation_per_run_13img.csv',10)]:
    a=pd.read_csv(root/path,dtype={'Fitness':str})
    assert not a.isna().any().any() and np.isfinite(a.select_dtypes('number')).all().all()
    a['score']=a.Fitness.map(lambda x:int(Decimal(x)*10**8))
    wide=a.pivot(index=keys,columns='Algorithm',values='score')
    assert not wide.isna().any().any() and len(wide)==65*n
    if n==30:
        scene=wide.groupby(level=[0,1]).sum()
        rank=scene.rank(axis=1)
        save(rank.reset_index(),'各场景名次')
        save(rank.groupby(level=1).mean().T.assign(total=rank.mean()).reset_index(),'平均秩')
        a['F']=a.score/1e8
        save(a.groupby(['K','Algorithm'])[['F','PSNR','SSIM']].mean().reset_index(),'整体指标')
        diff=((scene.RIME-scene['E-MSSAO'])/3e9).rename('delta').reset_index()
        save(diff,'对RIME')
for alt,name in [('w/o Valley','跳跃'),('w/o Sort','排序'),('w/o LocalRef','等轮细化')]:
    df=wide[['E-MSSAO',alt]].reset_index()
    df.columns=['image','k','run','on','off']
    df['seed']=df.run+41
    df['d']=df.off-df.on
    grouped=[]
    for (im,k),g in df.groupby(['image','k']):
        def iqr(col):
            x=sorted(col.tolist())
            return (x[6]+3*x[7]-3*x[2]-x[3])/4e8
        w,t=(g.d>0).sum(),(g.d==0).sum()
        grouped.append(dict(image=im,k=k,mean_delta=g.d.mean()/1e8,median_delta=g.d.median()/1e8,
            wins=w,ties=t,losses=10-w-t,on_mean=g.on.mean()/1e8,off_mean=g.off.mean()/1e8,
            on_iqr=iqr(g.on),off_iqr=iqr(g.off),tight=iqr(g.off)-iqr(g.on),
            drop_best=(g.d.sum()-g.d.max())/9e8))
    s=pd.DataFrame(grouped)
    if name=='跳跃':
        old=pd.read_csv(root/'对话记录/关键结果/研究二_逐图结果.csv').sort_values(['image','k']).reset_index(drop=True)
        assert s[['image','k']].equals(old[['image','k']])
        for col in s.columns[2:-2]:np.testing.assert_allclose(old[col],s[col],atol=1e-10,rtol=0)
    df[['on','off','d']]=df[['on','off','d']]/1e8
    save(df,name+'逐次');save(s,name+'逐图')
    tab=[]
    for k,g in s.groupby('k'):
        good=g.mean_delta>0
        tight=g.tight>0
        majority=g.wins>=6
        leave=(g.mean_delta.sum()-g.mean_delta)/12
        tab.append([k,g.mean_delta.mean(),good.sum(),majority.sum(),tight.sum(),(good&tight).sum(),
            ((g.mean_delta<0)&tight).sum(),(majority&tight).sum(),g.wins.sum(),g.ties.sum(),g.losses.sum(),leave.min(),leave.max()])
    save(pd.DataFrame(tab,columns='k delta positive majority tighter both worse_tighter majority_tighter wins ties losses leave_min leave_max'.split()),name+'分档')
    if name=='排序':
        print(s.query("k==25 and image in ['Chelsea','Baboon']").to_string(index=False))
        print(s.groupby('k').drop_best.min())
im=images['Satellite']
f=make_kapur_fitness_2d(compute_2d_histogram(im))
rows=[]
selected=[]
class Tap:
    def __init__(self,rng):self.rng=rng
    def __getattr__(self,k):return getattr(self.rng,k)
    def uniform(self,*args,**kw):
        x=self.rng.uniform(*args,**kw)
        if np.shape(x)==(30,15):self.coef=x.copy()
        return x
for flag in (True,False):
    pool=[]
    def observe(x):
        pool.append(x.copy())
        return f(x)
    def init(fn):return EnhancedMSSAO(fn,15,0,255,pop_size=30,max_iter=300,seed=42,histogram_1d=compute_histogram(im),use_sort_repair=flag)
    trial=init(observe)
    trial.rng=Tap(trial.rng)
    pop=trial._init_population()
    baseline=init(f)
    assert np.array_equal(baseline._init_population(),pop) and baseline.rng.bit_generator.state==trial.rng.bit_generator.state
    indices=np.argsort([f(x) for x in pool])[:30].tolist()
    selected.append(indices)
    for i,x in enumerate(pool):
        coef=trial.rng.coef[i-60] if i>=60 else np.array([])
        if i>=60:assert np.array_equal(x,trial._repair(127.5+coef*(127.5-pool[i-30])))
        rows.append(dict(sort=flag,slot=i,rank=indices.index(i)+1 if i in indices else 0,x=x.tolist(),decoded=np.sort(np.rint(x)).tolist(),score=f(x),coefficients=coef.tolist()))
save(pd.DataFrame(rows),'初筛追踪')
print('common slots',len(set(selected[0])&set(selected[1])),'same rank',sum(a==b for a,b in zip(*selected)))
print('same selected decoded',len(set(tuple(r['decoded']) for r in rows[:90] if r['rank'])&set(tuple(r['decoded']) for r in rows[90:] if r['rank'])))
for x in [[40,200],[200,40]]:
    b=np.array([70,180])
    y=b+.5*(x-b)
    print(x,f(x),y,sorted(y),f(y))
save(pd.DataFrame([dict(image=i,height=a.shape[0],width=a.shape[1],sha256=hashof(a.tobytes())) for i,a in images.items()]),'像素')


