"""研究一只读复核。python -B check.py <MS-SAO 根目录> <空输出目录>。需安装仓库依赖。"""
import sys,hashlib,io,zipfile,json
from pathlib import Path
import numpy as np
import pandas as pd
repo=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
assert not list(out.iterdir()),'请指定空输出目录'
sys.path.insert(0,str(repo))
from plan_b.experiment import _load_test_images
from plan_b.fitness import compute_histogram, compute_2d_histogram, kapur_entropy_2d
from plan_b.enhanced_optimizer import EnhancedMSSAO
dat=repo/'论文/研究一/数据'
lock=json.loads((dat/'protocol.json').read_text(encoding='utf8'))
digest=lambda b:hashlib.sha256(b).hexdigest()
for f,h in lock['archive'].items():
    b=(repo/f).read_bytes()
    print(f,'exact',digest(b)==h)
    assert h in (digest(b),digest(b.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')),digest(b.replace(b'\r\n',b'\n')))
ims=_load_test_images()
assert len(ims)==13 and sorted(ims)==lock['images']
for name,img in ims.items(): assert digest(img.tobytes())==lock['pixels'][name]
hs={n:compute_histogram(v) for n,v in ims.items()}
js={n:compute_2d_histogram(v) for n,v in ims.items()}
differ=[]; rows=[]; xr=[]; gens=0; nf=0; mismatch=0; sd=0.; vd=0.
a,b=np.triu_indices(30,1)
with zipfile.ZipFile(dat/'正式候选.zip') as z:
    hashes=json.loads(z.read('manifest.json'))['files']
    assert len(hashes)==65
    for file,h in sorted(hashes.items()):
        raw=z.read(file);assert digest(raw)==h
        with np.load(io.BytesIO(raw),allow_pickle=False) as d:
            name=str(d['image']); k=int(d['k'])
            V,S,L,P=(d[n] for n in ('vectors','scores','selected','priorities'))
            assert V.shape==(10,2,90,k) and S.shape==L.shape==(10,2,90)
            assert str(d['pixel_sha256'])==lock['pixels'][name]
            assert list(d['seeds'])==list(range(42,52)) and list(d['arms'])==['guided','uniform']
            assert np.array_equal(V[:,0,:60],V[:,1,:60])
            m=len(d['real_positions'])
            for i,seed in enumerate(range(42,52)):
                streams=np.random.SeedSequence([seed,sorted(ims).index(name),k]).spawn(4)
                com=EnhancedMSSAO(None,k,0,255,seed=streams[0])
                t=np.sort(255*com._tent_map(30,k),axis=1)
                r=np.sort(127.5+com.rng.uniform(0,1,(30,k))*(127.5-t),axis=1)
                alg=EnhancedMSSAO(None,k,0,255,seed=streams[1],histogram_1d=hs[name])
                assert np.array_equal(alg.candidates,d['real_positions'] if m else np.linspace(20,235,15).astype(int))
                g=np.array([alg._sample_from_candidates() for _ in range(30)])
                u=np.sort(np.random.default_rng(streams[2]).uniform(0,255,(30,k)),axis=1)
                v=np.stack([np.vstack((t,r,g)),np.vstack((t,r,u))])
                gens+=int(np.array_equal(v,V[i]))
                vd=max(vd,np.max(np.abs(v-V[i])))
                assert np.array_equal(np.random.default_rng(streams[3]).permutation(90),P[i])
                row=dict(image=name,k=k,seed=seed)
                more=dict(row,m=m);scores=[]
                for j,label in enumerate(('guided','uniform')):
                    f=np.asarray([kapur_entropy_2d(x,js[name]) for x in V[i,j]])
                    assert np.isfinite(f).all()
                    scores.append(f);nf+=len(f)
                    for idx in np.flatnonzero(f!=S[i,j]):
                        differ.append(dict(image=name,k=k,seed=seed,group=label,slot=idx,stored=S[i,j,idx],rescored=f[idx],diff=f[idx]-S[i,j,idx],selected=int(L[i,j,idx])))
                    mismatch+=int(np.sum(f!=S[i,j]));sd=max(sd,np.max(abs(f-S[i,j])))
                    order=sorted(range(90),key=lambda q:(float(f[q]),int(P[i,q])))[:30]
                    assert sorted(order)==list(np.flatnonzero(L[i,j]))
                    assert order==sorted(range(90),key=lambda q:(float(S[i,j,q]),int(P[i,q])))[:30]
                    sel=np.array(order); w=np.rint(V[i,j,sel]).astype(int)
                    row[label+'_median']=(f[order[14]]+f[order[15]])/2
                    row[label+'_best']=f[order[0]];row[label+'_third']=np.mean(sel>=60)
                    row[label+'_spread']=np.abs(w[a]-w[b]).mean()
                    more[label+'_tent']=np.mean(sel<30);more[label+'_qobl']=np.mean((sel>=30)&(sel<60))
                    more[label+'_idx1']=order[0]; more[label+'_thirdtop16']=int((sel[:16]>=60).sum())
                    for place in (15,16): more[label+'_F'+str(place)]=f[order[place-1]]
                C=min(scores[0][:60]);G=min(scores[0][60:]);U=min(scores[1][60:])
                for metric in ('best','median','spread'):
                    row['delta_'+metric]=(row['uniform_'+metric]-row['guided_'+metric])*(-1 if metric=='spread' else 1)
                assert min(C,U)-min(C,G)==row['delta_best']
                more.update(C=C,G=G,U=U,g_better_C=int(G<C),u_better_C=int(U<C),
                            same_shared=int(more['guided_idx1']==more['uniform_idx1']<60))
                xr.append(dict(row,**{key:val for key,val in more.items() if key not in row}))
                rows.append(row)
        if len(rows)%100==0:print(file,len(rows),flush=True)
print('exact vector pairs',gens,'max |dv|',vd,'scores',nf,'mismatched',mismatch,'max |ds|',sd)
assert gens == 650 and vd == 0 and nf == 117000
assert sd <= (0.0 if "--strict" in sys.argv[3:] else 1e-12), f"重评分最大绝对误差 {sd}"
pd.DataFrame(differ,columns=['image','k','seed','group','slot','stored','rescored','diff','selected']).to_csv(out/'评分差异.csv',encoding='utf-8-sig',index=False,float_format='%.17g')
p=pd.DataFrame(rows);x=pd.DataFrame(xr)
def cmp(frame,fil,keys):
    ref=pd.read_csv(dat/fil).set_index(keys).sort_index()
    test=frame.set_index(keys).sort_index()
    assert test.index.is_unique and ref.index.equals(test.index)
    assert set(test.columns)<=set(ref.columns)
    mx=(test-ref[test.columns]).abs().max().max()
    print(fil,len(test),'fields',len(test.columns),'max |diff|',mx)
    assert mx<1e-9
    for col in ('delta_median','delta_best','delta_spread'):
        if col in test: assert np.array_equal(np.sign(test[col]),np.sign(ref[col]))
cmp(p,'逐次配对.csv',['image','k','seed'])
s=p.drop(columns='seed').groupby(['image','k']).mean().reset_index()
s['real_positions']=x.groupby(['image','k']).m.first().values
for col in ['guided_tent','guided_qobl','uniform_tent','uniform_qobl']:
    s[col]=x.groupby(['image','k'])[col].mean().values
cmp(s,'逐图结果.csv',['image','k'])
by=s.groupby('k')[list(p.columns[3:])].mean().reset_index()
for t0 in ['median','best']:by[t0+'_positive']=s.groupby('k')['delta_'+t0].apply(lambda v:(v>0).sum()).values
cmp(by,'分K.csv',['k'])
loo=[]
for img in sorted(ims):
    for kk,v in s[s.image!=img].groupby('k'):
        loo.append(dict(omit=img,k=kk,n=len(v),median=v.delta_median.mean(),best=v.delta_best.mean(),
                        spread=v.delta_spread.mean(),median_positive=(v.delta_median>0).sum()))
cmp(pd.DataFrame(loo),'逐图留一.csv',['omit','k'])
cross=np.array([[((np.sign(s.delta_median)==a)&(np.sign(s.delta_best)==b)).sum() for b in [1,0,-1]] for a in [1,0,-1]])
assert np.array_equal(cross,pd.read_csv(dat/'交叉统计.csv').iloc[:,1:].values)
print('cross',cross)
print('distance',pd.crosstab(s.delta_median>0,s.delta_spread<0))
print('pairs',pd.crosstab(np.sign(p.delta_median),np.sign(p.delta_best)))
print('ties',pd.crosstab(p.delta_best==0,x.same_shared));print('beat C',pd.crosstab(x.g_better_C,x.u_better_C))
print('by K',x.groupby('k')[['same_shared','g_better_C','u_better_C']].sum())
print('Satellite',x[(x.k==15)&(x.image=='Satellite')][['seed','C','G','U','delta_median','delta_best','guided_thirdtop16','uniform_thirdtop16']].round(5).to_string(index=False))
for label,z in [('m>=5',s.real_positions>=5),('0<m<5',s.real_positions.between(1,4)),('m=0',s.real_positions==0)]:
    t=s[(s.k==5)&z];print('K5',label,len(t),(t.delta_median>0).sum(),t.delta_median.mean())
for fil,df in [('配对溯源',x),('场景复算',s)]:
    df.to_csv(out/(fil+'.csv'),encoding='utf-8-sig',index=False,float_format='%.17g')
