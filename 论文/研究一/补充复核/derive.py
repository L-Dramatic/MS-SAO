"""仅从归档分数、优先号和关键表独立复核文中建议。python -B derive.py 仓库根目录 空目录"""
from pathlib import Path
import hashlib,io,json,sys,zipfile
import numpy as np
import pandas as pd
repo=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2])
out.mkdir(parents=True,exist_ok=True)
assert not list(out.iterdir()),'请指定一个新的输出目录'
root=repo/'论文/研究一/数据'
key=repo/'对话记录/关键结果'
def save(data,file):
    data.to_csv(out/(file+'.csv'),index=False,encoding='utf-8-sig',float_format='%.15g')
rows=[]
with zipfile.ZipFile(root/'正式候选.zip') as z:
    for member,checksum in json.loads(z.read('manifest.json'))['files'].items():
        binary=z.read(member)
        assert hashlib.sha256(binary).hexdigest()==checksum
        with np.load(io.BytesIO(binary),allow_pickle=False) as f:
            assert list(f['arms'])==['guided','uniform']
            assert np.array_equal(f['vectors'][:,0,:60,:],f['vectors'][:,1,:60,:])
            m=len(f['real_positions'])
            P=f['priorities'];A=f['scores'];L=f['selected']
            for i,seed in enumerate(f['seeds']):
                pos=np.argsort(P[i])
                assert np.array_equal(A[i,0,:60],A[i,1,:60])
                idx=pos[np.argsort(A[i][:,pos],axis=1,kind='stable')[:,:30]]
                for arm in (0,1):assert set(idx[arm])==set(np.flatnonzero(L[i,arm]))
                ordered=np.take_along_axis(A[i],idx,axis=1)
                g,u=ordered[:,0]
                gm,um=np.median(ordered,axis=1)
                c=A[i,0,:60].min();G,U=A[i,:,60:].min(axis=1)
                assert u-g==min(c,U)-min(c,G)
                rows.append(dict(image=str(f['image']),k=int(f['k']),seed=seed,m=m,med=um-gm,best=u-g,
                                 same_shared=int(idx[0,0]==idx[1,0]<60),C=c,G=G,U=U))
x=pd.DataFrame(rows).sort_values(['image','k','seed'])
assert len(x)==650 and not x.duplicated(['image','k','seed']).any()
assert ((x.best==0)==(x.same_shared==1)).all()
assert ((x.best==0)==((x.G>=x.C)&(x.U>=x.C))).all()
for name,c in [('med','delta_median'),('best','delta_best')]:
    orig=pd.read_csv(root/'逐次配对.csv').sort_values(['image','k','seed'])
    assert np.array_equal(np.sign(x[name]),np.sign(orig[c]))
    assert np.allclose(x[name],orig[c],rtol=0,atol=1e-9)
sc=[]
for (image,k),q in x.groupby(['image','k']):
    assert len(q)==10 and q.m.nunique()==1
    ll=[(q[q.seed!=seed].med.mean(),q[q.seed!=seed].best.mean()) for seed in q.seed]
    sc.append(dict(image=image,k=k,m=int(q.m.iloc[0]),median_delta=q.med.mean(),best_delta=q.best.mean(),
                   median_wins=int((q.med>0).sum()),best_wins=int((q.best>0).sum()),best_ties=int((q.best==0).sum()),
                   joint_count=int(((q.med>0)&(q.best<0)).sum()),opposed=int(q.med.mean()>0 and q.best.mean()<0),
                   opposed_after_omission=sum(a>0 and b<0 for a,b in ll)))
s=pd.DataFrame(sc)
assert len(s)==65
base=pd.read_csv(key/'研究一_逐图结果.csv').sort_values(['image','k'])
assert np.array_equal(base[['image','k']].values,s[['image','k']].values)
assert np.array_equal(base.real_positions,s.m)
for col,res in [('delta_median','median_delta'),('delta_best','best_delta')]:
    assert np.allclose(base[col],s[res],atol=1e-9,rtol=0) and np.array_equal(np.sign(s[res]),np.sign(base[col]))
save(s,'01_平均方向与逐次方向')
a=s[s.opposed==1]
print('平均反向场景数、其中十次均未同时反向的场景数、14场景合计同次反向对数、全样本同次反向对数',len(a),(a.joint_count==0).sum(),a.joint_count.sum(),s.joint_count.sum())
print(a[a.joint_count==0][['image','k']].to_string(index=False))
print('平均反向场景中，删除任一种子仍维持反向',sum(a.opposed_after_omission==10))
print('最好相同、同一共享槽位',sum(x.best==0),x.same_shared.sum())
d=[]
for kk,g in x.groupby('k'):
    d.append(dict(k=kk,pairs=len(g),median_wins=int((g.med>0).sum()),median_ties=int((g.med==0).sum()),median_losses=int((g.med<0).sum()),best_wins=int((g.best>0).sum()),best_ties=int((g.best==0).sum()),best_losses=int((g.best<0).sum()),same_shared=g.same_shared.sum(),guided_beats_shared=int((g.G<g.C).sum()),uniform_beats_shared=int((g.U<g.C).sum()),joint_count=int(((g.med>0)&(g.best<0)).sum())))
save(pd.DataFrame(d),'02_最好候选与逐次计数')
print('Satellite K=15 删种子48的最好改善量',x[(x.image=='Satellite')&(x.k==15)&(x.seed!=48)].best.mean())
d=[]
for k,v in s.groupby('k'):
    for src,t in [('m>=K',v[v.m>=k]),('0<m<K',v[(v.m>0)&(v.m<k)]),('m=0',v[v.m==0])]:
        d.append(dict(k=k,source=src,n=len(t),images=' | '.join(t.image),improved=(t.median_delta>0).sum() if len(t) else None,mean_median_delta=t.median_delta.mean()))
save(pd.DataFrame(d),'03_同K位置供给分组')
print(pd.DataFrame(d).head(3).to_string(index=False))
r=pd.read_csv(key/'研究二_逐图结果.csv')
assert len(r)==65 and (r.wins+r.ties+r.losses==10).all()
assert np.allclose(r.off_mean-r.on_mean,r.mean_delta,atol=1e-9,rtol=0)
dd=[]
for kk,g in r.groupby('k'):
    dd.append(dict(k=kk,images=len(g),mean_delta=g.mean_delta.mean(),positive_images=(g.mean_delta>0).sum(),
                   wins_ge6_images=(g.wins>=6).sum(),iqr_lower_images=(g.on_iqr<g.off_iqr).sum(),
                   iqr_equal_images=(g.on_iqr==g.off_iqr).sum(),iqr_higher_images=(g.on_iqr>g.off_iqr).sum(),
                   wins=g.wins.sum(),ties=g.ties.sum(),losses=g.losses.sum()))
save(pd.DataFrame(dd),'04_研究二写作核对')
print(pd.DataFrame(dd).to_string(index=False))
# 原消融归档只保存小数点后八位。用整数比较方向，避免同分被浮点舍入打破。
allruns=pd.read_csv(repo/'experiments/results/ablation_per_run_13img.csv')
two=allruns.loc[allruns.Algorithm.isin(['E-MSSAO','w/o Valley'])]
pivot=two.pivot(index=['Image','K','Run'],columns='Algorithm',values='Fitness')
assert pivot.shape==(650,2) and not pivot.isna().any().any()
def iqr(q):return float(np.percentile(q,75)-np.percentile(q,25))
res=[]
for (image,k),group in pivot.groupby(level=[0,1]):
    assert group.index.get_level_values(2).to_list()==list(range(1,11))
    on=group['E-MSSAO'].to_numpy();off=group['w/o Valley'].to_numpy()
    delta=(np.rint(off*1e8).astype(np.int64)-np.rint(on*1e8).astype(np.int64))/1e8
    res.append(dict(image=image,k=k,mean_delta=delta.mean(),median_delta=np.median(delta),iqr_delta=iqr(delta),wins=(delta>0).sum(),ties=(delta==0).sum(),losses=(delta<0).sum(),mean_drop1=np.sort(delta)[:-1].mean(),mean_drop2=np.sort(delta)[:-2].mean(),on_mean=on.mean(),off_mean=off.mean(),on_median=np.median(on),off_median=np.median(off),on_iqr=iqr(on),off_iqr=iqr(off)))
rr=pd.DataFrame(res).set_index(['image','k']).sort_index()
old=r.set_index(['image','k']).sort_index()[rr.columns]
assert rr.index.equals(old.index)
print('Q2 原消融终值和逐图表的最大字段偏差', (rr-old).abs().max().max())
assert np.allclose(rr,old,rtol=0,atol=1e-9)
bb=r[r.k==25]
tab=[]
for kk,v in r.groupby('k'):
    for freq in [True,False]:
        sub=v[(v.wins>=6)==freq]
        tab.append(dict(k=kk,win_group="6–10" if freq else "0–5",n=len(sub),iqr_lower=(sub.on_iqr<sub.off_iqr).sum(),iqr_equal=(sub.on_iqr==sub.off_iqr).sum(),iqr_higher=(sub.on_iqr>sub.off_iqr).sum(),names_iqr_higher=' | '.join(sub.loc[sub.on_iqr>sub.off_iqr,'image'])))
save(pd.DataFrame(tab),'05_研究二获益频率与终值波动')
print('K=25, 至少6胜和IQR缩小的交叉',pd.crosstab(bb.wins>=6,bb.on_iqr<bb.off_iqr))
print('至少6胜、IQR增大',bb.loc[(bb.wins>=6)&(bb.on_iqr>bb.off_iqr),'image'].to_list())
rv=pd.read_csv(key/'研究二_案例回放.csv')
assert len(rv)==4 and rv.match_8dp.all()
for row in rv.itertuples():
    v=pivot.loc[(row.image,row.k,row.seed-41),'E-MSSAO' if row.arm=='on' else 'w/o Valley']
    assert v==row.archived and round(row.observed,8)==v
print('回放汇总的4个终值与档案吻合至8位小数。未重新运行优化器。')
