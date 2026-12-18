"""Pure standard library readback. No imports from the trial, NumPy or the primary evaluator."""
from pathlib import Path
import csv,json,gzip,math,hashlib,statistics,collections
from itertools import product
root=Path(__file__).resolve().parent
p=root/'正式'
read=lambda s:json.loads((p/s).read_bytes())
def rows(file):
    with (p/file).open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
def keyed(file,*fields):
    seq=rows(file)
    obj={tuple(r[x] for x in fields):r for r in seq}
    assert len(seq)==len(obj)
    return obj
def same(row,**vals):
    for field,val in vals.items():
        a=row[field]
        assert (not a if val==None else math.isclose(float(a),val,rel_tol=1e-12,abs_tol=1e-12)),(field,a,val)
avg=statistics.mean
med=statistics.median
def iqr(seq):
    q=statistics.quantiles(seq,n=4,method='inclusive')
    return q[-1]-q[0]
def summary():
    lock=read('冻结.json')
    ref=read('参照.json')
    raw=keyed('检查点.csv','image','k','seed','on','FE')
    index=keyed('日志索引.csv','image','k','seed','on')
    diff=keyed('逐对.csv','image','k','seed','FE')
    scenes=keyed('逐图.csv','image','k','FE')
    overall=keyed('分档.csv','k','FE')
    goals=keyed('达标.csv','k','FE','on','tol')
    sens=keyed('容差.csv','k','FE','eps')
    curves=keyed('前缀曲线.csv','k','on','FE')
    assert list(map(len,[index,raw,diff,scenes,overall,goals,sens]))==[1300,2600,1300,130,10,40,30]
    hits=collections.defaultdict(list)
    grid=collections.defaultdict(list)
    results={}
    for (n,k,s,on) in index:
        file=p/'轨迹'/f"{lock['version']}_{n}_{k}_{s}_{on}.json.gz"
        bs=file.read_bytes()
        assert hashlib.sha256(bs).hexdigest()==index[n,k,s,on]['sha256']
        z=json.loads(gzip.decompress(bs))['data']
        assert (z['name'],z['k'],z['seed'],int(z['on']))==(n,int(k),int(s),int(on))
        a=z['values']
        best=math.inf
        target=ref[n][k]['value']
        ticks=[120,150,200,300,400,*range(500,15001,250)]
        pos=0
        for u in ticks:
            best=min(best,min(a[pos:u]))
            pos=u
            grid[k,on,str(u)].append(best-target)
        for e in ('5000','15000'):
            part=a[:int(e)]
            f=min(part)
            g=f-target
            row=raw[n,k,s,on,e]
            same(row,best=f,first=part.index(f)+1,gap=g)
            results[n,k,s,on,e]=g
            for col,tol in [('hit_1e3',.001),('hit_1e4',.0001)]:
                first=next((i for i,v in enumerate(part,1) if v-target<=tol*abs(target)),None)
                hits[k,e,on,str(tol)].append(first)
                same(row,**{col:first})
    assert set(grid)==set(curves)
    for j,vals in grid.items():
        assert len(vals)==130
        same(curves[j],gap=avg(vals))
    for j,vals in hits.items():
        arr=[x for x in vals if x is not None]
        same(goals[j],hit=len(arr),miss=len(vals)-len(arr),n=130,rate=len(arr)/130,median=med(arr) if arr else None)
    for (k,e),r in overall.items():
        ds=[]
        means=[]
        iqrs=[[],[]]
        gaps=[[],[]]
        for n in ref:
            group=[[results[n,k,str(s),on,e] for s in range(42,52)] for on in ('0','1')]
            d=[a-b for a,b in zip(*group)]
            for s,v in enumerate(d,42):
                same(diff[n,k,str(s),e],d=v,result=int(v>1e-9)-int(v< -1e-9))
            ds+=d
            means.append(avg(d))
            for i,u in enumerate(group):
                iqrs[i].append(iqr(u))
                gaps[i].append(avg(u))
            w=sum(v>1e-9 for v in d)
            l=sum(v< -1e-9 for v in d)
            same(scenes[n,k,e],mean=avg(d),median=med(d),w=w,l=l,t=10-w-l,off_iqr=iqrs[0][-1],on_iqr=iqrs[1][-1])
        loo=[avg(means[:i]+means[i+1:]) for i in range(13)]
        same(r,delta=avg(ds),median=med(ds),lo=min(loo),hi=max(loo),off=avg(gaps[0]),on=avg(gaps[1]),
             off_iqr=avg(iqrs[0]),on_iqr=avg(iqrs[1]),tighter=sum(a>b+1e-9 for a,b in zip(*iqrs)),
             improved=sum(v>1e-9 for v in means),majority=sum(sum(x>1e-9 for x in ds[i:i+10])>=6 for i in range(0,130,10)))
        for eps in [0.,1e-9,1e-8]:
            w=sum(v>eps for v in ds)
            l=sum(v< -eps for v in ds)
            same(sens[k,e,str(eps)],w=w,t=130-w-l,l=l)
            if eps==1e-9:same(r,wins=w,losses=l,ties=130-w-l)
        print(k,e,avg(ds),min(loo),max(loo))
    print('Validated raw log digests, all checkpoint hits, differences, IQR, counts, leave-one-image-out ranges and grid.')
if __name__=='__main__':
    if not __debug__:raise RuntimeError()
    summary()
