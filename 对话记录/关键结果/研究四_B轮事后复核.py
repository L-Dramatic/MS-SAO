"""Post-hoc readback only. Run with Python 3 and NumPy, emits CSV to stdout.
Positive delta = off gap minus on gap. All intervals are inclusive FE positions.
No alternate scheduling, tuning or new independent repetitions.
"""
import sys
import csv,gzip,json,hashlib
from pathlib import Path
from zipfile import ZipFile
import numpy as np
if not __debug__:raise RuntimeError('Run without -O')
d=Path(__file__).resolve().parents[2]/'论文'/'第四章实验与分析'/'正式'
def get(name):return json.loads((d/name).read_bytes())
def data(file):
 with (d/file).open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))
manifest=get('压缩包摘要.json')
indices={ (q['image'],int(q['k']),int(q['seed']),int(q['on'])):q['sha256'] for q in data('日志索引.csv') }
refs=get('参照.json')
name_list=sorted(refs)
ks=[5,10,15,20,25]
assert len(manifest)==13==len(name_list) and len(indices)==1300
fp=get('冻结.json')
assert fp['version']=='FE-v2.1B'
jobs=set(tuple(j) for j in fp['jobs'])
assert len(jobs)==1300
prefix_diffs=np.zeros((5,13,15000))
checkpts={ (q['image'],int(q['k']),int(q['seed']),int(q['on'])):q for q in data('检查点.csv') if q['FE']=='15000' }
assert len(checkpts)==1300
hits=np.full((5,13,10,2),np.inf)
hashstr=lambda payload:hashlib.sha256(payload).hexdigest()
for i,n in enumerate(name_list):
 p=d/'按图归档'/(n+'.zip')
 assert hashstr(p.read_bytes())==manifest[p.name]
 with ZipFile(p) as f:
  assert len(f.namelist())==100==len(set(f.namelist()))
  for j,k in enumerate(ks):
   target=refs[n][str(k)]['value']
   for s in range(42,52):
    pair=[]
    for a in [0,1]:
     key=n,k,s,a
     raw=f.read(f'FE-v2.1B_{n}_{k}_{s}_{a}.json.gz')
     assert hashstr(raw)==indices.pop(key)
     z=json.loads(gzip.decompress(raw))['data']
     assert (z['name'],z['k'],z['seed'],z['on'])==key
     jobs.remove((*key,z['version']))
     x=np.asarray(z['values'])
     assert x.shape==(15000,) and np.isfinite(x).all()
     g=np.minimum.accumulate(x)-target
     pair.append(g)
     ok=np.flatnonzero(g<=0.001*abs(target))
     row=checkpts[key]
     if len(ok): hits[j,i,s-42,a]=1+ok[0]
     assert hits[j,i,s-42,a]==float(row['hit_1e3'] or 'inf')
     assert abs(g[-1]-float(row['gap']))<1e-12
    prefix_diffs[j,i]+=(pair[0]-pair[1])/10
assert not indices and not jobs
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow(['K','pairs','min_delta_200_1750','max_delta_3000_15000','delta_5000','delta_15000','sign_changes_after_200','off_hit_1000','on_hit_1000','off_hit_15000','on_hit_15000','both','both_on_earlier','both_off_earlier','both_same','paired_median_off_minus_on','images_more_on_hits_at_1000','min_delta_leave_one_200_1750','max_delta_leave_one_3000_15000','max_delta_leave_one_5000','max_delta_leave_one_15000'])
for k,v,t in zip(ks,prefix_diffs,hits):
    delta=v.mean(axis=0)
    lo=(13*delta-v)/12
    u=np.where(np.diff(np.sign(delta[199:]))!=0)[0]+201
    a,b=t[:,:,0],t[:,:,1]
    paired=np.isfinite(a)&np.isfinite(b)
    earlier=a[paired]-b[paired]
    n_better=np.sum((b<=1000).sum(axis=1)>(a<=1000).sum(axis=1))
    out.writerow([k,a.size,delta[199:1750].min(),delta[2999:].max(),delta[4999],delta[-1],';'.join(map(str,u)),(a<=1000).sum(),(b<=1000).sum(),np.isfinite(a).sum(),np.isfinite(b).sum(),paired.sum(),(earlier>0).sum(),(earlier<0).sum(),(earlier==0).sum(),np.median(earlier) if len(earlier) else '',n_better,lo[:,199:1750].min(),lo[:,2999:].max(),lo[:,4999].max(),lo[:,-1].max()])

