from budget import *
from budget import _load_test_images
import pandas as pd
os.chdir(here)
p=Path('试跑')
ims=_load_test_images()
logs=[]
for file in p.glob('*.json.gz'):
    with gzip.open(file,'rt') as fp:z=json.load(fp)
    k=z['k']
    ref=json.loads((p/(z['name']+'.json')).read_text())[str(k)]
    validate(z,ref['value'])
    assert z['version']==hashof(Path('budget.py').read_bytes())
    im=ims[z['name']]
    score=make_kapur_fitness_2d(compute_2d_histogram(im))
    for e,v,x in z['records']:assert v==score(x)
    vals=np.array(z['values'])
    m=np.minimum.accumulate(vals)
    cost=30+4*k*z['on']
    for e in [120,121,150,151,119+cost,120+cost,121+cost,5000,15000]:
        assert min(v for i,v,x in z['records'] if i<=e)==min(vals[:e])
    for q in z['snap']:
        idx=(q['FE']-121)%cost+1
        assert q['index']==(idx if idx<=30 else idx-30)
        assert q['phase']==('group' if idx<=30 else 'refine')
        assert score(q['decoded'])==q['best']
    logs.append((z['name'],k,z['on'],len(vals),len(z['records']),len(z['rounds']),z['snap'][-1]['elapsed'],file.stat().st_size))
a=pd.DataFrame(logs,columns='image k on calls improvements rounds seconds bytes'.split())
assert len(a)==12 and not a.duplicated(['image','k','on']).any()
a.to_csv('试跑/审计.csv',index=False)
print(a.groupby(['k','on']).seconds.mean(),a.sum(numeric_only=True))
print('DP',[(i,max(x['error'] for x in r.values()),r['25']['setup'],r['25']['recursion_and_trace']) for i in set(a.image) for r in [json.loads((p/(i+'.json')).read_text())]])
d=pd.read_csv('初筛追踪.csv')
for start in [0,30,60]:
    g=d[d.slot.between(start,start+29)]
    print(start,(g.iloc[:30,3:6].values!=g.iloc[30:,3:6].values).sum(0))
for name in ['跳跃','排序']:
    a=pd.read_csv(name+'逐图.csv')
    print(a.query("k==25 and image in ['Chelsea','BrainMRI','Astronaut']").to_string(index=False))
    print(a.query("mean_delta>0 and drop_best<=0").shape)
print(pd.read_csv('对RIME.csv').query('K==15').sort_values('delta').to_string(index=False))

