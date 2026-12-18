"""FE-v2.1B. Run preflight, then freeze, then run. Never mutate archived inputs."""
from budget import *
from budget import _load_test_images
from importlib.metadata import version
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor
import tempfile,csv,copy,uuid
if not __debug__: raise RuntimeError("Assertions required")
V='FE-v2.1B'
out=here/'正式'
logs=out/'轨迹'
now=lambda:datetime.now().astimezone().isoformat(timespec='milliseconds')
def raw(z):
    return json.dumps(z,ensure_ascii=False,allow_nan=False,separators=(',',':'),sort_keys=True).encode()
def read(p):
    return json.loads(p.read_bytes())
def write(p,b):
    tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.part')
    with tmp.open('xb') as fp:
        fp.write(b)
        fp.flush()
        os.fsync(fp.fileno())
    if os.name=="nt":
        os.rename(tmp,p) # Windows refuses existing destination
    else:
        os.link(tmp,p)
        tmp.unlink()
def save(p,obj):
    write(p,(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode())
def digest(p):
    return hashof(p.read_bytes())
def inputs():
    paths=[here/'formal.py',here/'budget.py',here/'像素.csv',here.parent/'研究一/数据/protocol.json',
           root/'plan_b/experiment.py',root/'plan_b/enhanced_optimizer.py',root/'plan_b/fitness.py',out/'规则.md']
    return dict(files={p.relative_to(root).as_posix():digest(p) for p in paths},
        packages={n:version(n) for n in ('numpy','scipy','pandas','scikit-image','pillow','joblib')},
        python=platform.python_version(),system=platform.platform(),cpu=platform.processor(),logical=os.cpu_count(),
        threads={k:os.environ[k] for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS')})
def images(ims):
    proto=read(here.parent/'研究一/数据/protocol.json')
    with (here/'像素.csv').open(encoding='utf-8-sig') as stream:rows=list(csv.DictReader(stream))
    assert len(ims)==len(rows)==13 and set(ims)==set(proto['pixels'])=={r['image'] for r in rows}
    for r in rows:
        a=ims[r['image']]
        assert a.shape==(int(r['height']),int(r['width'])) and a.dtype==np.uint8
        assert hashof(a.tobytes())==proto['pixels'][r['image']]==r['sha256']
    return ims
def jobs(names):
    for i,n in enumerate(sorted(names)):
        for k,s in itertools.product(Ks,range(42,52)):
            for on in ([True,False] if (s+k//5+i)%2 else [False,True]):
                yield n,k,s,on,V
def key(z):
    return z['name'],z['k'],z['seed'],z['on'],z['version']
def fname(j):
    n,k,s,on,v=j
    return f'{v}_{n}_{k}_{s}_{int(on)}.json.gz'
def unique(seq):
    assert len(seq)==len(set(seq))
    return set(seq)
def equal(a,b):
    assert a==b,'Incompatible inputs or dependencies'
def encode(z):
    return gzip.compress(raw(dict(sha256=hashof(raw(z)),data=z)),compresslevel=3,mtime=0)
def decode(p,j,stamp):
    outer=json.loads(gzip.decompress(p.read_bytes()))
    z=outer['data']
    assert hashof(raw(z))==outer['sha256']
    assert key(z)==j and z['stamp']==stamp
    return z
def reverse(P):
    # Independent suffix recurrence, integral images for mass and p*log(p).
    assert P[P>0].min()>1e-12
    def diag(A):
        t=np.pad(A.cumsum(0).cumsum(1),((1,0),(1,0)))
        return t.diagonal()[:,None]+t.diagonal()[None,:]-t-t.T
    m=diag(P)
    q=diag(P*np.log(np.where(P>0,P,1)))
    h=np.zeros_like(m)
    good=m>=1e-12
    h[good]=np.log(m[good])-q[good]/m[good]
    h=np.triu(h)
    w=h[:256,256]
    transitions=h[:256,:256].copy()
    transitions[np.tril_indices(256,-1)]=-np.inf
    ans={}
    for j in range(1,26):
        w=(transitions+w[None,:]).max(1)
        if j in Ks:ans[j]=-float(w[0])
    return ans
def reject(a,fn,*args):
    try:fn(*args)
    except (AssertionError,EOFError,OSError,ValueError,KeyError) as e:
        return [a,type(e).__name__]
    raise AssertionError(a+' accepted')
def fault_tests(ims,cfg):
    n=next(iter(ims))
    alt=ims[n].copy()
    alt[0,0]^=1
    records=[reject('missing image',images,{k:v for k,v in ims.items() if k!=n})]
    for label,sub in [('extra',{'extra':alt}),('dimensions',{n:alt[1:]}),('pixel',{n:alt}),('type',{n:alt.astype(float)})]:
        records.append(reject(label,images,{**ims,**sub}))
    for name in ['packages','files']:
        other=copy.deepcopy(cfg)
        other[name][next(iter(other[name]))]='modified'
        records.append(reject('change '+name,equal,other,cfg))
    tasks=list(jobs(ims))
    records.append(reject('duplicate',unique,tasks+[tasks[0]]))
    with tempfile.TemporaryDirectory(dir=out) as td:
        path=Path(td)/fname(tasks[0])
        z=dict(zip(['name','k','seed','on','version'],tasks[0]),stamp='test',values=[0,1,2])
        b=encode(z)
        part=path.with_suffix('.part')
        part.write_bytes(b[:len(b)//2])
        assert not path.exists()
        write(path,b)
        assert decode(path,tasks[0],'test')==z and part.exists()
        records.append(reject('half file',decode,part,tasks[0],'test'))
        records.append(reject('overwrite',write,path,b'bad'))
        records.append(reject('wrong key',decode,path,tasks[1],'test'))
        records.append(reject('wrong fingerprint',decode,path,tasks[0],'other'))
        assert decode(path,tasks[0],'test')==z
        outer=json.loads(gzip.decompress(b))
        outer['data']['values'][0]=7
        part.write_bytes(gzip.compress(raw(outer)))
        records.append(reject('altered scores',decode,part,tasks[0],'test'))
    return records
def preflight():
    assert not (out/'冻结.json').exists()
    cfg=inputs()
    ims=images(_load_test_images())
    assert len(unique(list(jobs(ims))))==1300
    faults=fault_tests(ims,cfg)
    tests()
    assert schedule(12000,120)['n']==6
    for p in (here/'试跑').glob('*.json.gz'):
        z=json.loads(gzip.decompress(p.read_bytes()))
        assert z['version']==digest(here/'budget.py') and z['seed']==52
        validate(z,z['snap'][0]['ref'])
    assert len(list((here/'试跑').glob('*.json.gz')))==12
    refs={}
    for n,im in sorted(ims.items()):
        P=compute_2d_histogram(im)
        seq=reference(P,Ks)
        alt=reverse(P)
        prev=np.inf
        for k,r in seq.items():
            x=r['x']
            assert len(x)==k and x==sorted(x) and all(type(a)==int and 0<=a<=255 for a in x)
            r['rescore']=float(make_kapur_fitness_2d(P)(x))
            r['reverse']=alt[k]
            r['error']=abs(r['rescore']-r['value'])
            assert r['value']<=prev+1e-9 and r['error']<=1e-9 and abs(alt[k]-r['value'])<=1e-9
            prev=r['value']
        refs[n]=seq
        print(n,prev,flush=True)
    assert sum(map(len,refs.values()))==65
    equal(inputs(),cfg)
    save(out/'参照.json',refs)
    save(out/'预检.json',dict(end=now(),config=cfg,images=13,scenes=65,exhaustive=27,pilot=12,rejections=faults,
        max_reverse_error=max(abs(r['reverse']-r['value']) for seq in refs.values() for r in seq.values()),
        max_rescore_error=max(r['error'] for seq in refs.values() for r in seq.values()),ref_sha=digest(out/'参照.json')))
    print('PASS')
def freeze(workers):
    z=read(out/'预检.json')
    equal(inputs(),z['config'])
    assert z['ref_sha']==digest(out/'参照.json') and z['scenes']==65 and len(z['rejections'])==13
    jobs_list=list(jobs(images(_load_test_images())))
    assert len(unique(jobs_list))==1300 and workers>0
    save(out/'冻结.json',dict(time=now(),version=V,workers=workers,pre_sha=digest(out/'预检.json'),
        B=B,H=H,N=30,FE=[5000,B],primary=B,tie=1e-9,sensitivity=[0,1e-8],targets=[.001,.0001],jobs=jobs_list))
def guard():
    z=read(out/'冻结.json')
    assert z['pre_sha']==digest(out/'预检.json') and z['version']==V
    pre=read(out/'预检.json')
    equal(inputs(),pre['config'])
    assert pre['ref_sha']==digest(out/'参照.json')
    return z
class Timed(Trial):
    def __init__(self,*args):
        super().__init__(*args)
        score=self.scorer
        self.logging=0.
        self.scoretime=0.
        def timed(x):
            a=time.perf_counter()
            v=score(x)
            self.scoretime+=time.perf_counter()-a
            return v
        self.scorer=timed
    def observe(self,x):
        start=time.perf_counter()
        old=self.scoretime
        try:return super().observe(x)
        finally:
            self.logging+=(time.perf_counter()-start)-(self.scoretime-old)
            if len(self.values)==120:
                self.init_s=time.perf_counter()-self.start-self.logging
def setup():
    global ims,stamp,refs
    guard()
    ims=images(_load_test_images())
    stamp=digest(out/'冻结.json')
    refs=read(out/'参照.json')
def validate_run(z,j):
    name,k,seed,on,v=j
    a=ims[name]
    assert key(z)==j and z['stamp']==stamp and z['sha']==hashof(a.tobytes())
    ref=refs[name][str(k)]['value']
    validate(z,ref)
    score=make_kapur_fitness_2d(compute_2d_histogram(a))
    for q in z['snap']:
        assert q['ref']==ref and q['gap']==q['best']-ref and score(q['vector'])==q['best']
    return z
def pair(tasks):
    assert len(tasks)==2
    both=[]
    for j in tasks:
        name,k,seed,on,v=j
        p=logs/fname(j)
        if not p.exists():
            start=now()
            a=ims[name]
            tic=time.perf_counter()
            t=Timed(a,k,seed,on)
            prep=time.perf_counter()-tic
            try:t.run()
            except Stop:pass
            total=time.perf_counter()-t.start
            ref=refs[name][str(k)]['value']
            for q in t.snap:q.update(ref=ref,gap=q['best']-ref)
            z=dict(name=name,k=k,seed=seed,on=on,version=v,stamp=stamp,sha=hashof(a.tobytes()),initial=t.init_hash,
                values=t.values,rounds=t.rounds,records=t.records,snap=t.snap,start=start,end=now(),
                prep_s=prep,init_s=t.init_s,search_s=total-t.init_s-t.logging,record_s=t.logging,total_s=total,score_s=t.scoretime)
            validate_run(z,j)
            write(p,encode(z))
        z=validate_run(decode(p,j,stamp),j)
        both.append((z['initial'],z['values'][:150]))
    assert both[0]==both[1]
    return tasks[0][:3]
def run():
    z=guard()
    setup()
    logs.mkdir(exist_ok=True)
    tasks=list(jobs(ims))
    assert z['jobs']==list(map(list,tasks)) and len(unique(tasks))==1300
    names={fname(j):j for j in tasks}
    assert len(names)==1300
    old=[]
    for p in logs.iterdir():
        if p.name.endswith('.part'):
            print('uncommitted, restart',p.name)
            continue
        j=names[p.name]
        validate_run(decode(p,j,stamp),j)
        old.append(j)
    unique(old)
    started=now()
    with ProcessPoolExecutor(max_workers=z['workers'],initializer=setup) as pool:
        for i,j in enumerate(pool.map(pair,zip(tasks[::2],tasks[1::2])),1):
            if i%25==0:print(now(),i,j,flush=True)
    guard()
    assert {p.name for p in logs.glob('*.gz')}==set(names)
    print('Completed',started,now(),'resumed',len(old))
if __name__=='__main__':
    if sys.argv[1]=='preflight':preflight()
    elif sys.argv[1]=='freeze':freeze(int(sys.argv[2]))
    elif sys.argv[1]=='run':run()
