"""Run the instrumented endpoint on two excluded pilot runs before freezing."""
from formal import *
from formal import _load_test_images
ims=images(_load_test_images())
rows=[]
for on in (False,True):
    path=here/'试跑'/f'Satellite_25_52_{int(on)}.json.gz'
    old=json.loads(gzip.decompress(path.read_bytes()))
    t=Timed(ims['Satellite'],25,52,on)
    try:t.run()
    except Stop:pass
    assert t.values==old['values'] and t.records==old['records'] and t.rounds==old['rounds']
    assert t.init_hash==old['initial'] and len(t.values)==15000
    for q,r in zip(t.snap,old['snap']):
        assert all(r[k]==v for k,v in q.items() if k!='elapsed')
    item=dict(name='Satellite',k=25,seed=52,on=on,version=V,stamp='test',values=t.values,records=t.records,rounds=t.rounds,snap=t.snap)
    with tempfile.TemporaryDirectory(dir=out) as td:
        file=Path(td)/fname(key(item))
        write(file,encode(item))
        assert decode(file,key(item),'test')==item
    rows.append(dict(pilot=path.name,sha=digest(path),evaluations=len(t.values),records=len(t.records),states=len(t.rounds),init=t.init_hash))
print(rows)
save(out/'计时回归.json',dict(time=now(),script=digest(here/'formal.py'),matched=rows))
