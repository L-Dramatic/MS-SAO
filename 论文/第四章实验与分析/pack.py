"""Lossless per-image packaging for transfer. Never overwrites a trial."""
from pathlib import Path
from zipfile import ZipFile,ZIP_STORED,ZipInfo
from hashlib import sha256
import csv,sys,json,os
if not __debug__:raise RuntimeError()
p=Path(__file__).resolve().parent/'正式'
z=p/'按图归档'
d=p/'轨迹'
def main(mode):
    z.mkdir(exist_ok=True)
    if mode=='unpack': d.mkdir(exist_ok=True)
    with (p/'日志索引.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    assert len(rows)==1300
    indices={}
    for r in rows:
        file=f"{r['version']}_{r['image']}_{r['k']}_{r['seed']}_{r['on']}.json.gz"
        assert Path(file).name==file and Path(r['image']).name==r['image']
        indices.setdefault(r['image'],{})[file]=r['sha256']
    assert len(indices)==13 and all(len(g)==100 for g in indices.values())
    manifest={}
    for n,g in sorted(indices.items()):
        arc=z/(n+'.zip')
        if mode=='pack' and not arc.exists():
            temp=arc.with_suffix('.tmp')
            with ZipFile(temp,'x',compression=ZIP_STORED) as fp:
                for file in sorted(g):
                    data=(d/file).read_bytes()
                    assert sha256(data).hexdigest()==g[file]
                    fp.writestr(ZipInfo(file),data)
            temp.rename(arc)
        with ZipFile(arc) as fp:
            assert sorted(fp.namelist())==sorted(g)
            for file,h in g.items():
                data=fp.read(file)
                assert sha256(data).hexdigest()==h
                if mode=='unpack' and not (d/file).exists():
                    tmp=d/(file+'.part')
                    with tmp.open('xb') as out:out.write(data)
                    tmp.rename(d/file)
                if (d/file).exists():assert data==(d/file).read_bytes()
        manifest[arc.name]=sha256(arc.read_bytes()).hexdigest()
    file=p/'压缩包摘要.json'
    if mode=='pack' and not file.exists():
        file.write_text(json.dumps(manifest,indent=2),encoding='utf8')
    assert manifest==json.loads(file.read_bytes())
    assert set(t.name for t in z.iterdir())==set(manifest)
    print('13 archives, 1,300 compressed traces, SHA-256 verified')
if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('pack','unpack','check')
    main(sys.argv[1])
