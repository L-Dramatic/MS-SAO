from budget import *
from budget import _load_test_images
import pandas as pd
import ast
import re
import fitz
from docx import Document
os.chdir(here)
for name in ['跳跃','排序','等轮细化']:
    pairs=pd.read_csv(name+'逐次.csv')
    s=pd.read_csv(name+'逐图.csv')
    tab=pd.read_csv(name+'分档.csv')
    assert len(pairs)==650 and len(s)==65 and len(tab)==5
    assert (s.wins+s.ties+s.losses==10).all() and (tab.wins+tab.ties+tab.losses==130).all()
    assert set(pairs.seed)==set(range(42,52))
    assert not pairs.duplicated(['image','k','seed']).any()
    assert set(np.sign(pairs.d))=={-1,0,1}
    for g in s.itertuples():
        r=pairs[(pairs.image==g.image)&(pairs.k==g.k)]
        assert abs((r.off-r.on).mean()-g.mean_delta)<1e-9
        for col in ('on','off'):
            assert abs(np.diff(np.percentile(r[col],[25,75]))[0]-getattr(g,col+'_iqr'))<1e-9
im=_load_test_images()['Satellite']
f=make_kapur_fitness_2d(compute_2d_histogram(im))
out=[]
for x in [(65,125,190),(65,65,190),(65.1,65.4,190),(40,200)]:
    for v in sorted(set(itertools.permutations(x))):
        assert f(x)==f(v)
        y=np.array([70,180])*.5+np.array(v)*.5 if len(v)==2 else None
        out.append([v,sorted(np.rint(v).astype(int).tolist()),f(v),'' if y is None else y.tolist(),'' if y is None else f(y)])
pd.DataFrame(out,columns=['x','decoded','fitness','next','next_score']).to_csv('排列.csv',index=False)
a=pd.read_csv('初筛追踪.csv')
for flag,g in a.groupby('sort'):
    assert len(g)==90 and sum(g['rank']>0)==30
    print(flag,g.query('rank>0').sort_values('rank').slot.tolist())
assert a.coefficients.iloc[60:90].tolist()==a.coefficients.iloc[150:].tolist()
for n in range(3):
    g=a[a.slot.between(n*30,n*30+29)]
    print((g.iloc[:30,3:6].values!=g.iloc[30:,3:6].values).sum(0))
d=Document(next(here.glob('*.docx')))
assert len(d.tables)==10 and len(d.inline_shapes)==8
pdf=fitz.open(next(here.glob('*.pdf')))
txt=''.join(p.get_text() for p in pdf)
assert all(x in txt for x in ['−0.764','−0.005957','0.997593','1.184601','−59.23230525','4.5.4','0.524021']) and chr(65533) not in txt
for i,t in enumerate(d.tables,1):
    assert '表 4-'+str(i) in txt
for line in Path('第四章.md').read_text(encoding='utf-8-sig').splitlines():
    if line.startswith('#'):assert line.split(' ',1)[1].replace('　',' ') in txt
print('PDF pages',len(pdf),'Body checked')

