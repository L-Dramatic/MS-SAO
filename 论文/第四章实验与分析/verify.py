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
name='第四章_实验设计与结果分析'
d=Document(here/(name+'.docx'))
pdf=fitz.open(here/(name+'.pdf'))
clean=lambda s:re.sub(r'\s+','',s)
txt=clean(''.join(''.join(p.get_text().splitlines()[2:]) for p in pdf))
assert len(d.tables)==14 and len(d.inline_shapes)==10
assert len(d.element.xpath("//*[local-name()='oMath']"))==4
assert all(x in txt for x in ['−0.764','−0.005957','0.997593','1.184601','+0.381236','4.5.4','0.524021','−0.311802','−0.379874','−3.049139','6.91×10','+6.382818']) and chr(65533) not in txt
md=Path('第四章.md').read_text(encoding='utf8')
for para in d.paragraphs:
    if para.style.name.startswith('Heading'):
        assert para.runs[0].font.name=='黑体'
    if para.text and not para.text.startswith('\t'):
        assert clean(para.text) in txt,para.text
for line in md.splitlines():
    if line.startswith('#'):assert clean(line.split(' ',1)[1]) in txt
tables=[block.splitlines() for block in md.split('\n\n') if block.startswith('|')]
assert len(tables)==14
for i,tab in enumerate(d.tables,1):
    data=[[c.text for c in r.cells] for r in tab.rows]
    assert data==[v.strip('|').split('|') for v in tables[i-1] if not v.startswith('|---')]
    text=clean(''.join(''.join(r) for r in data))
    matches=[j for j,p in enumerate(pdf,1) if text in clean(p.get_text())]
    assert len(matches)==1,(i,matches)
    assert '表4-'+str(i) in clean(pdf[matches[0]-1].get_text())
    print('Table',i,'page',matches[0])
for i in range(1,11):
    cap=next(p.text for p in d.paragraphs if p.text.startswith('图 4-'+str(i)+'　'))
    assert any(clean(cap) in clean(p.get_text()) and p.get_images() for p in pdf),cap
for j,p in enumerate(pdf,1):
    assert len(clean(p.get_text()))>120 and str(j) in p.get_text().splitlines()[:2][1].strip()
    assert not any(x in p.get_text() for x in ('Error!','错误!','未找到引用源','□'))
print('PDF pages',len(pdf),'checked all 14 tables and 10 captions')
m=pd.read_csv('RIME回放.csv')
assert len(m)==4 and m.tests.sum()==900000 and m.triggers.sum()==0
r=pd.read_csv('回放.csv')
ev=pd.read_csv('逃逸事件.csv')
assert len(r)==8 and len(ev)==r.escapes.sum() and len(pd.read_csv('逐轮回放.csv'))==2400
assert np.allclose(r.score,r.archive,atol=5e-9,rtol=0)
assert ev.query("action=='Valley' and winner==1").t.to_list()==[111,181]
assert (ev.accepted==(ev.score<ev.parent)).all()
a=pd.read_csv('排序逐图.csv')
assert len(a.query('mean_delta>0 and tight>0 and wins>=6'))==32
g=pd.read_csv('正式/逐对.csv').query('FE==15000 and k==25')
for value in [g.d.median(),g.d[g.d>0].mean(),-g.d[g.d<0].mean()]:assert f'{value:.6f}' in txt
assert len(pd.read_csv('正式/检查点.csv'))==2600
print('B replay counts, sorting intersections, loss magnitudes verified.')
