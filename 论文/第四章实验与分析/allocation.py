"""Account for the partial last round using the log checkpoint position."""
from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parent/'正式'
t=pd.read_csv(p/'检查点.csv')
g=[]
for (e,k,on),rows in t.groupby(['FE','k','on']):
    fields=['completed','phase','index']
    assert len(rows)==130 and len(rows[fields].drop_duplicates())==1
    done,phase,i=rows.iloc[0][fields]
    partial=int(phase=='refine' or (phase=='group' and i<30) or on==1)
    if on and phase=='refine' and i==4*k:partial=0
    group=30*done+(min(i,30) if phase=='group' else 30)*partial
    local=4*k*done*on+(i if phase=='refine' else 0)*partial
    assert 120+group+local==e
    g.append(dict(FE=e,k=k,on=on,startup=120,rounds=done,phase=phase,index=i,group=group,local=local,local_share=local/e))
pd.DataFrame(g).to_csv(p/'预算分配.csv',index=False)
r=pd.read_csv(p/'逐对.csv')
a=r.pivot(index=['k','image','seed'],columns='FE',values='result')
assert len(a)==650 and a.notna().all().all()
pd.crosstab([a.index.get_level_values(0),a[5000]],a[15000]).rename_axis(['K','FE5000']).rename_axis('FE15000',axis=1).to_csv(p/'方向变化.csv')
print(pd.DataFrame(g).to_string(index=False))
