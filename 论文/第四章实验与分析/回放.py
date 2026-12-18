"""Observe archived trials without drawing additional random numbers."""
from pathlib import Path
import sys,hashlib,inspect
import pandas as pd
import numpy as np
here=Path(__file__).resolve().parent
repo=here.parents[1]
sys.path.insert(0,str(repo))
from plan_b.experiment import _load_test_images
from plan_b.enhanced_optimizer import EnhancedMSSAO,EMSSAO_NoValley
from plan_b.fitness import compute_histogram, compute_2d_histogram, make_kapur_fitness_2d,segment_image,compute_psnr,compute_ssim
from src.algorithms.rime import RIME
ims=_load_test_images()
for p in pd.read_csv(here/'像素.csv').itertuples():
    assert hashlib.sha256(ims[p.image].tobytes()).hexdigest()==p.sha256
def archive(path):
    return pd.read_csv(repo/path).set_index(['Image','K','Algorithm','Run'],verify_integrity=True)
base=archive('revision/results/merged_per_run.csv')
abl=archive('experiments/results/ablation_per_run_13img.csv')
def rime(name,k,seed):
    a=ims[name]
    f=make_kapur_fitness_2d(compute_2d_histogram(a))
    calls=0
    def count(x):
        nonlocal calls
        calls+=1
        return f(x)
    opt=RIME(count,k,0,255,pop_size=30,max_iter=500,seed=seed)
    lines,first=inspect.getsourcelines(RIME.optimize)
    line=next(first+i for i,s in enumerate(lines) if 'if self.rng.random() < fits_norm[i]' in s)
    orig=opt.rng
    class Watch:
        tested=triggered=0
        largest=-np.inf
        def random(self,*args):
            v=orig.random(*args)
            frame=sys._getframe(1)
            if frame.f_lineno==line:
                ctx=frame.f_locals
                limit=float(ctx['fits_norm'][ctx['i']])
                self.largest=max(self.largest,limit)
                self.tested+=1
                self.triggered+=int(v<limit)
            return v
    w=opt.rng=Watch()
    pos,val,_=opt.optimize()
    seg=segment_image(a,pos)
    ps,ss=compute_psnr(a,seg),compute_ssim(a,seg)
    arch=base.loc[name,k,'RIME',seed-41]
    assert w.tested==15000*k and w.triggered==0 and w.largest<=0 and calls==15030
    for v,t,d in zip([val,ps,ss],arch[['Fitness','PSNR','SSIM']],[8,4,6]):
        assert f'{v:.{d}f}'==f'{t:.{d}f}',(v,t)
    return dict(image=name,k=k,seed=seed,run=seed-41,calls=calls,score=val,psnr=ps,ssim=ss,archive=arch.Fitness,archive_psnr=arch.PSNR,archive_ssim=arch.SSIM,tests=w.tested,triggers=w.triggered,max_limit=w.largest)
def observe(name,k,seed,arm):
    a=ims[name]
    f=make_kapur_fitness_2d(compute_2d_histogram(a))
    key=dict(image=name,k=k,seed=seed,run=seed-41,arm=arm)
    events,rounds=[],[]
    calls=0
    def count(x):
        nonlocal calls
        calls+=1
        return f(x)
    cls=EnhancedMSSAO if arm=='on' else EMSSAO_NoValley
    opt=cls(count,k,0,255,pop_size=30,max_iter=300,seed=seed,histogram_1d=compute_histogram(a))
    record,refine=opt.escape_tracker.record,opt._local_refine
    def event(op,gain):
        c=sys._getframe(1).f_locals
        i=c['i']
        score=float(c['new_fitness'][i])
        parent=score+c['improvement'] if gain>0 else float(c['fitness'][i])
        assert (score<parent)==(gain>0)
        events.append(dict(**key,t=c['t'],slot=i,action=['Levy','DE','Valley'][op],gain=gain,parent=parent,score=score,accepted=int(gain>0),beats_start=int(score<c['prev_best'])))
        record(op,gain)
    def end(x,fit):
        c=sys._getframe(1).f_locals
        out,val=refine(x,fit)
        rounds.append(dict(**key,t=c['t'],start=c['prev_best'],after_population=fit,after_local=val,escapes=int((c['iter_actions']>=0).sum()),fe=calls))
        return out,val
    opt.escape_tracker.record=event
    opt._local_refine=end
    pos,val,path=opt.optimize()
    arch=abl.loc[name,k,'E-MSSAO' if arm=='on' else 'w/o Valley',seed-41].Fitness
    assert f'{val:.8f}'==f'{arch:.8f}' and calls==120+300*(30+4*k) and f(pos)==val
    assert sum(r['escapes'] for r in rounds)==len(events)
    np.testing.assert_array_equal(path,[rounds[0]['start']]+[r['after_local'] for r in rounds])
    for e in events:
        e.update(rounds[e['t']-1])
        e['winner']=int(e['beats_start'] and e['score']==e['after_population'])
    vs=[e for e in events if e['action']=='Valley']
    row=dict(**key,score=val,archive=arch,calls=calls,escapes=len(events),first=events[0]['t'],op=events[0]['action'],valley=len(vs),accepted=sum(e['accepted'] for e in vs),beats=sum(e['beats_start'] for e in vs),wins=','.join(str(e['t']) for e in vs if e['winner']))
    return row,events,rounds
def save(rows,path):
    df=pd.DataFrame(rows)
    df.to_csv(here/path,index=False)
    if len(rows)<10:print(df.to_string(index=False),flush=True)
save([rime(n,k,42) for n in ['Baboon','Satellite'] for k in [5,25]],'RIME回放.csv')
rows,events,rounds=[],[],[]
for n,k,s in [('Cameraman',10,42),('Astronaut',25,42),('Astronaut',25,47),('Chelsea',25,42)]:
    for arm in ['on','off']:
        row,ev,rs=observe(n,k,s,arm)
        rows.append(row)
        events.extend(ev)
        rounds.extend(rs)
save(rows,'回放.csv')
save(events,'逃逸事件.csv')
save(rounds,'逐轮回放.csv')
