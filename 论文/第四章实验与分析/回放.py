"""Observe two fixed archive runs in each arm without changing optimizer source or RNG."""
from pathlib import Path
from hashlib import sha256
from importlib.metadata import version
import json
import platform
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
sys.path.insert(0,str(REPO))
from plan_b.ablation_experiment import _load_test_images, _run_single
from plan_b.enhanced_optimizer import EnhancedMSSAO, EMSSAO_NoValley
from plan_b.fitness import compute_histogram, compute_2d_histogram, make_kapur_fitness_2d


def observe(cls,k,hist,joint):
    events, rounds = [], []
    calls = 0
    scorer=make_kapur_fitness_2d(joint)
    def count(x):
        nonlocal calls
        calls+=1
        return scorer(x)
    opt=cls(count,k,np.zeros(k),np.full(k,255.0),pop_size=30,max_iter=300,seed=42,histogram_1d=hist)
    record=opt.escape_tracker.record
    refine=opt._local_refine
    def event(op,gain):
        ctx=sys._getframe(1).f_locals
        i=int(ctx["i"])
        score=float(ctx["new_fitness"][i])
        events.append(dict(t=ctx["t"],slot=i,action=["Levy","DE","Valley"][op],gain=float(gain),
                           prev_best=float(ctx["prev_best"]),score=score,improved_parent=int(gain>0),
                           beats_round_start=int(score<ctx["prev_best"])))
        record(op,gain)
    def round_end(x,fit):
        ctx=sys._getframe(1).f_locals
        start=float(ctx["prev_best"])
        pos,score=refine(x,fit)
        rounds.append(dict(t=ctx["t"],stagnation_in=ctx["stag_count"],escape_probability=ctx["p_escape"],
                           start=start,after_population=float(fit),after_local=float(score),
                           escapes=int((ctx["iter_actions"]>=0).sum()),fe=calls))
        return pos,score
    opt.escape_tracker.record=event
    opt._local_refine=round_end
    pos,final,trace=opt.optimize()
    assert len(rounds)==300 and sum(r["escapes"] for r in rounds)==len(events)
    assert calls==120+300*(30+4*k) and scorer(pos)==final
    np.testing.assert_array_equal(trace,[rounds[0]["start"]]+[r["after_local"] for r in rounds])
    # Determine whether a candidate attained the post-population best after ALL updates.
    for e in events:
        r=rounds[e["t"]-1]
        e["is_population_winner"]=int(e["beats_round_start"] and e["score"]==r["after_population"])
    return pos,final,trace,rounds,events,calls



images=_load_test_images()
rows=[]
for row in pd.read_csv(REPO/'对话记录/关键结果/研究二_案例回放.csv').itertuples():
    a=images[row.image]
    cls=EnhancedMSSAO if row.arm=='on' else EMSSAO_NoValley
    pos,val,trace,rs,events,n=observe(cls,row.k,compute_histogram(a),compute_2d_histogram(a))
    vs=[e for e in events if e['action']=='Valley']
    assert round(val,8)==round(row.archived,8) and n==row.fitness_calls and len(vs)==row.valley_events
    rows.append([row.image,row.k,row.arm,val,n,len(vs),sum(e['improved_parent'] for e in vs)])
pd.DataFrame(rows,columns=['image','k','arm','score','calls','valley','accepted']).to_csv(HERE/'回放.csv',index=False)
