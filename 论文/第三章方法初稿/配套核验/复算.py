from pathlib import Path
import sys, hashlib, json
import numpy as np, scipy
from PIL import Image
from scipy.ndimage import gaussian_filter1d
here=Path(__file__).resolve().parent
root=here.parents[2]
sys.path.insert(0,str(root))
from plan_b.enhanced_optimizer import EnhancedMSSAO,detect_histogram_features
from plan_b.fitness import compute_histogram,compute_2d_histogram,make_kapur_fitness_2d
image=np.array(Image.open(root/'plan_b/test_images/Satellite.png').convert('L'))
sha=hashlib.sha256(image.tobytes()).hexdigest()
assert sha==json.loads((root/'论文/研究一/数据/protocol.json').read_text(encoding='utf-8-sig'))['pixels']['Satellite']
h=compute_histogram(image); smooth=gaussian_filter1d(h,5)
peaks=[i for i in range(3,253) if smooth[i]>max(smooth[i-1],smooth[i+1],.005*smooth.max())]
mid=[(a+b)//2 for a,b in zip(peaks,peaks[1:])]
pos,val=detect_histogram_features(h)
assert list(pos)==[12,54,60,121,143,165,171,202,212]
f=make_kapur_fitness_2d(compute_2d_histogram(image))
calls=[]
def score(x):
    v=f(x);calls.append((x.copy(),v));return v
data=dict(image_sha256=sha,numpy=np.__version__,scipy=scipy.__version__,peaks=peaks,valleys=val.tolist(),midpoints=mid)
class Stop(Exception):pass
class Trace(EnhancedMSSAO):
    def _local_refine(self,x,x_fit):
        n=len(calls)
        data.update(first_guided=calls[0][0].tolist(),first_guided_score=calls[0][1],entry=x.tolist(),entry_score=x_fit)
        keep=x.copy();cost=x_fit
        final,final_f=super()._local_refine(x,x_fit)
        path=[]
        for i,(trial,y) in enumerate(calls[n:]):
            j=i//4;delta=(-2,-1,1,2)[i%4]
            expected=keep.copy();expected[j]+=delta
            assert np.array_equal(self._repair(expected),trial)
            old=keep.copy();old_f=cost
            if y<cost:keep=trial;cost=y
            path.append(dict(j=j+1,delta=delta,before=old.tolist(),before_f=old_f,trial=trial.tolist(),f=y,accept=bool(y<old_f),after=keep.tolist()))
        assert len(calls)==170 and n==150 and np.array_equal(final,keep) and cost==final_f
        assert [round(t['f'],6) for t in path[:4]]==[-37.442100,-37.483232,-37.442100,-37.378255]
        assert np.rint(calls[0][0]).tolist()==[12,121,139,170,209]
        data.update(trace=path,before_calls=n,first_round_end_calls=len(calls),full_FE_formula=4*30+300*(30+4*5))
        raise Stop
try:Trace(score,5,0,255,pop_size=30,max_iter=300,seed=42,histogram_1d=h).optimize()
except Stop:pass
assert data['full_FE_formula']==15120
b=np.array([70,180])
data['permutations']=[np.sort(b+.5*(np.asarray(x)-b)).tolist() for x in [(40,200),(200,40)]]
assert data['permutations']==[[55,190],[110,135]]
(here/'复算记录.json').write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf8')
print({k:v for k,v in data.items() if k!='trace'})
