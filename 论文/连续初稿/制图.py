"""从正式候选、归档图像及历史消融表制作共同模型和研究二的图件。"""
from pathlib import Path
import io, sys, hashlib, json, zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager, patches, colors
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent/'图'
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT))
from plan_b.experiment import _load_test_images
from plan_b.fitness import compute_histogram,compute_2d_histogram,kapur_entropy_2d,segment_image
font=Path('C:/Windows/Fonts/msyh.ttc')
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
else: plt.rcParams['font.family']=['Noto Sans CJK SC','sans-serif']
plt.rcParams.update({'axes.unicode_minus':False,'font.size':10,'savefig.dpi':200})
blue='#235c77';rust='#a84f35'
with zipfile.ZipFile(ROOT/'论文/研究一/数据/正式候选.zip') as archive:
    with np.load(io.BytesIO(archive.read('Satellite_K05.npz')),allow_pickle=False) as d:
        i=0
        assert d['seeds'][i]==42 and d['arms'][0]=='guided'
        slot=np.lexsort((d['priorities'][i],d['scores'][i,0]))[0]
        v=d['vectors'][i,0,slot].copy()
        value=d['scores'][i,0,slot]
        expected=str(d['pixel_sha256'])
im=_load_test_images()['Satellite']
assert hashlib.sha256(im.tobytes()).hexdigest()==expected
t=np.rint(v).astype(int)
bounds=np.r_[0,t,256]
joint=compute_2d_histogram(im)
assert abs(kapur_entropy_2d(v,joint)-value)<1e-12
print('Satellite K5 seed42 guided slot',slot,'thresholds',t,'score',value)
rec=segment_image(im,v)
fig,axes=plt.subplots(2,2,figsize=(8,6.1),layout='constrained')
for ax,img,title in [(axes[0,0],im,'（a）原始灰度图'),(axes[1,1],rec,'（d）区间均值重建')]:
    ax.imshow(img,cmap='gray',vmin=0,vmax=255);ax.axis('off');ax.set_title(title)
ax=axes[0,1];ax.plot(compute_histogram(im),color=blue,lw=1.2)
for b in t: ax.axvline(b,color=rust,lw=1)
ax.set(xlim=(0,255),xlabel='像素灰度',ylabel='像素比例',title='（b）一维分布与五个切点')
ax=axes[1,0];ax.imshow(np.ma.masked_equal(joint.T,0),origin='lower',norm=colors.LogNorm(),cmap='Blues',extent=(0,256,0,256))
for a,b in zip(bounds,bounds[1:]):
    ax.add_patch(patches.Rectangle((a,a),b-a,b-a,fc='none',ec=rust,lw=1))
ax.set(xlabel='像素灰度',ylabel='邻域均值',title='（c）联合频率与评分对角块')
fig.savefig(OUT/'01_阈值分割.png',bbox_inches='tight');plt.close(fig)
# 图2使用审定的双栏图；可编辑矢量源和导出说明见图/图2源文件。
# 重建数据图时保留审定图，防止被旧的单线流程覆盖。
if not (OUT/'02_总体流程.png').is_file():
    raise FileNotFoundError("请按 README 从图2矢量源导出审定的 PNG")
a=pd.read_csv(ROOT/'experiments/results/ablation_per_run_13img.csv')
fig,axes=plt.subplots(1,3,figsize=(8.5,3.2),layout='constrained')
for ax,name in zip(axes,['Chelsea','BrainMRI','Astronaut']):
    q=a[(a.Image==name)&(a.K==25)].pivot(index='Run',columns='Algorithm',values='Fitness')
    vals=q[['w/o Valley','E-MSSAO']].to_numpy()
    ax.plot([0,1],vals.T,marker='o',ms=2,color='#8b9fab',lw=.8)
    ax.plot([0,1],np.median(vals,axis=0),marker='s',ms=4,color=rust,lw=2)
    ax.set(xticks=[0,1],xticklabels=['关闭','开启'],xlim=(-.2,1.2),title=name)
axes[0].set_ylabel('终值负熵（越低越好）')
fig.savefig(OUT/'03_终值配对.png',bbox_inches='tight')
