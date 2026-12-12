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
fig,ax=plt.subplots(figsize=(8.5,6.0),layout='constrained')
ax.set(xlim=(0,10),ylim=(0,10));ax.axis('off')
def box(x,y,w,h,s,fill='#f0f4f5'):
    ax.add_patch(patches.FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.04',fc=fill,ec=blue))
    ax.text(x+w/2,y+h/2,s,ha='center',va='center',fontsize=9)
def arr(a,b):
    ax.annotate('',b,a,arrowprops=dict(arrowstyle='->',color=blue,lw=1.1))
box(.2,8.55,3.6,1,'一维直方图 → 位置集合\n谷点、峰间中点或等距后备')
box(5.5,8.55,3.9,1,'生成混合候选 → 负熵筛选\n保存初始种群与全局最好值')
arr((3.85,9.05),(5.45,9.05))
box(5.5,6.98,3.9,.87,'研究一观测点：初筛结束\n记录质量及阈值分散度','#f7ede7')
arr((7.45,8.52),(7.45,7.89))
box(.2,5.25,3.6,1,'按进度划分探索与开发个体\n探索：依停滞计数求逃逸概率')
box(5.5,5.25,3.9,1,'进入逃逸时自适应选择算子\nLévy、差分、谷点跳跃（研究二开关）','#f7ede7')
arr((5.48,7.24),(3.2,6.28));arr((3.86,5.76),(5.44,5.76))
box(.2,3.3,3.6,.94,'常规探索或开发更新\n形成试探向量')
box(5.5,3.3,3.9,.94,'限幅及状态排序 → 评分\n严格改善才替换；记录逃逸收益')
arr((2,5.21),(2,4.28));arr((3.85,3.76),(5.45,3.76));arr((7.45,5.22),(7.45,4.28))
box(5.5,1.63,3.9,.94,'更新全局最好 → 逐坐标细化\n更新停滞计数及收敛记录')
arr((7.45,3.27),(7.45,2.61))
box(.2,1.63,3.6,.94,'迭代未结束：回到种群更新\n达到轮数：输出阈值与终值')
arr((5.44,2.09),(3.86,2.09))
ax.plot([.25,.02,.02,.18],[2.06,2.06,5.65,5.65],lw=1,color=blue)
fig.savefig(OUT/'02_总体流程.png',bbox_inches='tight');plt.close(fig)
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
