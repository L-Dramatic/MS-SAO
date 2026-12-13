from pathlib import Path
import sys,json
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from scipy.ndimage import gaussian_filter1d
p=Path(__file__).resolve().parent
r=p.parents[2]
mpl.rcParams.update({'font.family':'Microsoft YaHei','svg.fonttype':'none','axes.unicode_minus':False,'font.size':12})
def save(f,name):
    for ext in ['svg','png']:
        f.savefig(p/(name+'.'+ext),dpi=230,bbox_inches='tight',pad_inches=.06,facecolor='white')
    plt.close(f)
def canvas(w,h):
    f,ax=plt.subplots(figsize=(w,h));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off');return f,ax
def box(ax,x,y,w,h,label,fill='#f1f3f4',size=12):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.006,rounding_size=0.012',facecolor=fill,edgecolor='#475966',lw=1))
    ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=size,color='#182934',linespacing=1.3)
def arr(ax,a,b):
    ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',color='#374957',lw=1.25,shrinkA=0,shrinkB=0))
f,ax=canvas(10,5.3)
box(ax,.01,.79,.235,.14,'输入灰度图像\n及阈值数 K')
box(ax,.34,.84,.30,.12,'一维频率 → 灰度位置集合')
box(ax,.34,.64,.30,.12,'二维联合直方图 → 评分 F')
arr(ax,(.245,.89),(.34,.90));arr(ax,(.245,.82),(.34,.70))
box(ax,.72,.73,.265,.21,'三批候选合并\n初筛、重评〔F〕')
arr(ax,(.64,.90),(.72,.88));arr(ax,(.64,.70),(.72,.77))
box(ax,.72,.44,.265,.17,'轮初状态：分组\n由停滞和收益确定概率')
arr(ax,(.85,.73),(.85,.61))
box(ax,.345,.44,.295,.17,'探索／开发／逃逸\n跳跃时再次读取灰度位置')
arr(ax,(.72,.525),(.64,.525))
ax.plot([.50,.50,.675,.675,.56],[.84,.805,.805,.628,.628],color='#63737c',ls=':',lw=1.3)
arr(ax,(.56,.628),(.56,.61))
box(ax,.012,.44,.26,.17,'修复全部试探并评分〔F〕\n择优替换，登记逃逸收益')
arr(ax,(.345,.525),(.272,.525))
box(ax,.012,.15,.26,.16,'更新最好解\n顺序局部细化〔F〕')
arr(ax,(.14,.44),(.14,.31))
box(ax,.345,.15,.295,.16,'写回最好解\n按轮末最好值更新停滞计数')
arr(ax,(.272,.23),(.345,.23))
box(ax,.72,.12,.265,.14,'结束：返回阈值和得分\n按区间均值重建图像')
arr(ax,(.64,.19),(.72,.19))
ax.plot([.60,.60,.85],[.31,.36,.36],color='#374957',lw=1.2);arr(ax,(.85,.36),(.85,.44))
ax.text(.717,.373,'下一轮',ha='center',fontsize=10)
ax.text(.01,.02,'〔F〕表示调用同一二维负熵评分函数。虚线表示重复读取已提取的位置集合。',fontsize=10)
save(f,'图3-1_算法流程')
data=json.loads((p/'复算记录.json').read_text(encoding='utf8'))
im=np.array(Image.open(r/'plan_b/test_images/Satellite.png').convert('L'));hist=np.bincount(im.ravel(),minlength=256)/im.size;sm=gaussian_filter1d(hist,5)
f,(a,b)=plt.subplots(1,2,figsize=(10,3.4),gridspec_kw={'width_ratios':[1,2.3]});a.imshow(im,cmap='gray');a.axis('off');a.set_title('Satellite 灰度图像')
b.plot(hist,color='.75',lw=.9,label='原始频率');b.plot(sm,color='.15',label='平滑频率')
for label,key,m in [('检出谷点','valleys','v'),('峰间中点','midpoints','s')]:
    x=data[key];b.scatter(x,sm[x],marker=m,edgecolor='black',facecolor='white' if m=='s' else 'black',s=44,zorder=3,label=label)
for x,offset in [(94,(-14,13)),(121,(-3,17)),(148,(10,10))]:
    b.annotate(str(x),(x,sm[x]),xytext=offset,textcoords='offset points',fontsize=10,arrowprops=dict(arrowstyle='-',lw=.8))
b.set(xlim=(0,255),xlabel='灰度级',ylabel='像素频率',ylim=(0,max(hist)*1.18));b.legend(fontsize=9,ncol=2,loc='upper right');f.tight_layout()
save(f,'图3-2_候选位置')
f,ax=canvas(10,2.35)
for x,t in [(.095,'当前表示'),(.35,'当前整数分界'),(.615,'逐坐标更新'),(.885,'后继整数分界')]:ax.text(x,.90,t,ha='center',weight='bold')
for row,y in enumerate([.52,.19]):
    vals=[['(40, 200)','(40, 200)','(55, 190)','(55, 190)'],['(200, 40)','(40, 200)','(135, 110)','(110, 135)']][row]
    for x,v in zip([.01,.265,.53,.80],vals):box(ax,x,y,.173,.21,v,fill='white' if row else '#eaf0f2')
    for l,rgt in [(.183,.265),(.438,.53),(.703,.80)]:
        if l==.438:continue
        arr(ax,(l,y+.105),(rgt,y+.105))
ax.text(.49,.43,'同一参考与系数',ha='center',fontsize=10)
ax.text(.5,.02,'分别由各行的当前浮点表示生成试探；当前解码列仅作评分比较。',ha='center',fontsize=10)
save(f,'图3-3_排列演算')
