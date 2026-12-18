from budget import _load_test_images
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.colors import SymLogNorm
from PIL import Image
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'axes.unicode_minus':False,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
img=Path('图')
img.mkdir(exist_ok=True)
def save(fig,i):
    fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(img/f'{i}.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)
ims=_load_test_images()
fig,ax=plt.subplots(2,3,figsize=(9,3.45),gridspec_kw={'height_ratios':[1.6,1]})
for j,name in enumerate(['Satellite','Chelsea','Baboon']):
    a=ims[name]
    ax[0,j].imshow(a,cmap='gray',vmin=0,vmax=255)
    ax[0,j].set_title(name);ax[0,j].axis('off')
    ax[1,j].plot(np.bincount(a.ravel(),minlength=256)/a.size,color='#14546a',lw=1)
    ax[1,j].set(xlim=(0,255),xticks=[0,64,128,192,255])
ax[1,0].set_ylabel('像素频率')
save(fig,1)
d=pd.read_csv('对RIME.csv').pivot(index='Image',columns='K',values='delta').T
fig,ax=plt.subplots(figsize=(9.6,3.3))
ax.imshow(d,cmap='RdBu',norm=SymLogNorm(.01,vmin=-1,vmax=1),aspect='auto')
ax.set(yticks=range(5),yticklabels=d.index,ylabel='阈值数 K')
ax.set_xticks(range(13),d.columns,rotation=35,ha='right')
for (i,j),v in np.ndenumerate(d.values):
    ax.text(j,i,('+' if v>0 else '−' if v<0 else '0') if abs(v)<.001 else f'{v:+.3f}',color='white' if abs(v)>.065 else 'black',ha='center',va='center',fontsize=8.5)
save(fig,2)
for i,file in [(3,'../五章稿/图/前期分割示例.png'),(4,'../研究一/图/03_配对.png')]:
    if Path(file).exists(): Image.open(file).save(img/f'{i}.png')
for i,fn in [(5,'../研究一/数据/逐图结果.csv'),(7,'排序逐图.csv')]:
    d=pd.read_csv(fn)
    x,y=('delta_median','delta_best') if i==5 else ('mean_delta','tight')
    fig,axes=plt.subplots(1,2,figsize=(9.4,3.65),gridspec_kw={'width_ratios':[1.4,1]})
    for a in axes:
        a.axhline(0,c='.4',lw=.8);a.axvline(0,c='.4',lw=.8)
        for (k,g),mark,color in zip(d.groupby('k'),'os^DX',['#235a80','#9c492a','#477643','#774c87','#c58a15']):
            a.scatter(g[x],g[y],s=33,marker=mark,alpha=.8,c=color,label=str(k),edgecolor='white',linewidth=.4)
        a.set_xlabel('中位负熵改善量' if i==5 else '平均终值改善量')
    axes[0].set_ylabel('最低负熵改善量' if i==5 else '四分位距缩小量')
    axes[0].set_title('全部 65 个场景')
    axes[0].legend(ncol=5,loc='upper center',bbox_to_anchor=(.91,-.25),fontsize=9,title='阈值数 K')
    axes[1].set(xlim=(-.1,.1),ylim=(-.1,.1),title='原点附近放大')
    if i==7:
        axes[0].set_title('左上 6 例　右上 41 例　坐标轴上 3 例',fontsize=11)
    print('overlap' ,d.groupby([x,y]).size().max())
    save(fig,i)
for i,file,names in [(6,'跳跃逐次.csv',['Chelsea','BrainMRI','Astronaut']),(8,'排序逐次.csv',['Chelsea','Baboon'])]:
    d=pd.read_csv(file)
    fig,axes=plt.subplots(1,len(names),figsize=(9.6,3.0))
    for a,n in zip(axes,names):
        g=d[(d.image==n)&(d.k==25)]
        a.axhline(0,c='.3',lw=.8)
        a.bar(g.seed,g.d,color=np.where(g.d>=0,'#175d74','#ae512f'))
        a.set(xticks=range(42,52),xlabel='随机种子',title=n)
        a.tick_params(labelsize=9)
    axes[0].set_ylabel('关闭减开启的负熵差')
    save(fig,i)



# FE curves use the exact prefix including the labelled call.
from matplotlib.ticker import FuncFormatter,FixedLocator
curves=pd.read_csv('正式/前缀曲线.csv')
fig,axes=plt.subplots(1,2,figsize=(10.2,3.95))
for a,k,yticks in zip(axes,[5,25],[[.001,.003,.01,.03,.1,.3,1],[1.5,2,3,5,10,15]]):
    for flag,style,color,label in [(0,'-','#253f59','关闭细化'),(1,'--','#ad4a1d','开启细化')]:
        v=curves[(curves.k==k)&(curves.on==flag)]
        a.plot(v.FE,v.gap,style,lw=2,c=color,label=label)
        q=v[v.FE.isin([5000,15000])]
        a.scatter(q.FE,q.gap,c=color,s=26,zorder=5,marker='o' if flag==0 else 's')
    a.set_yscale('log')
    a.set(xlim=(-100,15500),xticks=[0,2500,5000,7500,10000,12500,15000],title=f'K = {k}',xlabel='累计评价次数')
    a.yaxis.set_major_locator(FixedLocator(yticks))
    a.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'))
    a.yaxis.set_minor_locator(FixedLocator([]))
    a.tick_params(labelsize=9)
    a.grid(axis='y',lw=.55,alpha=.4)
    a.axvline(5000,lw=.8,c='.6',zorder=0)
    a.legend(frameon=False,fontsize=10)
axes[0].set_ylabel('平均最优差距（对数刻度）')
save(fig,9)
q=pd.read_csv('正式/逐对.csv').query('k==25 and FE==15000')
fig,a=plt.subplots(figsize=(9.5,5.15))
a.axvline(0,c='0.25',lw=1)
for i,(n,r) in enumerate(q.groupby('image')):
    a.axhline(i,lw=.55,c='.87',zorder=0)
    a.scatter(r.d,i+(r.seed-46.5)*.044,s=31,marker='o',edgecolor='#235978',facecolors='none',lw=1.15,label='单次配对' if i==0 else None)
    a.scatter(r.d.mean(),i,s=44,c='#ae4418',marker='D',label='十对均值' if i==0 else None,zorder=5)
a.set(yticks=range(13),yticklabels=sorted(q.image.unique()),ylim=(12.7,-.8),xlim=(-5,3),xlabel='配对收益（关闭组差距减开启组差距）')
a.spines['left'].set_visible(False)
a.tick_params(axis='y',length=0)
a.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=2,frameon=False)
save(fig,10)
