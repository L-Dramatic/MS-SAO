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
    print('overlap',d.groupby([x,y]).size().max())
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


