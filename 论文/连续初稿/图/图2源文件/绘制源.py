from pathlib import Path
from html import escape
p=Path(__file__).resolve().parent
d=['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1800 1000" width="1800" height="1000">
<title>研究一与研究二的实验设计及观测时点</title><desc>两项研究各自生成起点。左侧在初筛后停止，右侧沿用原始初始化运行三百轮，比较是否纳入谷点跳跃。</desc>
<defs>
<marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 Z" fill="#526d7b"/></marker>
</defs>
<rect width="1800" height="1000" fill="#fff"/>''']
navy='#163c56';teal='#08645f';orange='#9a3e17';ink='#162f41';grey='#526d7b'
def rect(x,y,w,h,f='white',c='#a9bec8',r=12,sw=2.4):
 d.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{f}" stroke="{c}" stroke-width="{sw}"/>')
def text(x,y,txt,size=30,col=ink,b=False,align='middle'):
 d.append(f'<text x="{x}" y="{y}" font-family="Noto Sans CJK SC,Microsoft YaHei,Source Han Sans SC,sans-serif" font-size="{size}" fill="{col}" font-weight="{700 if b else 400}" text-anchor="{align}">{escape(txt)}</text>')
def arr(s):d.append(f'<path d="{s}" fill="none" stroke="{grey}" stroke-width="3.5" stroke-linejoin="round" marker-end="url(#arr)"/>')
def row(cx,y,t,u,col=ink):
 text(cx,y,t,32,col,True);text(cx,y+44,u,29)
def area(x,w,c,title,sub):
 rect(x,8,w,982,'#f7fafb','#cedbe0',16,2)
 rect(x,8,w,94,c,c,14,1)
 text(x+30,68,title,39,'white',True,'start')
 text(x+w-28,65,sub,29,'white',False,'end')
area(8,737,teal,'研究一　初始种群质量','新增受控对照')
area(772,1020,navy,'研究二　终值与运行波动','前期消融重分析')
rect(40,139,673,122)
row(376,185,'两组共用同一批 60 个候选','30 个 Tent 向量及其 30 个准反向向量')
arr('M376 261 V291 H200 V327');arr('M376 291 H553 V327')
rect(40,332,320,133,'#e6f4ef','#65a497')
rect(393,332,320,133)
row(200,383,'引导组','加入 30 个引导候选',teal)
row(553,383,'均匀组','加入 30 个均匀候选')
arr('M200 465 V500 H376 V532');arr('M553 465 V500 H376 V532')
rect(40,537,673,126)
row(376,585,'两组分别从 90 个候选中选取 30 个','负熵越低越优，同分时共用随机优先号')
arr('M376 663 V708')
rect(40,714,673,131,'#e6f4ef','#65a497')
row(376,765,'在首次迭代前测量并停止','比较中位负熵、最低负熵和个体间距离',teal)
text(376,909,'引导位置取自谷点与相邻峰中点',30,teal,True)
text(376,956,'两项研究均在无检出时使用等距后备位置',28,grey)
rect(809,133,893,84)
text(1255,186,'均沿用原引导初始化，90 选 30 后重新评分',32,ink,True)
arr('M1255 217 V253')
rect(809,258,893,87)
text(1255,313,'排序并划分探索与开发个体，按停滞计数确定逃逸概率',29,ink,True)
arr('M994 345 V392');arr('M1438 345 V392')
rect(809,397,369,133)
text(993,447,'未进入逃逸分支',32,ink,True)
text(993,490,'常规探索或开发',30)
rect(1200,397,502,133,'#fff1e8','#c77d55')
text(1451,446,'逃逸时是否纳入谷点跳跃',32,orange,True)
text(1451,490,'两组均可选 Lévy 飞行和差分变异',28,ink)
arr('M994 530 V569');arr('M1451 530 V569')
rect(809,574,893,84)
text(1255,627,'限幅与排序后评分，择优替换并记录逃逸收益',30,ink,True)
arr('M1255 658 V696')
rect(809,701,893,87)
text(1255,755,'更新全局最优解，逐坐标细化，再更新停滞计数',30,ink,True)
arr('M1702 744 H1750 V300 H1707')
d.append('<g transform="translate(1760 526) rotate(-90)">')
rect(-91,-30,182,40,'#f7fafb','#f7fafb',1,0)
text(0,0,'未满 300 轮',26,grey,True)
d.append('</g>')
arr('M1255 788 V829')
rect(809,834,893,124,'#e8f1f8','#7395ad')
row(1255,881,'运行 300 轮后比较两组终值','统计平均改善量、严格获益次数及各组终值四分位距',navy)
d.append('</svg>')
(p/'图2_两项研究的实验设计.svg').write_text('\n'.join(d),encoding='utf8')
