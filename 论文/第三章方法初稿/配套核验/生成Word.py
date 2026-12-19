from pathlib import Path
from xml.sax.saxutils import escape
from lxml import etree as E
import re, json
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH as A
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.shared import Cm,Pt,RGBColor
p=Path(__file__).resolve().parent
d=Document()
d.core_properties.title='第三章　面向灰度多阈值分割的 E-MSSAO 方法'
d.core_properties.author='李星烁'
s=d.sections[0];s.page_height=Cm(29.7);s.page_width=Cm(21);s.left_margin=Cm(2.65);s.right_margin=Cm(2.65);s.top_margin=Cm(2.35);s.bottom_margin=Cm(2.2);s.header_distance=Cm(1.0);s.footer_distance=Cm(1.05)
def style(name,east,size,bold=False):
    v=d.styles[name];v.font.name='Times New Roman';v.font.size=Pt(size);v.font.bold=bold;v.font.italic=False;v.font.color.rgb=RGBColor(0,0,0)
    v.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),east)
    return v.paragraph_format
f=style('Normal','宋体',12);f.line_spacing=1.45;f.first_line_indent=Pt(24);f.space_after=Pt(5);f.alignment=A.JUSTIFY
for n,sz in [('Title',18),('Heading 1',15),('Heading 2',12)]:
    f=style(n,'黑体',sz,True);f.space_before=Pt(9);f.space_after=Pt(6);f.first_line_indent=Pt(0);f.keep_with_next=True
    fonts=d.styles[n].element.rPr.rFonts
    for key in list(fonts.attrib):
        if key.lower().endswith('theme'): del fonts.attrib[key]
    for field in ('ascii', 'hAnsi', 'eastAsia', 'cs'):
        fonts.set(qn('w:'+field),'黑体')
    border=d.styles[n].element.find('.//'+qn('w:pBdr'))
    if border is not None:border.getparent().remove(border)
f=style('Caption','宋体',10);f.first_line_indent=Pt(0);f.space_before=Pt(3);f.space_after=Pt(6);f.alignment=A.CENTER
def plain(pp,align=A.LEFT):
    f=pp.paragraph_format;f.first_line_indent=Pt(0);f.alignment=align;return pp
def keep(pp):pp.paragraph_format.keep_with_next=True;return pp
def text(pp,value):
    # Use real subscript runs for short expressions used repeatedly in prose.
    mapping={'Sₜ':('S','t'),'H₂D':('H','2D'),'Wₖ':('W','k'),'gᵢ':('g','i'),'σᵤ':('σ','U'),'xᵢ':('x','i'),'xᵣ':('x','r'),'N₁':('N','1'),'z₀':('z','0'),'dₜ':('d','t'),'p₁':('p','1'),'pₘ':('p','m'),'C₀':('C','0'),'xⱼ':('x','j'),'rⱼ':('r','j'),'qⱼ':('q','j'),'F₍ⱼ₎':('F','(j)'),'nₖ':('n','k'),'cₖ':('c','k'),'πᵥ':('π','v'),'Jᵥ':('J','v'),'eⱼ':('e','j'),'wⱼ':('w','j'),'nᵍ':('n','g')}
    for t in re.split('('+'|'.join(map(re.escape,mapping))+')',value):
        if not t:continue
        if t in mapping:
            a,b=mapping[t];pp.add_run(a);pp.add_run(b).font.subscript=True
        else:pp.add_run(t)
trans=E.XSLT(E.parse('C:/Program Files/Microsoft Office/root/Office16/MML2OMML.XSL'))
def node(tag,body):return '<'+tag+'>'+body+'</'+tag+'>'
def mi(t):return node('mi',escape(str(t)))
def mn(t):return node('mn',str(t))
def mo(t):return node('mo',escape(t))
def word(t):return node('mtext',escape(t))
def row(*s):return node('mrow',''.join(s))
def frac(a,b):return node('mfrac',row(a)+row(b))
def sub(a,b):return node('msub',row(a)+row(b))
def power(a,b):return node('msup',row(a)+row(b))
def par(a):return mo('(')+a+mo(')')
def vec(a):return '<mi mathvariant="bold">'+a+'</mi>'
def lin(t):
    # MathML tokenization of fixed equation fragments. Identifiers separated by spaces.
    tokens=re.findall(r'[A-Za-zΑ-Ωα-ω]+|\d+(?:\.\d+)?|[^\s]',t)
    return ''.join(mi(k) if k.isalpha() else mn(k) if k[0].isdigit() else mo(k) for k in tokens)
def mat(lines):
    return '<mtable columnalign="left">'+''.join(node('mtr',node('mtd',row(x))) for x in lines)+'</mtable>'
def cases(left,lines):return left+mo('=')+'<mfenced open="{" close="" separators="">'+mat(lines)+'</mfenced>'
def addmath(pp,m):
    x=E.fromstring(('<math xmlns="http://www.w3.org/1998/Math/MathML">'+row(m)+'</math>').encode())
    elem=trans(x).getroot()
    if E.QName(elem).localname=='oMathPara':elem=elem.find(qn('m:oMath'))
    pp._p.append(elem)
def ij(a,b):return sub(vec(a),mi(b))
xi=ij('x','i');xr=ij('x','r');zi=sub(mi('z'),mn(0));y=ij('y','i');z=vec('z');b=vec('b');dt=sub(mi('d'),mi('t'));e=sub(vec('e'),mi('j'))
PE=sub(mi('p'),mi('e'))+par(mi('s'))
Pi=sub(mi('π'),mi('v'));N1=sub(mi('N'),mn(1))+par(mi('t'));H=mi('H')
sig=sub(mi('σ'),mi('U'))
levy_scale=power(par(frac(mi('Γ')+par(lin('1+β'))+mi('sin')+par(frac(lin('π β'),mn(2))),mi('Γ')+par(frac(lin('1+β'),mn(2)))+mi('β')+power(mn(2),frac(lin('β−1'),mn(2))))),frac(mn(1),mi('β')))
form={
1:N1+lin('=max(1,⌊N(1−t/T)⌋)'),
2:cases(y,[xi+mo('+')+z+mo('⊙')+par(zi+par(xi+mo('−')+xr)),xi+mo('+')+z+mo('⊙')+par(b+mo('−')+mi('u')+xi)]),
3:cases(y,[b+mo('+')+mi('a')+dt+par(xi+mo('−')+b),xi+mo('+')+dt+z+mo('⊙')+par(b+mo('−')+xi)])+word('，　')+dt+mo('=')+mi('exp')+par(lin('−t/T')),
4:sub(mi('C'),mn(0))+mo('=')+mi('V')+mo('∪')+mo('{')+mo('⌊')+frac(sub(mi('p'),mi('j'))+mo('+')+sub(mi('p'),lin('j+1')),mn(2))+mo('⌋')+word('  |  ')+lin('1≤j<m')+mo('}'),
5:PE+mo('=')+mi('min')+par(mn('0.5')+mo(',')+mi('max')+par(mn(0)+mo(',')+frac(lin('s−H'),H)))+word('，　')+lin('H=max(10,⌊T/10⌋)'),
6:sig+mo('=')+levy_scale+word('，　')+lin('β=1.5'),
7:sub(mi('g'),mi('i'))+mo('=')+mi('max')+par(mn(0)+mo(',')+mi('F')+par(xi)+mo('−')+mi('F')+par(mi('R')+par(y)))+word('，　')+sub(mi('c'),mi('k'))+mo('=')+frac(sub(mo('∑'),row(mi('i')+mo('∈')+sub(mi('W'),mi('k'))))+sub(mi('g'),mi('i')),sub(mi('n'),mi('k')))+word('　')+par(sub(mi('n'),mi('k'))+lin('>0')),
8:lin('Pr')+par(word('跳跃')+mo('|')+word('探索个体，轮初状态'))+mo('=')+PE+Pi+word('，　')+mi('E')+mo('[')+sub(mi('J'),mi('v'))+mo('|')+word('轮初状态')+mo(']')+mo('=')+N1+PE+Pi,
9:mat([mi('R')+par(vec('x'))+mo('=')+mi('sort')+par(sub(mi('clip'),lin('[0,255]'))+par(vec('x'))),mi('D')+par(vec('x'))+mo('=')+sub(mi('clip'),lin('[0,255]'))+par(mi('sort')+par(mi('round')+par(vec('x'))))]),
10:vec('y')+mo('=')+mi('R')+par(vec('z')+mo('+')+mi('δ')+e)+word('，　')+cases(sub(vec('z'),word('新')),[vec('y')+word('，　')+lin('F(y)<F(z)'),vec('z')+word('，　')+lin('F(y)≥F(z)')]),
11:sub(mi('N'),word('FE'))+lin('=3N+N+T(N+4K)=4N+T(N+4K)')}
def eq(i):
    pp=plain(d.add_paragraph(),A.CENTER);pp.paragraph_format.line_spacing=1.13;pp.paragraph_format.keep_together=True
    addmath(pp,form[i]);pp.add_run('　（3-'+str(i)+'）')
def table(head,rows,widths,lab):
    cap=keep(d.add_paragraph(lab,'Caption'));cap.alignment=A.CENTER
    tb=d.add_table(rows=0,cols=len(head));tb.alignment=WD_TABLE_ALIGNMENT.CENTER;tb.autofit=False
    for col,w in zip(tb.columns,widths):col.width=Cm(w)
    for i,rr in enumerate([head,*rows]):
        rrw=tb.add_row();tv=rrw._tr.get_or_add_trPr();tv.append(OxmlElement('w:cantSplit'))
        if not i:tv.append(OxmlElement('w:tblHeader'))
        for j,(c,v,w) in enumerate(zip(rrw.cells,rr,widths)):
            c.width=Cm(w);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            pp=plain(c.paragraphs[0],A.LEFT if (len(head)==3 and j>0) else A.CENTER)
            ff=pp.paragraph_format;ff.space_before=Pt(3);ff.space_after=Pt(3);ff.line_spacing=1.2
            ff.keep_with_next=i<len(rows)
            if isinstance(v,tuple):addmath(pp,v[0])
            else:
                run=pp.add_run(str(v));run.bold=(i==0);run.font.size=Pt(10.5)
            edges=OxmlElement('w:tcBorders')
            for nm,cond in [('top',i==0),('bottom',i==0 or i==len(rows))]:
                if cond:
                    edge=OxmlElement('w:'+nm);edge.set(qn('w:val'),'single');edge.set(qn('w:sz'),'6');edge.set(qn('w:color'),'707070');edges.append(edge)
            c._tc.get_or_add_tcPr().append(edges)
def alg():
    title=keep(plain(d.add_paragraph()));title.add_run('算法 3-1　E-MSSAO 的种群更新与局部细化').bold=True
    lines=[
    (0,'输入　灰度图像、K、N、T 与随机种子。初始化随机数发生器。'),
    (0,'建立一维灰度频率、二维联合直方图及可用位置集合 C。'),
    (0,'按引导、Tent、准反向的顺序构造 3N 个候选并评分，按负熵升序保留前 N 个。'),
    (0,'重新评价入选者；保存最好状态 b、得分及收敛记录初项。'),
    (0,'置 s＝0，清空逃逸历史。'),
    (0,'对 t＝1,…,T：'),
    (1,'按得分重排个体；保存轮初最好值，计算探索人数、逃逸概率和算子概率。'),
    (1,'对每个个体 i，从轮初状态构造一个试探：'),
    (2,'若属于开发组，执行常规开发；'),
    (2,'否则若通过逃逸抽样，按本轮概率选择算子，执行并记下编号；'),
    (2,'否则执行常规探索。'),
    (1,'统一修复全部试探并评分。逐一与对应父个体比较：'),
    (2,'保存替换前得分差；严格改善才替换父个体及其得分。'),
    (2,'若试探来自逃逸，登记算子及非负改善量，失败也登记。'),
    (1,'找出当前最好个体的下标，若得分更低则更新全局最好记录。'),
    (1,'从 b 顺序细化；若严格改善，则更新 b、最好值及该下标的个体和得分。'),
    (1,'按细化后与轮初的最好值更新 s，向收敛记录追加本轮最好值。'),
    (0,'返回　最好浮点状态、最好负熵和收敛记录。')]
    for n,(ind,line) in enumerate(lines,1):
        pp=plain(d.add_paragraph());ff=pp.paragraph_format;ff.left_indent=Cm(.78+ind*.56);ff.first_line_indent=Cm(-.66);ff.line_spacing=1.1;ff.space_after=Pt(2);ff.keep_with_next=n<len(lines);ff.keep_together=True
        run=pp.add_run(f'{n:02d}   ');run.font.size=Pt(9);run.font.color.rgb=RGBColor(90,90,90)
        rr=pp.add_run(line);rr.font.size=Pt(10.5)
def visual(line):
    file,caption=line.split('|')
    pp=keep(plain(d.add_paragraph(),A.CENTER));pp.paragraph_format.space_after=Pt(0)
    pp.add_run().add_picture(str(p/(file+'.png')),width=Cm(15.5))
    pp=d.add_paragraph(caption,'Caption');pp.paragraph_format.keep_with_next=False
ref=[
'Li X. E-MSSAO: Enhanced Multi-Strategy Snow Ablation Optimizer for Multi-Level Threshold Image Segmentation Using 2D Kapur Entropy. Advanced Intelligent Computing Technology and Applications. LNCS 16647. Springer, 2027: 528–539. DOI: 10.1007/978-981-92-3397-7_44.',
'Deng L, Liu S. Snow ablation optimizer: A novel metaheuristic technique for numerical optimization and engineering design. Expert Systems with Applications, 2023, 225: 120069. DOI: 10.1016/j.eswa.2023.120069.',
'Rahnamayan S, Tizhoosh H R, Salama M M A. Quasi-oppositional differential evolution. 2007 IEEE Congress on Evolutionary Computation, 2007: 2229–2236. DOI: 10.1109/CEC.2007.4424748.',
'Hammouche K, Diaf M, Siarry P. A multilevel automatic thresholding method based on a genetic algorithm for a fast image segmentation. Computer Vision and Image Understanding, 2008, 109(2): 163–175. DOI: 10.1016/j.cviu.2007.09.001.',
'Fialho Á, Da Costa L, Schoenauer M, Sebag M. Extreme value based adaptive operator selection. Parallel Problem Solving from Nature – PPSN X. LNCS 5199. Springer, 2008: 175–184. DOI: 10.1007/978-3-540-87700-4_18.']
header=plain(s.header.paragraphs[0],A.RIGHT);header.add_run('李星烁　本科毕业论文').font.size=Pt(9)
foot=plain(s.footer.paragraphs[0],A.CENTER);field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');foot._p.append(field)
plain(d.add_paragraph(d.core_properties.title,'Title'),A.CENTER)
def write_part(fn):
    for l in (p/fn).read_text(encoding='utf-8-sig').splitlines():
        if not l.strip():continue
        if l.startswith('# '):d.add_heading(l[2:],level=1)
        elif l.startswith('## '):d.add_heading(l[3:],level=2)
        elif l.startswith('EQ '):eq(int(l[3:]))
        elif l.startswith('FIG '):visual(l[4:])
        elif l=='ALGORITHM':alg()
        elif l=='TABLE1':table(['图像','检出数','K','实际检出','固定后备','均匀补足'],[['Satellite',9,5,5,0,0],['HubbleDF',1,5,1,0,4],['Chelsea',0,20,0,15,5]],[3.7,2.1,1.6,2.7,2.7,2.7],'表 3-1　一个引导向量在添加扰动前的坐标来源（个）')
        elif l=='TABLE2':
            step=lin('ℓ')+mo('=')+frac(mi('U'),power(row(mo('|')+mi('V')+mo('|')),frac(mn(1),mi('β'))))
            table(['逃逸算子','修复前的试探','随机量与约束'],[
            ['Lévy 飞行',(xi+mo('+')+mn('0.01')+vec('ℓ')+mo('⊙')+par(b+mo('−')+xi),),(mat([step,mi('U')+mo('∼')+mi('N')+par(mn(0)+mo(',')+power(sig,mn(2))),mi('V')+mo('∼')+lin('N(0,1)')]),)],
            ['差分变异',(xi+mo('+')+mi('λ')+par(b+mo('−')+xi)+mo('+')+mi('λ')+par(sub(vec('x'),sub(mi('r'),mn(1)))+mo('−')+sub(vec('x'),sub(mi('r'),mn(2)))),),'λ＝0.5＋0.3u，u 在 [0,1) 上均匀抽取。'],
            ['谷点跳跃','被抽中坐标取 c＋ε；保留其余坐标。','各目标 c 独立取自 C，ε～N(0,2²)。']],[2.35,7.65,5.6],'表 3-2　一次逃逸试探可采用的三种更新')
        elif l=='TABLE3':
            trace=json.loads((p/'复算记录.json').read_text(encoding='utf8'))['trace'][:4]
            table(['偏移','当前分界','试探分界','试探负熵','决定','保留分界'],[[f"{a['delta']:+d}",round(a['before'][0]),round(a['trial'][0]),f"{a['f']:.6f}",'接受' if a['accept'] else '拒绝',round(a['after'][0])] for a in trace],[1.65,2.75,2.75,3.15,2.2,2.9],'表 3-3　第一轮中第一个坐标的四次顺序试探（显示值保留六位小数）')
        else:
            pp=d.add_paragraph();text(pp,l)
            if pp._p.getprevious() is not None and pp._p.getprevious().tag==qn("w:tbl"): pp.paragraph_format.space_before=Pt(6)
            if l.startswith(('第一，在候选总数','第二，允许谷点','第三，改变阈值','第四，固定目标')):pp.paragraph_format.keep_together=True
for fn in ['章首与3.1.txt','3.2.txt','3.3-3.4.txt','3.5-3.6.txt','3.7.txt']:write_part(fn)
d.add_heading('本章参考文献',2)
for i,t in enumerate(ref,1):
    pp=plain(d.add_paragraph());f=pp.paragraph_format;f.left_indent=Cm(.72);f.first_line_indent=Cm(-.72);f.line_spacing=1.14;f.keep_together=True;f.space_after=Pt(3)
    pp.add_run(f'[{i}] {t}').font.size=Pt(10.5)
    pp.paragraph_format.keep_with_next=i<len(ref)
d.save(p.parent/'第三章_E-MSSAO方法_正式初稿.docx')
