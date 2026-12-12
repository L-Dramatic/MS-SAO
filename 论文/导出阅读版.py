"""python 导出阅读版.py 输入.md 输出.pdf；Windows 中文阅读版，无需联网。"""
import argparse
import io
import re
import tempfile
from pathlib import Path
from html import escape
from urllib.parse import quote
from PIL import Image as PillowImage
import matplotlib
from matplotlib.mathtext import math_to_image
from matplotlib.font_manager import FontProperties
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Paragraph, SimpleDocTemplate, Table, TableStyle, Image,
                                KeepTogether, Spacer, Flowable, CondPageBreak)
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.graphics import renderPDF
from svglib.svglib import svg2rlg

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('markdown',type=Path)
ap.add_argument('pdf',type=Path)
args=ap.parse_args()
source=args.markdown.resolve()
for name,file in [('Song','simsun.ttc'),('Hei','simhei.ttf'),('Latin','times.ttf')]:
    pdfmetrics.registerFont(TTFont(name,'C:/Windows/Fonts/'+file))
pdfmetrics.registerFontFamily('Song',normal='Song',bold='Hei',italic='Song',boldItalic='Hei')
matplotlib.rcParams['mathtext.fontset']='stix'
cache=tempfile.TemporaryDirectory()
equations={}
def canonical(tex):
    tex=re.sub(r'\\(mathbf|mathcal|tilde)\s+([a-zA-Z])',r'\\\1{\2}',tex)
    return (re.sub(r'\\(ge|le)(?![a-zA-Z])',r'\\\1q ',tex)
            .replace(r'\boldsymbol\varepsilon',r'\boldsymbol{\varepsilon}')
            .replace(r'\lvert','|').replace(r'\rvert','|'))

def inline(tex,size):
    key=tex,size
    if key not in equations:
        path=Path(cache.name)/f'e{len(equations)}.png'
        depth=math_to_image('$'+canonical(tex)+'$',path,prop=FontProperties(size=size),
                            dpi=360,format='png')
        with PillowImage.open(path) as im: width,height=im.size
        equations[key]=f'<img src="{path}" width="{width/5}" height="{height/5}" valign="{-depth}"/>'
    return equations[key]

def rich(line,size):
    line=re.sub(r'\[([^\]]+)\]\((https://[^ )]+)\)',lambda m:'<link href="'+quote(m[2],safe=':/().-')+'" color="#304e5d">'+m[1]+'</link>',line)
    tokens=re.split(r'(\$[^$\n]+\$|\*\*|\*|<link [^>]+>|</link>)',line)
    bold=ital=False
    out=[]
    for token in tokens:
        if token=='**':
            out.append('</b>' if bold else '<b>');bold=not bold
        elif token=='*':
            out.append('</font>' if ital else '<font name="Times-Italic">');ital=not ital
        elif token.startswith('$'):out.append(inline(token[1:-1],size))
        elif token.startswith(('<link ','</link>')):out.append(token)
        else:out.append(escape(token).replace('−','<font name="Latin">−</font>'))
    return ''.join(out)

width=A4[0]-100
def para(txt,size=11,lead=17.5,font='Song',indent=0,after=5,keep=False,align=0):
    result=Paragraph(rich(txt,size),ParagraphStyle('body',fontName=font,fontSize=size,leading=lead,
                     alignment=align,wordWrap='CJK',firstLineIndent=indent,spaceAfter=after,
                     keepWithNext=keep,textColor=colors.HexColor('#192128')))
    # Unicode object replacement character lets the CJK line breaker measure inline equations.
    for frag in result.frags:
        if hasattr(frag,"cbDefn") and not frag.text: frag.text="\ufffc"
    return result

class Formula(Flowable):
    def __init__(self,tex,tag):
        super().__init__()
        stream=io.BytesIO()
        math_to_image('$'+canonical(tex)+'$',stream,prop=FontProperties(size=13),format='svg')
        stream.seek(0)
        self.diagram=svg2rlg(stream)
        self.tag=tag
        self.width=width;self.height=self.diagram.height+13
    def draw(self):
        d=self.diagram
        renderPDF.draw(d,self.canv,(width-d.width)/2,7)
        self.canv.setFont('Latin',11)
        self.canv.drawRightString(width-8,self.height*.4,'('+self.tag+')')

def table(block):
    rows=[[v.strip() for v in row.strip('|').split('|')] for row in [block[0]]+block[2:]]
    n=len(rows[0])
    assert all(len(row)==n for row in rows)
    proportions={2:[.19,.81],3:[.16,.42,.42],5:[.22,.2,.2,.19,.19],6:[.16,.18,.14,.14,.19,.19],7:[.065,.145,.13,.14,.13,.18,.21]}
    parts=proportions.get(n,[1/n]*n)
    size=9.5 if n<6 else 9
    data=[[para(v,size,size*1.42,'Hei' if j==0 else 'Song',after=0,align=0 if n==2 else 1) for v in row] for j,row in enumerate(rows)]
    t=Table(data,colWidths=[width*i for i in parts],repeatRows=1,hAlign='CENTER')
    t.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),4),
        ('BOTTOMPADDING',(0,0),(-1,-1),4),('LEFTPADDING',(0,0),(-1,-1),3),('RIGHTPADDING',(0,0),(-1,-1),3),
        ('LINEABOVE',(0,0),(-1,0),.9,colors.black),('LINEBELOW',(0,0),(-1,0),.5,colors.grey),
        ('LINEBELOW',(0,-1),(-1,-1),.9,colors.black),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#edf1f2'))]))
    return t

lines=source.read_text(encoding='utf8').splitlines()
title=lines[0].lstrip('# ')
story=[]
i=0
while i<len(lines):
    s=lines[i].strip();i+=1
    if not s:continue
    if s.startswith('#'):
        if s.endswith('实验结果与分析'): story.append(CondPageBreak(170))
        n=len(s.split(' ')[0]);pt={1:18,2:14,3:12,4:11}[n]
        story.append(para(s[n+1:],pt,pt*1.45,'Hei',after=7,keep=True))
    elif s.startswith('!['):
        img=source.parent/re.search(r'\(([^)]+)\)$',s)[1]
        with PillowImage.open(img) as im: a,b=im.size
        w=min(width,235*a/b) if a/b<1.7 else width
        while i<len(lines) and not lines[i].strip():i+=1
        assert lines[i].startswith('**图')
        story.append(KeepTogether([Image(str(img),width=w,height=w*b/a),para(lines[i],9.5,14,after=8)]))
        i+=1
    elif s.startswith('**表'):
        while not lines[i].strip():i+=1
        block=[]
        while i<len(lines) and lines[i].startswith('|'):block.append(lines[i]);i+=1
        story.extend([KeepTogether([para(s,10.5,15,after=4),table(block)]),Spacer(1,6)])
    elif s=='$$':
        parts=[]
        while lines[i].strip()!='$$':parts.append(lines[i].strip());i+=1
        i+=1
        tag=re.fullmatch(r'\\tag\{([^}]+)\}',parts.pop())[1]
        story.append(Formula(' '.join(parts),tag))
    else:
        isref=bool(re.match(r'\[\d+\]',s))
        story.append(para(s,10 if isref else 11,15 if isref else 17.5,
                          indent=0 if isref or s.startswith('**') or re.match(r'\d+\.',s) else 22,
                          keep=s.startswith('**算法')))
def furniture(c,doc):
    c.saveState();c.setFont('Song',9);c.setFillColor(colors.HexColor('#5b646a'))
    c.drawString(50,A4[1]-32,'E-MSSAO  ·  本科毕业论文')
    c.line(50,A4[1]-39,A4[0]-50,A4[1]-39)
    c.setFont('Latin',10);c.drawCentredString(A4[0]/2,25,str(doc.page));c.restoreState()
doc=SimpleDocTemplate(str(args.pdf),pagesize=A4,leftMargin=44,rightMargin=44,
                      topMargin=48,bottomMargin=38,title=title,author='李星烁')
doc.build(story,onFirstPage=furniture,onLaterPages=furniture)
cache.cleanup()
