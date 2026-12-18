from pathlib import Path
from docx import Document
from docx.shared import Pt,Cm
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
import re
src=Path('第四章.md').read_text(encoding='utf-8-sig').strip()
d=Document()
s=d.sections[0]
s.page_height=Cm(29.7);s.page_width=Cm(21);s.left_margin=s.right_margin=Cm(2.65);s.top_margin=Cm(2.35);s.bottom_margin=Cm(2.2)
s.header_distance=Cm(1);s.footer_distance=Cm(1.05)
d.core_properties.author='李星烁'
d.core_properties.title=src.splitlines()[0][2:]
def font(r,n,size,bold):
    r.font.name=n
    r.font.size=Pt(size)
    r.font.bold=bold
    r._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),n)
def paragraph(p,v,size=12,title=False,center=False):
    f=p.paragraph_format
    f.line_spacing=1.45 if size==12 and not title else 1.19
    f.space_after=Pt(5)
    f.space_before=Pt(7 if title else 0)
    f.keep_with_next=title
    f.widow_control=True
    f.first_line_indent=Pt(0 if title or size!=12 else 24)
    p.alignment=1 if center else 0 if title else 3
    r=p.add_run(v)
    font(r,'黑体' if title else 'Times New Roman',size,title)
    if not title:r._element.rPr.rFonts.set(qn('w:eastAsia'),'宋体')
    if title:
        from docx.shared import RGBColor
        r.font.color.rgb=RGBColor(0,0,0)
p=s.header.paragraphs[0];p.alignment=2;font(p.add_run('李星烁　本科毕业论文'),'宋体',9,False)
p=s.footer.paragraphs[0];p.alignment=1;field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');p._p.append(field)
widths=[[3.3,6.2,6.2],[3.1]+[2.1]*6,[1.4,5,4.4,4.9],[1.6,5,5,4.1],[2.65,2.7,1.8,1.8,3.25,3.5],[1,3,2.45,2.45,2.8,3.2],[3.6,1.6,2.1,2.1,2.1,4.2],[4,4,4,3.7],[1.1,2.6,2.1,2.1,2.35,2,3.45],[2.6,4.1,3.6,2.8,2.6]]
for block in src.split('\n\n'):
    t=block.strip()
    if not t:continue
    if t.startswith('#'):
        n=t.split()[0]
        p=d.add_paragraph(style='Heading '+str(len(n)-1) if len(n)>1 else 'Normal')
        paragraph(p,t[len(n)+1:],[18,15,12][len(n)-1],True,len(n)==1)
    elif t.startswith('**'):
        p=d.add_paragraph();paragraph(p,t.strip('*'),10.5,False,True);p.paragraph_format.keep_with_next=True
    elif t.startswith('!'):
        caption,file=t[2:-1].split('](')
        p=d.add_paragraph();p.alignment=1;p.paragraph_format.keep_with_next=True;p.paragraph_format.space_after=Pt(1)
        p.add_run().add_picture(file,width=Cm(14.5 if file.endswith("8.png") else 15.5))
        p=d.add_paragraph();paragraph(p,caption,10,False,True);p.paragraph_format.keep_together=True
    elif t.startswith('|'):
        rows=[x.strip('|').split('|') for x in t.splitlines() if not x.startswith('|---')]
        w=widths[len(d.tables)]
        tb=d.add_table(rows=0,cols=len(w));tb.autofit=False;tb.alignment=1
        for c,a in zip(tb.columns,w):c.width=Cm(a)
        for i,row in enumerate(rows):
            assert len(row)==len(w)
            tr=tb.add_row()
            if i==0:tr._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
            for a,c,v in zip(w,tr.cells,row):
                c.width=Cm(a);p=c.paragraphs[0];p.alignment=1;c.vertical_alignment=1
                f=p.paragraph_format;f.space_after=Pt(3);f.space_before=Pt(3);f.line_spacing=1.12;f.keep_with_next=i<len(rows)-1
                font(p.add_run(v),'宋体',9 if len(d.tables) in (5,9) else 10,i==0)
                borders=OxmlElement('w:tcBorders')
                for side in (['top','bottom'] if not i else ['bottom'] if i==len(rows)-1 else []):
                    a=OxmlElement('w:'+side);a.set(qn('w:val'),'single');a.set(qn('w:sz'),'6');borders.append(a)
                c._tc.get_or_add_tcPr().append(borders)
    else:
        p=d.add_paragraph()
        paragraph(p,t,10.5 if t.startswith('[') else 12)
        if t.startswith('['):
            p.paragraph_format.keep_together=True
            p.paragraph_format.keep_with_next=not t.startswith('[4]')
            p.paragraph_format.line_spacing=1.05
            p.paragraph_format.space_after=Pt(2)
d.save('第四章_4.1-4.5.docx')

