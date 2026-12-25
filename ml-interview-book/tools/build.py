"""Typeset the manuscript and assemble unchanged course-source appendices.

Run with the task's Python environment. No network or model calls occur here.
"""
from __future__ import annotations
import argparse, hashlib, html, json, re, shutil, subprocess, sys
from pathlib import Path
from urllib.parse import urlparse
from pypdf import PdfReader, PdfWriter
from pypdf.generic import ArrayObject, DictionaryObject, NameObject, Destination, Fit, TextStringObject, NumberObject
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak

# MIT's official approximation-theory deck contains long decimal tokens.
# This finite allowance also applies when rereading the merged source volume.
# All 53 original deck pages are raster-compared by verify.py.
NumberObject._LENGTH_LIMIT = max(NumberObject._LENGTH_LIMIT, 256)

BOOK=Path(__file__).resolve().parents[1]
REPO=BOOK.parent
WORK=REPO/'tmp/pdfs/ml-book/build'
OUT=REPO/'output/pdf/ml-interview-book'
sys.path.insert(0,str(REPO/'tools'))
import build_manual as common
common.MANUAL=BOOK
_base_escape=common.escape

def book_escape(value):
    # Preserve opening/closing quotation direction; the older shared renderer
    # normalizes both to a literal quote, which TeX prints as a closing quote.
    quotes={'“':r'\textquotedblleft{}','”':r'\textquotedblright{}',
            '‘':r'\textquoteleft{}','’':r'\textquoteright{}'}
    return ''.join(quotes[p] if p in quotes else _base_escape(p)
                   for p in re.split('([“”‘’])',value))

common.escape=book_escape

class Renderer(common.Latex):
    def __init__(self, files, page_map):
        super().__init__(files);self.page_map=page_map
    def text(self, value):
        return common.escape(value)
    def href(self,target,body,raw=''):
        if urlparse(target).scheme in ('http','https') and raw.strip()==target:
            return r'\url{'+target.replace('{','%7B').replace('}','%7D')+'}'
        if target.startswith('source:'):
            ident=target.split(':',1)[1]
            if ident not in self.page_map:raise ValueError(f'Unknown source {ident}')
            page=self.page_map[ident]
            return r'\href{ml-interview-sources.pdf\#'+ident+'}{'+body+r'}~(source p.~'+str(page)+')'
        if target.startswith('workbook:'):
            _, ident, page = target.split(':')
            if ident not in ('DSA', 'MSD', 'MLNOTES') or not page.isdigit():
                raise ValueError(target)
            return r'\href{ml-interview-revised.pdf\#'+ident+'-'+page+'}{'+body+'}'
        return super().href(target,body,raw)
    def table(self,tokens):
        """Real tables for any column count; widths follow content length."""
        rows=[];row=[];cell=[]
        for t in tokens:
            if t['type']=='tr_open':row=[]
            elif t['type'] in ('th_open','td_open'):cell=[]
            elif t['type']=='inline':cell.append(t)
            elif t['type'] in ('th_close','td_close'):row.append(cell)
            elif t['type']=='tr_close':rows.append(row)
        if not rows:return ''
        self.in_table=True
        rendered=[[self.inline(c[0]['children']) if c else '' for c in r] for r in rows]
        self.in_table=False
        n=len(rendered[0])
        lengths=[max(len((r[j][0]['content'] if j<len(r) and r[j] else '')) for r in rows) for j in range(n)]
        weights=[min(max(l,4),60)**0.7 for l in lengths]
        total=sum(weights)
        # Quantize once and preserve an exact unit sum. Independently rounding
        # four widths to three decimals could produce 1.001 linewidth and a
        # real margin overrun in the expanded competency matrix.
        units=[int(w/total*1_000_000) for w in weights]
        units[-1]+=1_000_000-sum(units)
        widths=[u/1_000_000 for u in units]
        size={True:r'\small',False:r'\footnotesize'}[n<=4] if n<=6 else r'\scriptsize'
        spec=''.join(r'>{\raggedright\arraybackslash}p{\dimexpr'+f'{w:.6f}'+r'\linewidth-2\tabcolsep\relax}' for w in widths)
        header=' & '.join(r'\textbf{'+c+'}' for c in rendered[0])+r' \\'
        body='\n'.join(' & '.join(r)+r' \\ \addlinespace[3pt]' for r in rendered[1:])
        return ('\n{'+size+r'\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.18}'+'\n'
                +r'\begin{longtable}{'+spec+'}\n'+r'\toprule '+header+r' \midrule\endfirsthead'+'\n'
                +r'\toprule '+header+r' \midrule\endhead'+'\n'+body+'\n'+r'\bottomrule\end{longtable}}'+'\n')

    def inline(self,tokens):
        out=[];stack=[];quote_open=False
        for token in tokens or []:
            typ=token['type'];value=token['content']
            if stack and typ in ('text','math_inline','code_inline'):stack[-1][2].append(value)
            if typ=='text':
                for part in re.split('(")',value):
                    if part=='"':
                        out.append(r'\textquotedblright{}' if quote_open else r'\textquotedblleft{}')
                        quote_open=not quote_open
                    else:out.append(self.text(part))
            elif typ=='math_inline':
                value=value.strip('`')
                out.append((r'\tmath{'+value+'}') if self.in_table else r'\('+value+r'\)')
            elif typ=='code_inline':
                value=common.escape(value)
                for character in ['.',r'\_','/','-']:
                    value=value.replace(character,character+r'\allowbreak{}')
                out.append(r'\texttt{'+value+'}')
            elif typ in ('softbreak','hardbreak'):out.append(' ')
            elif typ=='strong_open':out.append(r'\textbf{')
            elif typ=='em_open':out.append(r'\emph{')
            elif typ in ('strong_close','em_close'):out.append('}')
            elif typ=='link_open':stack.append((len(out),dict(token['attrs']).get('href',''),[]))
            elif typ=='link_close':
                start,target,raw=stack.pop();body=''.join(out[start:]);out[start:]=[self.href(target,body,''.join(raw))]
            elif typ=='image':
                src=dict(token['attrs']).get('src','');path=(BOOK/self.path).parent.joinpath(src).resolve()
                # Chapters link to the SVG export for GitHub; LaTeX needs the vector PDF beside it.
                if path.suffix=='.svg':path=path.with_suffix('.pdf')
                if not path.is_relative_to(BOOK) or not path.exists():raise ValueError(src)
                # Keep the caption with the vector figure when a page fills.
                out.append(r'\par\begin{center}\begin{minipage}{\linewidth}\centering'
                           +r'\includegraphics[width=\linewidth]{'+str(path)
                           +r'}\par{\small '+common.escape(value)
                           +r'}\end{minipage}\end{center}')
            elif typ=='html_inline':out.append(common.escape(value))
        return ''.join(out)

PREAMBLE=r'''
\documentclass[11pt,a4paper,oneside,openany]{book}
\usepackage[margin=24mm,headheight=14pt,headsep=8mm,footskip=11mm]{geometry}
\usepackage{fontspec}
\setmainfont{TeX Gyre Pagella}
\setsansfont{TeX Gyre Heros}
\setmonofont{DejaVu Sans Mono}[Scale=0.80]
\usepackage{amsmath,amssymb,mathtools}
\usepackage{unicode-math}
\setmathfont{Latin Modern Math}
\usepackage{graphicx,adjustbox,array,longtable,booktabs}
\usepackage[table]{xcolor}
\definecolor{ink}{HTML}{17364A}
\definecolor{accent}{HTML}{156B79}
\usepackage{enumitem,fancyhdr,titlesec,fvextra,framed}
\definecolor{shadecolor}{HTML}{FFF3C4}
\renewenvironment{quote}{\begin{shaded}\small}{\end{shaded}}
\usepackage[unicode,colorlinks=true,linkcolor=ink,urlcolor=accent,
 bookmarksnumbered=true,bookmarksopen=true,bookmarksdepth=3]{hyperref}
\hypersetup{pdftitle={Machine Learning Research Interview Reference - Expanded Final Edition},
 pdfauthor={Original teaching manuscript; course sources credited separately},
 pdfsubject={ML, mathematics, statistics, algorithms, software design, and ML system design}}
\urlstyle{same}
\usepackage{xurl}
\setcounter{tocdepth}{1}
\setcounter{secnumdepth}{2}
\setlength{\parindent}{0pt}
\setlength{\parskip}{6pt plus 1pt minus 1pt}
\clubpenalty=10000
\widowpenalty=10000
\displaywidowpenalty=10000
\emergencystretch=2em
\setlist{topsep=5pt,itemsep=3pt,parsep=2pt,leftmargin=1.6em}
\titleformat{\chapter}[display]{\sffamily\bfseries\color{ink}\raggedright}{\large Chapter \thechapter}{8pt}{\huge}
\titlespacing*{\chapter}{0pt}{0pt}{20pt}
\titleformat{\section}{\Large\sffamily\bfseries\color{ink}\raggedright}{\thesection}{.7em}{}
\titleformat{\subsection}{\large\sffamily\bfseries\color{ink}\raggedright}{\thesubsection}{.7em}{}
\titlespacing*{\section}{0pt}{16pt}{7pt}
\titlespacing*{\subsection}{0pt}{12pt}{5pt}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\small\sffamily ML Research Interview Reference}
\fancyhead[R]{\small\sffamily Final edition}
\fancyfoot[C]{\small\thepage}
\renewcommand{\headrulewidth}{.3pt}
\fancypagestyle{plain}{\fancyhf{}\fancyfoot[C]{\small\thepage}\renewcommand{\headrulewidth}{0pt}}
\newcommand{\tmath}[1]{\ensuremath{#1}}
\makeatletter
\renewcommand{\@pnumwidth}{2.8em}\renewcommand{\@tocrmarg}{3.6em}
\renewcommand*\l@section{\@dottedtocline{1}{1.5em}{3.2em}}
\makeatother
\newcommand{\E}{\mathbb{E}}
\newcommand{\R}{\mathbb{R}}
\newcommand{\KL}{\operatorname{KL}}
\newcommand{\Var}{\operatorname{Var}}
\newcommand{\Cov}{\operatorname{Cov}}
\newcommand{\diag}{\operatorname{diag}}
\DeclareMathOperator*{\argmin}{arg\,min}
\DeclareMathOperator*{\argmax}{arg\,max}
\RecustomVerbatimEnvironment{Verbatim}{Verbatim}{breaklines=true,breakanywhere=true,
 fontsize=\footnotesize,frame=single,rulecolor=\color{accent},framesep=5pt}
\begin{document}
\frontmatter
\begin{titlepage}
\vspace*{18mm}
{\color{accent}\sffamily\large Mathematics / Models / Implementation / Systems\par}
\vspace{12mm}
{\color{ink}\sffamily\bfseries\fontsize{34}{40}\selectfont Machine Learning,\par Algorithms and\par System Design\par Interview Reference\par}
\vspace{12mm}
{\Large Expanded final edition\par}
\vspace{5mm}{\large 3 November 2026\par}
\vfill
{\large Derivations, reference implementations, worked problems,\par CUDA kernels, and attributed course appendices.\par}
\vspace{12mm}
{\small A revised reference in 73 chapters, with complete DSA and ML system-design
workbooks as core reading, including their original reader annotations.
Based on Revision 6 (173 chapters, 3,327 pages).
The supplied Revision 6 and the reader's annotations are preserved; the revision ledger
records where each original chapter is treated, and Appendix D what remains open.\par}
\end{titlepage}
\tableofcontents
'''

def source_appendix():
    manifest=json.loads((BOOK/'sources/manifest.json').read_text())
    assets=manifest['assets']
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle('Entry',parent=styles['BodyText'],spaceAfter=9,leading=13))
    story=[Paragraph('Current courses and reference-source appendix',styles['Title']),Spacer(1,16),
        Paragraph('Resources verified 1 November 2026',styles['Heading2']),
        Paragraph('Current 2026 Stanford and MIT course PDFs appear first, followed by books, reviews, and dated reference courses. Live Fall 2026 courses contain only material publicly posted at verification time. Historical course dates are retained. Original visible pages and notices are preserved; navigation and this index are added separately.',styles['Entry']),
        Paragraph('Each document retains its own license and copyright. The older Stanford SEE and MIT OCW licenses do not extend to new Stanford notes, external lecture slides, or third-party books. Resources without an established open redistribution license are private study copies in this private repository. No institutional endorsement is implied.',styles['Entry']),
        Paragraph('Per-document authors, versions, URLs, licenses and SHA-256 hashes are recorded in sources/library.json and audit/resource-refresh.json. Current HTML-only notes are linked in the manuscript guide. The S/M historical citation IDs remain available after the current resources.',styles['Entry']),PageBreak()]
    for g in json.loads((BOOK/'sources/library.json').read_text()):
        pages=sum(d['pages'] for d in g['documents'])
        versions='; '.join(dict.fromkeys(d['version'] for d in g['documents']))
        story.append(Paragraph(f"<b>{g['id']} - {html.escape(g['title'])}</b><br/>{html.escape(g['authors'])}. {len(g['documents'])} document(s), {pages} pages. Editions: {html.escape(versions)}. {html.escape(g['license'])}. Verified {g.get('verified_on','historical archive')}. <a href='{html.escape(g['source_page'],quote=True)}' color='#156B79'>Source page</a>. Unchanged pages.",styles['Entry']))
    for a in assets:
        title=html.escape(a['title'])
        url=html.escape(a['url'],quote=True)
        story.append(Paragraph(f"<b>{a['id']} - {title}</b><br/>{html.escape(a['authors'])}. {html.escape(a['version'])}. {a['pages']} pages.<br/><a href='{url}' color='#156B79'>Original source PDF</a>. {html.escape(a['license'])}. Unchanged pages.",styles['Entry']))
    front=WORK/'source-front.pdf'
    SimpleDocTemplate(str(front),pagesize=A4,rightMargin=55,leftMargin=55,topMargin=55,bottomMargin=55).build(story)
    writer=PdfWriter();writer.append(front)
    page_map={}
    library=json.loads((BOOK/'sources/library.json').read_text())
    for g in library:
        first=True
        for d in g['documents']:
            file=REPO/d['file']
            if hashlib.sha256(file.read_bytes()).hexdigest()!=d['sha256']:raise ValueError(f"Changed source {g['id']}: {d['title']}")
            start=len(writer.pages)
            writer.append(file,outline_item=f"{g['id']} - {g['title']}: {d['title']}")
            if first:
                page_map[g['id']]=start+1;first=False
                writer.add_named_destination_object(Destination(TextStringObject(g['id']),writer.pages[start].indirect_reference,Fit.fit()))
    for a in assets:
        file=BOOK/a['file']
        if hashlib.sha256(file.read_bytes()).hexdigest()!=a['sha256']:raise ValueError(f"Changed source {a['id']}")
        start=len(writer.pages);page_map[a['id']]=start+1
        writer.append(file,outline_item=f"{a['id']} - {a['title']}")
        writer.add_named_destination(a['id'],start)
    writer.add_metadata({'/Title':'ML Interview Reference - Current Courses and Reference Sources','/Author':'Original authors and lecturers credited in the source index'})
    with (OUT/'ml-interview-sources.pdf').open('wb') as stream:writer.write(stream)
    (OUT/'source-page-map.json').write_text(json.dumps(page_map,indent=2)+'\n')
    return page_map

def expand_includes(text):
    def sub(m):
        path=BOOK/m[1]
        if not path.resolve().is_relative_to(BOOK):raise ValueError('Include outside book')
        return '\n```'+m[2]+'\n'+path.read_text()+'\n```\n'
    return re.sub(r'\{\{include:([^|}]+)\|([^}]+)\}\}',sub,text)

def normalize_heading_numbers(text):
    """Typesetting owns numbering; preserve code and in-prose section references."""
    lines=[];in_fence=False
    for line in text.splitlines():
        if line.lstrip().startswith('```'):in_fence=not in_fence
        if not in_fence:
            match=re.match(r'^(#{1,6})\s+(.*)',line)
            if match:
                title=re.sub(r'^(?:Chapter\s+\d+[.:]?\s*|\d+(?:\.\d+)*[.)]?\s+)','',match[2],flags=re.I)
                line=match[1]+' '+title
        lines.append(line)
    return '\n'.join(lines)+'\n'

def check_math_delimiters(text,name):
    in_fence=False;in_math=False
    for number,line in enumerate(text.splitlines(),1):
        if line.lstrip().startswith('```'):in_fence=not in_fence;continue
        if in_fence:continue
        value=line.strip()
        if value.startswith('$$'):
            if in_math:
                if value[2:].strip():raise ValueError(f'{name}:{number}: text after closing display delimiter would be dropped')
                in_math=False
            elif value.count('$$')==1:in_math=True
    if in_math:raise ValueError(f'{name}: unclosed display math')

def safe_heading_tokens(source):
    # unicode-math macros such as lambda are not expandable in hyperref's PDF
    # strings. Use readable plain notation in headings, retaining math in prose.
    for i,token in enumerate(source['tokens'][:-1]):
        if token['type']!='heading_open':continue
        inline=source['tokens'][i+1]
        for child in inline.get('children') or []:
            if child['type']=='math_inline':
                value=child['content'].strip('`')
                value=re.sub(r'\\([A-Za-z]+)',r'\1',value)
                value=value.replace('{','(').replace('}',')').replace('\\','')
                child.update(type='text',content=value)

PARTS={1:'Mathematical foundations',7:'Classical machine learning',13:'Neural architectures',
 22:'Generative and representation learning',27:'Reinforcement learning and agents',33:'Language models',
 38:'GPU programming and machine-learning systems',48:'Structured, geometric, and domain machine learning',
 60:'Implementation from scratch',61:'Interview reasoning',65:'Data engineering, reliable services, and research practice',
 68:'Software, algorithms, and end-to-end system-design workbooks'}

def manuscript(page_map):
    files=sorted((BOOK/'chapters').glob('*.md'))+sorted((BOOK/'appendices').glob('*.md'))
    included=[str(p.relative_to(BOOK)) for p in files]
    payload=[]
    for path in files:
        raw=path.read_bytes()
        payload.append({'file':str(path.relative_to(BOOK)),
                        'text':normalize_heading_numbers(expand_includes(raw.decode())),
                        'source_sha256':hashlib.sha256(raw).hexdigest()})
    for source in payload:check_math_delimiters(source['text'],source['file'])
    result=subprocess.run(['node',str(BOOK/'tools/parse-md.js')],input=json.dumps(payload),text=True,capture_output=True,check=True)
    parsed=json.loads(result.stdout);renderer=Renderer(included,page_map)
    body=[];main_started=False;appendix_started=False
    for source in parsed:
        safe_heading_tokens(source)
        if source['file'].startswith('chapters/00-'):
            rendered=renderer.render(source)
            rendered=rendered.replace(r'\chapter{',r'\chapter*{',1)
            body.append(rendered);continue
        if not main_started:body.append(r'\mainmatter');main_started=True
        if source['file'].startswith('appendices/') and not appendix_started:
            appendix_started=True;body.append(r'\appendix\titleformat{\chapter}[display]{\sffamily\bfseries\color{ink}\raggedright}{\large Appendix \thechapter}{8pt}{\huge}\part*{Appendices}\addcontentsline{toc}{part}{Appendices}')
        number=re.match(r'chapters/(\d+)-',source['file'])
        if number and int(number[1]) in PARTS:body.append(r'\part{'+PARTS[int(number[1])]+'}')
        rendered=renderer.render(source)
        # Conventional smaller bibliography type keeps long source trails
        # legible without leaving a two-line reference orphan on a new page.
        reference=re.search(r'\\section\{(?:Sources(?: and locators)?|References|Further reading|Primary references[^}]*)\}',rendered,re.I)
        if reference:
            rendered=rendered[:reference.end()]+r'\begingroup\small'+rendered[reference.end():]+r'\endgroup'
        body.append(rendered)
    tex=PREAMBLE+'\n'.join(body)+'\n\\end{document}\n'
    (WORK/'book.tex').write_text(tex)
    for suffix in ['aux','toc','out']:
        (WORK/('book.'+suffix)).unlink(missing_ok=True)
    for run in range(3):
        proc=subprocess.run(['xelatex','-interaction=nonstopmode','-halt-on-error','-file-line-error',f'-output-directory={WORK}',str(WORK/'book.tex')],cwd=BOOK,text=True,capture_output=True)
        (WORK/f'compile-{run+1}.txt').write_text(proc.stdout+'\n'+proc.stderr)
        if proc.returncode:raise RuntimeError(f'TeX failed: inspect {WORK}/compile-{run+1}.txt\n'+proc.stdout[-5000:])
    shutil.copyfile(WORK/'book.pdf',OUT/'ml-interview-revised.pdf')
    for source in payload:
        if hashlib.sha256((BOOK/source['file']).read_bytes()).hexdigest()!=source['source_sha256']:
            raise RuntimeError('Manuscript changed during typesetting; rebuild: '+source['file'])
    return payload

def integrate_workbooks():
    """Retain every original page, annotation and nested outline in core reading."""
    catalog=json.loads((BOOK/'audit/companion-books.json').read_text())
    writer=PdfWriter();writer.append(OUT/'ml-interview-revised.pdf')
    teaching_pages=len(writer.pages);ranges={};resolved_links=0
    for item in catalog:
        path=REPO/item['file']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError('Changed supplied workbook: '+item['id'])
        if item.get('render_file'):
            path=REPO/item['render_file']
            if hashlib.sha256(path.read_bytes()).hexdigest()!=item['render_sha256']:
                raise ValueError('Changed corrected rendering: '+item['id'])
        start=len(writer.pages)
        reader=PdfReader(path);names=reader.named_destinations
        # Different LaTeX books reuse names such as chapter.1. Resolve their
        # own named links before merging, otherwise the first book's name can
        # silently capture the later book's contents/index links.
        converted=0
        for page in reader.pages:
            for ref in page.get('/Annots',[]):
                annot=ref.get_object();action=annot.get('/A')
                owner=annot if '/Dest' in annot else action
                key='/Dest' if '/Dest' in annot else '/D'
                if owner is None or (key=='/D' and owner.get('/S')!='/GoTo'):continue
                dest=owner.get(key)
                if isinstance(dest,str):
                    if dest not in names:raise ValueError('Unknown workbook link '+item['id']+': '+dest)
                    owner[NameObject(key)]=ArrayObject(names[dest].dest_array)
                    converted+=1
        writer.append(reader,outline_item=item['id']+' - '+item['title'])
        resolved_links+=converted
        if len(writer.pages)-start!=item['pages']:
            raise ValueError('Workbook page accounting: '+item['id'])
        for number in range(1,item['pages']+1):
            writer.add_named_destination(f"{item['id']}-{number}",start+number-1)
        ranges[item['id']]={'start_pdf_page':start+1,'end_pdf_page':len(writer.pages),
                            'pages':item['pages'],'original_sha256':item['sha256'],
                            'annotations':item['annotations'],
                            'rendering_repairs':item.get('corrected_pages',[]),
                            'original_named_links_resolved':converted}
    rewritten=0
    for page in writer.pages[:teaching_pages]:
        for ref in page.get('/Annots',[]):
            annot=ref.get_object();action=annot.get('/A')
            if not action:continue
            target=None
            if action.get('/S')=='/GoToR' and str(action.get('/F','')).endswith('ml-interview-revised.pdf'):
                target=str(action.get('/D',''))
            elif action.get('/S')=='/URI':
                match=re.search(r'ml-interview-revised\.pdf#((?:DSA|MSD|MLNOTES)-\d+)',str(action.get('/URI','')))
                if match:target=match[1]
            if target and re.fullmatch(r'(DSA|MSD|MLNOTES)-\d+',target):
                ident,number=target.split('-');n=int(number)
                if not 1<=n<=ranges[ident]['pages']:raise ValueError(target)
                index=ranges[ident]['start_pdf_page']+n-2
                annot[NameObject('/A')]=DictionaryObject({NameObject('/S'):NameObject('/GoTo'),
                    NameObject('/D'):ArrayObject([writer.pages[index].indirect_reference,NameObject('/Fit')])})
                rewritten+=1
    writer.add_metadata({'/Title':'ML, Algorithms and System Design Interview Reference - Integrated Edition',
                         '/Subject':'73 teaching chapters and complete annotated DSA and ML system-design workbooks'})
    temporary=WORK/'integrated.pdf'
    with temporary.open('wb') as stream:writer.write(stream)
    shutil.copyfile(temporary,OUT/'ml-interview-revised.pdf')
    result={'teaching_pages':teaching_pages,'workbooks':ranges,'workbook_links_rewritten':rewritten,
            'original_named_links_resolved':resolved_links}
    (OUT/'workbook-page-map.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

def combined():
    writer=PdfWriter();writer.append(OUT/'ml-interview-revised.pdf');offset=len(writer.pages)
    writer.append(OUT/'ml-interview-sources.pdf',outline_item='Original course-source appendix')
    page_map=json.loads((OUT/'source-page-map.json').read_text());rewritten=0
    for page in writer.pages[:offset]:
        for ref in page.get('/Annots',[]):
            annotation=ref.get_object();action=annotation.get('/A')
            if not action:continue
            uri=str(action.get('/URI',''))
            match=re.search(r'ml-interview-sources\.pdf#page=(\d+)',uri)
            if action.get('/S')=='/GoToR' and str(action.get('/F','')).endswith('ml-interview-sources.pdf'):
                destination=str(action.get('/D',''))
                page_number=page_map.get(destination)
                if page_number:
                    match=re.match(r'(\d+)',str(page_number))
            if match:
                target=offset+int(match[1])-1
                annotation[NameObject('/A')]=DictionaryObject({NameObject('/S'):NameObject('/GoTo'),NameObject('/D'):ArrayObject([writer.pages[target].indirect_reference,NameObject('/Fit')])})
                rewritten+=1
    writer.add_metadata({'/Title':'ML Research Interview Reference - Expanded Final Edition with Course Appendix'})
    with (OUT/'ml-interview-revised-with-sources.pdf').open('wb') as stream:writer.write(stream)
    combined_map={ident:{'source_pdf_page':number,'combined_pdf_page':offset+number}
                  for ident,number in page_map.items()}
    (OUT/'combined-source-page-map.json').write_text(json.dumps(combined_map,indent=2)+'\n')
    return rewritten

def check_laboratory_evidence():
    """Reject a passing record for an older version of a chapter's code."""
    evidence_path = BOOK/'audit/code-checks.json'
    records = {r['file']: r for r in json.loads(evidence_path.read_text())}
    for path in sorted((BOOK/'chapters').glob('*.md')):
        blocks = re.findall(r'^```python[^\n]*\n(.*?)^```', path.read_text(), re.M | re.S)
        if not blocks:
            continue
        record = records.get(str(path.relative_to(BOOK)), {})
        code_hash = hashlib.sha256('\n\n'.join(blocks).encode()).hexdigest()
        if record.get('python_code_sha256') != code_hash or record.get('execution', {}).get('status') != 'pass':
            raise RuntimeError(f'Run tools/check_code.py {path.name[:2]}: missing, stale, or failing laboratory evidence')
    return hashlib.sha256(evidence_path.read_bytes()).hexdigest()

def source_inputs():
    return {str(p.relative_to(BOOK)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [BOOK/'sources/manifest.json', BOOK/'sources/library.json', BOOK/'sources/library-current.json']}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--reuse-sources',action='store_true');args=parser.parse_args()
    laboratory_hash=check_laboratory_evidence()
    WORK.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    if args.reuse_sources:
        previous=json.loads((OUT/'build-report.json').read_text())
        if previous.get('source_manifest_sha256') != source_inputs():
            raise RuntimeError('Source catalog changed: rebuild without --reuse-sources')
        expected=previous['outputs']['ml-interview-sources.pdf']['sha256']
        if hashlib.sha256((OUT/'ml-interview-sources.pdf').read_bytes()).hexdigest()!=expected:
            raise RuntimeError('Source volume changed: rebuild without --reuse-sources')
        page_map=json.loads((OUT/'source-page-map.json').read_text())
    else:page_map=source_appendix()
    payload=manuscript(page_map);workbooks=integrate_workbooks();rewritten=combined()
    report={'edition':'integrated ML, DSA and system-design edition, 3 November 2026; course resources verified 1 November 2026',
            'core_reading':workbooks,
            'teaching_pdf_sha256':hashlib.sha256((WORK/'book.pdf').read_bytes()).hexdigest(),
            'companion_catalog_sha256':hashlib.sha256((BOOK/'audit/companion-books.json').read_bytes()).hexdigest(),
            'laboratory_records_sha256':laboratory_hash,
            'source_manifest_sha256':source_inputs(),
            'manuscript_sources_sha256':{p['file']:p['source_sha256'] for p in payload},
            'diagram_sources_sha256':{str(p.relative_to(BOOK)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((BOOK/'diagrams').glob('*.pdf'))},
            'manuscript_files':len(payload),'manuscript_words':sum(len(x['text'].split()) for x in payload),
            'internal_source_links':rewritten,'outputs':{}}
    for path in OUT.glob('*.pdf'):
        report['outputs'][path.name]={'pages':len(PdfReader(path).pages),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size}
    (OUT/'build-report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    subprocess.run([sys.executable, str(REPO/'ml-system-design-book/tools/build.py'), *sys.argv[1:]], check=True)
