"""Build the typeset manual, course-source appendix, and combined PDF book.

Requirements: XeLaTeX, Node and tools/package.json dependencies; Python packages
reportlab, pypdf, requests, beautifulsoup4. Run modernize_manual_sources.py first to
populate the optional source cache. All generated files go under output/ or
tmp/pdfs/, which are ignored by Git.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import logging
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from urllib.parse import unquote, urlparse

from pypdf import PdfReader, PdfWriter
from pypdf.generic import ArrayObject, DictionaryObject, NameObject, NumberObject, TextStringObject
from pypdf.constants import PageLabelStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
MANUAL = ROOT/'mathematical-manual'
WORK = ROOT/'tmp/pdfs/manual'
OUT = ROOT/'output/pdf'
DATE = '30 October 2026'
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import source_guide
GUIDE_MD = source_guide.GUIDE_MD


def label(path, fragment=''):
    return 's'+hashlib.sha1((str(path)+'#'+fragment).encode()).hexdigest()[:16]


def slug(text):
    return re.sub(r'\s+', '-', re.sub(r'[^\w\s-]', '', text.lower())).strip('-')


def escape(text):
    text = text.replace('–', '-').replace('—', '-').replace('‑', '-').replace('−', '-')
    text = text.replace('“','"').replace('”','"').replace('’',"'").replace('‘',"'")
    mapping = {'\\':r'\textbackslash{}', '&':r'\&', '%':r'\%', '$':r'\$', '#':r'\#', '_':r'\_', '{':r'\{', '}':r'\}', '~':r'\textasciitilde{}', '^':r'\textasciicircum{}', '→':r'\ensuremath{\to}', '≤':r'\ensuremath{\le}', '≥':r'\ensuremath{\ge}', '✓':r'\ensuremath{\checkmark}'}
    return ''.join(mapping.get(c,c) for c in text)


def clean_source(text):
    # Remove browser-style navigation rows, but retain substantive paragraphs.
    lines = [line for line in text.splitlines() if not (line.startswith('[') and (' · ' in line))]
    return '\n'.join(lines)+'\n'


class Latex:
    def __init__(self, included, appendix=None):
        self.included = set(included)
        self.path = ''
        self.in_table = False
        self.appendix = appendix or {}

    def text(self, value):
        pieces=re.split(r'\b(A[0-9]{2,3})\b',value)
        return ''.join(r'\href{mathematical-manual-sources.pdf\#nameddest=source-'+part+'}{'+part+'}' if re.fullmatch(r'A[0-9]{2,3}',part) else escape(part) for part in pieces)

    def href(self, target, body, raw=''):
        parsed = urlparse(target)
        if parsed.scheme in ('http','https','mailto'):
            safe = target.replace('%',r'\%').replace('#',r'\#').replace('&',r'\&')
            return r'\href{'+safe+'}{'+body+'}'
        name, _, fragment = target.partition('#')
        path = (MANUAL/self.path).parent.joinpath(unquote(name)).resolve() if name else MANUAL/self.path
        try:
            rel = str(path.relative_to(MANUAL))
        except ValueError:
            workspace_path = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else ''
            remotes = {
                'memory-limited-linear-learning/paper-v6/':'https://github.com/arielgj95/quadratic-memory-online-regression/blob/main/',
                'grow-on-novelty/':'https://github.com/arielgj95/grow-on-novelty/blob/main/',
                'joint-sensing-computation/':'https://github.com/arielgj95/joint-sensing-computation/blob/main/',
            }
            for prefix, base in remotes.items():
                if workspace_path.startswith(prefix):
                    return self.href(base+workspace_path[len(prefix):],body)
            return body
        if rel == GUIDE_MD and self.appendix.get('groups'):
            match = re.match(r'(a\d\d)-', fragment)
            if match:
                title = '*' if raw.strip() == 'the complete collection' else raw.strip()
                page = source_guide.resolve(self.appendix['groups'], match.group(1).upper(), title)
                if page:
                    return r'\srclink{'+str(page)+'}{'+body+'}~(p.~'+str(page+self.appendix['offset'])+')'
        if rel in self.included:
            return r'\hyperlink{'+label(rel,fragment)+'}{'+body+'}'
        return body

    def inline(self, tokens):
        out=[]
        stack=[]
        for token in tokens or []:
            typ, text = token['type'], token['content']
            if stack and typ in ('text','math_inline','code_inline'): stack[-1][2].append(text)
            if typ == 'text': out.append(self.text(text))
            elif typ == 'math_inline':
                tex = text[1:-1] if text.startswith('`') and text.endswith('`') else text
                out.append((r'\tmath{'+tex+'}') if self.in_table else r'\('+tex+r'\)')
            elif typ == 'code_inline': out.append(r'\texttt{'+escape(text)+'}')
            elif typ in ('softbreak','hardbreak'): out.append(' ')
            elif typ == 'strong_open':out.append(r'\textbf{')
            elif typ == 'em_open':out.append(r'\emph{')
            elif typ in ('strong_close','em_close'):out.append('}')
            elif typ == 'link_open':
                stack.append((len(out),dict(token['attrs']).get('href',''),[]))
            elif typ == 'link_close':
                start,target,raw=stack.pop()
                body=''.join(out[start:]);out[start:]=[self.href(target,body,''.join(raw))]
            elif typ == 'image':out.append(escape(text))
            elif typ == 'html_inline':out.append(escape(text))
        return ''.join(out)

    def table(self, tokens):
        rows=[];row=[];cell=[];head=False
        for t in tokens:
            if t['type']=='tr_open':row=[]
            elif t['type'] in ('th_open','td_open'):cell=[]
            elif t['type']=='inline':cell.append(t)
            elif t['type'] in ('th_close','td_close'):row.append(cell)
            elif t['type']=='tr_close':rows.append(row)
        if not rows:return ''
        self.in_table=True
        rendered=[[self.inline(c[0]['children']) if c else '' for c in row] for row in rows]
        self.in_table=False
        # Wide editorial/source matrices become readable full-width records.
        # They retain every cell and header, without shrinking paragraphs.
        if len(rendered[0])>=4:
            out=[]
            for row in rendered[1:]:
                out.append(r'\par\medskip\noindent{\sffamily\bfseries '+row[0]+r'}\par\smallskip')
                for heading,value in zip(rendered[0][1:],row[1:]):
                    out.append(r'\noindent\textbf{'+heading+r':} '+value+r'\par\smallskip')
            return '\n'.join(out)+'\n'
        n=len(rendered[0]); widths={2:[.32,.68],3:[.27,.38,.35]}[n]
        spec=''.join(r'>{\raggedright\arraybackslash}p{\dimexpr'+str(w)+r'\linewidth-2\tabcolsep\relax}' for w in widths)
        header=' & '.join(r'\textbf{'+cell+'}' for cell in rendered[0])+r' \\'
        body='\n'.join(' & '.join(row)+r' \\ \addlinespace[4pt]' for row in rendered[1:])
        return '\n'+r'{\small\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.18}'+'\n'+r'\begin{longtable}{'+spec+'}\n'+r'\toprule '+header+r' \midrule\endfirsthead'+'\n'+r'\toprule '+header+r' \midrule\endhead'+'\n'+body+'\n'+r'\bottomrule\end{longtable}}'+'\n'

    def render(self, source):
        if source['file']==GUIDE_MD and self.appendix.get('groups'):
            return guide_latex(self.appendix)
        self.path=source['file'];tokens=source['tokens'];out=[];i=0;seen={}
        while i<len(tokens):
            t=tokens[i];typ=t['type']
            if typ=='heading_open':
                entry=tokens[i+1];raw=entry['content'];level=int(t['tag'][1]);key=slug(raw)
                count=seen.get(key,0);seen[key]=count+1
                if count:key+=f'-{count}'
                if level==1:
                    title=re.sub(r'^\d+\.\s*','',raw)
                    out.append(r'\chapter{'+escape(title)+r'}\hypertarget{'+label(self.path)+'}{}')
                else:
                    command={2:'section',3:'subsection',4:'subsubsection'}.get(level,'paragraph')
                    children=[dict(c) for c in entry['children']]
                    if children and children[0]['type']=='text':children[0]['content']=re.sub(r'^\d+\.\s*','',children[0]['content'])
                    out.append('\\'+command+'{'+self.inline(children)+'}')
                out.append(r'\hypertarget{'+label(self.path,key)+'}{}')
                i+=3;continue
            if typ=='table_open':
                end=next(j for j in range(i+1,len(tokens)) if tokens[j]['type']=='table_close')
                out.append(self.table(tokens[i:end+1]));i=end+1;continue
            if typ=='paragraph_open':pass
            elif typ=='paragraph_close':out.append('\n\n')
            elif typ=='inline':out.append(self.inline(t['children']))
            elif typ in ('math_block','math_block_eqno') or (typ=='fence' and (t.get('info') or '').strip()=='math'):
                # A ```math fence is display math; GitHub leaves its TeX untouched, unlike $$ blocks.
                tex=t['content'].strip()
                out.append('\n'+r'\begin{equation*}\begin{adjustbox}{max width=\linewidth}$\displaystyle '+tex+r'$\end{adjustbox}\end{equation*}'+'\n')
            elif typ=='bullet_list_open':out.append('\n'+r'\begin{itemize}')
            elif typ=='bullet_list_close':out.append(r'\end{itemize}'+'\n')
            elif typ=='ordered_list_open':out.append('\n'+r'\begin{enumerate}')
            elif typ=='ordered_list_close':out.append(r'\end{enumerate}'+'\n')
            elif typ=='list_item_open':out.append('\n'+r'\item ')
            elif typ=='list_item_close':out.append('\n')
            elif typ=='blockquote_open':out.append(r'\begin{quote}')
            elif typ=='blockquote_close':out.append(r'\end{quote}')
            elif typ=='fence':
                out.append('\n'+r'\begin{Verbatim}[breaklines=true,fontsize=\small]'+'\n'+t['content']+r'\end{Verbatim}'+'\n')
            elif typ=='hr':out.append('\n'+r'\medskip\hrule\medskip'+'\n')
            i+=1
        return '\n'.join(out)


def guide_latex(appendix):
    """The guide chapter: every appended source with description and page links."""
    data=json.loads((MANUAL/'source-library/guide.json').read_text())
    manifest=json.loads((MANUAL/'source-library/modern-assets.json').read_text())
    groups=appendix['groups'];off=appendix['offset']
    titles={}
    for a in manifest['assets']:
        if a['status']=='included':titles.setdefault(a['course_id'],a['course_title'])
    used={}
    for rel,items in data['chapters'].items():
        for item in items:
            if rel not in used.setdefault(item[0],[]):used[item[0]].append(rel)
    out=[r'\chapter{Guide to the source appendix}\hypertarget{'+label(GUIDE_MD)+'}{}',r'\addtocontents{toc}{\protect\srctochead}']
    out.append(escape('The source appendix reproduces complete, openly licensed books, course notes, and lecture slides, unchanged and with their original authorship and licenses. This guide describes each source: its level, what it covers, when to use it, which chapters of this book point to it, and its contents. Every title below links to its first page in the appendix; numbers in parentheses are page numbers of the combined edition. In the main manuscript alone, the links open the separate source-appendix file. Each chapter of the book also ends with a section listing the parts of these sources that develop it further.')+'\n\n')
    out.append(escape('Complete textbooks give full proofs and exercises. Complete lecture notes follow a single course. Lecture slides give a fast visual review and are best read after the corresponding chapter.')+'\n\n')
    for ident in sorted(groups,key=id_key):
        g=groups[ident];info=data['groups'].get(ident,{});name=titles.get(ident,g['title'])
        docs=[a for a in manifest['assets'] if a['course_id']==ident and a['status']=='included']
        out.append(r'\section*{'+escape(ident+'  '+name)+r'}\label{grp-'+ident+r'}\hypertarget{'+label(GUIDE_MD,slug(ident+' '+name))+'}{}')
        out.append(r'\addtocontents{toc}{\protect\srctocline{'+ident+'}{'+escape(name)+'}{'+str(g['page'])+'}{'+str(g['page']+off)+'}}')
        if docs:
            a=docs[0]
            out.append(r'{\small\textbf{Authors.} '+escape(a.get('authors') or 'Yury Polyanskiy and Yihong Wu')+r'. \textbf{Version.} '+escape(a.get('version',''))+r'. \textbf{License.} '+escape(a.get('license_basis',''))+r'. \textbf{Level.} '+escape(info.get('level',''))+r'. \textbf{Starts at} \srclink{'+str(g['page'])+'}{p.~'+str(g['page']+off)+r'}.}'+'\n\n')
        if info:out.append(escape(info['about']+' '+info['use'])+'\n\n')
        if ident in used:
            links=[r'\hyperlink{'+label(rel)+'}{'+escape(source_guide.chapter_title(rel))+'}' for rel in used[ident]]
            out.append(r'\textbf{Used in.} '+'; '.join(links)+'.\n\n')
        documents=[e for e in g['entries'] if e[0]==1]
        items=[]
        for doc in documents:
            nxt=[d[1] for d in documents if d[1] and doc[1] and d[1]>doc[1]]
            subs=[e for e in g['entries'] if e[0]==2 and e[1] and doc[1] and e[1]>=doc[1] and (not nxt or e[1]<min(nxt)) and not source_guide.SKIP.match(e[2])]
            line=r'\srclink{'+str(doc[1])+r'}{\emph{'+escape(doc[2])+'}}~('+str(doc[1]+off)+')'
            if subs:line+=': '+'; '.join(r'\srclink{'+str(p_)+'}{'+escape(t)+'}~('+str(p_+off)+')' for _,p_,t in subs)
            items.append(line+'.')
        if items:out.append(r'{\small\textbf{Contents.} '+' '.join(items)+'}\n\n')
    out.append(r'\section*{Linked sources}'+'\n'+escape('These references are freely readable from their authors or publishers but are not reproduced here, because permission to redistribute them has not been established.')+'\n\n')
    seen=set()
    for item in manifest.get('linked_sources',[]):
        key=(item['course_id'],item['title'])
        if key in seen:continue
        seen.add(key)
        safe=item['url'].replace('%',r'\%').replace('#',r'\#').replace('&',r'\&')
        line=r'{\small\textbf{'+item['course_id']+r'.} \href{'+safe+'}{'+escape(item['title'])+'}. '+escape(item.get('version',''))+'.'
        if item['course_id'] in used:line+=r' \textbf{Used in.} '+'; '.join(r'\hyperlink{'+label(rel)+'}{'+escape(source_guide.chapter_title(rel))+'}' for rel in used[item['course_id']])+'.'
        out.append(line+'}\n\n')
    return '\n'.join(out)


PREAMBLE=r'''
\documentclass[11pt,a4paper,oneside,openany]{book}
\usepackage[margin=24mm,headheight=15pt,headsep=9mm,footskip=12mm]{geometry}
\usepackage{fontspec}
\setmainfont{TeX Gyre Pagella}
\setsansfont{TeX Gyre Heros}
\setmonofont{DejaVu Sans Mono}[Scale=0.83]
\usepackage{amsmath,amssymb,mathtools}
\usepackage{graphicx,adjustbox,array,longtable,booktabs}
\usepackage[table]{xcolor}
\usepackage{enumitem,fancyhdr,titlesec,fvextra}
\definecolor{ink}{HTML}{19364A}
\definecolor{accent}{HTML}{157F86}
\usepackage[unicode,colorlinks=true,linkcolor=ink,urlcolor=accent,bookmarksnumbered=true,bookmarksopen=true]{hyperref}
\hypersetup{pdftitle={Mathematical Foundations for Learning and Research},pdfauthor={Original teaching manuscript; sources credited separately},pdfsubject={Teaching manual, mathematical reference, and source guide}}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5.5pt}
\widowpenalty=10000\clubpenalty=10000
\setlength{\emergencystretch}{3em}
\sloppy
\linespread{1.06}
\setcounter{tocdepth}{0}
\setcounter{secnumdepth}{1}
\setlist{itemsep=3pt,topsep=5pt,leftmargin=20pt}
\titleformat{\chapter}[display]{\color{ink}\sffamily\bfseries\raggedright\hyphenpenalty=10000}{\large\chaptertitlename\ \thechapter}{9pt}{\Huge}
\titlespacing*{\chapter}{0pt}{5mm}{12mm}
\titleformat{\section}{\Large\sffamily\bfseries\color{ink}}{\thesection}{.7em}{}
\titleformat{\subsection}{\large\sffamily\bfseries\color{ink}}{\thesubsection}{.7em}{}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\small\sffamily Mathematical Foundations for Learning and Research}
\fancyhead[R]{\small\sffamily Edition of 30 October 2026}
\fancyfoot[C]{\small\thepage}
\renewcommand{\headrulewidth}{0.35pt}
\fancypagestyle{plain}{\fancyhf{}\fancyfoot[C]{\small\thepage}\renewcommand{\headrulewidth}{0pt}}
\DeclareRobustCommand{\srclink}[2]{\href{mathematical-manual-sources.pdf\#srcpage-#1}{#2}}
\DeclareRobustCommand{\srctochead}{\par\addvspace{8pt}\noindent{\sffamily\bfseries\color{ink} Source appendix: books, notes, and slides}\hfill{\small\sffamily guide\quad book}\par\smallskip}
\DeclareRobustCommand{\srctocline}[4]{\par\noindent{\small\hangindent=6.2em\hspace*{1.5em}\hyperref[grp-#1]{\makebox[2.6em][l]{#1}#2}\nobreak\dotfill\nobreak\hyperref[grp-#1]{\pageref*{grp-#1}}\quad\srclink{#3}{#4}}\par}
\newsavebox{\mathcell}
\newcommand{\tmath}[1]{\sbox{\mathcell}{$#1$}\ifdim\wd\mathcell>\linewidth\resizebox{\linewidth}{!}{\usebox{\mathcell}}\else\usebox{\mathcell}\fi}
\begin{document}
\begin{titlepage}
{\color{accent}\sffamily\Large A MATHEMATICAL RESEARCH MANUAL\par}
\vspace{29mm}
{\color{ink}\sffamily\bfseries\fontsize{34}{41}\selectfont Mathematical\par Foundations for\par Learning and\par Research\par}
\vspace{12mm}
{\Large Foundations, worked mathematics,\par and quick reference\par}
\vfill
{\sffamily\large Foundations edition\par}
\vspace{5mm}
{\sffamily Edition of 30 October 2026\par}
\vspace{9mm}
{\small A connected course in the mathematics of machine learning,\par from foundations to research arguments.\par}
\end{titlepage}
\frontmatter
\chapter*{About this edition}
\addcontentsline{toc}{chapter}{About this edition}
This edition develops a public study route from school algebra to independent research in the mathematics of machine learning. It is organized in nine parts. A five-chapter introduction rebuilds numbers and functions, logic and proof, sets and relations, and the formulation of learning problems, and closes with a worked research tour. Fifty-one foundation chapters follow in eight parts: foundations of mathematics; linear algebra, calculus, and analysis; probability and statistics; learning, information, and optimization; decisions, agents, and society; deep and generative learning; geometry, symmetry, and topology; and research practice. A worked least-squares chapter, twelve reference sheets, a supplementary-topics appendix, and source and coverage guides complete the manuscript.

Each chapter explains its subject in words, defines its objects precisely, proves its central theorems, works examples, marks the failure cases, and ends with problems and answers. Results stated without proof are marked in the text and listed in the coverage ledger, with a pointer to a complete treatment. The main text is intended to be sufficient for research in the areas it covers without consulting the appendices; the sources provide alternative explanations, further depth, and exercises.

No degree, professional discipline, or research background is assumed. The initial prerequisite is secondary-school algebra; later chapters build on earlier tools. The formulas of the original teaching manuscript are checked automatically for typesetting, but its mathematics has not received independent peer review; corrections are welcome.

The companion source appendix contains a curated set of complete, individually attributed PDFs. Source IDs A01--A108 navigate to the corresponding source or linked-source guide. Current publication, revision, and retrieval dates are distinguished. Original documents retain their own authorship, notation, pagination, and notices. Some recent books remain linked under their providers' terms, and an explicitly historical information-theory source is retained. The universities and authors do not endorse this compilation.

\begingroup\small\setlength{\parskip}{0pt}\tableofcontents\endgroup
\mainmatter
'''


def build_main(manifest, appendix=None):
    # Reading order by part. File numbers are stable identifiers, not the reading order.
    f=lambda *names:['foundations/'+name+'.md' for name in names]
    optional=lambda paths:[p for p in paths if (MANUAL/p).exists()]
    parts=[
        ('Introduction: language, proof, and the shape of learning problems',['README.md','introduction/00-orientation-and-map.md','introduction/01-numbers-algebra-and-functions.md','introduction/02-logic-and-proof.md','introduction/03-sets-functions-and-relations.md','introduction/04-formulating-learning-problems.md','01-from-model-to-proof.md','foundations/README.md']),
        ('Foundations of mathematics',f('20-set-theory-and-logic','21-abstract-algebra','22-discrete-mathematics-and-computation','28-category-theory')),
        ('Linear algebra, calculus, and analysis',optional(f('01-linear-algebra','41-matrix-analysis-and-perturbation','02-differential-calculus','03-integration-and-vector-calculus','04-analysis-and-topology','23-functional-analysis-and-kernels','34-fourier-and-harmonic-analysis','42-complex-analysis','43-partial-differential-equations','32-numerical-analysis-and-automatic-differentiation'))),
        ('Probability and statistics',optional(f('05-probability-and-measure','17-high-dimensional-probability','24-stochastic-processes-and-monte-carlo','06-statistical-inference','19-statistical-models','36-bayesian-inference-and-graphical-models','37-causal-inference'))),
        ('Learning, information, and optimization',optional(f('07-statistical-learning','38-advanced-learning-theory','09-information-and-lower-bounds','44-coding-theory','49-boolean-analysis-and-computational-lower-bounds','51-communication-complexity-and-memory-lower-bounds','08-convex-optimization','35-stochastic-and-nonconvex-optimization','50-algorithmic-and-spectral-methods-for-learning','10-sequential-learning','27-algorithmic-information-and-universal-ai','45-quantum-computation'))),
        ('Decisions, agents, and society',optional(f('15-dynamics-and-decisions','39-bandits-and-online-decisions','25-reinforcement-learning','26-agents-games-and-multiagent-systems','29-fairness-privacy-and-robustness'))),
        ('Deep and generative learning',optional(f('11-neural-and-generative-models','33-deep-learning-theory-and-transformers','47-language-model-theory','46-mechanistic-interpretability','30-optimal-transport'))),
        ('Geometry, symmetry, and topology',optional(f('18-differential-geometry','31-riemannian-geometry-lie-groups-and-information-geometry','12-geometric-deep-learning','13-graphs-and-message-passing','14-topology-and-topological-learning','40-algebraic-topology-sheaves-and-manifold-learning'))),
        ('Research practice',optional(f('16-causality-numerics-and-research','48-formal-verification'))+['02-projections-and-least-squares.md']),
        ('Mathematical quick reference',['cheat-sheets/README.md']+[str(p.relative_to(MANUAL)) for p in sorted((MANUAL/'cheat-sheets').glob('[0-9]*.md'))]),
        ('APPENDIX',['supplementary-topics.md','curriculum.md','source-library/README.md']+([GUIDE_MD] if (MANUAL/GUIDE_MD).exists() else [])+['source-updates.md','course-coverage.md']),
    ]
    included=[p for _,paths in parts for p in paths]
    data=[{'file':p,'text':clean_source((MANUAL/p).read_text())} for p in included]
    parsed=json.loads(subprocess.check_output(['node',str(ROOT/'tools/manual_tokens.js')],input=json.dumps(data).encode(),cwd=ROOT))
    by_file={s['file']:s for s in parsed};renderer=Latex(included,appendix)
    content=[PREAMBLE]
    for title,paths in parts:
        content.append(r'\appendix' if title=='APPENDIX' else r'\part{'+escape(title)+'}')
        for path in paths:content.append(renderer.render(by_file[path]))
    content.append(r'\end{document}')
    tex=WORK/'manual.tex';tex.write_text('\n'.join(content))
    for run in range(3):
        command=['xelatex','-interaction=nonstopmode','-halt-on-error','-file-line-error',f'-output-directory={WORK}',str(tex)]
        result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True)
        (WORK/f'xelatex-{run+1}.log').write_text(result.stdout+'\n'+result.stderr)
        if result.returncode:
            raise RuntimeError('XeLaTeX failed:\n'+'\n'.join(result.stdout.splitlines()[-35:]))
    destination=OUT/'mathematical-manual.pdf'
    destination.write_bytes((WORK/'manual.pdf').read_bytes())
    # hyperref interprets a relative PDF fragment as a remote named target.
    # Its target is the name itself, without the URL-style nameddest= prefix.
    reader=PdfReader(destination);writer=PdfWriter();writer.clone_document_from_reader(reader)
    for page in writer.pages:
        for annotation in page.get('/Annots',[]):
            action=annotation.get_object().get('/A')
            if not action:continue
            action=action.get_object()
            if action.get('/S')=='/GoToR' and str(action.get('/F','')).endswith('mathematical-manual-sources.pdf'):
                dest=str(action['/D']).removeprefix('nameddest=')
                if dest.startswith('srcpage-'):
                    action[NameObject('/D')]=ArrayObject([NumberObject(int(dest[8:])-1),NameObject('/Fit')])
                else:
                    action[NameObject('/D')]=TextStringObject(dest)
    normalized=WORK/'main-normalized.pdf'
    with normalized.open('wb') as stream:writer.write(stream)
    writer.close();destination.write_bytes(normalized.read_bytes())
    tracked=MANUAL/'pdf/mathematical-manual.pdf'
    tracked.parent.mkdir(parents=True,exist_ok=True)
    tracked.write_bytes(destination.read_bytes())
    print(f'Main manual: {len(PdfReader(destination).pages)} pages',flush=True)
    return destination


def font_setup():
    fonts=Path('/usr/share/fonts/truetype/dejavu')
    pdfmetrics.registerFont(TTFont('BookSans',str(fonts/'DejaVuSans.ttf')))
    pdfmetrics.registerFont(TTFont('BookSans-Bold',str(fonts/'DejaVuSans-Bold.ttf')))
    pdfmetrics.registerFontFamily('BookSans',normal='BookSans',bold='BookSans-Bold',italic='BookSans',boldItalic='BookSans-Bold')


def source_front(manifest, groups):
    font_setup()
    styles=getSampleStyleSheet()
    for style in styles.byName.values():style.fontName='BookSans'
    styles.add(ParagraphStyle('CourseTitle',fontName='BookSans-Bold',fontSize=22,leading=28,textColor=colors.HexColor('#19364A'),spaceAfter=15))
    styles.add(ParagraphStyle('SmallBody',fontName='BookSans',fontSize=9,leading=13,spaceAfter=7))
    styles.add(ParagraphStyle('FileEntry',fontName='BookSans',fontSize=8,leading=11,spaceAfter=5,wordWrap='CJK'))
    story=[Paragraph('Original books and course sources',styles['Title']),Spacer(1,6*mm),Paragraph('Companion appendix to Mathematical Foundations for Learning and Research',styles['Heading2']),Paragraph(f'Original teaching manuscript; sources credited separately - {DATE}',styles['Normal']),Spacer(1,8*mm)]
    count=sum(len(items) for items in groups.values());pages=sum(a['pages'] for items in groups.values() for a in items)
    story.append(Paragraph(f'{count} original PDF documents, {pages:,} source pages, across {len(groups)} source collections. These are complete texts and notes selected from author and provider indexes for this edition. It is not a claim that every lecture, textbook passage, or course topic is represented.',styles['BodyText']))
    story.append(Paragraph('Use PDF bookmarks to jump to a course and then to an original file. Every source page is reproduced without changing its mathematical content. Original printed pagination is retained. The combined book has different PDF-viewer page numbers; its generated page map identifies each file boundary. The revised library favors complete texts rather than overlapping lecture fragments. The historical bulk collection remains available in the earlier release.',styles['BodyText']))
    story.append(Paragraph('Authorship and reuse',styles['Heading2']))
    story.append(Paragraph('Each document retains its original authorship and individual license. The source-specific conditions include attribution, noncommercial use, share-alike, or no-derivatives terms as recorded below and in the manifest. No blanket provider license is imposed on unrelated works. No mathematical source pages have been abridged, translated, or rewritten. Preserve all source notices. The named providers and authors do not endorse this compilation.',styles['BodyText']))
    story.append(Paragraph('The original editorial pages of this source compilation are offered under CC BY-NC-SA 4.0. This notice does not replace the license notices in the underlying documents.',styles['SmallBody']))
    story.append(Paragraph('Source collections',styles['Heading2']))
    for ident,items in sorted(groups.items(),key=lambda kv:id_key(kv[0])):
        story.append(Paragraph(f'<b>{ident} - {html.escape(items[0]["course_title"])}</b>: {len(items)} documents, {sum(a["pages"] for a in items):,} pages.',styles['SmallBody']))
    story.append(Paragraph('Linked sources',styles['Heading2']))
    for item in manifest.get('linked_sources',[]):
        story.append(Paragraph(f'<b>{item["course_id"]}</b> - <link href="{html.escape(item["url"])}" color="#157F86">{html.escape(item["title"])}</link>. {html.escape(item["reason"])}.',styles['SmallBody']))
    linked_ids={a['course_id'] for a in manifest.get('linked_sources',[])}
    excluded=[a for a in manifest['assets'] if a['status'] in ('linked_only','unavailable') and a['course_id'] not in linked_ids]
    for item in excluded:
        story.append(Paragraph(f'<b>{item["course_id"]}</b> - {html.escape(item["title"])}. {html.escape(item.get("exclusion_reason",item.get("error","")))}',styles['SmallBody']))
    front=WORK/'source-front.pdf'
    SimpleDocTemplate(str(front),pagesize=A4,rightMargin=23*mm,leftMargin=23*mm,topMargin=23*mm,bottomMargin=23*mm,title='Original books and course sources',author='Original authors; compilation curated source library').build(story)
    dividers={}
    for ident,items in sorted(groups.items(),key=lambda kv:id_key(kv[0])):
        story=[Paragraph(ident,styles['Heading1']),Paragraph(items[0]['course_title'],styles['CourseTitle']),Paragraph(f'{len(items)} original documents - {sum(a["pages"] for a in items):,} source pages',styles['BodyText']),Paragraph('Original authorship and provider notices apply. Filenames below correspond to PDF bookmarks. See the source manifest for exact URLs, hashes, retrieval date, and notice inspection status.',styles['SmallBody']),Paragraph(f'<link href="{html.escape(items[0]["source_page"])}" color="#157F86">Official source index</link>',styles['SmallBody'])]
        if ident=='A01':
            story.append(Paragraph('Source attribution: Mathematics for Computer Science, MIT OpenCourseWare, Spring 2015; Albert R. Meyer and Adam Chlipala (course), with textbook authors credited in the original text.',styles['SmallBody']))
        elif ident=='A08':
            story.append(Paragraph('Source attribution: Stephen Boyd, Convex Optimization I, Stanford Engineering Everywhere; coauthors and contributors are credited in the original slides and handouts.',styles['SmallBody']))
        elif ident=='A09':
            story.append(Paragraph('Source attribution: Yury Polyanskiy and Yihong Wu, Information Theory lecture notes, MIT 6.441, Spring 2016; guest contributors credited in the original documents.',styles['SmallBody']))
        for number,a in enumerate(items,1):
            story.append(Paragraph(f'{number}. {html.escape(a["title"])} <font color="#637582">({a["pages"]} pages)</font>',styles['FileEntry']))
            for value in [a.get('authors','Yury Polyanskiy and Yihong Wu'),a.get('version',''),a.get('license_basis','')]:
                if value:story.append(Paragraph(html.escape(value),styles['SmallBody']))
            if a.get('license_url'):story.append(Paragraph(f'<link href="{html.escape(a["license_url"])}" color="#157F86">Reuse terms and attribution</link>',styles['SmallBody']))
        path=WORK/f'{ident}-divider.pdf'
        SimpleDocTemplate(str(path),pagesize=A4,rightMargin=23*mm,leftMargin=23*mm,topMargin=23*mm,bottomMargin=23*mm).build(story)
        dividers[ident]=path
    return front,dividers


def id_key(ident):
    return int(ident[1:])


def natural_key(text):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r'(\d+)',text)]


def build_sources(manifest):
    groups=defaultdict(list)
    for asset in manifest['assets']:
        if asset['status']=='included':groups[asset['course_id']].append(asset)
    for ident in groups:groups[ident].sort(key=lambda a:natural_key(a['title']))
    front,dividers=source_front(manifest,groups)
    added_path=MANUAL/'source-library/added-bookmarks.json'
    added=json.loads(added_path.read_text()) if added_path.exists() else {}
    writer=PdfWriter();writer.append(front,import_outline=False)
    writer.add_outline_item('Source-library guide',0)
    for number in range(1,200):
        ident=f'A{number:02}'
        if ident not in groups:writer.add_named_destination('source-'+ident,0)
    mapping=[]
    for ident,items in sorted(groups.items(),key=lambda kv:id_key(kv[0])):
        start=len(writer.pages);writer.append(dividers[ident],import_outline=False)
        parent=writer.add_outline_item(f'{ident} - {items[0]["course_title"]}',start)
        writer.add_named_destination('source-'+ident,start)
        for asset in items:
            page=len(writer.pages)
            original=PdfReader(ROOT/asset['local_path'])
            writer.append(original,import_outline=False)
            document_parent=writer.add_outline_item(asset['title'],page,parent=parent)
            def retain_outlines(entries, outline_parent):
                previous=outline_parent
                for entry in entries:
                    if isinstance(entry,list):retain_outlines(entry,previous)
                    else:
                        destination=original.get_destination_page_number(entry)
                        if destination is not None and 0<=destination<len(original.pages):
                            previous=writer.add_outline_item(entry.title,page+destination,parent=outline_parent)
            # Hand-checked chapter bookmarks replace an original outline that covers only part of the document.
            replaced=added.get(asset['sha256'],{}).get('rule')=='hand-checked chapter pages'
            if not replaced:retain_outlines(original.outline,document_parent)
            # Documents without a usable outline get the derived section bookmarks (tools/add_bookmarks.py).
            def count(entries):return sum(count(e) if isinstance(e,list) else 1 for e in entries)
            if (replaced or count(original.outline)<=2) and asset['sha256'] in added:
                for title,number in added[asset['sha256']]['bookmarks']:
                    writer.add_outline_item(title,page+number-1,parent=document_parent)
            mapping.append({'course_id':ident,'title':asset['title'],'url':asset['url'],'sha256':asset['sha256'],'source_pages':asset['pages'],'appendix_viewer_page':page+1})
        print(f'Assembled {ident}: source appendix now {len(writer.pages):,} pages',flush=True)
    writer.add_metadata({'/Title':'Original Course Sources - Mathematical Foundations for Learning and Research','/Author':'Original authors; compilation curated source library','/Subject':'Noncommercial source-library compilation; original notices preserved'})
    writer.page_mode='/UseOutlines'
    writer.set_page_label(0,len(writer.pages)-1,style=PageLabelStyle.DECIMAL,start=1)
    destination=OUT/'mathematical-manual-sources.pdf'
    with destination.open('wb') as stream:writer.write(stream)
    writer.close()
    return destination,mapping


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--main-only',action='store_true')
    parser.add_argument('--reuse-sources',action='store_true',help='Reuse the already built source appendix and page map')
    parser.add_argument('--sources-only',action='store_true',help='Build only the source appendix and its page map')
    args=parser.parse_args()
    logging.getLogger('pypdf').setLevel(logging.ERROR)
    WORK.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    manifest_path=MANUAL/'source-library/modern-assets.json'
    manifest=json.loads(manifest_path.read_text())
    parser_sources=OUT/'mathematical-manual-sources.pdf'
    if not args.main_only:
        print('Building source-library front matter and original-source appendix',flush=True)
        if args.reuse_sources:
            sources=parser_sources
            mapping=json.loads((OUT/'source-page-map.json').read_text())
        else:sources,mapping=build_sources(manifest)
        if args.sources_only:
            (OUT/'source-page-map.json').write_text(json.dumps(mapping,indent=2,ensure_ascii=False)+'\n');return
    appendix=None
    if parser_sources.exists():
        appendix=dict(groups=source_guide.groups(source_guide.load_outline(parser_sources)),offset=0)
    print('Typesetting the main manuscript',flush=True)
    previous=None
    for attempt in range(4):
        if appendix:appendix['offset']=previous or 0
        book=build_main(manifest,appendix)
        labels=PdfReader(book).page_labels
        front=next((i for i in range(1,len(labels)) if labels[i].isdigit() and not labels[i-1].isdigit()),0)
        pages=len(labels)-front
        if not appendix or pages==previous:break
        previous=pages
    if args.main_only:return
    print('Building combined book',flush=True)
    writer=PdfWriter();writer.append(book)
    offset=len(writer.pages)
    writer.append(sources,outline_item='Original course-source appendices')
    for page in list(writer.pages)[:offset]:
        for annotation in page.get('/Annots',[]):
            item=annotation.get_object();action=item.get('/A')
            if not action:continue
            action=action.get_object()
            uri=str(action.get('/URI',''))
            match=re.search(r'mathematical-manual-sources\.pdf#nameddest=(source-A\d{2,3})',uri)
            if action.get('/S')=='/GoToR' and str(action.get('/F','')).endswith('mathematical-manual-sources.pdf'):
                match=re.fullmatch(r'(source-A\d{2,3})',str(action.get('/D','')))
            dest=action.get('/D')
            if action.get('/S')=='/GoToR' and isinstance(dest,ArrayObject) and str(action.get('/F','')).endswith('mathematical-manual-sources.pdf'):
                target=writer.pages[offset+int(dest[0])].indirect_reference
                item[NameObject('/A')]=DictionaryObject({NameObject('/S'):NameObject('/GoTo'),NameObject('/D'):ArrayObject([target,NameObject('/Fit')])})
            elif match:
                item[NameObject('/A')]=DictionaryObject({NameObject('/S'):NameObject('/GoTo'),NameObject('/D'):TextStringObject(match.group(1))})
    writer.add_metadata({'/Title':'Mathematical Foundations for Learning and Research - Expanded Edition with Sources','/Author':'Original teaching manuscript; sources credited separately; sources retain original authorship','/Subject':'Expanded teaching text, mathematical reference, and attributed source appendices'})
    writer.page_mode='/UseOutlines'
    # Keep the manuscript's printed numbering and continue it through the appendix,
    # so the page numbers printed in the contents and guide match the viewer labels.
    if front:
        writer.set_page_label(0,0,style=PageLabelStyle.DECIMAL,start=1)
        if front>1:writer.set_page_label(1,front-1,style=PageLabelStyle.LOWERCASE_ROMAN,start=1)
    writer.set_page_label(front,len(writer.pages)-1,style=PageLabelStyle.DECIMAL,start=1)
    combined=OUT/'mathematical-manual-complete.pdf'
    with combined.open('wb') as stream:writer.write(stream)
    writer.close()
    for item in mapping:item['combined_viewer_page']=item['appendix_viewer_page']+offset
    mapfile=OUT/'source-page-map.json';mapfile.write_text(json.dumps(mapping,indent=2,ensure_ascii=False)+'\n')
    report={'edition':'foundations-5','edition_date':DATE,'source_manifest':str(manifest_path.relative_to(ROOT)),'main_pages':offset,'source_pages':len(PdfReader(sources).pages),'combined_pages':len(PdfReader(combined).pages),'source_documents':len(mapping),'outputs':[]}
    for path in [book,sources,combined]:report['outputs'].append({'path':str(path.relative_to(ROOT)),'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    (OUT/'build-report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
