"""Build the canonical 166-chapter interview reference.

Two reading editions are produced: chapters only, and chapters with editorial
appendices/references plus a complete eligible noncommercial source collection.
Both preserve the reader's original annotated pages. Source licenses remain separate.
Usage: /tmp/ml-book-venv/bin/python ml-system-design-book/tools/build.py
"""
from __future__ import annotations
import argparse, hashlib, html, importlib.util, json, os, re, shutil, subprocess, sys
from pathlib import Path
from pypdf import PdfReader, PdfWriter
from pypdf.generic import ArrayObject, DictionaryObject, NameObject, Destination, Fit, TextStringObject
import pypdf.generic._base as _pypdf_base
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

# One attached course PDF (MIT 6.5940, Lecture 20) contains number tokens longer than pypdf's
# 64-character safety limit. Raising the limit lets the file be attached byte-for-byte unchanged.
_pypdf_base.NumberObject._LENGTH_LIMIT = 4096
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak

SD = Path(__file__).resolve().parents[1]
REPO = SD.parent
ML = REPO/'ml-interview-book'
DSA = REPO/'dsa-book'
WORK = REPO/'tmp/pdfs/ml-system-design-book/build'
OUT = REPO/'output/pdf/ml-system-design-book'
ML_OUT = REPO/'output/pdf/ml-interview-book'

spec = importlib.util.spec_from_file_location('mlbuild', ML/'tools/build.py')
ml = importlib.util.module_from_spec(spec); spec.loader.exec_module(ml)
common = ml.common
# Paths in the payload are relative to the repository root, so images and Markdown
# links in either book resolve, and links between the two books become internal.
ml.BOOK = REPO
common.MANUAL = REPO

SD_SOURCES = 'system-design-and-coding-sources.pdf'
ML_SOURCES = 'ml-interview-sources.pdf'

class Renderer(ml.Renderer):
    """Route D-series (system design) and G-series (coding) source links to their source volume."""
    def href(self, target, body, raw=''):
        if target.startswith('source:'):
            ident = target.split(':', 1)[1]
            if ident not in self.page_map:
                raise ValueError(f'Unknown source {ident}')
            if ident in getattr(self, 'attached_source_ids', set()):
                return r'\href{publication-source-appendix.pdf\#'+ident+'}{'+body+'}'
            return r'\href{'+self.page_map[ident].replace('%', r'\%').replace('#', r'\#')+'}{'+body+'}'
        return super().href(target, body, raw)

    def render(self, source):
        rendered = super().render(source)
        # A figure is an unbreakable minipage. Reserve its space before the
        # preceding heading as well, otherwise TeX can carry the heading onto
        # the next page after hyperref has already created its destination.
        pattern = r'(?m)^(\\(?:sub){0,2}section\{[^\n]+\}\n\\hypertarget\{[^\n]+\}\{\}\n)(?=\\par\\begin\{center\})'
        rendered = re.sub(pattern, lambda m: r'\Needspace{.48\textheight}' + '\n' + m[1], rendered)
        # A quote is a shaded (framed) box. When too little of it fits below
        # a heading, framed moves the heading to the next page after hyperref
        # has created the destination, so reserve room for the heading and the
        # first lines of the box as well.
        pattern = r'(?m)^(\\(?:sub){0,2}section\{[^\n]+\}\n\\hypertarget\{[^\n]+\}\{\}\n)(?=\\begin\{quote\})'
        return re.sub(pattern, lambda m: r'\Needspace{.25\textheight}' + '\n' + m[1], rendered)

    def table(self, tokens):
        """The ML book's tables, with each column at least as wide as its longest word.

        Widths there follow total content length, so a column of short entries with one
        long word (e.g. "Recommendation") could overflow its cell.
        """
        rendered = super().table(tokens)
        cells = [[(c['content'] if c else '') for c in row] for row in self._rows(tokens)]
        if not cells:
            return rendered
        n = len(cells[0])
        widths = [float(w) for w in re.findall(r'p\{\\dimexpr([0-9.]+)\\linewidth', rendered)]
        if len(widths) != n:
            return rendered
        size = 5.8 if n <= 4 else 5.3 if n <= 6 else 4.4   # generous character width in pt
        need = []
        for j in range(n):
            longest = max((len(word) for row in cells if j < len(row)
                           for word in re.sub(r'\$[^$]*\$', 'x', row[j]).split()), default=4)
            need.append(min((longest * size + 10) / 455, 0.45))
        fixed = [max(w, m) for w, m in zip(widths, need)]
        excess = sum(fixed) - 1
        if excess > 0:
            slack = [f - m for f, m in zip(fixed, need)]
            total = sum(slack)
            fixed = [f - excess * s / total for f, s in zip(fixed, slack)]
        units = [int(f * 1_000_000) for f in fixed]; units[-1] += 1_000_000 - sum(units)
        for old, new in zip(widths, units):
            rendered = rendered.replace(r'p{\dimexpr%.6f\linewidth' % old, r'p{\dimexpr%.6f\linewidth' % (new / 1e6), 1)
        return rendered

    @staticmethod
    def _rows(tokens):
        rows = []; row = []; cell = []
        for t in tokens:
            if t['type'] == 'tr_open': row = []
            elif t['type'] in ('th_open', 'td_open'): cell = []
            elif t['type'] == 'inline': cell.append(t)
            elif t['type'] in ('th_close', 'td_close'): row.append(cell[0] if cell else None)
            elif t['type'] == 'tr_close': rows.append(row)
        return rows

SD_PARTS = {68: 'Machine-learning system design: method and foundations',
            78: 'Product machine-learning systems',
            88: 'Frontier and generative AI systems',
            96: 'Experimentation, governance, performance, and platforms',
            100: 'System design interview practice',
            105: 'Coding interviews: method, language, design, and proof',
            111: 'Core data structures and algorithms',
            124: 'Advanced algorithms and data structures',
            128: 'Coding interview practice',
            130: 'The system-design mock library',
            143: 'General system design, SQL, computer systems, and behavioural rounds',
            147: 'Coding practice by pattern',
            148: 'Machine-learning implementation practice',
            151: 'Role tracks: agentic AI engineering and reinforcement learning for vision',
            153: 'Role tracks: video, 3D, speech, multimodal models and trustworthy reasoning',
            161: 'Company-specific rounds: assessments, practical coding, quizzes, Amazon, values and talks'}
LAST_CHAPTER = 166
RESEARCH_ROUTE = SD/'front/01-research-scientist-route.md'

CONTENTS = r'''\makeatletter
\chapter*{Contents}
\noindent\textbf{Finding a topic.} The printed contents lists parts and chapters.
Open the PDF viewer's bookmarks or outline panel and expand a part, then a chapter,
to reveal its sections and subsections. Click an entry to jump to it. The sidebar
starts collapsed; viewers that hide it can usually show it through their outline
button. Search also finds text inside chapters.\par\medskip
\@starttoc{toc}
\makeatother'''

TITLE_STANDALONE = r'''
\begin{titlepage}
\vspace*{18mm}
{\color{accent}\sffamily\large Requirements / Data / Serving / Frontier systems / Algorithms / Coding\par}
\vspace{12mm}
{\color{ink}\sffamily\bfseries\fontsize{32}{38}\selectfont Machine Learning\par System Design and\par Coding Interview Reference\par}
\vspace{12mm}
{\Large Parts XII--XXVII of the complete interview reference\par}
\vspace{5mm}{\large EDITION_DATE\par}
\vfill
{\large Methods, estimates, architectures, data structures, algorithms, proofs,\par executed laboratories, worked designs, company-style mocks, and attributed course appendices.\par}
\vspace{12mm}
{\small Chapters 68--104 rewrite and expand the ML System Design Interview Handbook (September 2026,
1,883 pages), whose complete mock interviews form Chapters 130--142; Chapters 105--129 rewrite and expand
the DSA Interview Reference (definitive edition 5, 868 pages); Chapters 143--147 add classic system design,
SQL, computer systems, behavioural rounds and a coding problem bank; Chapters 148--150 implement classical ML,
deep-learning components, distributed training, RL and generative models from scratch; Chapters 151--152 treat
agentic AI engineering in production (with TypeScript) and reinforcement learning for vision and multimodal systems; Chapters 153--160
treat long-video understanding, human pose, state estimation, real-time C++ and GPU systems, video and 3D generation,
multimodal LLM training, speech generation, and explainable and robust multimodal reasoning; Chapters 161--166 treat
company-specific rounds: multi-level coding assessments, practical engineering and ML coding rounds, quizzes and timed tests,
the Amazon applied-scientist loop, and values interviews and technical talks. Chapters continue the numbering of the ML research interview reference (Chapters 1--67),
to which they refer for derivations. The originals, the preparation dialogue and the reader's annotated
copy are preserved; Appendices F and H record where each original chapter, mock and margin note is now treated.\par}
\end{titlepage}
'''

TITLE_COMBINED = r'''
\begin{titlepage}
\vspace*{18mm}
{\color{accent}\sffamily\large Mathematics / Statistics / Models / ML systems / System design / Algorithms\par}
\vspace{12mm}
{\color{ink}\sffamily\bfseries\fontsize{30}{36}\selectfont Machine Learning,\par System Design, and Coding\par Interview Reference\par}
\vspace{12mm}
{\Large Complete edition\par}
\vspace{5mm}{\large EDITION_DATE\par}
\vfill
{\large Derivations, reference implementations, worked problems, CUDA kernels,\par
system designs, algorithms with proofs, company-style mocks, and attributed course appendices.\par}
\vspace{12mm}
{\small Chapters 1--67: machine learning with its mathematics and statistics (the ML research interview
reference, final edition). Chapters 68--104: machine-learning system design. Chapters 105--129: data
structures, algorithms and coding interviews. Chapters 130--142: the complete system-design mock library.
Chapters 143--147: classic system design, SQL, computer systems, behavioural rounds and a coding problem bank; Chapters 148--150 implement classical ML,
deep-learning components, distributed training, RL and generative models from scratch; Chapters 151--152 treat
agentic AI engineering in production and reinforcement learning for vision and multimodal systems; Chapters 153--160
treat video, 3D, human pose, state estimation, real-time systems, multimodal LLMs, speech generation and trustworthy reasoning; Chapters 161--166
treat company-specific rounds: assessments, practical and ML coding, quizzes, the Amazon loop, values interviews and technical talks. VARIANT_NOTE\par}
\end{titlepage}
'''

EDITION_DATE = '18 November 2026'
READING_EDITION_DATE = '24 December 2026'
REWRITTEN = '1--5, 7--13, 16, 18, 19, 24, 30, 33--37, 44, 50, 51, 58, 68, 69, 72, 73, 76--79, 82, 88, 89, 91, 92, 94--96, 111--116, 119, 148--160'

def preamble(title_page, header, pdf_title, right_header, variant_note='', contents=CONTENTS,
             edition_date=EDITION_DATE):
    text = ml.PREAMBLE.replace(r'\emergencystretch=2em', r'\emergencystretch=3em'+'\n'+r'\tolerance=1800')
    # Keep the printed contents short. The independent PDF outline retains
    # every heading, with branches closed until the reader expands them.
    text = text.replace(r'\setcounter{tocdepth}{1}', r'\setcounter{tocdepth}{0}')
    text = text.replace('bookmarksopen=true', 'bookmarksopen=false')
    # The book class reserves only 1.5 em for chapter numbers, which makes
    # three-digit numbers touch their titles. Patch that specific allocation.
    text = text.replace(r'\makeatletter', r'''\usepackage{etoolbox}
\makeatletter
\patchcmd{\l@chapter}{1.5em}{2.8em}{}{\errmessage{Chapter contents indent changed}}''', 1)
    text = text.replace(r'\tableofcontents', contents)
    # titlesec/hyperref can place a bookmark before a heading's page break.
    # Reserve heading/body space before entering either section command, so
    # the automatic PDF destination and printed contents page agree.
    heading_space = r"""
\usepackage{needspace}
\let\BookSection\section
\renewcommand{\section}{\Needspace{7\baselineskip}\BookSection}
\let\BookSubsection\subsection
\renewcommand{\subsection}{\Needspace{6\baselineskip}\BookSubsection}
"""
    text = text.replace(r'\begin{document}', heading_space + r'\begin{document}', 1)
    title_page = title_page.replace('VARIANT_NOTE', variant_note)
    start = text.index(r'\begin{titlepage}'); end = text.index(r'\end{titlepage}') + len(r'\end{titlepage}')
    text = text[:start] + title_page.replace('EDITION_DATE', edition_date) + text[end:]
    text = text.replace(r'\fancyhead[L]{\small\sffamily ML Research Interview Reference}',
                        r'\fancyhead[L]{\small\sffamily '+header+'}')
    text = text.replace(r'\fancyhead[R]{\small\sffamily Final edition}', r'\fancyhead[R]{\small\sffamily '+right_header+'}')
    text = re.sub(r'pdftitle=\{[^}]*\}', 'pdftitle={'+pdf_title+'}', text)
    if 'pdftitle={'+pdf_title+'}' not in text or header not in text or right_header not in text:
        raise RuntimeError('ML preamble changed: update the substitutions in this build script')
    return text

def files_for(part, chapters=None, appendices=True):
    sd_chapters = sorted(list((SD/'chapters').glob('*.md')) + list((DSA/'chapters').glob('*.md')),
                         key=lambda p: int(p.name.split('-', 1)[0]))
    if chapters:
        sd_chapters = [p for p in sd_chapters if int(p.name[:p.name.index('-')]) in chapters]
    sd_appendices = sorted((SD/'appendices').glob('*.md')) + sorted((DSA/'appendices').glob('*.md'))
    if part == 'standalone':
        return sd_chapters + ([] if chapters or not appendices else sd_appendices)
    return ([RESEARCH_ROUTE, SD/'front/00-complete-edition.md'] + [p for p in sorted((ML/'chapters').glob('*.md')) if not p.name.startswith('00-')] + sd_chapters
            + ((sorted((ML/'appendices').glob('*.md')) + sd_appendices) if appendices else []))

def expand_includes(path):
    """The ML book's {{include:file|lang}} directive, resolved relative to the book owning the file."""
    book = REPO / path.relative_to(REPO).parts[0]
    def sub(m):
        target = (book / m[1]).resolve()
        if not target.is_relative_to(book.resolve()):
            raise ValueError(f'Include outside {book.name}: {m[1]}')
        return '\n```' + m[2] + '\n' + target.read_text() + '\n```\n'
    return re.sub(r'\{\{include:([^|}]+)\|([^}]+)\}\}', sub, path.read_text())

def chapter_number(path):
    match = re.match(r'(\d+)-', path.name)
    return int(match[1]) if match and path.parent.name == 'chapters' else None

def manuscript(part, page_map, chapters=None, appendices=True, attached_sources=False,
               reuse_typeset=False, public_draft=False):
    files = files_for(part, chapters, appendices)
    payload = [{'file': str(p.relative_to(REPO)),
                'source_sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
                'text': ml.normalize_heading_numbers(reading_text(p, appendices or public_draft))}
               for p in files]
    for source in payload:
        ml.check_math_delimiters(source['text'], source['file'])
    result = subprocess.run(['node', str(ML/'tools/parse-md.js')], input=json.dumps(payload),
                            text=True, capture_output=True, check=True)
    parsed = json.loads(result.stdout)
    renderer = Renderer([p['file'] for p in payload], page_map)
    if attached_sources:
        rights = json.loads((SD/'publication/source-rights-manifest.json').read_text())
        groups = {a['group'] for a in rights['documents']}
        # A group-level citation must not silently open a different surviving
        # document when part of a course is linked-only (e.g. excluded images).
        renderer.attached_source_ids = {group for group in groups
                                       if all(a['disposition']=='include complete original work'
                                              for a in rights['documents'] if a['group']==group)}
    parts = {n: title for n, title in ml.PARTS.items() if n < 68} if part == 'combined' else {}
    parts.update(SD_PARTS)
    body = []; main_started = False; appendix_started = False
    for source, path in zip(parsed, files):
        ml.safe_heading_tokens(source)
        if source['file'].startswith(('ml-interview-book/chapters/00-', 'ml-system-design-book/front/')):
            # Unnumbered front chapters: their sections are unnumbered too (no "0.1" headings).
            front = renderer.render(source)
            front = re.sub(
                r'^\\chapter\{([^\n{}]+)\}',
                lambda m: r'\chapter*{' + m[1] + r'}\phantomsection\addcontentsline{toc}{chapter}{' + m[1] + '}',
                front, count=1,
            )
            body.append(re.sub(r'\\(sub)?section\{', lambda m: '\\' + (m[1] or '') + 'section*{', front))
            if path == RESEARCH_ROUTE:
                body.append(CONTENTS)
            continue
        if not main_started:
            body.append(r'\mainmatter'); main_started = True
        number = chapter_number(path)
        if path.parent.name == 'appendices' and not appendix_started:
            appendix_started = True
            body.append(r'\appendix\titleformat{\chapter}[display]{\sffamily\bfseries\color{ink}\raggedright}'
                        r'{\large Appendix \thechapter}{8pt}{\huge}\part*{Appendices}\addcontentsline{toc}{part}{Appendices}')
            if part == 'standalone':
                body.append(r'\setcounter{chapter}{4}')
        if part == 'standalone' and number:
            # Keep the combined edition's part and chapter numbers in the standalone volume
            # (and in drafts of a few chapters).
            body.append(r'\setcounter{part}{%d}\setcounter{chapter}{%d}'
                        % (11 + sum(1 for k in SD_PARTS if k < number), number - 1))
        if number in parts:
            body.append(r'\part{'+parts[number]+'}')
        rendered = renderer.render(source)
        reference = re.search(r'\\section\{(?:Sources(?: and locators)?|References|Further reading|Primary references[^}]*)\}', rendered, re.I)
        if reference:
            rendered = rendered[:reference.end()]+r'\begingroup\small'+rendered[reference.end():]+r'\endgroup'
        body.append(rendered)
    if part == 'standalone':
        head = preamble(TITLE_STANDALONE, 'ML System Design and Coding Interview Reference',
                        'Machine Learning System Design and Coding Interview Reference', 'Parts XII--XXVII')
        name = 'ml-system-design-and-coding'
    else:
        note = ('Appendices A--D belong to the ML chapters, E--F to system design, G--H to coding; '
                'Appendix I explains the separately attributed eligible source collection.') if appendices else \
               ('This edition contains the teaching chapters and the reader annotations; the companion '
                'edition adds the editorial appendices and source guides.')
        route_target = common.label(RESEARCH_ROUTE.relative_to(REPO))
        cover = TITLE_COMBINED.replace(
            r'\vfill', r'\par\medskip\noindent\hyperlink{' + route_target
            + r'}{Research Scientist study route}\par\vfill', 1,
        )
        edition = 'Complete edition'
        date = EDITION_DATE
        if public_draft:
            edition = 'Interim reading edition'
            date = READING_EDITION_DATE
            cover = cover.replace('Complete edition', edition)
            cover = cover.replace('company-style mocks, and attributed course appendices',
                                  'company-style mocks, and worked exercises')
            note = ('This interim edition appears while the book is being rewritten for clarity. '
                    'Chapters ' + REWRITTEN + ' have been rewritten; the others keep the text of the '
                    '20 December edition with smaller corrections. Reader feedback and detailed human review are welcome.')
        head = preamble(cover, 'ML, System Design and Coding Interview Reference',
                        'Machine Learning, System Design, and Coding Interview Reference', edition, note,
                        contents='', edition_date=date)
        if public_draft:
            name = 'ai-research-interview-reference'
        else:
            name = 'complete-interview-reference' + ('-with-appendices' if appendices else '-chapters-only')
    tex = head + '\n'.join(body) + '\n\\end{document}\n'
    work = WORK/name; work.mkdir(parents=True, exist_ok=True)
    cache_path = work/'typeset-cache.json'
    if reuse_typeset:
        cache = json.loads(cache_path.read_text())
        expected = {'tex_sha256':hashlib.sha256(tex.encode()).hexdigest(),
                    'pdf_sha256':hashlib.sha256((work/'book.pdf').read_bytes()).hexdigest(),
                    'log_sha256':hashlib.sha256((work/'final-compile.txt').read_bytes()).hexdigest()}
        if cache != expected or (work/'book.tex').read_text() != tex:
            raise RuntimeError(f'Typeset cache changed or is stale: {work}; compile again')
        shutil.copyfile(work/'book.pdf', OUT/(name+'.pdf'))
        return payload, OUT/(name+'.pdf')
    (work/'book.tex').write_text(tex)
    # A cancelled TeX process can truncate navigation files. Start from clean
    # auxiliaries and require convergence after at least two successful passes.
    # Never trust an old log as evidence for a new build.
    for extension in ('aux', 'toc', 'out'):
        (work/('book.'+extension)).unlink(missing_ok=True)
    for old_log in work.glob('compile-*.txt'):
        old_log.unlink()
    converged = False
    for run in range(4):
        before = [(work/('book.'+ext)).read_bytes() if (work/('book.'+ext)).exists() else b''
                  for ext in ('toc', 'out')]
        # The appendix edition outgrew TeX Live's default 5,000,000-word main memory at
        # 152 chapters; extra_mem_bot enlarges it at run time without changing the output.
        env = dict(os.environ, extra_mem_bot=os.environ.get('extra_mem_bot', '10000000'))
        proc = subprocess.run(['xelatex', '-interaction=nonstopmode', '-halt-on-error', '-file-line-error',
                               f'-output-directory={work}', str(work/'book.tex')], cwd=REPO, text=True,
                              capture_output=True, env=env)
        (work/f'compile-{run+1}.txt').write_text(proc.stdout+'\n'+proc.stderr)
        if proc.returncode:
            raise RuntimeError(f'TeX failed: inspect {work}/compile-{run+1}.txt\n'+proc.stdout[-5000:])
        after = [(work/('book.'+ext)).read_bytes() for ext in ('toc', 'out')]
        if run >= 1 and before == after:
            (work/'final-compile.txt').write_text(proc.stdout+'\n'+proc.stderr)
            converged = True
            break
    if not converged:
        raise RuntimeError(f'Contents/bookmarks did not converge: {work}')
    cache_path.write_text(json.dumps({
        'tex_sha256':hashlib.sha256(tex.encode()).hexdigest(),
        'pdf_sha256':hashlib.sha256((work/'book.pdf').read_bytes()).hexdigest(),
        'log_sha256':hashlib.sha256((work/'final-compile.txt').read_bytes()).hexdigest()},indent=2)+'\n')
    shutil.copyfile(work/'book.pdf', OUT/(name+'.pdf'))
    return payload, OUT/(name+'.pdf')

def check_laboratory_evidence(paths, root=SD):
    records = {r['file']: r for r in json.loads((root/'audit/code-checks.json').read_text())} \
        if (root/'audit/code-checks.json').exists() else {}
    for path in paths:
        blocks = re.findall(r'^```python[^\n]*\n(.*?)^```', path.read_text(), re.M | re.S)
        if not blocks:
            continue
        record = records.get(str(path.relative_to(root)), {})
        code_hash = hashlib.sha256('\n\n'.join(blocks).encode()).hexdigest()
        if record.get('python_code_sha256') != code_hash or record.get('execution', {}).get('status') != 'pass':
            raise RuntimeError(f"Run {root.name}/tools/check_code.py {path.name.split('-', 1)[0]}: "
                               'missing, stale, or failing laboratory evidence')


def reading_text(path, appendices):
    text = expand_includes(path)
    if not appendices and path.parent.name == 'chapters':
        # References are provided by the companion edition. The teaching/practice
        # text and every executable laboratory remain identical in both editions.
        text = re.split(r'\n## (?:Further reading|Sources(?: and locators)?|References|Primary references[^\n]*)\s*\n', text, flags=re.I)[0] + '\n'
    return text


def source_urls():
    result = {}
    for book in (ML, SD, DSA):
        for group in json.loads((book/'sources/library.json').read_text()):
            result[group['id']] = group['source_page']
    for asset in json.loads((ML/'sources/manifest.json').read_text())['assets']:
        result[asset['id']] = asset['url']
    return result


def add_reader_notes(path):
    """Retain the actual ink and highlight annotation objects, not flattened pictures."""
    from pypdf.generic import NumberObject
    writer = PdfWriter(); writer.append(path)
    notes = [(ML/'archive/revision-6-original.pdf', 'ML reader notes'),
             (REPO/'DSA-book/DSA_Interview_Reference_2026_Definitive_Edition_5.pdf', 'DSA reader notes')]
    records = []
    for source, label in notes:
        reader = PdfReader(source)
        selected = []
        annotations = 0
        for i, page in enumerate(reader.pages):
            own = [a.get_object() for a in page.get('/Annots', [])
                   if a.get_object().get('/Subtype') != '/Link']
            if own:
                selected.append(i); annotations += len(own)
        offset = len(writer.pages)
        parent = writer.add_outline_item(label + ': original annotated pages', offset)
        # Named internal links on isolated original pages could lead outside the
        # excerpt. Reader annotations are retained; navigation links are removed.
        writer.append(reader, pages=selected, import_outline=False)
        for j, original in enumerate(selected):
            page = writer.pages[offset+j]
            retained = ArrayObject(a for a in page.get('/Annots', [])
                                   if a.get_object().get('/Subtype') != '/Link')
            page[NameObject('/Annots')] = retained
            writer.add_outline_item(f'{label}: original PDF page {original+1}', offset+j, parent=parent)
            writer.add_named_destination(f'NOTE-{source.parent.name}-{original+1}', offset+j)
        records.append({'file':str(source.relative_to(REPO)), 'sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                        'start_pdf_page':offset+1, 'original_pages':[i+1 for i in selected], 'annotations':annotations})
    writer.add_metadata({'/Title':'Machine Learning, System Design, and Coding Interview Reference',
                         '/Subject':'Complete edition; ML 1-67, system design 68-104, DSA 105-129, mock library 130-142, general design, SQL, systems, behavioural and coding bank 143-147, ML implementation 148-150, role tracks 151-160, company-specific rounds 161-166'})
    from pdf_navigation import configure_writer_navigation
    navigation = configure_writer_navigation(writer)
    temp = path.with_suffix('.notes.pdf')
    with temp.open('wb') as stream: writer.write(stream)
    temp.replace(path)
    return records, navigation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--public-draft', action='store_true',
                        help='Build the editorial PDF with chapter citations and without attachments')
    parser.add_argument('--manuscript-only', action='store_true',
                        help='Layout-check build without appending the large source collection')
    parser.add_argument('--reuse-typeset', action='store_true',
                        help='Reuse converged TeX/PDF/log only when exact cached hashes match generated TeX')
    parser.add_argument('--typeset-only', action='store_true',
                        help='Compile exact final-edition TeX and hash-bound caches; defer notes/source assembly')
    parser.add_argument('--typeset-variant', choices=('chapters-only','with-appendices'),
                        help='With --typeset-only, compile just one intermediate cache')
    args = parser.parse_args()
    if args.public_draft and (args.manuscript_only or args.typeset_variant):
        parser.error('--public-draft already selects its publication material')
    if args.typeset_only and args.manuscript_only:
        parser.error('--typeset-only and --manuscript-only serve different purposes')
    if args.typeset_variant and not args.typeset_only:
        parser.error('--typeset-variant requires --typeset-only; final builds always produce both editions')
    WORK.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    for root in (ML, SD, DSA):
        evidence_paths = list((root/'chapters').glob('*.md'))
        if not args.public_draft:
            evidence_paths += list((root/'appendices').glob('*.md'))
        check_laboratory_evidence(evidence_paths, root)
    report = {'edition': READING_EDITION_DATE if args.public_draft else EDITION_DATE,
              'base_commit':('e2f28f90ea739549ffdc05ee4e62ba4d69fda5c9' if args.public_draft
                             else '61b22beb31b4be8321cf97f9af449a5dd2d22f29'),
              'chapters':LAST_CHAPTER, 'outputs':{}, 'variants':{}}
    report['diagram_sha256'] = {str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest()
                               for book in (ML,SD,DSA) for p in (book/'diagrams').glob('*.pdf')}
    report['build_tools_sha256'] = {str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in (Path(__file__), ML/'tools/build.py', ML/'tools/parse-md.js',
                                              REPO/'tools/build_manual.py', SD/'tools/attach_publication_sources.py',
                                              SD/'tools/publication_sources.py', SD/'tools/publication_figures.py',
                                              SD/'tools/system_architecture_figures.py', ML/'tools/check_code.py',
                                              SD/'tools/pdf_navigation.py',
                                              SD/'tools/check_code.py', DSA/'tools/check_code.py',
                                              SD/'tools/verify_complete.py')}
    report['included_files_sha256'] = {}
    for path in files_for('combined', appendices=not args.public_draft):
        book = REPO/path.relative_to(REPO).parts[0]
        for include in re.findall(r'\{\{include:([^|}]+)\|[^}]+\}\}', path.read_text()):
            dependency = (book/include).resolve()
            if not dependency.is_relative_to(book.resolve()):
                raise ValueError('Include outside owning book')
            report['included_files_sha256'][str(dependency.relative_to(REPO))] = hashlib.sha256(dependency.read_bytes()).hexdigest()
    report['source_catalogs_sha256'] = {str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest()
                                        for p in [ML/'sources/manifest.json', SD/'publication/source-rights-manifest.json', *[b/'sources/library.json' for b in (ML,SD,DSA)]]}
    for appendices in (False,) if args.public_draft else (False, True):
        if args.typeset_variant and appendices != (args.typeset_variant=='with-appendices'):
            continue
        payload, pdf = manuscript('combined', source_urls(), appendices=appendices,
                                  attached_sources=appendices and not args.manuscript_only,
                                  reuse_typeset=args.reuse_typeset, public_draft=args.public_draft)
        if args.typeset_only:
            continue
        if args.public_draft:
            from pdf_navigation import configure_navigation
            notes, navigation = [], configure_navigation(pdf)
        else:
            notes, navigation = add_reader_notes(pdf)
        collection = None
        if appendices and not args.manuscript_only:
            from attach_publication_sources import assemble
            collection = assemble(pdf)
            navigation = collection['navigation']
        report['variants'][pdf.name] = {
            'sources_sha256':{p['file']:p['source_sha256'] for p in payload},
            'reader_notes':notes, 'appendices':appendices, 'references':appendices or args.public_draft,
            'source_collection':collection, 'navigation':navigation}
        if not args.public_draft:
            report['variants'][pdf.name]['words'] = sum(len(p['text'].split()) for p in payload)
        report['outputs'][pdf.name] = {'pages':len(PdfReader(pdf).pages), 'bytes':pdf.stat().st_size,
                                       'sha256':hashlib.sha256(pdf.read_bytes()).hexdigest()}
        report['outputs'][pdf.name]['tracked_pdf'] = pdf.stat().st_size < 90_000_000
        if args.public_draft:
            continue
        if report['outputs'][pdf.name]['tracked_pdf']:
            shutil.copyfile(pdf, SD/'pdf'/pdf.name)
        else:
            # GitHub's per-file limit is 100 MB. The final collection is a
            # release artifact; never leave a smaller stale file at its name.
            (SD/'pdf'/pdf.name).unlink(missing_ok=True)
    if args.typeset_only:
        print('Editorial draft TeX cache compiled.' if args.public_draft else
              'Final-edition TeX caches compiled; run --reuse-typeset to assemble both reading editions.')
        return
    (OUT/'build-report.json').write_text(json.dumps(report,indent=2)+'\n')
    if not args.public_draft:
        (SD/'pdf/build-report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'outputs':report['outputs'], 'chapters':LAST_CHAPTER},indent=2))

if __name__ == '__main__':
    main()
