"""Generate GitHub reading pages for chapters that are too heavy for one page on GitHub.

In the two machine-learning books the reason is the mathematics, of which GitHub renders only a limited amount.
In dsa-book it is the length: a chapter with many programs and step tables opens slowly as one page.

The chapter file in <book>/chapters/ stays the single source for editing and for the PDF, where <book> is
ml-interview-book, ml-system-design-book or dsa-book. This script splits it at existing section headings into linked
pages under <book>/reading/, with a landing page per chapter and previous/next links. A level-2 section stays on one page unless it
alone exceeds the page budget; then it is split at its level-3 headings, so each derivation stays
together with its worked example and code.

Usage:
    python tools/build_reading_pages.py           # regenerate the pages
    python tools/build_reading_pages.py --check   # fail if the pages are missing or out of date
"""
import argparse
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLIT = {
    'ml-interview-book': ['01-linear-algebra', '03-probability-information', '04-statistics-experiments-causality',
                          '08-kernels-svm-knn-bayes', '10-clustering-mixtures-dimensionality',
                          '12-learning-theory-scaling', '15-recurrent-networks', '19-state-space-linear-recurrence-ode', '22-generative-modelling-vae',
                          '24-diffusion-score-flow-matching',
                          '61-probability-logic-estimation'],
    'ml-system-design-book': ['148-classical-ml-from-scratch',
                              '152-reinforcement-learning-vision-multimodal', '155-state-estimation-slam-vio'],
    'dsa-book': ['111-arrays-hashing-two-pointers-windows', '112-linked-lists-stacks-queues-monotonic'],
}
# GitHub stopped rendering mathematics on pages near 2,000 units of this measure in October 2026 tests,
# and the repository checker fails pages above 1,900. The pages aim well below both, so that a later
# edit can add equations without breaking a page.
PAGE_BUDGET = 1500
# Characters on one page, for the chapters of dsa-book only.
LENGTH_BUDGET = 70_000
FENCE = re.compile(r'^(```|~~~)')


def math_cost(text):
    """Sum over formulas of (number of opening braces + 1), the measure used by the repository checker."""
    fenced_math = re.findall(r'^[ \t]*```math[ \t]*\n(.*?)\n[ \t]*```[ \t]*$', text, flags=re.S | re.M)
    text = re.sub(r'^[ \t]*(```|~~~).*?^[ \t]*\1[^\n]*$', '', text, flags=re.S | re.M)
    protected = re.findall(r'\$`([^`\n]*)`\$', text)             # GitHub's protected inline form
    text = re.sub(r'\$`[^`\n]*`\$', ' ', text)
    text = re.sub(r'`[^`\n]*`', '', text)
    display = re.findall(r'\$\$(.*?)\$\$', text, flags=re.S)
    text = re.sub(r'\$\$.*?\$\$', '', text, flags=re.S)
    inline = re.findall(r'\$([^$\n]+?)\$', text)
    return sum(f.count('{') + 1 for f in display + inline + protected + fenced_math)


def blocks(lines, prefix):
    """Split lines at headings that start with `prefix`, ignoring fenced code. Returns (preamble, [(heading, lines)])."""
    pre, parts, fenced = [], [], False
    for line in lines:
        if FENCE.match(line):
            fenced = not fenced
        if not fenced and line.startswith(prefix):
            parts.append((line[len(prefix):].strip(), [line]))
        elif parts:
            parts[-1][1].append(line)
        else:
            pre.append(line)
    return pre, parts


def fits(text, book):
    return math_cost(text) <= PAGE_BUDGET and (book != 'dsa-book' or len(text) <= LENGTH_BUDGET)


def units(section_heading, section_lines, book):
    """A level-2 section as one unit, or as level-3 units when it alone exceeds the budget."""
    text = ''.join(section_lines)
    if fits(text, book):
        return [dict(sections=[section_heading], text=text, continues=None)]
    pre, subs = blocks(section_lines, '### ')
    if not subs:
        raise SystemExit(f'section "{section_heading}" exceeds the page budget and has no ### headings to split at')
    out = []
    for i, (heading, sub_lines) in enumerate(subs):
        body = (''.join(pre) if i == 0 else '') + ''.join(sub_lines)
        if not fits(body, book):
            raise SystemExit(f'subsection "{heading}" of "{section_heading}" alone exceeds the page budget')
        out.append(dict(sections=[f'{section_heading} › {heading}' if i else section_heading], text=body,
                        continues=section_heading if i else None))
    return out


def pack(all_units, book):
    pages, current = [], None
    for unit in all_units:
        if current and fits(current['text'] + unit['text'], book):
            current['text'] += unit['text']
            current['sections'] += unit['sections']
        else:
            current = dict(sections=list(unit['sections']), text=unit['text'], continues=unit['continues'])
            pages.append(current)
    return pages


def rewrite_links(text, page_dir, chapters):
    """Re-anchor relative links, which were written relative to the chapters directory."""
    def fix(match):
        label, target = match.group(1), match.group(2)
        if re.match(r'[a-zA-Z][a-zA-Z0-9+.-]*:', target) or target.startswith('#'):
            return match.group(0)
        path, _, anchor = target.partition('#')
        new = os.path.relpath(os.path.normpath(chapters / path), page_dir).replace(os.sep, '/')
        return f'{label}({new}{"#" + anchor if anchor else ""})'
    # Fenced code stays as it is: an expression such as f[i](x) is not a link.
    pieces = re.split(r'(^```.*?^```[ \t]*$)', text, flags=re.S | re.M)
    return ''.join(piece if piece.startswith('```') else re.sub(r'(!?\[[^\]]*\])\(([^)\s]+)\)', fix, piece)
                   for piece in pieces)


def plain(heading):
    return re.sub(r'\s+', ' ', heading).strip()


def entry(heading, page):
    """A contents entry linking to the page, and to the heading's anchor when GitHub's anchor is predictable."""
    text = plain(heading.split(' › ')[-1])
    if '$' in text or '`' in text:
        return f'[{plain(heading)}]({page})'
    slug = re.sub(r'[^\w\- ]', '', text.lower()).replace(' ', '-')
    return f'[{plain(heading)}]({page}#{slug})'


def generate(book, stem):
    chapters = ROOT / book / 'chapters'
    source = chapters / f'{stem}.md'
    lines = source.read_text().splitlines(keepends=True)
    if not lines[0].startswith('# '):
        raise SystemExit(f'{source} does not start with a level-1 title')
    title, number = lines[0][2:].strip(), int(stem.split('-')[0])
    intro, sections = blocks(lines[1:], '## ')
    pages = pack([u for heading, body in sections for u in units(heading, body, book)], book)
    out_dir = ROOT / book / 'reading' / stem
    rel_source = os.path.relpath(source, out_dir).replace(os.sep, '/')
    stamp = f'<!-- Generated by tools/build_reading_pages.py from {book}/chapters/{stem}.md. Edit the chapter, not this page. -->\n'
    names = [f'part-{i + 1:02d}.md' for i in range(len(pages))]
    files = {}
    landing = [stamp, f'# Chapter {number}. {title}\n\n',
               ('This chapter is long and opens slowly as one page, so it is split into ' if book == 'dsa-book' else
                'GitHub renders only a limited amount of mathematics on one page, so this chapter is split into ') +
               f'{len(pages)} reading pages here. The [complete chapter]({rel_source}) is the same text in one file, '
               f'used for editing and for the PDF, where it is Chapter {number}.\n\n',
               rewrite_links(''.join(intro).strip('\n'), out_dir, chapters) + '\n\n', '## Contents\n\n']
    for i, page in enumerate(pages):
        items = [f'   - {entry(s, names[i])}\n' for s in page['sections']]
        if book == 'dsa-book':
            # Readers look for a problem by its name, so the contents list the problems too.
            text = re.sub(r'^```.*?^```', '', page['text'], flags=re.S | re.M)
            items = [('   - ' if level == '##' else '     - ') + entry(heading, names[i]) + '\n'
                     for level, heading in re.findall(r'^(###?) (.+)$', text, flags=re.M)]
        landing.append(f'{i + 1}. Part {i + 1}\n' + ''.join(items))
    files['README.md'] = ''.join(landing)
    for i, page in enumerate(pages):
        links = ([f'[← Previous: part {i}]({names[i - 1]})'] if i else []) + ['[Chapter contents](README.md)'] + \
                ([f'[Next: part {i + 2} →]({names[i + 1]})'] if i + 1 < len(pages) else [])
        nav = ' · '.join(links) + '\n'
        head = [stamp, f'# Chapter {number}. {title}\n\n', f'*Part {i + 1} of {len(pages)}.* ' + nav + '\n']
        if page['continues']:
            head.append(f'*This page continues the section “{plain(page["continues"])}”.*\n\n')
        body = rewrite_links(page['text'], out_dir, chapters).rstrip('\n') + '\n\n'
        files[names[i]] = ''.join(head) + body + '---\n\n' + nav
    return out_dir, files


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', action='store_true', help='verify that the pages are current without writing')
    args = parser.parse_args()
    stale = []
    for book, stem in [(b, s) for b, stems in SPLIT.items() for s in stems]:
        out_dir, files = generate(book, stem)
        existing = {p.name for p in out_dir.glob('*.md')} if out_dir.exists() else set()
        for name, text in files.items():
            path = out_dir / name
            if args.check:
                if not path.exists() or path.read_text() != text:
                    stale.append(str(path.relative_to(ROOT)))
            else:
                out_dir.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
        for name in existing - set(files):
            if args.check:
                stale.append(str((out_dir / name).relative_to(ROOT)))
            else:
                (out_dir / name).unlink()
        costs = ', '.join(f'{n} {math_cost(t)}' for n, t in files.items())
        print(f'{stem}: {len(files) - 1} pages; math cost {costs}')
    if stale:
        print('out of date:', *stale, sep='\n  ')
        sys.exit(1)


if __name__ == '__main__':
    main()
