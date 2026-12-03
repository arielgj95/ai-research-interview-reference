"""Generate the source-appendix guide and the per-chapter reading sections.

The curated data live in mathematical-manual/source-library/guide.json: a
description of every appended source and, for each manual chapter, the sections
of appended books that develop it further. Section titles are resolved to page
numbers through the bookmarks of the built source appendix, so the source PDF
(output/pdf/mathematical-manual-sources.pdf) must exist.

Linked-only books (not reproduced, for licensing reasons) are listed in the
"linked" map of guide.json with the URL of the author's PDF. Their chapter titles
are resolved to pages through the PDF's own bookmarks, read from a local cache
(output/pdf/source-cache/linked, gitignored, downloaded on first use for page
lookup only), and rendered as external links of the form URL#page=N. An item may
also give the page explicitly as a third element, for PDFs without bookmarks.

The "sections" map of guide.json attaches source pointers to individual sections
of a chapter; each becomes a short paragraph at the end of that section.

Usage: python3 tools/source_guide.py   (rewrites appendix-guide.md, the
"Reading in the source appendix" section of every mapped chapter, and the
section-level pointers)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANUAL = ROOT/'mathematical-manual'
SOURCES = ROOT/'output/pdf/mathematical-manual-sources.pdf'
GUIDE = MANUAL/'source-library/guide.json'
GUIDE_MD = 'source-library/appendix-guide.md'
SECTION = '## Reading in the source appendix'
POINTER = '*Further reading for this section:*'
LINKED_CACHE = ROOT/'output/pdf/source-cache/linked'
SKIP = re.compile(r'^(contents|preface|acknowledg|about the author|photo credits|colophon|index|symbol index|notation index|list of notation|bibliography|references|back matter|title page|blank page|further reading|features of the text|students!|instructors!|how to use|graphics and technology|note to the reader|$)', re.I)


def slug(text):
    return re.sub(r'\s+', '-', re.sub(r'[^\w\s-]', '', text.lower())).strip('-')


def load_outline(path=SOURCES):
    """Return the appendix bookmarks as (depth, page, title); depth 0 are collections."""
    from pypdf import PdfReader
    import logging
    logging.getLogger('pypdf').setLevel(logging.ERROR)
    reader = PdfReader(path)
    out = []
    def walk(items, depth):
        for item in items:
            if isinstance(item, list):
                walk(item, depth+1)
            else:
                try:
                    page = reader.get_destination_page_number(item)+1
                except Exception:
                    page = None
                out.append((depth, page, item.title.strip()))
    walk(reader.outline, 0)
    return out


def groups(outline):
    """Map each collection ID to its bookmark slice and starting page."""
    result = {}
    current = None
    for entry in outline:
        depth, page, title = entry
        if depth == 0:
            match = re.match(r'(A\d{2,3}) - (.*)', title)
            current = match.group(1) if match else None
            if current:
                result[current] = dict(title=match.group(2), page=page, entries=[])
        elif current:
            result[current]['entries'].append(entry)
    return result


def resolve(group_map, ident, title):
    """Page of a section title (or '*' for the collection start) in the appendix."""
    group = group_map.get(ident)
    if not group:
        return None
    if title == '*':
        return group['page']
    for depth in (2, 1, 3, 4):
        for d, page, entry in group['entries']:
            if d == depth and entry == title:
                return page
    return None


_linked_outlines = {}


def linked_outline(ident, url):
    """(depth, page, title) bookmarks of a linked-only PDF, cached locally."""
    if ident in _linked_outlines:
        return _linked_outlines[ident]
    from pypdf import PdfReader
    import logging
    logging.getLogger('pypdf').setLevel(logging.ERROR)
    path = LINKED_CACHE/f'{ident}.pdf'
    if not path.exists():
        import requests
        response = requests.get(url, timeout=(15, 120), headers={'User-Agent': 'Mozilla/5.0'})
        response.raise_for_status()
        if not response.content.lstrip().startswith(b'%PDF'):
            raise SystemExit(f'Linked source {ident} did not return a PDF: {url}')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    reader = PdfReader(path)
    out = []
    def walk(items, depth):
        for item in items:
            if isinstance(item, list):
                walk(item, depth+1)
            else:
                try:
                    page = reader.get_destination_page_number(item)+1
                except Exception:
                    page = None
                out.append((depth, page, item.title.strip()))
    walk(reader.outline, 0)
    _linked_outlines[ident] = out
    return out


def resolve_linked(data, ident, item):
    """External URL with page fragment for a linked-only source item."""
    url = data['linked'][ident]
    if len(item) > 2:
        return f'{url}#page={item[2]}'
    title = item[1]
    for depth, page, entry in linked_outline(ident, url):
        if entry == title and page:
            return f'{url}#page={page}'
    raise SystemExit(f'Unresolved linked section {ident}: {title}')


def link_items(rel, items, data, group_map, manifest_titles):
    """Markdown fragments, grouped by source, for a list of guide items."""
    by_group = {}
    for item in items:
        by_group.setdefault(item[0], []).append(item)
    guide_link = relative(rel, GUIDE_MD)
    out = []
    for ident, group in by_group.items():
        if ident in data.get('linked', {}):
            name = data.get('linked_titles', {}).get(ident, ident)
            parts = [f'[{item[1]}]({resolve_linked(data, ident, item)})' for item in group]
            out.append((ident, name+' (linked, not reproduced)', parts))
            continue
        name = manifest_titles.get(ident, ident)
        anchor = guide_link+'#'+slug(f'{ident} {name}')
        parts = []
        for item in group:
            title = item[1]
            if title == '*':
                parts.append(f'[the complete collection]({anchor})')
            else:
                if resolve(group_map, ident, title) is None:
                    raise SystemExit(f'Unresolved source section {ident}: {title} (in {rel})')
                parts.append(f'[{title}]({anchor})')
        out.append((ident, name, parts))
    return out


def chapter_title(rel):
    text = (MANUAL/rel).read_text()
    return text.splitlines()[0].lstrip('# ').strip()


def relative(from_rel, to_rel):
    import os
    return os.path.relpath(MANUAL/to_rel, (MANUAL/from_rel).parent).replace(os.sep, '/')


def reading_section(rel, items, data, group_map, manifest_titles):
    """Markdown body for a chapter's reading section."""
    guide_link = relative(rel, GUIDE_MD)
    paragraphs = [SECTION, '', 'The following parts of the appended sources develop this chapter further. In the PDF edition each title links to its first page; the [guide to the source appendix]('+guide_link+') describes every source. Books marked as linked are not reproduced; their titles link to the corresponding page of the author\'s own PDF.', '']
    for ident, name, parts in link_items(rel, items, data, group_map, manifest_titles):
        paragraphs.append(f'**{ident}, {name}.** '+'; '.join(parts)+'.')
        paragraphs.append('')
    return '\n'.join(paragraphs).rstrip()+'\n'


def section_pointers(text, rel, sections, data, group_map, manifest_titles):
    """Insert (or refresh) a pointer paragraph at the end of each mapped section."""
    text = re.sub(r'\n'+re.escape(POINTER)+r'[^\n]*\n', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    for heading, items in sections.items():
        match = re.search(r'^(#{2,4}) '+re.escape(heading)+r'\s*$', text, re.M)
        if not match:
            raise SystemExit(f'Section not found in {rel}: {heading}')
        level = len(match.group(1))
        nxt = re.search(r'^#{2,%d} ' % level, text[match.end():], re.M)
        end = match.end()+nxt.start() if nxt else len(text)
        fragments = [f'{ident}: '+'; '.join(parts) for ident, name, parts in link_items(rel, items, data, group_map, manifest_titles)]
        line = POINTER+' '+'. '.join(fragments)+'.'
        body = text[:end].rstrip('\n')
        text = body+'\n\n'+line+'\n\n'+text[end:].lstrip('\n')
    return text


def replace_section(text, body):
    if SECTION in text:
        start = text.index(SECTION)
        rest = text[start+len(SECTION):]
        nxt = re.search(r'\n## ', rest)
        end = start+len(SECTION)+(nxt.start()+1 if nxt else len(rest))
        return text[:start]+body+('\n'+text[end:] if nxt else '')
    return text.rstrip()+'\n\n'+body


def main():
    data = json.loads(GUIDE.read_text())
    manifest = json.loads((MANUAL/'source-library/modern-assets.json').read_text())
    outline = load_outline()
    group_map = groups(outline)
    titles = {}
    for asset in manifest['assets']:
        if asset['status'] == 'included':
            titles.setdefault(asset['course_id'], asset['course_title'])
    used = {}
    for rel, items in data['chapters'].items():
        for item in items:
            ident = item[0]
            if rel not in used.setdefault(ident, []):
                used[ident].append(rel)
        path = MANUAL/rel
        text = replace_section(path.read_text(), reading_section(rel, items, data, group_map, titles))
        text = section_pointers(text, rel, data.get('sections', {}).get(rel, {}), data, group_map, titles)
        path.write_text(text)
    lines = ['# Guide to the source appendix', '',
             'The source appendix reproduces complete, openly licensed books, course notes, and lecture slides, unchanged and with their original authorship and licenses. This guide describes each source: its level, what it covers, when to use it, which chapters of this book point to it, and its contents. Appendix page numbers refer to the separate source-appendix PDF; in the combined edition every title is a link, and its page number is the combined-book page.', '',
             'Sources fall into three kinds. Complete textbooks give full proofs and exercises. Complete lecture notes follow a single course. Lecture slides give a fast visual review and are best read after the corresponding chapter. Sources that may not be redistributed are listed at the end with links.', '']
    for ident in sorted(group_map, key=lambda i: int(i[1:])):
        group = group_map[ident]
        info = data['groups'].get(ident, {})
        name = titles.get(ident, group['title'])
        docs = [a for a in manifest['assets'] if a['course_id'] == ident and a['status'] == 'included']
        lines.append(f'## {ident} {name}')
        lines.append('')
        if docs:
            first = docs[0]
            lines.append(f"**Authors.** {first.get('authors') or 'Yury Polyanskiy and Yihong Wu'}. **Version.** {first.get('version','')}. **License.** {first.get('license_basis','')}. **Level.** {info.get('level','')}.")
            lines.append('')
        if info:
            lines.append(info['about']+' '+info['use'])
            lines.append('')
        if ident in used:
            links = [f'[{chapter_title(rel)}]({relative(GUIDE_MD, rel)})' for rel in used[ident]]
            lines.append('**Used in.** '+'; '.join(links)+'.')
            lines.append('')
        contents = []
        documents = [e for e in group['entries'] if e[0] == 1]
        for doc in documents:
            subs = [e for e in group['entries'] if e[0] == 2 and doc[1] is not None and e[1] is not None and e[1] >= doc[1]]
            nxt = [d[1] for d in documents if d[1] is not None and doc[1] is not None and d[1] > doc[1]]
            if nxt:
                subs = [e for e in subs if e[1] < min(nxt)]
            subs = [e for e in subs if not SKIP.match(e[2])]
            entry = f'*{doc[2]}* (appendix p. {doc[1]})'
            if subs:
                entry += ': '+'; '.join(f'{t} ({p})' for _, p, t in subs)
            contents.append(entry+'.')
        if contents:
            lines.append('**Contents.** '+' '.join(contents))
            lines.append('')
    lines.append('## Linked sources')
    lines.append('')
    lines.append('These references are freely readable from their authors or publishers but are not reproduced here, because permission to redistribute them has not been established. Each is cited in the chapters it supports.')
    lines.append('')
    seen = set()
    for item in manifest.get('linked_sources', []):
        key = (item['course_id'], item['title'])
        if key in seen:
            continue
        seen.add(key)
        entry = f"**{item['course_id']}.** [{item['title']}]({item['url']}). {item.get('version','')}."
        if item['course_id'] in used:
            entry += ' **Used in.** '+'; '.join(f'[{chapter_title(rel)}]({relative(GUIDE_MD, rel)})' for rel in used[item['course_id']])+'.'
        lines.append(entry)
        lines.append('')
    (MANUAL/GUIDE_MD).write_text('\n'.join(lines).rstrip()+'\n')
    print(f'Wrote {GUIDE_MD} with {len(group_map)} collections; updated {len(data["chapters"])} chapters and {sum(len(v) for v in data.get("sections", {}).values())} section pointers')


if __name__ == '__main__':
    main()
