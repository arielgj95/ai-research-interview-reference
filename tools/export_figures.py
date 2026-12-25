#!/usr/bin/env python3
"""Export every diagram PDF as an SVG beside it, so that GitHub can show the figure.

Chapters link to the .svg file. The PDF builder uses the .pdf file with the same name.
With --check, report missing exports and chapters that still embed a PDF.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def export(pdf):
    svg = pdf.with_suffix('.svg')
    subprocess.run(['pdftocairo', '-svg', str(pdf), str(svg)], check=True)
    text = svg.read_text()
    # A white ground keeps black lines and labels readable in GitHub's dark theme.
    text, count = re.subn(r'(<svg [^>]*>)',
                          r'\1\n<rect width="100%" height="100%" fill="white"/>',
                          text, count=1)
    if count != 1:
        raise ValueError(f'No svg element in {svg}')
    svg.write_text(text)


def main():
    figures = sorted(ROOT.glob('*/diagrams/*.pdf'))
    if '--check' not in sys.argv:
        for pdf in figures:
            export(pdf)
    problems = [f'Missing export: {p.with_suffix(".svg").relative_to(ROOT)}'
                for p in figures if not p.with_suffix('.svg').exists()]
    for page in sorted(ROOT.glob('*/chapters/**/*.md')):
        for target in re.findall(r'!\[[^\]]*\]\(([^)]+)\)', page.read_text()):
            if target.endswith('.pdf') or not (page.parent/target).exists():
                problems.append(f'{page.relative_to(ROOT)}: {target}')
    print('\n'.join(problems) or f'{len(figures)} figures exported and linked')
    return bool(problems)


if __name__ == '__main__':
    sys.exit(main())
