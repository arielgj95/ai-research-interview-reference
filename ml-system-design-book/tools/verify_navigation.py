"""Verify the compact printed contents and expandable outline in both editions."""
from pathlib import Path
import hashlib
import json
import re
import pymupdf as fitz
from pypdf import PdfReader
import pypdf.generic._base as _pypdf_base
from pdf_navigation import children

_pypdf_base.NumberObject._LENGTH_LIMIT = 4096
ROOT = Path(__file__).resolve().parents[2]
SD = ROOT/'ml-system-design-book'
OUT = ROOT/'output/pdf/ml-system-design-book'


def main():
    build = json.loads((SD/'pdf/build-report.json').read_text())
    errors = []; results = {}
    for name, variant in build['variants'].items():
        path = OUT/name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != build['outputs'][name]['sha256']:
            errors.append('PDF differs from build: '+name)
        doc = fitz.open(path)
        route_title = 'Research Scientist study route'
        orientation_title = 'A reference for learning, implementation, and interview practice'
        front_bookmarks = {title: page - 1 for level, title, page in doc.get_toc() if level == 1}
        route = front_bookmarks.get(route_title, -1)
        contents = next(i for i in range(1, 20) if doc[i].get_text().startswith('Contents\n'))
        front = next(i for i in range(min(80, len(doc))) if doc[i].get_text().startswith(
            'A reference for learning, implementation, and'))
        if not 0 < front - contents <= 10:
            errors.append('Printed contents exceeds ten pages: '+name)
        if not 0 < route < contents or not doc[route].get_text().startswith(route_title):
            errors.append('Research Scientist study route is missing before the contents: '+name)
        if front_bookmarks.get(orientation_title) != front:
            errors.append('Missing orientation bookmark: '+name)
        if route not in {link.get('page') for link in doc[0].get_links()}:
            errors.append('Cover does not link to the research route: '+name)
        route_destinations = {link.get('page') for link in doc[route].get_links()} if route >= 0 else set()
        expected_route_headings = (
            'Confidence intervals and the bootstrap', 'Paper critique', 'Simulation set A',
            'From a paper to a defensible experiment', 'Implementation laboratory: building and testing',
            'Debugging a training script', 'The technical talk', 'Mock loops',
            'A reference for learning, implementation, and',
        )
        for heading in expected_route_headings:
            if not any(heading in ' '.join(doc[i].get_text().split()) for i in route_destinations
                       if i is not None and i >= 0):
                errors.append(f'Research route does not link to {heading}: {name}')
        toc_destinations = {link.get('page') for i in range(contents, front) for link in doc[i].get_links()}
        if not {route, front} <= toc_destinations:
            errors.append('Printed contents omits the front matter links: '+name)
        reader = PdfReader(path)
        targets = []
        for page in reader.pages[contents:front]:
            for ref in page.get('/Annots', []):
                node = ref.get_object(); action = node.get('/A')
                if action and action.get('/S') == '/GoTo':
                    targets.append(str(action.get('/D')))
        expected = {'chapter.'+str(n) for n in range(1, build['chapters']+1)}
        if not expected.issubset(targets):
            errors.append('Printed contents omits teaching chapter links: '+name)
        if any(re.match(r'(?:sub)*section\.', target) for target in targets):
            errors.append('Detailed sections leaked into printed contents: '+name)
        names = reader.named_destinations
        if any(target not in names for target in targets):
            errors.append('Unresolved printed contents target: '+name)
        roots = list(children(reader.trailer['/Root']['/Outlines']))
        if len(roots) > 33:                     # 27 parts plus front matter, reader notes and appendix groups
            errors.append('Too many top-level outline entries: '+name)
        collection = variant.get('source_collection')
        if collection:
            libraries = [node for node in roots if node.get('/Title') == 'Attached source library']
            if len(libraries) != 1:
                errors.append('Missing unique source-library parent: '+name)
            else:
                actual = {str(node.get('/Title', '')).split(' - ', 1)[0]
                          for node in children(libraries[0])}
                required = {entry['id'] for entry in collection['complete_sources']}
                if not required.issubset(actual) or len(actual) != len(required)+1:
                    errors.append('Source library children differ from manifest: '+name)
        results[name] = {'pdf_sha256': digest, 'printed_contents_pages': front-contents,
                         'research_route_pdf_page': route + 1, 'research_route_linked_sections': len(expected_route_headings),
                         'printed_contents_chapter_links': len(expected.intersection(targets)),
                         'printed_contents_all_links': len(targets),
                         'outline_entries': len(doc.get_toc()),
                         'top_level_outline_entries': len(roots),
                         'grouped_source_documents': collection['included_documents'] if collection else 0}
        doc.close()
    report = {'status': 'fail' if errors else 'pass', 'outputs': results, 'errors': errors,
              'validator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'scope': 'Actual PDF printed contents targets and outline grouping; heading destinations, collapsed states, source bounds and reader notes are checked by verify_complete.py. Viewer-specific presentation remains dependent on the reader.'}
    (SD/'audit/publication/navigation-validation.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
