"""Verify the two canonical PDFs, source hashes, chapter structure and reader notes.

Every newly typeset page is rendered. Annotation preservation is compared on all
70 original note pages in both editions. Automated checks do not replace visual
review or establish semantic correctness of every teaching statement.
"""
from pathlib import Path
import hashlib
import json
import re
import sys
import zipfile
import pymupdf as fitz
from pypdf import PdfReader
import pypdf.generic._base as _pypdf_base
_pypdf_base.NumberObject._LENGTH_LIMIT = 4096

REPO=Path(__file__).resolve().parents[2]
SD=REPO/'ml-system-design-book'
OUT=REPO/'output/pdf/ml-system-design-book'
WORK=REPO/'tmp/pdfs/ml-system-design-book/build'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def annotations(page):
    return [(a.type, tuple(round(v,5) for v in a.rect), a.info.get('id'),
             a.info.get('content'), a.colors, a.vertices)
            for a in page.annots() or [] if a.type[1]!='Link']


def verify():
    report=json.loads((SD/'pdf/build-report.json').read_text())
    errors=[]; outputs={}
    native=json.loads((SD/'audit/publication/native-code-checks.json').read_text())
    for evidence in (native, native['distributed_cpu'], native['spsc_ring']):
        source=evidence.get('source',evidence.get('file'))
        if digest(REPO/source)!=evidence['sha256']:
            errors.append('Stale standalone execution evidence: '+source)
    for root in ['ml-interview-book','ml-system-design-book','dsa-book']:
        records={r['file']:r for r in json.loads((REPO/root/'audit/code-checks.json').read_text())}
        for path in list((REPO/root/'chapters').glob('*.md'))+list((REPO/root/'appendices').glob('*.md')):
            blocks=re.findall(r'^```python[^\n]*\n(.*?)^```',path.read_text(),re.M|re.S)
            if not blocks:continue
            rec=records.get(str(path.relative_to(REPO/root)),{})
            if rec.get('python_code_sha256')!=hashlib.sha256('\n\n'.join(blocks).encode()).hexdigest():
                errors.append('Stale code record: '+str(path.relative_to(REPO)))
            if rec.get('execution',{}).get('status')!='pass':
                errors.append('Missing/failing code record: '+str(path.relative_to(REPO)))
    for group in ('included_files_sha256','source_catalogs_sha256'):
        for path,expected in report.get(group,{}).items():
            if digest(REPO/path)!=expected:errors.append('Changed build input: '+path)
    for path,expected in report.get('build_tools_sha256',{}).items():
        if digest(REPO/path)!=expected:errors.append('Changed build tool: '+path)
    for path,expected in report['diagram_sha256'].items():
        if digest(REPO/path)!=expected:errors.append('Changed diagram: '+path)
    for name,expected in report['outputs'].items():
        path=(SD/'pdf'/name) if expected.get('tracked_pdf',True) else (OUT/name)
        data=report['variants'][name]
        if digest(path)!=expected['sha256']:errors.append('Changed PDF: '+name)
        if digest(OUT/name)!=expected['sha256']:errors.append('Output/tracked copy differs: '+name)
        for src,sha in data['sources_sha256'].items():
            if digest(REPO/src)!=sha:errors.append('Changed manuscript after build: '+src)
        if errors:
            (SD/'audit/complete-validation.json').write_text(json.dumps({'status':'fail','errors':errors},indent=2)+'\n')
            raise SystemExit('Source or code evidence changed; rebuild before rendering verification.')
        doc=fitz.open(path)
        if len(doc)!=expected['pages']:errors.append('Page count differs: '+name)
        collection=data.get('source_collection')
        teaching_limit=collection['teaching_and_editorial_pages'] if collection else len(doc)
        chapter_toc=[(int(m[1]),item[1],item[2]) for item in doc.get_toc() if item[2]<=teaching_limit
                     if item[0]==2 and (m:=re.match(r'^(\d+)\s+(.+)',item[1]))]
        if [n for n,_,_ in chapter_toc]!=list(range(1,report['chapters']+1)):
            errors.append('Chapter sequence differs from 1-%d: %s'%(report['chapters'],name))
        starts={n:page for n,_,page in chapter_toc}
        part_titles=[item[1] for item in doc.get_toc() if item[0]==1]
        if not any('system design: method' in t.lower() for t in part_titles):
            errors.append('System-design part missing from contents: '+name)
        if not any('core data structures' in t.lower() for t in part_titles):
            errors.append('DSA part missing from contents: '+name)
        appendix_letters=[m[1] for level,title,page in doc.get_toc() if level==2 and page<=teaching_limit
                          if (m:=re.match(r'^([A-I])\s+',title))]
        has_appendix=bool(appendix_letters)
        if data['appendices'] and appendix_letters!=list('ABCDEFGHI'):
            errors.append('Editorial appendix sequence differs from A-I: '+name)
        if has_appendix!=data['appendices']:errors.append('Appendix variant mismatch: '+name)
        if not data['references'] and any(re.search(r'\bFurther reading$',item[1],re.I) for item in doc.get_toc()):
            errors.append('Reference section in chapters-only variant: '+name)
        first_notes=min(n['start_pdf_page'] for n in data['reader_notes'])-1
        outliers=[]; rendered=0; render_hash=hashlib.sha256()
        for index,page in enumerate(doc):
            # All note pages are rendered and compared independently below.
            if index<first_notes:
                pix=page.get_pixmap(matrix=fitz.Matrix(.3,.3),alpha=False)
                render_hash.update(pix.samples);rendered+=1
                for word in page.get_text('words'):
                    x0,y0,x1,y1=word[:4]
                    if x0<-.8 or y0<-.8 or x1>page.rect.width+.8 or y1>page.rect.height+.8:
                        outliers.append({'page':index+1,'word':word[4],'rect':list(word[:4])})
        if outliers:errors.append(f'{len(outliers)} words outside physical page: {name}')
        note_count=0;note_pages=0
        for note in data['reader_notes']:
            source=REPO/note['file']
            if digest(source)!=note['sha256']:errors.append('Changed original: '+note['file'])
            orig=fitz.open(source)
            for k,number in enumerate(note['original_pages']):
                a=orig[number-1];b=doc[note['start_pdf_page']-1+k]
                if annotations(a)!=annotations(b):errors.append(f'Annotation changed: {name}, {note["file"]}:{number}')
                pa=a.get_pixmap(matrix=fitz.Matrix(.5,.5),alpha=False)
                pb=b.get_pixmap(matrix=fitz.Matrix(.5,.5),alpha=False)
                if pa.samples!=pb.samples:errors.append(f'Note appearance changed: {name}, {number}')
                note_count+=len(annotations(b));note_pages+=1
            orig.close()
        if note_count!=851 or note_pages!=70:errors.append('Reader preservation totals differ: '+name)
        log=(WORK/path.stem/'final-compile.txt').read_text()
        overfull=[float(x) for x in re.findall(r'Overfull \\[hv]box \(([\d.]+)pt',log)]
        if any(x>1 for x in overfull):errors.append('TeX overflow > 1 pt: '+name)
        if 'Missing character:' in log:errors.append('Missing TeX glyph: '+name)
        if re.search(r'undefined references|undefined on input',log,re.I):errors.append('Unresolved TeX reference: '+name)
        reader=PdfReader(path)
        from pdf_navigation import children
        outline_root=reader.trailer['/Root']['/Outlines']
        outline_stack=list(children(outline_root));closed_branches=0
        while outline_stack:
            node=outline_stack.pop();entries=list(children(node))
            if entries:
                closed_branches+=1
                if node.get('/Count')!=-len(entries):
                    errors.append('PDF outline branch not initially collapsed: '+str(node.get('/Title')))
            outline_stack.extend(entries)
        if reader.trailer['/Root'].get('/PageMode')!='/UseOutlines':
            errors.append('PDF does not request the outline sidebar: '+name)
        remote_links=0; uri_links=0; invalid_internal=0
        refs={p.indirect_reference.idnum for p in reader.pages}
        names=reader.named_destinations
        # TeX writes all heading positions to .toc even when deeper entries
        # are hidden from the printed contents. Check each destination: a
        # valid but one-page-early bookmark passes ordinary link validation.
        toc=(WORK/path.stem/'book.toc').read_text()
        printed=[(int(page),anchor) for page,anchor in re.findall(
            r'\}\{(\d+)\}\{((?:chapter|section|subsection)\.[^}]+)\}',toc)]
        first_chapter_page=next(page for page,anchor in printed if anchor=='chapter.1')
        main_offset=starts[1]-first_chapter_page
        destination_page_mismatches=[]
        for printed_page,anchor in printed:
            if anchor not in names:
                errors.append('Missing teaching destination: '+anchor);continue
            actual=reader.get_destination_page_number(names[anchor])+1
            expected_page=printed_page+main_offset
            if actual!=expected_page:
                destination_page_mismatches.append({'anchor':anchor,'actual':actual,'expected':expected_page})
        if destination_page_mismatches:
            errors.append('Teaching bookmarks differ from heading pages: '+repr(destination_page_mismatches[:20]))
        for page in reader.pages[:teaching_limit]:
            for ref in page.get('/Annots',[]):
                a=ref.get_object();action=a.get('/A')
                dest=a.get('/Dest')
                if action:
                    if action.get('/S')=='/GoToR':remote_links+=1
                    if action.get('/S')=='/URI':uri_links+=1
                    if action.get('/S')=='/GoTo':dest=action.get('/D')
                if isinstance(dest,list) and dest and getattr(dest[0],'idnum',None) not in refs:
                    invalid_internal+=1
                elif isinstance(dest,str) and dest not in names:
                    invalid_internal+=1
        if remote_links:errors.append(f'Unresolved companion-file links ({remote_links}): '+name)
        if invalid_internal:errors.append(f'Invalid internal links ({invalid_internal}): '+name)
        source_pages_checked=0
        archive_evidence=None
        if collection:
            source_index={s['id']:s for s in collection['complete_sources']}
            active=None;seen_sources=set();bad_source_bookmarks=[]
            for level,title,page_number in doc.get_toc():
                if level<=2:
                    active=source_index.get(title.split(' - ',1)[0])
                    if active:seen_sources.add(active['id'])
                if active and page_number>0 and not active['start_pdf_page']<=page_number<active['start_pdf_page']+active['pages']:
                    bad_source_bookmarks.append({'source':active['id'],'title':title,'page':page_number})
            if seen_sources!=set(source_index):errors.append('Missing complete-source bookmark parents')
            if bad_source_bookmarks:errors.append('Source bookmarks outside their original work: '+repr(bad_source_bookmarks[:20]))
            if digest(SD/'publication/source-rights-manifest.json')!=collection['source_rights_manifest_sha256']:
                errors.append('Changed source rights manifest')
            for source in collection['complete_sources']:
                original=REPO/source['file']
                if digest(original)!=source['sha256']:errors.append('Changed attached source: '+source['id'])
                original_doc=fitz.open(original)
                for j,original_page in enumerate(original_doc):
                    embedded=doc[source['start_pdf_page']-1+j]
                    a=original_page.get_pixmap(matrix=fitz.Matrix(.25,.25),alpha=False)
                    b=embedded.get_pixmap(matrix=fitz.Matrix(.25,.25),alpha=False)
                    if a.samples!=b.samples:errors.append('Attached source appearance changed: '+source['id']+':'+str(j+1))
                    source_pages_checked+=1
                original_doc.close()
            archive=OUT/'noncommercial-reference-sources.zip'
            with zipfile.ZipFile(archive) as z:
                if len(z.namelist())!=len(collection['complete_sources'])+1:
                    errors.append('Unexpected source ZIP entry count')
                for source in collection['complete_sources']:
                    if hashlib.sha256(z.read('sources/'+source['id']+'.pdf')).hexdigest()!=source['sha256']:
                        errors.append('Source ZIP bytes differ: '+source['id'])
                if json.loads(z.read('ATTRIBUTION-AND-LICENSES.json'))!=json.loads((SD/'publication/source-rights-manifest.json').read_text()):
                    errors.append('Source ZIP attribution differs')
            archive_evidence={'sha256':digest(archive),'documents_checked':len(collection['complete_sources']),
                              'bytes':archive.stat().st_size}
        outputs[name]={'complete_source_pages_compared':source_pages_checked,'pages':len(doc),'sha256':digest(path),'chapters':len(chapter_toc),
                       'initially_closed_outline_branches':closed_branches,
                       'byte_identical_source_archive':archive_evidence,
                       'ml_system_design_starts_pdf_page':starts.get(68),'dsa_starts_pdf_page':starts.get(105),
                       'newly_typeset_pages_rendered':rendered,'render_stream_sha256':render_hash.hexdigest(),
                       'reader_note_pages_compared':note_pages,'annotation_objects_verified':note_count,
                       'words_outside_physical_page':outliers[:20],'tex_overfull_boxes_pt':overfull,
                       'remote_file_links':remote_links,'uri_links':uri_links,'invalid_internal_links':invalid_internal,
                       'teaching_heading_destinations_checked':len(printed),
                       'teaching_destination_page_mismatches':destination_page_mismatches,
                       'chapter_starts':starts}
        doc.close()
    result={'status':'pass' if not errors else 'fail','outputs':outputs,'errors':errors,
            'scope':'All newly typeset pages rendered; full 70-page/851-object note comparison in each PDF; current source/diagram/code evidence hashes and chapter/link/layout checks. Visual sampling and semantic correctness are separate.'}
    for dest in [SD/'audit/complete-validation.json',OUT/'complete-validation.json']:
        dest.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='outputs'},indent=2))
    if errors:raise SystemExit(1)

if __name__=='__main__':verify()
