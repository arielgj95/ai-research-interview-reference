"""Append only eligible complete works to the free noncommercial collection.

The teaching PDF is unchanged apart from source-link navigation. Source pages,
notices and their own licenses remain intact. A separate source ZIP preserves
byte-identical documents for independent use, including ND-licensed whole books.
"""
from pathlib import Path
import hashlib,html,json,zipfile
from pypdf import PdfReader,PdfWriter
import pypdf.generic._base as _pypdf_base
_pypdf_base.NumberObject._LENGTH_LIMIT = 4096
from pypdf.generic import NameObject,DictionaryObject,ArrayObject,Destination,Fit
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,PageBreak
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.pagesizes import A4

ROOT=Path(__file__).resolve().parents[2]
SD=ROOT/'ml-system-design-book'
OUT=ROOT/'output/pdf/ml-system-design-book'
WORK=ROOT/'tmp/pdfs/publication-source-assembly'


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def make_front(rows,excluded):
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle('SourceEntry',parent=styles['BodyText'],leading=13,spaceAfter=10))
    story=[Paragraph('Complete source collection: attribution and navigation',styles['Title']),Spacer(1,14),
           Paragraph('Free noncommercial distribution; source licenses remain separate',styles['Heading2']),
           Paragraph('This appendix is a collection of complete, separately authored books, papers and course documents with identified redistribution permission. Each original work retains its own copyright, license and notices. Inclusion does not imply author, university or employer endorsement, or place third-party material under a new blanket license. Source pages are unchanged; collection navigation and this index are separate additions.',styles['SourceEntry']),
           Paragraph('Works carrying a NoDerivatives condition are included only as complete original works. Do not extract, adapt or republish their figures or text on the assumption that a collection grants that permission. A companion source ZIP preserves the original PDF bytes and a per-document attribution manifest. ShareAlike and attribution conditions remain applicable to the works that carry them. The author confirmed a free noncommercial publication mode.',styles['SourceEntry']),
           Paragraph('Sources without established redistribution permission are listed as links in the teaching source guides and the rights manifest; they are not silently bundled. A freely readable web page is not itself a redistribution license. Historical course dates are preserved. Attaching a source does not mean its contents have been rewritten into, or certified as part of, the teaching manuscript.',styles['SourceEntry']),
           Paragraph(f'{len(rows)} complete documents, {sum(a["pages"] for a in rows):,} original pages. {len(excluded)} source documents remain linked only. The following index records attribution and source/permission links for every included work.',styles['SourceEntry']),PageBreak()]
    for a in rows:
        title=html.escape(a['title']);authors=html.escape(a.get('authors','See original document'))
        license=html.escape(a['license']);url=html.escape(a['license_evidence_url'],quote=True)
        original=html.escape(a.get('url',a.get('source_page','')),quote=True)
        story.append(Paragraph(f'<b>{html.escape(a["id"])} - {title}</b><br/>{authors}. {html.escape(a.get("version","See original edition"))}. {a["pages"]} pages.<br/>{license}. <a href="{url}" color="#156B79">Permission/source notice</a>; <a href="{original}" color="#156B79">original source</a>. Complete original pages; collection navigation added separately.',styles['SourceEntry']))
    path=WORK/'source-attribution.pdf'
    SimpleDocTemplate(str(path),pagesize=A4,leftMargin=55,rightMargin=55,topMargin=55,bottomMargin=55).build(story)
    return path


def resolve_named_links(reader):
    names=reader.named_destinations;count=0
    def resolve(a):
        nonlocal count
        action=a.get('/A')
        if action is not None:action=action.get_object()
        if action and action.get('/S')=='/GoTo' and isinstance(action.get('/D'),str):
            name=str(action['/D']);dest=names.get(name)
            if dest is not None:action[NameObject('/D')]=dest.dest_array;count+=1
        elif isinstance(a.get('/Dest'),str):
            dest=names.get(str(a['/Dest']))
            if dest is not None:a[NameObject('/Dest')]=dest.dest_array;count+=1
    for page in reader.pages:
        for ref in page.get('/Annots',[]):resolve(ref.get_object())
    # Bookmarks can use the same names as the teaching PDF ("chapter.1").
    # Resolve them in their original reader too, before namespace collisions.
    outline=reader.trailer['/Root'].get('/Outlines')
    stack=[outline.get_object().get('/First')] if outline else []
    seen=set()
    while stack:
        ref=stack.pop()
        if ref is None:continue
        identity=(getattr(ref,'idnum',None),getattr(ref,'generation',None),id(ref) if not hasattr(ref,'idnum') else 0)
        if identity in seen:continue
        seen.add(identity);node=ref.get_object();resolve(node)
        stack.extend([node.get('/Next'),node.get('/First')])
    return count


def assemble(path):
    WORK.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((SD/'publication/source-rights-manifest.json').read_text())
    included=[a for a in manifest['documents'] if a['disposition']=='include complete original work']
    excluded=[a for a in manifest['documents'] if a['disposition']!='include complete original work']
    front=make_front(included,excluded)
    writer=PdfWriter();writer.append(path);teaching_pages=len(writer.pages)
    writer.append(front,outline_item='Complete source collection: attribution and navigation')
    locations={};entries=[];named_resolved=0
    for a in included:
        source=ROOT/a['file']
        if digest(source)!=a['sha256']:raise ValueError('Changed source '+a['id'])
        reader=PdfReader(source);named_resolved+=resolve_named_links(reader)
        start=len(writer.pages);writer.append(reader,outline_item=a['id']+' - '+a['title'])
        # Some original MediaBoxes are indirect objects; pypdf's convenience
        # method assumes a direct rectangle. A page-fit destination needs none.
        writer.add_named_destination_object(Destination('SOURCE-'+a['id'],
                                            writer.pages[start].indirect_reference,Fit.fit()))
        if a['group'] not in locations:locations[a['group']]=start
        entries.append({'id':a['id'],'group':a['group'],'file':a['file'],'sha256':a['sha256'],
                        'start_pdf_page':start+1,'pages':a['pages'],'license':a['license']})
    rewritten=0
    for page in writer.pages[:teaching_pages]:
        for ref in page.get('/Annots',[]):
            action=ref.get_object().get('/A')
            if action and action.get('/S')=='/GoToR' and str(action.get('/F','')).endswith('publication-source-appendix.pdf'):
                key=str(action.get('/D',''));target=locations.get(key)
                if target is None:raise ValueError('Missing included source '+key)
                action.clear();action.update({NameObject('/S'):NameObject('/GoTo'),
                  NameObject('/D'):ArrayObject([writer.pages[target].indirect_reference,NameObject('/Fit')])})
                rewritten+=1
    writer.add_metadata({'/Title':'ML, System Design, and Coding Interview Reference with Attributed Source Collection',
                         '/Subject':'Free noncommercial collection; each source retains its own license and notices'})
    from pdf_navigation import configure_writer_navigation
    navigation = configure_writer_navigation(writer, {'teaching_and_editorial_pages':teaching_pages,
                                                       'complete_sources':entries})
    temp=path.with_suffix('.collection.pdf')
    with temp.open('wb') as stream:writer.write(stream)
    temp.replace(path)
    report={'teaching_and_editorial_pages':teaching_pages,'navigation':navigation,'attribution_pages':len(PdfReader(front).pages),
            'complete_sources':entries,'included_documents':len(entries),'source_pages':sum(e['pages'] for e in entries),
            'source_links_internalized':rewritten,'original_named_source_navigation_resolved':named_resolved,
            'source_rights_manifest_sha256':digest(SD/'publication/source-rights-manifest.json')}
    (OUT/'publication-source-assembly.json').write_text(json.dumps(report,indent=2)+'\n')
    (SD/'audit/publication/source-assembly.json').write_text(json.dumps(report,indent=2)+'\n')
    # The byte-identical archive avoids any ambiguity about source PDF recovery.
    archive=OUT/'noncommercial-reference-sources.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        z.writestr('ATTRIBUTION-AND-LICENSES.json',json.dumps(manifest,indent=2))
        for a in included:z.write(ROOT/a['file'],'sources/'+a['id']+'.pdf')
    print(json.dumps({k:v for k,v in report.items() if k!='complete_sources'},indent=2),flush=True)
    return report

if __name__=='__main__':
    import sys
    assemble(Path(sys.argv[1]))
