"""Prepare the noncommercial source collection without treating free access as permission.

The manifest records explicit source-specific license evidence and retains excluded
sources as links. Whole ND-licensed works remain separate, intact works in this
collection; they are not used as a license to republish adapted figures or prose.
"""
from pathlib import Path
import hashlib,json,re
import pymupdf as fitz

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'ml-system-design-book/publication'
LICENSES={
 'CC BY 4.0':'https://creativecommons.org/licenses/by/4.0/',
 'CC BY-SA 4.0':'https://creativecommons.org/licenses/by-sa/4.0/',
 'CC BY-SA 3.0':'https://creativecommons.org/licenses/by-sa/3.0/',
 'CC BY-NC 4.0':'https://creativecommons.org/licenses/by-nc/4.0/',
 'CC BY-NC-SA 4.0':'https://creativecommons.org/licenses/by-nc-sa/4.0/',
 'CC BY-NC-ND 4.0':'https://creativecommons.org/licenses/by-nc-nd/4.0/'}
# Evidence is specific to these sources; it is not a general URL/domain allowlist.
VERIFIED={
 'B01':'https://github.com/udlbook/udlbook/blob/main/LICENSE',
 'B02':'https://github.com/d2l-ai/d2l-en/blob/master/LICENSE',
 'B04':'https://probml.github.io/pml-book/book2.html',
 'B05':'https://mlstory.org/', 'B06':'https://algorithmsbook.com/optimization/',
 'B07':'https://algorithmsbook.com/decisionmaking/', 'B14':'https://fairmlbook.org/',
 'B23':'https://linear.axler.net/', 'D01':'https://mlsysbook.ai/vol1/',
 'D02':'https://mlsysbook.ai/vol2/', 'G01':'https://jeffe.cs.illinois.edu/teaching/algorithms/',
 'G02':'https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/',
 'G03':'https://opendatastructures.org/', 'G05':'https://ocw.mit.edu/courses/6-042j-mathematics-for-computer-science-spring-2015/',
 'G06':'https://greenteapress.com/wp/semaphores/'}


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def document_exclusions(doc):
    """Explicit source-specific exclusions override a provider's general license.

    A generic conditional notice (such as 'unless indicated otherwise') is not
    itself an identified excluded asset. These records capture actual notices.
    """
    rx=re.compile(r'(?i)this\s*content\s*is\s*excluded\s*from\s*(?:our|the)\s*creative\s*commons\s*licen[cs]e')
    rows=[]
    for index,page in enumerate(doc):
        text=' '.join(page.get_text().split())
        for match in rx.finditer(text):
            rows.append({'pdf_page':index+1,'notice':' '.join(text[max(0,match.start()-120):match.end()+100].split())})
    return rows


def main():
    OUT.mkdir(parents=True,exist_ok=True);rows=[]
    for book in ('ml-interview-book','ml-system-design-book','dsa-book'):
        for group in json.loads((ROOT/book/'sources/library.json').read_text()):
            for index,asset in enumerate(group['documents'],1):
                path=ROOT/asset['file'];doc=fitz.open(path)
                evidence=[]
                # A notice in a book's front matter can occur well after contents.
                for i in range(min(len(doc),35)):
                    text=doc[i].get_text()
                    for m in re.finditer(r'(?i)creative commons|creativecommons\.org|CC[ -]BY(?:[ -][A-Z]+)*|attribution.noncommercial',text):
                        excerpt=' '.join(text[max(0,m.start()-55):m.start()+190].split())
                        evidence.append({'pdf_page':i+1,'excerpt':excerpt})
                        if len(evidence)>=3:break
                    if len(evidence)>=3:break
                exclusions=document_exclusions(doc)
                license_text=asset.get('license',group.get('license',''))
                normalized=next((key for key in sorted(LICENSES,key=len,reverse=True) if key in license_text),'')
                permission=bool(normalized)
                url=asset.get('license_url') or group.get('license_url') or VERIFIED.get(group['id'],'')
                if normalized and '/arxiv.org/pdf/' in asset.get('url',''):
                    # Permission is tied to this exact version's arXiv record;
                    # its view-license link was checked against the catalog.
                    url=asset['url'].replace('/pdf/','/abs/')
                if group['id']=='G03':
                    normalized='CC BY 2.5 Canada';url='https://opendatastructures.org/'
                    permission=True
                if not normalized:
                    permission=False
                if not url:
                    # Do not silently promote an unverified attribution label.
                    permission=False
                if exclusions:permission=False
                if digest(path)!=asset['sha256']:raise ValueError('Changed cached source: '+asset['file'])
                row={**asset,'id':group['id']+'-'+str(index),'group':group['id'],'group_title':group['title'],
                     'authors':asset.get('authors',group.get('authors','')),'license':normalized or license_text,
                     'explicit_excluded_material':exclusions,
                     'whole_document_permission':'not established: the PDF identifies excluded third-party content' if exclusions else 'evaluated against document/provider terms',
                     'license_evidence_url':url,'source_page':group['source_page'],'notice_samples':evidence,
                     'disposition':'include complete original work' if permission else 'link only; redistribution permission not established',
                     'checked_on':'2026-11-03','pages':len(doc),'sha256':digest(path),
                     'collection_changes':'Separate collection navigation and attribution; source pages/notices unchanged.' if permission else 'No source pages included.'}
                if permission:row['license_url']=LICENSES.get(normalized,'https://creativecommons.org/licenses/by/2.5/ca/')
                rows.append(row);doc.close()
    # Historical official course archive has documented provider licensing.
    for a in json.loads((ROOT/'ml-interview-book/sources/manifest.json').read_text())['assets']:
        path=ROOT/'ml-interview-book'/a['file'];ident=a['id'];license_url=('https://see.stanford.edu/UsingSEE' if ident.startswith('S') else 'https://ocw.mit.edu/pages/privacy-and-terms-of-use/')
        assert digest(path)==a['sha256']
        with fitz.open(path) as doc:exclusions=document_exclusions(doc)
        rows.append({**a,'file':str(path.relative_to(ROOT)),'group':ident,'group_title':a['title'],
                     'disposition':'link only; excluded third-party content requires separate permission' if exclusions else 'include complete original work',
                     'explicit_excluded_material':exclusions,'license_evidence_url':license_url,
                     'license_url':'https://creativecommons.org/licenses/by-nc-sa/4.0/',
                     'checked_on':'2026-11-03','collection_changes':'No original pages included.' if exclusions else 'Separate collection navigation and attribution; original notices retained.'})
    eligible=[r for r in rows if r['disposition']=='include complete original work']
    report={'publication_mode':'free noncommercial collection','rights_policy':'Only explicit document/provider licenses identified in the source records or reviewed primary permission pages qualify. Whole books retain their own licenses and notices. No endorsement, new license over third-party works, or unrestricted commercial reuse is asserted.',
            'collection_guidance':'https://creativecommons.org/faq/#if-i-create-a-collection-that-includes-a-work-offered-under-a-cc-license-which-licenses-may-i-choose-for-the-collection',
            'documents':rows,'included_documents':len(eligible),'included_original_pages':sum(a['pages'] for a in eligible),
            'linked_only_documents':len(rows)-len(eligible)}
    (OUT/'source-rights-manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='documents'},indent=2))

if __name__=='__main__':main()
