"""Set portable, expandable PDF navigation without JavaScript or overlays.

Preserve existing destinations and source outlines. Group the complete source
works below one library entry, then close every branch. Viewers may choose not
to honor the initial panel setting; the ordinary outline remains available.
"""
from pypdf import PdfReader, PdfWriter
from pypdf.generic import NameObject, NumberObject


def children(node):
    ref = node.get('/First')
    seen = set()
    while ref is not None:
        identity = (ref.idnum, ref.generation)
        if identity in seen:
            raise ValueError('Cycle in PDF outline')
        seen.add(identity)
        child = ref.get_object()
        yield child
        ref = child.get('/Next')


def configure_navigation(path, collection=None):
    reader = PdfReader(path)
    # append() imports pages/outlines through pypdf's page-aware traversal.
    # clone_from recursively follows the entire catalog, which can exceed
    # Python's recursion limit on a 17,000-page source collection.
    writer = PdfWriter()
    writer.append(reader)
    if reader.metadata:
        writer.add_metadata({key: str(value) for key, value in reader.metadata.items()})
    result = configure_writer_navigation(writer, collection)
    temp = path.with_suffix('.navigation.pdf')
    with temp.open('wb') as stream:
        writer.write(stream)
    temp.replace(path)
    return result


def configure_writer_navigation(writer, collection=None):
    """Configure an existing assembly writer without copying the source library."""
    root = writer.get_outline_root()
    roots = list(children(root))
    grouped = 0
    if collection:
        title = 'Complete source collection: attribution and navigation'
        index = next(node for node in roots if node.get('/Title') == title)
        source_ids = {entry['id'] for entry in collection['complete_sources']}
        sources = [node for node in roots
                   if str(node.get('/Title', '')).split(' - ', 1)[0] in source_ids]
        if len(sources) != len(source_ids):
            raise ValueError('Source outline parents differ from manifest')
        library = writer.add_outline_item(
            'Attached source library', collection['teaching_and_editorial_pages'],
            before=index.indirect_reference, is_open=False).get_object()
        for node in [index, *sources]:
            root.remove_child(node)
            library.add_child(node, writer)
        grouped = len(sources)

    branches = 0
    def close(node):
        nonlocal branches
        entries = list(children(node))
        for entry in entries:
            close(entry)
        if entries:
            # All descendants are closed, so only immediate children would
            # become visible if this branch alone were opened (PDF /Count).
            node[NameObject('/Count')] = NumberObject(-len(entries))
            branches += 1
        else:
            node.pop('/Count', None)
    for node in children(root):
        close(node)
    root[NameObject('/Count')] = NumberObject(len(list(children(root))))
    writer.page_mode = '/UseOutlines'
    return {'printed_contents_depth': 'parts and chapters',
            'outline_depth': 'parts, chapters, sections and subsections',
            'initial_panel': 'UseOutlines (viewer dependent)',
            'all_branches_initially_closed': True,
            'closed_branches': branches,
            'top_level_entries': len(list(children(root))),
            'source_works_under_library': grouped}
