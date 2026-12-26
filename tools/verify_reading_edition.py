"""Check the staged manuscript and its public reading PDF."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pymupdf
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
BOOKS = ("ml-interview-book", "ml-system-design-book", "dsa-book")
CHAPTERS = set(range(1, 167))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    build = json.loads(args.report.read_text())
    output = build["outputs"][args.pdf.name]
    variant = build["variants"][args.pdf.name]
    assert set(build["outputs"]) == {args.pdf.name}, "Expected one publication PDF"
    digest = hashlib.sha256(args.pdf.read_bytes()).hexdigest()
    assert digest == output["sha256"], "PDF hash differs from build report"
    assert not variant["appendices"] and not variant["reader_notes"] and not variant["source_collection"]
    assert variant["references"], "Chapter reference sections are disabled"

    sources = {}
    for book in BOOKS:
        for path in (ROOT / book / "chapters").glob("*.md"):
            number = int(path.name.split("-")[0])
            if number == 0:
                continue
            assert number not in sources, f"Duplicate chapter {number}"
            sources[number] = path

    assert set(sources) == CHAPTERS
    practice_prompt_count = 0
    for number, path in sources.items():
        relative_name = path.relative_to(ROOT).as_posix()
        planned_hash = variant["sources_sha256"][relative_name]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == planned_hash, relative_name
        content = path.read_text()
        assert content.count("\n## Fundamentals and follow-up\n") == 1, number
        practice = content.split("\n## Fundamentals and follow-up\n", 1)[1]
        practice = practice.split("\n## ", 1)[0]
        prompts, solutions = practice.split("\n### Worked solutions\n")
        for heading in ("Fundamentals", "Follow-up"):
            prompt_label = rf"^\*\*{heading}\.\*\* \S"
            # Some chapters prefix the answers with the name of their practice scenario.
            solution_label = rf"^\*\*(?:[^*\n]+, )?{heading}\.\*\* \S"
            prompt_count = len(re.findall(prompt_label, prompts, re.M | re.I))
            solution_count = len(re.findall(solution_label, solutions, re.M | re.I))
            assert prompt_count == solution_count and prompt_count > 0, (
                number, heading, prompt_count, solution_count
            )
            practice_prompt_count += prompt_count

    reader = PdfReader(args.pdf)
    with pymupdf.open(args.pdf) as pdf:
        assert len(pdf) == output["pages"] and pdf.embfile_count() == 0
        outline = pdf.get_toc()
        chapters = set()
        practice_sections = set()
        current_chapter = None
        for level, title, page in outline:
            assert 1 <= page <= len(pdf), (title, page)
            if level == 2 and (match := re.match(r"^(\d+) ", title)):
                current_chapter = int(match[1])
                assert current_chapter not in chapters
                chapters.add(current_chapter)
            if level == 3 and title.endswith("Fundamentals and follow-up"):
                assert current_chapter in CHAPTERS and current_chapter not in practice_sections
                assert "Fundamentals and follow-up" in pdf[page - 1].get_text(), current_chapter
                practice_sections.add(current_chapter)

        assert chapters == practice_sections == CHAPTERS
        assert not any(title.startswith(("Appendix", "Original reader", "Attached source library"))
                       for level, title, _ in outline if level == 1)
        route = next(page - 1 for level, title, page in outline
                     if level == 1 and title == "Research Scientist study route")
        contents = next(i for i in range(1, 20) if pdf[i].get_text().startswith("Contents\n"))
        orientation = next(page - 1 for level, title, page in outline
                           if level == 1 and title.startswith("A reference for learning"))
        assert 0 < route < contents < orientation <= contents + 10
        assert route in {link.get("page") for link in pdf[0].get_links()}
        targets = set()
        for page in reader.pages[contents:orientation]:
            for ref in page.get("/Annots", []):
                action = ref.get_object().get("/A")
                if action and action.get("/S") == "/GoTo":
                    targets.add(str(action["/D"]))
        assert {f"chapter.{chapter}" for chapter in CHAPTERS} <= targets
        assert targets <= reader.named_destinations.keys()

    print(json.dumps({"pages": output["pages"], "chapters": len(sources),
                      "printed_chapter_links": len(chapters),
                      "bookmarked_practice_sections": len(practice_sections),
                      "fundamentals_and_follow_up_prompts": practice_prompt_count,
                      "embedded_files": 0, "sha256": digest}, indent=2))


if __name__ == "__main__":
    main()
