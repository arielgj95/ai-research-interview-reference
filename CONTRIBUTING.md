# Contributing

Open an issue or submit a pull request for a specific section. Include the chapter number, section heading and the opening words of the passage. PDF page numbers can help if you include the edition date.

- For a **mathematical correction**, give the intended assumptions, define the affected symbols, and show the derivation or a counterexample. Include a small numerical case when it helps.
- For a **missing explanation**, identify the first step a reader cannot reconstruct from that section. Add enough local background to make the reasoning possible at the point of use.
- For **practice material**, give the question and its standalone solution. State inputs and edge cases, and show how the solution reaches the answer. Where relevant, include a correctness argument and complexity in terms of defined input sizes.
- For a **research or system claim**, cite a primary source with a section, figure, theorem or version. Explain what evidence supports the claim and where its assumptions matter.
- For a **company-specific detail**, give a dated public source and identify whether it comes from hiring guidance or a candidate report. Submit original practice questions.

A section may need a paragraph or several pages. Let the reader's reasoning determine its length. Chapters should define new concepts before using them, introduce notation near the relevant calculation, and treat references to other chapters as optional further reading whenever the immediate derivation can be given locally.

## Building the reading PDF

Use Python, Node.js, XeLaTeX with the LaTeX extra packages, and the TeX Gyre Pagella, TeX Gyre Heros, DejaVu Sans Mono and Latin Modern Math fonts. From the repository root, create a Python environment, install the pinned renderer dependencies and run the editorial build.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-build.txt
npm ci --prefix tools
.venv/bin/python ml-system-design-book/tools/build.py --public-draft
```

The generated PDF and build report are written under `output/pdf/ml-system-design-book/`. The provided laboratory records capture validation of the inherited code blocks. If a Python block changes, regenerate its evidence with the chapter's `tools/check_code.py` in an environment that has the block's dependencies installed.

## GitHub reading pages for long chapters

GitHub renders only a limited amount of mathematics on one page. Chapters 1, 3, 4, 8, 10, 12, 19, 24, 61, 148, 152 and 155 are above or close to this amount, so `ml-interview-book/reading/` and `ml-system-design-book/reading/` hold linked reading pages generated from those chapter files. The pages split each chapter at its existing section headings, keep each section with its derivations and examples, and stay below a math budget of 1,500 units, below the 1,900 that the repository's checker allows. After editing one of these chapters, run `python tools/build_reading_pages.py`. `python tools/build_reading_pages.py --check` fails when a page is out of date. Long chapters of `dsa-book` are split in the same way because of their length, with at most 70,000 characters on a page, into `dsa-book/reading/`. To split another chapter, add its file stem to `SPLIT` in the script and a link to the `README.md` of the reading folder.
