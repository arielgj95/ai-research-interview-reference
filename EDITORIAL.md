# How I built the book

I used a multi-agent workflow with **Claude Opus 5.5** and **ChatGPT Sol 6.2**. I defined the curriculum and the standard for explanations, wrote and refined the prompts, and guided the agents through drafting, critique, and revision.

The editorial approach draws on my research writing. I asked the agents to introduce the problem and its assumptions, define symbols before using them, and explain the steps that connect each formula to the underlying idea. Small examples show how a result behaves, and difficult topics get room for a fuller derivation. Cross-references let readers explore a topic further after they can follow the argument in front of them.

The practice follows the same approach. Fundamentals questions cover the core idea. Follow-ups change an assumption, ask for a derivation, or ask the reader to design a check. Worked solutions, implementation labs, and mock interviews give readers a way to test their reasoning.

## PDF build and review

The manuscript is written in Markdown. The build uses a Node.js parser and Python tooling to generate LaTeX, then compiles it with XeLaTeX. The reading PDF includes the teaching chapters, chapter references, and a linked table of contents and bookmarks. [Build instructions](CONTRIBUTING.md#building-the-reading-pdf)

Publication checks cover chapter links, rendered page samples, and selected calculations. The proofs, notation, technical claims, citations, and solutions need detailed human review. [Chapter-by-chapter review](CHAPTER-REVIEW.md) · [Contributing](CONTRIBUTING.md)
