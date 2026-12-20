# Company tracks and interview loops

An interview loop is a series of conversations that assess different skills. A coding round may ask you to implement and test an algorithm. A research round may give you two plausible explanations for a result and ask how you would distinguish them. A design round may ask what happens to a system when traffic or reliability requirements change.

Use the role and the recruiter’s description to decide which skills to rehearse. The company sections point to public guidance and reported formats. Treat candidate accounts as examples from particular interviews, and check the current format with the hiring team for your role.

## The structure of a technical loop

Most technical hiring at the companies discussed here follows the same outline. A **recruiter screen** checks fit, logistics and level. A **technical screen**, a live coding interview or an online assessment (a timed set of problems on a platform such as CodeSignal or HackerRank), filters for basic coding fluency. The **onsite** (now usually virtual) is four to six interviews of 45–60 minutes: one to three coding interviews, one or two design interviews (system design, ML system design, object-oriented design, or product design depending on the role), for research and applied-science roles one or two machine-learning interviews (breadth, depth on the candidate's work, or a research discussion), and a behavioural interview, which at some companies is spread across all rounds. A **hiring committee or debrief** then makes a decision from written feedback, and the **level** is often decided here, largely from the design and behavioural rounds.

Each round produces evidence on a few dimensions, usually written down as a rubric: for coding, problem solving, code quality, verification and communication; for design, requirements gathering, high-level design, depth, trade-offs and operational thinking; for ML, correctness, depth of understanding and judgement; for behaviour, ownership, collaboration, handling conflict and ambiguity, and impact. Knowing the rubric changes behaviour: a candidate who silently writes a correct solution gives the interviewer little evidence on communication, and one who designs without stating trade-offs gives little evidence on judgement.

## What is reported about specific companies

**OpenAI.** Its [official interview guide](https://openai.com/interview-guide/), checked on 3 November 2026, describes team-dependent skills assessments that can include pair coding, take-home work or technical tests, followed by interviews focused on the candidate's expertise. It emphasizes code quality, performance, testing and communicating reasoning. It also says that permission to use AI tools depends on the particular assessment; follow the supplied instructions. This is stronger evidence than a universal round count copied from a preparation site. The book's preparation route is an editorial choice: Chapters 60–67 for implementation and research reasoning; 89, 91, 92, 95 and 101 for inference, post-training, agents and evaluation; 105–129 for coding, with the practical incremental problems in 129. These are original practice problems, not a published OpenAI question bank.

**Anthropic.** Its [careers page](https://www.anthropic.com/careers), checked on 3 November 2026, describes technical interviews using live coding environments, permission to consult references, and expectations of fluency with syntax and standard libraries. It also discusses experience and motivation and explains that research and engineering work overlap. Use the role-specific instructions for the exact tools and assessment format. The original handbook's subject route remains useful preparation: safeguards, reward robustness, behavioral evaluation, interpretability, secure agents and production inference (Chapters 91, 92, 95, 97 and 101), with practical coding, OOP and testing in 106, 107, 110 and 129, and concurrency in 66 and 127. This route is the book's recommendation, not a claim that every Anthropic loop contains those rounds.

**Google DeepMind.** Its [careers page](https://deepmind.google/careers/), checked on 3 November 2026, describes introductory, skills and final interviews, while explicitly stating that the steps depend on the role and that candidates receive detailed preparation information. Research and research-engineering preparation should therefore follow the specific team's competencies. The original handbook's preparation route includes mathematics and statistics (1–6), model depth and research reasoning (relevant model chapters and 60–67), multimodal training, distributed RL, research compute, checkpoint evaluation and scientific ML (90, 91, 93, 95, 99 and 101), plus algorithmic implementation in 105–129. It is not a promise of a fixed “ML quiz plus mathematics round” for every candidate.

**Google.** Google publishes general hiring guidance and describes structured interviews with standardized rubrics; software-engineering candidates report coding interviews on data structures and algorithms in a shared document or editor, with system design for experienced candidates, and a "Googleyness and leadership" behavioural interview. Coding questions are typically algorithmic and open to follow-ups that change constraints (Chapters 111–126 and 128). ML system design for Google products (search, ads, YouTube recommendations) draws on Chapters 78–80.

**Meta.** Meta's own preparation post describes the design interview as 45 minutes focused on either systems or product, almost never involving code ([Meta careers blog, 2022](https://www.metacareers.com/blog/preparing-for-your-software-engineering-interview-at-meta/)); current guides describe a recruiter screen, one or more technical screens, and an onsite of coding, system design (or product architecture), and behavioural rounds, and some 2026 guides report an AI-assisted coding round that the 2022 post does not mention ([Exponent guide](https://www.tryexponent.com/guides/meta-software-engineer-interview)). Meta's coding rounds are known for two problems in 45 minutes, so speed and fluency on standard patterns matter (Chapters 111–123 and the timed drills of Chapter 128). ML engineers have an ML system design round on ranking and recommendation problems: feed and Reels recommendation, ads ranking with auctions and pacing, real-time feature and embedding platforms, graph-based friend recommendation, and continual learning (Chapters 73, 78, 80, 83 and 100).

**Amazon.** Amazon's official preparation page for experienced software engineers says that interviews divide roughly evenly between Leadership Principles questions and technical content (coding and system design), and that candidates should ask questions to complete and validate their designs ([amazon.jobs SDE system design preparation](https://amazon.jobs/content/en/how-we-hire/sde-iii-interview-prep)); third-party guides describe a loop of coding rounds, a system design round, behavioural questions throughout, and a "bar raiser" interviewer from outside the team ([Exponent guide](https://www.tryexponent.com/guides/amazon-software-development-engineer-interview)). Amazon's coding rounds often include object-oriented design (a parking lot, a file system, a library), so Chapter 107 is important. Applied scientists have ML breadth and depth rounds (Chapter 63 of the ML part). ML system design prompts in the original track: product search, delivery-promise prediction, multi-surface recommendations, sponsored products, marketplace fraud, and a shared ML platform (Chapters 79–81, 84, 99 and 100). Prepare Leadership Principles stories with measurable outcomes in the situation–task–action–result format; each story should show one or two principles clearly.

**G-Research.** Its [quantitative research and ML assessment page](https://www.gresearch.com/teams/quantitative-research-machine-learning/), checked on 3 November 2026, distinguishes a general quant quiz from an ML quiz and describes technical interviews in mathematics or ML, including relevant programming and statistics, followed by leadership interviews. This describes quantitative/ML roles, not a universal software-engineering loop. Prepare Chapters 1–12, 53 and 61 (including its bank of trick questions, Problems 61.84–61.139) and the worked probability and statistics questions of ML Chapter 63 for the mathematical/statistical path and 60, 65, 106, 108–126 and 129 for implementation and algorithmic reasoning. The original DSA reference's code-review exercises remain useful in Chapter 110 without asserting that every role has a formal code-review round.

**Bending Spoons.** Its [official FAQ](https://jobs.bendingspoons.com/faq), checked on 3 November 2026, describes résumé screening, tasks and interviews, with variation by job. It says that the candidate support manager supplies preparation instructions where needed; if none are supplied, the FAQ says no specific preparation is needed. The book's optional skill-development route is logical and quantitative reasoning (Chapter 61, including its trick-question bank, and Chapter 109), clear problem solving and proofs (108 and 128), and practical mobile/backend design (70, 71 and 100). Do not convert this general route into a prediction that the candidate must face a particular puzzle, coding platform or round count.

**Other companies.** The original handbook included short maps of what other companies emphasize, which remain useful as a guide to likely subjects rather than as process descriptions. *Apple*: on-device intelligence under privacy constraints, personalization without centralized data, multimodal products (Chapters 87 and 93). *Microsoft*: copilots and enterprise retrieval-augmented assistants with tenant isolation, cloud ML platforms (Chapters 88 and 99). *NVIDIA*: accelerated computing, distributed training and inference performance, kernels (Chapters 38–39, 89 and 98). *Netflix*: recommendation and page construction, experimentation, media understanding, resilience (Chapters 78, 96 and 100). *Uber*: real-time prediction, marketplace optimization, geospatial state, ETA, switchback experiments (Chapters 84, 96 and 100). *LinkedIn*: feed, people and job recommendation, graph ML, ads, search (Chapters 78, 80, 83 and 100). *TikTok and ByteDance*: high-throughput recommendation with real-time feedback and creator ecosystems (Chapter 78).

## Round formats reported in 2025–2026, and where they are practised

A second pass over first-party pages and candidate reports in November 2026 found several round formats that the chapters above did not drill directly; Part XXVII (Chapters 161–166) was added for them. The reports are anonymous, small in number and sometimes contradictory, so each is an indication of what to practise, not a description of every loop.

**Timed multi-level coding projects.** Reports for Anthropic since 2024 describe an early CodeSignal assessment of about 70–90 minutes consisting of one project in four levels, such as an in-memory database (fields, then scans, then time-to-live, then backups and historical queries) or a banking system (transfers, then spending rankings, then scheduled payments with cashback, then account merges and historical balances), where each level's tests must pass before the next opens. Chapter 161 explains the format and solves three such projects with tests.

**Practical engineering problems.** Reports for OpenAI in 2025 list practical problems such as a spreadsheet with formulas and dependency tracking, `cd` with symbolic links, serialisation of arbitrary strings, a key-value store persisted in fixed-size shards, and resumable iteration, judged on working, tested code. Chapter 162 solves these problems.

**ML coding, numerical and debugging rounds.** Research-engineering reports describe NumPy rounds on vectorisation and numerical stability (a loop-free nearest-neighbour classifier, KL divergences, stable softmax), implementing model components, and debugging a training script with subtle bugs. **Meta's AI-assisted coding round**, reported from late 2025 for some engineering roles, replaces one onsite coding round with a multi-file task done in CoderPad with an AI assistant. **Take-homes and paid work trials** are common at AI start-ups. Chapter 163 covers all three.

**Quizzes and timed tests.** Google DeepMind research-engineering reports describe short-answer fundamentals quizzes (ML, statistics, computer science, and robotics for embodied roles); G-Research candidates report a ten-question, five-option quiz in about 90 minutes; quantitative trading firms use mental-arithmetic and probability assessments; Bending Spoons' process begins with timed logic and numerical tests. Chapter 164 gives a method for each and a bank of questions with answers verified by code.

**Amazon applied scientists.** Amazon's applied-scientist preparation page describes phone screens, a loop of four 55-minute interviews assessing science depth, breadth, application and coding, Leadership Principles throughout, and, for some teams, a one-hour technical talk. Chapter 165 treats the sixteen principles, story preparation, the bar raiser and worked science-application problems; Chapter 166 the talk.

**Values and research-discussion rounds.** Reports describe a values or culture interview at Anthropic about the mission and AI safety, Google's "Googleyness and leadership" interview, research discussions at Google DeepMind ("what would you work on here?"), and founder conversations at start-ups. Chapter 166 treats these rounds.

## Matching preparation to the role

The same company runs very different loops for different roles, so the role determines the allocation of preparation time more than the company does.

**Software engineer (infrastructure or product).** Coding dominates: two or three coding rounds, one system design round (general distributed systems, Chapters 70–71), behavioural. Time: about 50% coding (Chapters 105–129), 30% system design, 20% behavioural.

**Machine-learning engineer.** Coding (often slightly easier than for pure software roles), ML system design (Chapters 68–102), ML fundamentals (Chapters 7–18, 33–37), behavioural. Time: about 35% coding, 35% ML system design, 20% ML fundamentals, 10% behavioural.

**Research engineer at a frontier laboratory.** Coding (practical, often involving numerical code or model components: implementing attention or a training loop, Chapter 60), ML depth (transformers, optimization, distributed training), infrastructure design (Chapters 89–95, 98–99, 101), research discussion. Time: about 30% coding including ML implementation, 30% ML depth, 30% infrastructure design, 10% behavioural.

**Research scientist.** Research presentation and discussion (Chapter 62), ML breadth and mathematics (Chapters 1–37, 61), coding at a moderate level, sometimes ML design. Time: about 40% ML and mathematics, 25% research discussion, 25% coding, 10% behavioural.

**Applied scientist.** ML breadth and depth (Chapter 63), coding, science design (an ML system design focused on modelling and evaluation), behavioural (heavily weighted at Amazon). Time: about 35% ML, 25% coding, 25% design, 15% behavioural.

**Quantitative researcher or developer.** Probability, statistics and brainteasers (Chapters 3, 4 and 61, with the trick-question bank of Problems 61.84–61.139 grouped by trap type, and the worked questions of ML Chapter 63), coding (algorithmic, with attention to efficiency), sometimes ML. Time depends on the variant; quantitative researchers about 50% probability and statistics, 30% coding, 20% ML and discussion.

### A design-round rehearsal with changing requirements

Ask a partner to pose an image search problem with 20,000 daily uploads and a five-minute freshness requirement. Begin by naming the search unit, the relevance objective and the evaluation data. Draw ingestion, embedding, indexing and query serving, then give one capacity estimate with units. After ten minutes, have the partner change the requirement to a five-second freshness target. Explain which components change. A small delta index may make fresh images visible soon after embedding, but a slow embedding queue can still consume the whole freshness budget. Give a test that begins at upload time and ends when the new item is retrievable under its permissions.

When the rehearsal ends, review whether the initial assumptions were explicit and whether the revised plan still meets the safety and quality constraints. These are fictional interview requirements. For the actual loop, use role-specific guidance from the recruiter or the employer's public material.

## Study plans

**Eight-week plan for a machine-learning engineer loop.** Weeks 1–3: core data structures and algorithms (Chapters 111–123), three to four problems a day, timed, reviewing every problem against the chapter's patterns; review Python mechanics (Chapter 106). Weeks 2–4 in parallel: ML fundamentals review (Chapters 7–18), one chapter's interview questions a day. Weeks 4–6: ML system design method and building blocks (Chapters 68–77), then product designs (Chapters 78–84, 100), with one full timed design per day spoken aloud or written. Week 6: behavioural stories (eight to ten stories covering ownership, conflict, failure, ambiguity, impact, mentorship), each rehearsed aloud. Week 7: mixed mock interviews (Chapters 102, 128 and 129), at least two full mock loops with another person. Week 8: weak areas, the formula sheet and playbook (Chapter 104), rest before the onsite.

**Three-week compressed plan.** Week 1: the highest-frequency coding patterns (arrays and hashing, two pointers, sliding window, binary search, trees, graphs BFS/DFS, heaps, dynamic programming on sequences) and the system design method. Week 2: two designs per day from Chapters 78–102 relevant to the target team, and one coding mock per day. Week 3: full mock loops, behavioural stories, and the playbook.

**Principles for any plan.** Practise under realistic conditions: a timer, speaking aloud, writing code without running it first, and then running and testing it. Review solved problems a few days later to retain the pattern (spaced repetition). Track errors by category (off-by-one, missed edge case, wrong complexity, slow start) and target the categories. Do mock interviews with other people, because explaining while thinking is a separate skill from thinking.

### Rehearse the same project for two different rounds

Say you built a search ranker. In a research discussion, a useful question is “Why did held-out accuracy improve while the online result stayed flat?” Explain how the evaluation set was made, which cases moved, and what experiment would separate a modelling improvement from a logging or traffic change. Use enough detail that someone else could reproduce the check.

In a systems round, the same project gives a different prompt. Suppose the ranker scores 500 items per query at a peak of 2,000 queries per second. That is one million item scores per second. If ranking can handle only 600,000 scores per second within its deadline, a first capacity bound is 300 items per query. Explain how you would test recall at that shorter shortlist, which requests could still use more candidates, and how the service behaves when the queue fills.

Give yourself five minutes to present the initial answer, then ask a practice partner to change one requirement. For the research round, ask what you would do if the apparent gain occurred only in a high-volume language. For the systems round, ask what changes if only half the fleet stays available. During review, identify one assumption you stated early, one measurement you would request, and one decision you could defend from the numbers. For an example of public technical preparation guidance, see [Amazon’s software development interview topics](https://www.amazon.jobs/content/en-gb/how-we-hire/interview-prep/software-development-topics).

## Behavioural interviews

Behavioural interviews assess how the candidate has acted in situations that predict job performance. They are scored, often with as much weight as technical rounds at senior levels, and preparation pays off.

**Stories.** Prepare eight to ten stories from real experience, each usable for several questions: a project you led end to end, a technical decision you made under uncertainty, a disagreement with a colleague or manager and how it was resolved, a failure or mistake and what changed afterwards, a time you simplified something, a time you helped others grow, a time you delivered under a tight deadline, and a time you went beyond your role. Tell each in the **situation, task, action, result** structure: a short context, what you specifically were responsible for, what you did (most of the time goes here, in first person singular), and the measurable result and what you learned.

**What interviewers look for.** Ownership (you acted rather than waited), judgement (you weighed alternatives), collaboration (you worked through others), learning (you changed after failures), and scope appropriate to the level (a senior candidate's stories involve teams and long-term consequences). Vague answers ("we improved the system"), stories in which the candidate's role is unclear, and blaming others are the common failures. Amazon's Leadership Principles provide a vocabulary that is useful elsewhere too; frontier laboratories add questions about motivation for the mission and views on the safety and societal impact of AI, which deserve honest, considered answers rather than rehearsed slogans.

## Seniority calibration

The same design question is graded differently at different levels. At an entry or mid level, the interviewer looks for a correct, complete design with reasonable components and some trade-offs, guided by hints. At a senior level, the candidate drives the interview: clarifies requirements without prompting, estimates, chooses where to go deep, names trade-offs and failure modes, and connects the design to business or research outcomes. At staff level and above, the candidate also addresses organizational and long-term questions: how teams would own components, how the system evolves, migration from the current state, cost, risk, and what not to build. Chapter 68 discusses this further; the playbook in Chapter 104 lists the senior signals for each phase of an interview.

## Interview questions with model answers

**"Why do you want to work here?"** A specific answer connecting the company's work to your experience and interests: name the team's products or research you have studied, what problem you want to work on, and why your background fits. Generic praise is weak evidence.

**"Tell me about a time you disagreed with a technical decision."** A story in which you raised the disagreement with evidence, sought to understand the other view, and either persuaded, were persuaded, or disagreed and committed while managing the risk; the result and what you learned matter more than who was right.

**"What would you do in your first 90 days?"** Learn the systems, people and current priorities, deliver a small, useful change early to learn the development process, identify a larger problem whose solution would matter, and propose it with evidence.

## Exercises

**Exercise 103.1.** You have a loop for a machine-learning engineer role at a large social media company in four weeks, and you are strong at ML but weak at coding. Draft a weekly plan with hours.

*Solution.* With about 15 hours per week: weeks 1–2, 10 hours on coding (core patterns from Chapters 111–119, timed, about 25 problems per week), 3 hours on ML system design (Chapters 68, 78, 80), 2 hours on behavioural stories; week 3, 7 hours coding (mixed timed drills, Chapter 128), 6 hours design (two full timed designs from Chapters 78–83 and 100), 2 hours behavioural rehearsal; week 4, two full mock loops (8 hours), targeted review of error categories (5 hours), formula sheet and rest (2 hours). The allocation follows the weakness and the loop's composition (two coding rounds at a company known for speed).

**Exercise 103.2.** For each company in this chapter, name one system design prompt from this book that you would practise first and justify it.

*Solution (one reasonable set).* OpenAI: a global inference platform for reasoning models (Chapter 89), central to its products. Anthropic: a safeguards platform (Chapters 97 and 101), aligned with its emphasis on safety. Google DeepMind: an evaluation platform for many checkpoints (Chapter 95). Google: search ranking (Chapter 79). Meta: a short-video feed (Chapter 78). Amazon: product search with sponsored results (Chapters 79 and 100). G-Research: a low-latency data processing service (Chapters 70 and 71) for engineers. Bending Spoons: a recommendation or notification system for a consumer mobile application (Chapter 100).

**Exercise 103.3.** Rewrite this weak behavioural answer into a strong one: "We had a problem with our model and the team fixed it quickly; it went well."

*Solution (structure).* Situation: "Our fraud model's false-positive rate doubled overnight, blocking about 2,000 legitimate payments per hour." Task: "As the on-call ML engineer I owned the response." Action: "I rolled back to the previous model within 20 minutes after confirming the regression in the canary dashboard, then found that a currency-conversion feature had changed upstream; I added a schema check and a distribution monitor on that feature and proposed a feature-contract review with the payments team." Result: "Blocked legitimate payments returned to baseline within the hour; the new monitor caught two similar changes in the next quarter; I learned to put contracts on features we do not own."

## Fundamentals and follow-up

### Preparing for role-dependent rounds

**Fundamentals.** A recruiter confirms a research talk and a coding exercise but gives no fixed order. Which facts can a study plan use directly?

**Follow-up.** Plan two practice sessions for a hybrid research-engineering role. Give specific checks for each.

### Worked solutions

**Fundamentals.** The two confirmed assessment formats are firm preparation inputs. The order and additional rounds can be confirmed separately with the recruiting team.

**Follow-up.** For the research session, present a claim, evidence and limitation in a short talk, then defend the comparison under follow-up. For the engineering session, implement and test a numerical function on a timer, including empty inputs or extreme values as appropriate. Record which decisions needed help and repeat a fresh variant.

## Further reading

The first-party pages linked above, consulted on 2 November 2026: [Amazon's system design preparation page](https://amazon.jobs/content/en/how-we-hire/sde-iii-interview-prep), [Meta's software engineering interview post](https://www.metacareers.com/blog/preparing-for-your-software-engineering-interview-at-meta/), and [Bending Spoons' FAQ](https://jobs.bendingspoons.com/faq); the third-party guides and candidate reports linked in each company's paragraph, read as indications rather than authority. Gayle Laakmann McDowell et al., *Beyond Cracking the Coding Interview* (2025), on the structure of technical loops and behavioural preparation. Chapter 63 of the ML part treats the ML rounds of the same companies; Chapter 104 contains the playbook and checklists for the day itself.

**Primary course material (Appendix E).** [D03: StaffML: machine-learning systems interview preparation (paper)](source:D03).

### Source-check note, 3 November 2026

The OpenAI, Anthropic, Google DeepMind, G-Research and Bending Spoons primary pages were checked on 3 November 2026, and their paragraphs distinguish role-specific employer guidance from the book's preparation routes. Amazon's first-party page was also checked for this edition. They remain role-dependent guidance, not question banks. Meta's page returned a rate-limit response during this check; its earlier dated citation is retained without claiming fresh verification. Follow the actual role and candidate-support instructions when they differ from a preparation route.
