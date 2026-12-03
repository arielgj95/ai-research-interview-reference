# Values, mission and research-discussion rounds, and the technical talk

Beyond coding, design and machine-learning knowledge, most loops contain conversations whose evidence is about judgement, motivation and communication: a values or culture interview (reported at Anthropic, and present in some form everywhere), Google's "Googleyness and leadership" interview, research discussions and paper critiques at Google DeepMind and other laboratories, hiring-manager conversations, founder conversations at start-ups, and the technical talk used by some applied-science and research teams. These rounds are often treated as soft, and candidates prepare them least, but they decide many outcomes, especially at senior levels and at mission-driven organisations. This chapter describes what is reported about each, what they measure, and how to prepare. Chapter 146 covers behavioural interviews in general, Chapter 165 Amazon's Leadership Principles, and Chapter 62 research reasoning and paper critique in depth.

## What is reported about these rounds

**Anthropic.** Candidate reports and preparation guides describe a loop that, besides coding and system design, includes a hiring-manager conversation about past work in depth and a separate values or culture interview about the candidate's views on Anthropic's mission and on AI safety; research roles add rounds on ML and safety research. The careers page describes the company's mission and the expectation that employees care about the safe development of AI. Preparation therefore includes reading what the company has published about its views (its "core views on AI safety" essay, its Responsible Scaling Policy, its research on alignment and interpretability) and forming one's own considered opinions, including where they differ.

**Google and Google DeepMind.** Google's "How we hire" page names four attributes it assesses: general cognitive ability, leadership, role-related knowledge, and "Googleyness", which it describes in terms such as comfort with ambiguity, a bias to action and a collaborative nature. Reports describe a behavioural interview with both past-experience questions ("tell me about a time…") and hypothetical ones ("what would you do if…"), and a hiring committee that decides from written feedback. Google DeepMind's careers pages describe role-specific introductory, skills and final interviews; research-scientist candidates report research interviews in which they are asked what they would work on if they joined, and discussions of their own papers and of recent work.

**OpenAI.** OpenAI's interview guide describes interviews focused on the candidate's expertise and emphasises clear communication of reasoning; reports for research roles mention deep discussions of past projects and of research directions, and questions about motivation for the company's mission and views on safety.

**Meta.** Meta's behavioural interview, according to the preparation material Meta gives candidates as quoted in preparation guides, focuses on a small set of signals such as handling conflict, continuous growth, embracing ambiguity, driving results and communicating effectively, assessed through past experiences.

**Start-ups.** Founder conversations and paid work trials (Chapter 163) replace much of the formal structure. The questions are direct: why this company, what you would build in the first months, how you work when priorities change weekly.

## The values or mission interview

**What it measures.** Not agreement with the company, but whether the candidate has thought seriously about the work's consequences, can reason about trade-offs where values conflict, is honest about uncertainty, and would raise concerns rather than ignore them. Rehearsed slogans and unqualified enthusiasm are weak evidence; so is cynicism.

**How to prepare.** Read the company's own statements about its mission and policies, and two or three serious critiques of them. Write down your views on a few recurring questions, with reasons: What do you see as the most important risks of advanced AI, and how confident are you? How should a company balance releasing capable models against the risks of misuse? What would you do if you believed a launch you worked on was unsafe? Where do you disagree with the company's approach? Prepare one or two stories in which you acted on a value at a cost (raising a problem with a result, refusing a shortcut, protecting user data).

**Answering hypotheticals.** For "what would you do if…" questions, a structure keeps the answer concrete: clarify the facts and who is affected; name the values or interests in tension; consider options, including gathering information and escalating; choose one and say what would change your mind; and say how you would communicate it. For example, to "You discover that an evaluation you ran overstated a model's safety, a week before launch", a strong answer says that you would verify the problem quickly and quantify it, inform the launch owner immediately with the evidence rather than waiting for certainty, propose options (fix and re-run, delay, launch with restrictions), and document what happened, because the cost of a late correction is much higher than the discomfort of an early one. A weak answer either hides the problem or catastrophises without a plan.

## Research discussions and paper critiques

**Discussing your own work.** Interviewers choose a paper or project and probe: the problem and why it matters; what is new relative to the closest prior work; the key assumption and when it fails; the strongest evidence and its weakest point; what you would do next and why. Prepare each project with an honest list of its limitations; an interviewer who finds a weakness you had already identified gains confidence in your judgement.

**Discussing a paper given in advance.** Some laboratories send a paper before the interview, or ask the candidate to choose a recent paper. Read it with a template: the claim in one sentence; the method's key idea; the evidence (experiments, baselines, ablations, uncertainty); whether the evidence supports the claim and what alternative explanations remain; the most informative next experiment; and how it connects to other work. Chapter 62 develops this in detail with worked critiques.

**"What would you work on here?"** Have two or three research directions ready, each with: the problem, why it matters to the organisation, why now, a first concrete experiment that could fail, and what you would learn either way. Directions that build on your own expertise and connect to the team's published work are more convincing than fashionable topics.

## The technical talk

Amazon describes a one-hour presentation on a topic of the candidate's choice for some applied-scientist teams. Research teams may use a technical talk or a project discussion. Confirm the format and time allocation with the recruiter. The audience is mixed: some scientists from the candidate's field, some from other fields, and often engineers and managers. The talk is evaluated on the quality of the work, on depth under questioning, and on communication to that mixed audience.

**Choosing the topic.** Choose work in which your own contribution is clear and substantial, which you can defend at any level of detail, and whose relevance to the team you can explain. One project told deeply is better than a survey of everything you have done. Avoid confidential material; if the best work is confidential, present a public project or an abstracted version, and say so.

**Structure for 45 minutes of talk and 15 of questions.**
1. *Motivation and problem* (5 minutes): who has the problem, why it matters, and what success means, in terms everyone in the room understands.
2. *Background and what was missing* (5 minutes): the closest prior approaches and the specific limitation addressed.
3. *Key idea* (5 minutes): the one idea the audience should remember, with an intuitive explanation or figure before any equation.
4. *Method* (10 minutes): enough detail for specialists, structured so non-specialists can follow the main line; put derivations in backup slides.
5. *Results* (10 minutes): comparisons with strong baselines, with uncertainty; ablations that show which parts matter; one failure case.
6. *Impact and lessons* (5 minutes): what changed because of the work (adoption, metrics, decisions), limitations, and what you would do next.
7. *Summary* (1–2 minutes): three sentences.

**Slides.** One message per slide, stated in the slide title as a sentence ("Grouped splits remove a 3-point leakage inflation"), figures with labelled axes and units, large fonts, few equations with every symbol defined, and numbers with their uncertainty. Prepare backup slides for the questions you expect: details of the data, hyperparameters, additional ablations, comparisons with methods someone may ask about.

**Rehearsal.** Rehearse aloud at least three times with a timer, once in front of someone outside your field, who will show you where the talk loses non-specialists, and once in front of a specialist, who will find the weakest claim. Cut material rather than speaking faster.

**Questions.** Expect four kinds. *Clarification*: answer briefly and precisely. *Challenge* ("did you consider X?", "isn't this just Y?"): acknowledge what is right in the question, explain the difference or admit the limitation, and if you did not test something, say so and say how you would. *Extension* ("how would this work at our scale?"): reason aloud from what you know about the system. *Out of scope*: say it is outside what you studied and offer your best reasoning, labelled as such. Never bluff; panels include people who know the answer.

**For applied-science panels in particular,** connect results to decisions and impact: how the model was used, what it changed in a metric that mattered, what it cost, and what you learned about deploying it. A talk that stays at benchmark tables misses the evidence an applied panel looks for.

## Questions to ask the interviewers

Every round ends with time for the candidate's questions, which also provide evidence of curiosity and seriousness. Good questions are specific to the interviewer's work and to the role: what the team's hardest open problem is; how success in the first six months would be measured; how research ideas reach production; how the team decides what not to do; what the interviewer would change about how the team works. Generic questions about perks waste the opportunity; questions that show you read the team's papers or product announcements use it.

## Interview questions with model answers

**"Why do you want to work here rather than at another laboratory?"** Name specific aspects of this organisation's work (a research agenda, a product, a published policy) and connect each to specific experiences and goals of your own. Saying what you would contribute in the first year is stronger than saying what you hope to receive.

**"Describe a time you had to make a decision with ethical implications."** Choose a real situation with a real cost (delaying a result, reporting a problem, declining a use of data). Describe the considerations on each side, what you decided and why, the outcome, and what you would do differently. Avoid stories in which the ethical choice was costless.

**"What is the weakest part of the work you just presented?"** Name it directly, explain why it is a weakness (an untested assumption, a limited evaluation, a confound), and say what experiment would address it. Candidates who cannot find a weakness in their own work signal poor judgement.

## Exercises

**Exercise 166.1.** Write a one-page brief for your technical talk: the one-sentence claim, the three slides that carry the main evidence, the two hardest questions you expect and your answers, and the backup slides you need.

*Solution.* The procedure is the answer. Check the brief against three tests: a non-specialist could repeat the one-sentence claim after the talk; each of the three key slides makes a claim supported by a figure or table with uncertainty; and each hard question has an answer that admits what is not known. If the hardest question has no good answer, add the experiment or the caveat to the talk itself.

**Exercise 166.2.** Prepare a five-minute answer to "Where do you disagree with this company's approach to AI safety?" for a company you are applying to.

*Solution.* Read the company's published statements and two critiques; choose one specific point of disagreement or uncertainty (for example, how evaluation results should gate releases, how open model weights should be, or which risks are prioritised); state the company's position fairly; give your view with reasons and evidence; say what would change your mind; and say how you would work within the company's approach while holding the view. The aim is to show independent, informed judgement and the ability to disagree constructively.

## Fundamentals and follow-up

### Technical talks and defensible claims

**Fundamentals.** A project reports a five-point gain after changing both the model and dataset. What can you claim in a talk from that comparison alone?

**Follow-up.** An interviewer asks whether the proposed mechanism caused the gain. Give a concise answer and a follow-up experiment.

### Worked solutions

**Fundamentals.** The combined setting measured five points higher under the stated protocol. Give the baseline, metric and data split so the audience can interpret the result.

**Follow-up.** State the evidence the comparison provides and identify the remaining alternative explanation. Propose changing the mechanism while holding architecture, data and training budget fixed as far as feasible. State what pattern of results would support the mechanism and which would favor the alternative. Use independent runs and report uncertainty at the level of the intervention.

## Further reading

First-party pages: Google's "How we hire" page (google.com/about/careers), Google re:Work's guide to structured interviewing, Google DeepMind's careers pages, Anthropic's careers page and its published "Core views on AI safety" and Responsible Scaling Policy, OpenAI's interview guide and charter, Meta's careers blog on interview preparation, and Amazon's applied-scientist preparation page. Reports, read as indications: preparation guides on Anthropic's values interview by Exponent, Interview Query and IGotAnOffer (2025–2026), and Glassdoor reviews of research interviews at Google DeepMind. On talks: Alley, *The Craft of Scientific Presentations* (2nd edition, 2013); Peyton Jones, "How to give a great research talk" (Microsoft Research, available online); Doumont, *Trees, Maps, and Theorems* (2009).
