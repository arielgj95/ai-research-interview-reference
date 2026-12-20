# Values, mission and research-discussion rounds, and the technical talk

A technical talk asks the audience to follow one claim from the problem to the evidence. A research discussion asks what would change your mind about that claim. A mission conversation may ask you to make a choice when important goals conflict. The same habits help in all three settings. Say what you observed, who did the work, what the evidence can support and which uncertainty matters for the decision.

## What is reported about these rounds

**Anthropic.** Its careers page describes questions about experience and motivation. Candidate reports describe values discussions about the organisation's mission and approach to safety. Prepare for a substantive conversation by choosing a specific published policy or research result and identifying a trade-off you can discuss. [Anthropic careers](https://www.anthropic.com/careers)

**Google and Google DeepMind.** DeepMind's careers guide describes introductory interviews, skills interviews and a final stage that includes team goals, culture, mission and values. The exact stages depend on the role. Reports for research positions also describe discussing previous projects and new directions. [Google DeepMind careers](https://deepmind.google/careers/)

**OpenAI.** Its interview guide says that formats vary by team. It emphasises how candidates make decisions, communicate and collaborate. Prepare to explain a choice you made, the evidence you had at the time and what you would change with new information. [OpenAI interview guide](https://openai.com/interview-guide/)

**Meta and start-ups.** Behavioural preparation can cover conflict, growth, ambiguity, delivery and communication. A founder conversation or work trial may also ask how you prioritise when constraints change. Review the role description and the actual interview instructions before deciding which examples to prepare.

## The values or mission interview

**What to demonstrate.** Choose a decision with real consequences and explain the obligations in tension. Give the relevant facts, state which are still uncertain, and show how you would raise a concern with the people who can act on it.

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

### Rehearse a technical talk with one skeptical interruption

Explain one result from your work in three slides. First define the problem and the quantity you measured, then explain the experimental comparison, and finally show the result and a limitation. Ask a rehearsal partner to interrupt with a plausible alternative explanation. If they suggest that a new model saw cleaner data, describe the matched-data comparison you actually ran. If that comparison is still missing, say what the available result supports and how you would run the test. Give the audience enough context to assess the claim even if they have never worked on the application.

### Defend a gain when the compute budget changes

**Timed rehearsal.** Take three minutes. A new image retrieval model scores 66 correct top results on a fixed set of 100 queries. The baseline scores 60. You presented the six-point increase as evidence that the new architecture is better. Halfway through, the interviewer learns that the new model received twice the compute. Revise your claim and describe a test.

**Worked response.** “The current comparison measures the combined effect of changing the model and its training budget. It is six more correct queries out of 100 on this set. I cannot isolate the architecture from the budget with these two runs. I would train both architectures at each budget with the same data and evaluation rules, then compare them at each fixed budget. I would record which choices were mine, who ran the experiments and how the actual compute was measured.”

| Fixed evaluation set | One unit of training compute | Two units of training compute |
| --- | ---: | ---: |
| Baseline architecture | 60 correct | 64 correct |
| New architecture | 61 correct | 66 correct |

**Follow-up.** With these illustrative additional results, the architecture difference is $61-60=1$ point at the lower budget and $66-64=2$ points at the higher budget. The baseline's budget difference is $64-60=4$ points. Along that comparison path the observed six-point gain comprises a four-point budget difference and a two-point architecture difference. The new architecture instead gains $66-61=5$ points from the budget, so the estimated architecture difference changes by one point between budgets. One run in each cell cannot tell whether that interaction will repeat. To test it, repeat training across several seeds and compare predictions on the same queries. Report variation across runs and analyse query-level differences at the right independent unit. If related queries come from the same user or session, keep them together in the uncertainty calculation.

**Practice handoff.** By the end of the three minutes, a listener should be able to repeat the qualified claim, point to the missing comparison in the original talk, and say which result would make you retract the architecture claim. Invite the listener to propose a second explanation, such as a shift in the evaluation set, and say how the comparison would change.

```python
baseline_small, baseline_large = 60, 64
new_small, new_large = 61, 66
effect_small = new_small - baseline_small
effect_large = new_large - baseline_large
assert (effect_small, effect_large) == (1, 2)
assert (baseline_large - baseline_small) + effect_large == new_large - baseline_small
assert effect_large - effect_small == (new_large - new_small) - (baseline_large - baseline_small)
```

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
