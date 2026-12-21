# Behavioural interviews, project deep dives and the rest of the loop

“Tell me about a time you disagreed with a colleague” sounds like an invitation to describe the project. The interviewer usually needs a narrower account: what decision was contested, what you knew at the time, what you did, and what followed. Clear answers help the interviewer distinguish your contribution from the team's outcome without overlooking either.

Use situations you remember well enough to discuss under follow-up. If a number came from an experiment, recall how it was measured. If a colleague proposed the solution, name the proposal and explain your role in deciding or implementing it. Amazon's software engineering guidance, for example, asks candidates to recall specific details and bring metrics where they help. [Amazon SDE II interview preparation](https://atoz.amazon/en-us/jobs/hiring-process/interview-prep/software-development-engineer-ii)

## What behavioural rounds measure

Behavioural interviewing rests on the observation that past behaviour in similar situations predicts future behaviour better than hypothetical answers do. Questions therefore ask for specific past situations, and interviewers score the evidence against competencies that the company has defined. The lists differ in names but overlap heavily:

| Competency | What the interviewer looks for | Typical question |
|---|---|---|
| Ownership and drive | You took responsibility beyond your assignment and saw it through | "Tell me about a time you went beyond what was asked." |
| Dealing with ambiguity | You made progress when the goal or the method was unclear | "Describe a project where the requirements were unclear." |
| Judgement and decision-making | You chose under uncertainty, with explicit trade-offs | "Tell me about a difficult technical decision." |
| Conflict and influence | You disagreed productively and changed minds with evidence, or committed after losing | "Tell me about a disagreement with a colleague or manager." |
| Learning from failure | You own mistakes, analyse causes, and changed something | "Tell me about a time you failed." |
| Raising the bar | You improved quality, standards or others' work | "Tell me about code or research you were proud of." |
| Collaboration and helping others | You made a team more effective, mentored, unblocked | "How have you helped a colleague grow?" |
| Customer or user focus | You started from the user's problem, not the technology | "Tell me about a time you changed direction because of user feedback." |
| Delivering results | You shipped something with measurable impact, under constraints | "What is the most impactful project you delivered?" |
| Integrity and safety | You raised a concern, refused a shortcut, or protected users | "Tell me about a time you pushed back for ethical or safety reasons." |

Amazon publishes sixteen Leadership Principles and asks questions mapped to them: Customer Obsession; Ownership; Invent and Simplify; Are Right, A Lot; Learn and Be Curious; Hire and Develop the Best; Insist on the Highest Standards; Think Big; Bias for Action; Frugality; Earn Trust; Dive Deep; Have Backbone, Disagree and Commit; Deliver Results; Strive to be Earth's Best Employer; and Success and Scale Bring Broad Responsibility (list checked on Amazon's leadership-principles page on 3 November 2026). Each Amazon interviewer is typically assigned two or three principles, so a candidate needs distinct stories for many of them. Google's interviews assess general cognitive ability, role-related knowledge, leadership and "Googleyness" (comfort with ambiguity, collaboration, humility). Meta's behavioural interview asks about conflict, growth, ambiguity and driving impact. Frontier AI laboratories add questions about motivation for the mission and about safety, and research roles add deep discussion of past research. These descriptions summarise the companies' public preparation material as of November 2026; interview formats change, so check each company's current material.

## What the evidence says about interviews

Behavioural rounds are often treated as soft, but the interview is one of the most studied measurement instruments in applied psychology. Knowing what the research shows helps a candidate in two ways. It explains why interviewers ask what they ask and score the way they do. And it calibrates how much a single outcome means, which a candidate needs to know after a rejection and an interviewer needs to know when running a loop. This section explains the main quantity, the validity coefficient, and what the main meta-analyses report. It then explains why structure helps and how panels should combine their ratings, with a simulation of the last point.

### Validity, and how it is estimated

A hiring interview's **predictive validity** measures how well interview scores line up with a later measure of job performance. The measure here is the correlation $r$. Positive $r$ means higher interview scores tend to go with higher performance ratings. Zero means no linear association in the population measured. The performance rating is itself a measurement, so disagreement among supervisors can attenuate the observed correlation. Under classical measurement error, with independent rating error and a predictor measured without error, dividing the observed coefficient by the square root of the rating reliability estimates the correlation with the underlying performance measure.

A second difficulty is that performance is usually observed only for people who were hired. When selection favours one end of the score distribution, the scores of hires can have a narrower range than those of applicants. A correction tries to estimate the full-pool correlation using the degree of restriction and a model of how selection took place. Its accuracy depends on that model, including which variables drove hiring. A corrected value is an estimate of **operational validity** under stated assumptions.

**The two landmark syntheses.** Schmidt and Hunter (1998) summarised 85 years of research. Their corrected estimates put structured interviews at .51, unstructured interviews at .38, and general mental ability tests at .51. They also reported that combining an ability test with a structured interview gave .63. For two decades these numbers were the standard reference.

Sackett, Zhang, Berry and Lievens (2022) re-examined the corrections. They argued that many meta-analyses had applied large range-restriction corrections to studies with little restriction to correct, notably concurrent studies of current employees. The result was to overstate validities. Their revised estimates are lower across the board: structured interviews .42, unstructured interviews .19, general cognitive ability .31, job-knowledge tests .40 and work samples .33. Structured interviews have the highest mean validity of the procedures they reviewed, although the spread around that mean is wide. The estimates are reported in the authors' Table 3. The spread across settings and the choice of job-performance measure both matter when applying an estimate to a particular loop. [Sackett et al., 2022](https://doi.org/10.1037/apl0000994)

The authors estimated a higher average validity for structured interviews than for unstructured interviews or general cognitive ability tests in this synthesis.

**What a validity of .42 means in a model.** Suppose applicant scores $X$ and later performance $Y$ follow a joint normal distribution and have both been scaled to mean zero and variance one. In this model, the expected performance conditional on score $X=x$ is $rx$. One way to see this is to write $Y=rX+\sqrt{1-r^2}Z$, where $Z$ is an independent standard normal variable. Its mean is zero, so at any fixed $x$ only $rx$ contributes to the conditional mean.

Suppose the employer hires the top fraction $s$ by score. Let $\Phi$ and $\varphi$ denote the standard normal cumulative distribution function and density. The score cutoff $z_s=\Phi^{-1}(1-s)$ leaves fraction $s$ above it. The mean score conditional on hiring is $\int_{z_s}^{\infty} x\varphi(x)\thinspace dx / s$. The derivative $\varphi'(x)=-x\varphi(x)$ makes the numerator $\varphi(z_s)$, since the density tends to zero at infinity. The hires' expected performance in standard deviations above the population mean is then

```math
r\,\frac{\varphi(z_s)}{s}.
```

For $s=0.10$, the cutoff is about 1.282 and its density about 0.1755. The average hire scores $0.1755/0.10=1.755$ standard deviations above the applicant mean. With $r=0.42$, the model predicts an average performance of $0.42(1.755)\approx0.74$ standard deviations above the performance mean. With $r=0.19$, it gives about 0.33.

A separate question asks whether the higher-scoring of two independently chosen applicants will also do better on the performance measure. The two standardized differences have the same correlation $r$ as the original variables. Apply the representation above to those differences. In the plane of the two independent standard normals, the direction is uniform. The positive half-planes for score difference and performance difference have outward normals at angle $\arccos(r)$. The two sectors where the signs differ have combined angle $2\arccos(r)$, out of a full angle $2\pi$. Thus agreement has probability $1-\arccos(r)/\pi=\tfrac12+\arcsin(r)/\pi$. At $r=0.42$ it is about 0.64, and at $r=0.19$ it is about 0.56. These are model-based pairwise rates, with the assumed population, performance measure and score distribution held fixed.

**Behavioural against situational questions.** Behavioural questions ("tell me about a time when…") rest on the premise that past behaviour predicts future behaviour. Situational questions ("what would you do if…") ask about hypothetical dilemmas. Taylor and Small (2002) compared the two in a meta-analysis. Both were valid. Among studies using descriptively anchored rating scales, past-behaviour questions had a higher mean validity (.63) than situational ones (.47); both figures use the pre-2022 corrections. A later meta-analysis of 54 studies (Huffcutt, Conway, Roth and Klehe, 2004) found that situational questions lose validity for complex jobs while behavioural ones do not. This is consistent with technology companies' preference for behavioural questions for senior roles. The difference between the two question types is smaller than the difference that structure makes.

### Why structure works

Campion, Palmer and Campion (1997) listed fifteen components of interview structure. The most important are:

1. questions derived from an analysis of the job;
2. the same questions for every candidate;
3. each answer rated on a scale anchored with examples of poor, adequate and excellent answers;
4. detailed notes;
5. several interviewers;
6. interviewers who do not discuss a candidate before rating;
7. combining ratings by a rule rather than by discussion.

Psychometrics explains why they help. A measure's correlation with anything is limited by its reliability: $r_{xy}\le\sqrt{r_{xx}r_{yy}}$, where $r_{xx}$ is the correlation between two independent administrations of the same measure. Unstructured interviews have low reliability between interviewers, because each interviewer asks different questions and weighs answers differently, so their validity is capped. Standard questions and anchored scales raise reliability directly.

Averaging several interviewers raises it further. If the errors of $k$ interviewers are independent and the correlation between two interviewers' ratings is $\rho$, the reliability of their mean is $k\rho/(1+(k-1)\rho)$, the **Spearman–Brown formula**. The validity of the mean is $r_1\sqrt{k/(1+(k-1)\rho)}$, where $r_1$ is one interviewer's validity.

The formula requires independent errors. Interviewers who discuss a candidate before writing their ratings share an impression, and a shared error does not average away. This is the reason for the rule, common at large technology companies, that interviewers submit written feedback before any debrief.

The laboratory simulates panels in which each rating is true performance plus the interviewer's own noise, with parameters chosen so that one rating correlates 0.31 with performance. With independent ratings, the validity of the mean rises to 0.43, 0.56 and 0.63 for 2, 4 and 6 interviewers. These match the Spearman–Brown predictions of 0.43, 0.55 and 0.63. When a shared impression is added, as when interviewers talk first, four interviewers reach only 0.42 and six only 0.45.

**Combining ratings.** Some loops let any interviewer veto a candidate. In the same simulation, hiring the top 20 percent by the mean of four independent ratings yields hires 0.79 standard deviations above average, while ranking by the lowest rating, which is what a veto approximates, yields 0.64. A veto discards information, because one noisy low rating outweighs three good ones, and it rejects more good candidates. It can still be justified for a specific disqualifying signal, such as an integrity concern, that the mean would dilute. Hiring committees that read the written evidence, rather than tallying votes, are an attempt to combine ratings by evidence rather than by impression.

Google reported that its internal analysis found four interviews enough to predict a hiring decision with about 86 percent confidence, with little gained from more (Bock, *Work Rules!*, 2015). That figure is one company's internal analysis, not peer-reviewed research, but it matches the diminishing returns of the Spearman–Brown curve.

**Bias and impression management.** Interviewers form impressions within minutes and then seek confirming evidence. They rate candidates similar to themselves more highly, let one strong trait colour every rating (the halo effect), and judge a candidate against the previous one (contrast effects). Structure reduces these effects without removing them: the same questions and anchored scales leave less room for the interviewer's own agenda. Candidates manage impressions too, and some exaggerate (Levashina and Campion, 2007, studied faking in interviews). The follow-up probes of a structured behavioural interview are a defence: specific questions about what the candidate personally did, what the data showed and what they would change are hard to answer consistently about invented events. This is the evidence behind the advice, at the start of this chapter, never to embellish a story.

**What this implies for candidates.** Each interviewer rates assigned competencies against anchored scales, so specific, attributable evidence (what you did, why, and the measured result) scores higher than general claims, however fluent. Ratings are written independently, so every interviewer must receive a complete answer, even if a previous interviewer heard the same story. Different stories for different interviewers help when the competencies differ. A single loop is a noisy measurement, so a rejection says less about you than it feels like it does.

```python
# Laboratory: what a validity coefficient means, under a bivariate-normal model (a model, not data).
# Predictor score x and later job performance y are standard normal with correlation r.
import math, random
from statistics import NormalDist
rng_b1 = random.Random(1461)
N01 = NormalDist()
def draw(r):
    x = rng_b1.gauss(0, 1); return x, r * x + math.sqrt(1 - r * r) * rng_b1.gauss(0, 1)
def selected_mean(r, s):                       # mean standardised performance of those in the top fraction s of x
    z = N01.inv_cdf(1 - s); return r * N01.pdf(z) / s
for r, label in ((0.42, "structured interview, Sackett et al. 2022"), (0.19, "unstructured interview, Sackett et al. 2022"),
                 (0.51, "structured interview, Schmidt and Hunter 1998")):
    pop = sorted((draw(r) for _ in range(200_000)), reverse=True)
    sim = sum(y for _, y in pop[:20_000]) / 20_000
    conc = 0.5 + math.asin(r) / math.pi           # P(of two candidates, the higher-scored one performs better)
    sim_conc = sum((a[0] - b[0]) * (a[1] - b[1]) > 0 for a, b in ((draw(r), draw(r)) for _ in range(50_000))) / 50_000
    print(f"r = {r:.2f} ({label:45s}): top 10% perform {selected_mean(r, 0.1):.2f} SD above the mean "
          f"(simulated {sim:.2f}); pairs ordered correctly {conc:.3f} (simulated {sim_conc:.3f})")
    assert abs(sim - selected_mean(r, 0.1)) < 0.03 and abs(sim_conc - conc) < 0.01
```

```python
# Laboratory: panels of interviewers. Each rating = true performance signal + an impression shared by the panel when
# interviewers talk before scoring + the interviewer's own noise. Validity of the panel's mean, and a veto rule.
rng_b2 = random.Random(1462)
def panel(k, shared_sd, own_sd=3.0, n=40_000, hire=0.2):
    cands = []
    for _ in range(n):
        perf = rng_b2.gauss(0, 1); shared = rng_b2.gauss(0, shared_sd)
        ratings = [perf + shared + rng_b2.gauss(0, own_sd) for _ in range(k)]
        cands.append((perf, sum(ratings) / k, min(ratings)))
    def corr(i):
        mx = sum(c[i] for c in cands) / n; my = sum(c[0] for c in cands) / n
        sxy = sum((c[i] - mx) * (c[0] - my) for c in cands); sx = sum((c[i] - mx) ** 2 for c in cands); sy = sum((c[0] - my) ** 2 for c in cands)
        return sxy / math.sqrt(sx * sy)
    top_mean = sorted(cands, key=lambda c: -c[1])[: int(hire * n)]
    top_min = sorted(cands, key=lambda c: -c[2])[: int(hire * n)]
    return corr(1), sum(c[0] for c in top_mean) / len(top_mean), sum(c[0] for c in top_min) / len(top_min)
res = {}
for k in (1, 2, 4, 6):
    for shared in (0.0, 1.5):
        v, q_mean, q_min = panel(k, shared); res[(k, shared)] = v
        print(f"{k} interviewers, {'independent' if shared == 0 else 'shared impression':17s}: validity of the mean rating {v:.2f}; "
              f"hiring the top 20% by mean gives {q_mean:.2f} SD, by the lowest rating (veto-like) {q_min:.2f} SD")
# Spearman-Brown: with independent errors, validity of the mean of k = r1 * sqrt(k / (1 + (k - 1) rho)), rho the
# correlation between two interviewers' ratings.
r1 = 1 / math.sqrt(1 + 3.0 ** 2); rho = 1 / (1 + 3.0 ** 2)
for k in (1, 2, 4, 6):
    pred = r1 * math.sqrt(k / (1 + (k - 1) * rho))
    assert abs(res[(k, 0.0)] - pred) < 0.02
    print(f"Spearman-Brown prediction for {k}: {pred:.2f}")
assert res[(4, 1.5)] < res[(4, 0.0)] - 0.05
```

## Building a story bank

Preparation consists of selecting eight to twelve real experiences, writing each down in a structured way, and mapping them to competencies so that each competency has at least two stories and each story covers several competencies. Good stories are recent (the last three to five years), substantial (weeks or months of work, not an afternoon), and centred on the candidate's own actions and decisions. For a machine-learning engineer or researcher, good material includes: a model or system shipped to production and its measured effect; an investigation that found a subtle bug (data leakage, a training–serving skew, a metric error); a disagreement about a metric, a launch or a research direction; a project that failed or was cancelled; an ambiguous research question turned into a plan; helping a colleague or a junior researcher; a time when you changed your mind because of evidence; a decision to stop a launch or a paper because of a flaw.

For each story, write down: the context in two sentences; your specific role; the problem and why it was hard; what you did, step by step, including the decisions and the alternatives you rejected; the result, with numbers where they exist; and what you learned or would do differently. Write the numbers you can defend (a 2.1 percent lift in the online metric, three weeks saved, a 40 percent reduction in serving cost). Keep a short list of follow-up details ready, because the interviewer will ask for them.

## Structuring an answer: STAR and its extensions

The usual structure is **STAR**: Situation, Task, Action, Result. A few refinements make it work well.

- **Situation and task together should take about 20 percent of the answer.** Give just enough context to make the problem understandable. Candidates often spend half the time on background.
- **Action is the heart, about 60 percent.** Say "I", not "we", for the things you did, and say what others did when relevant. Explain why you chose each step, what alternatives existed, and what risks you managed. Interviewers score decisions and reasoning, not activity.
- **Result with evidence, about 15 percent.** Quantify. If the result was bad, say so plainly.
- **Learning or reflection, a sentence or two.** What you would do differently and what changed in your later behaviour (some call this STAR-L).

An answer should take two to three minutes; the interviewer then asks follow-ups, which are where most of the evaluation happens.

## Worked answers

The following answers are composites written for this book to show structure and level of detail; they are not anyone's real history. Use them to see the shape of a strong answer, then build your own from real experience.

**"Tell me about a time a model looked better offline than it was online."** *Situation.* I was the engineer responsible for the ranking model of a recommendation surface. A new model improved offline normalised discounted cumulative gain by 4 percent, and the team expected a clear online win. *Task.* I owned the launch decision and the experiment analysis. *Action.* The two-week A/B test showed a 0.3 percent lift in clicks that was not significant and a small drop in seven-day retention. Rather than rerun the test hoping for significance, I compared the feature distributions logged at serving time with those in the training set and found that one feature, the user's recent-category vector, was computed in training from a daily batch job that included events up to the end of the day, so the training data contained information from after the impression. In serving, the feature lagged by up to a day. The offline gain came largely from this leak. I proposed and implemented point-in-time feature generation for the training set, retrained, and the offline gain shrank to 1.2 percent. *Result.* The corrected model won a second experiment with a 0.9 percent lift in clicks and neutral retention, and we launched it. *Learning.* I added an automated check that compares training and serving feature distributions for every model candidate, and since then I treat a large offline gain as a hypothesis to test for leakage before celebrating. (This answer shows ownership, diving deep, evidence-based judgement and a process improvement.)

**"Tell me about a disagreement with a colleague."** *Situation.* A senior colleague wanted to evaluate a new speech model only on our standard benchmark, which was close to saturated. *Task.* I was responsible for the evaluation plan. *Action.* I thought the benchmark under-represented accented and noisy speech, which our product logs showed to be about a third of traffic. Instead of arguing in the abstract, I sampled 2,000 utterances from those segments, had them transcribed, and showed that the old and new models differed by 3 points of word error rate there while differing by 0.2 points on the benchmark. I presented both results in our review and proposed adding the slice as a release gate, while keeping the benchmark for continuity. My colleague agreed to add the slice but disagreed that it should block the release; we agreed to treat it as a gate only for regressions larger than a threshold. *Result.* The new model met the gate; a later model that regressed on the slice was stopped before launch. *Learning.* Bringing data turned a disagreement about opinions into a decision about thresholds. (Influence with evidence, disagree and commit, user focus.)

**"Tell me about a time you failed."** *Situation.* I led the migration of our training pipeline to a new data format. *Task.* The migration had to finish before a quarterly model refresh. *Action.* I validated the new pipeline by comparing row counts and summary statistics with the old one, which matched, and we switched. Two weeks later, a colleague noticed that the refreshed model underperformed on new users. I traced it to my migration: the new format's reader silently dropped rows with a malformed optional field, which were disproportionately recent sign-ups, and my aggregate checks had not detected a 0.4 percent row loss concentrated in one segment. I reported the cause to the team the same day, rolled back to the old pipeline for the refresh, fixed the reader to fail loudly on malformed rows, and added per-segment row-count comparisons. *Result.* The refresh was delayed by a week. *Learning.* Aggregate equality checks hide segment-level losses; I now validate migrations with per-segment reconciliation and make readers fail on unexpected input rather than skip it. (A real failure, owned plainly, with a specific cause and a specific change.)

**"Tell me about a time you had to deal with ambiguity."** *Situation.* My manager asked me to "use large language models to improve our support operations", with no defined metric. *Task.* Turn that into a project with a measurable outcome within a quarter. *Action.* I spent the first week reading 300 support tickets and interviewing four agents, which showed that a third of agent time went to finding the right internal document. I proposed a retrieval assistant for agents rather than a customer-facing chatbot, because errors would be caught by the agent and the value was measurable as handling time. I defined the metric (median handling time, with a quality audit of a sample), built a prototype in three weeks, and ran a two-week pilot with ten agents against a matched control group. *Result.* Median handling time fell by 18 percent for the pilot group without a change in audited quality, and the tool was rolled out. *Learning.* For an ambiguous mandate, spending the first week on the users' actual work produced a narrower but much more valuable problem than starting from the technology.

## Project and research deep dives

Many loops include a round in which the candidate presents or discusses a past project or research paper for 30 to 60 minutes, and the interviewers probe it. The round measures technical depth, ownership of decisions, scientific judgement, and the ability to explain.

Prepare one or two projects you know completely. Structure the presentation as: the problem and why it mattered; what was known and what was missing (the closest prior work); your approach and the key decisions, with the alternatives you rejected and why; the evaluation (baselines, metrics, ablations, uncertainty); results, including what did not work; and what you would do next. Expect questions such as: why this baseline and not a stronger one? Is the improvement larger than the variance across seeds? What would break the method? What was your contribution versus your co-authors'? What would you do with ten times the compute? Answer limitations directly: interviewers trust candidates who state what their results do not show.

For researchers interviewing at frontier laboratories, prepare also to discuss a recent paper outside your own work: summarise it in a minute, identify its central claim and the evidence for it, and say what experiment would test whether the claim holds (Chapter 62 treats research critique and proposals).

### A follow-up in a project discussion

You report that a training change reduced epoch time by 30%. An interviewer asks whether your data loader also began skipping expensive examples. Describe the data check you actually ran. For example, compare the IDs and sequence-length distribution presented to each run, the number of examples and tokens processed, and the validation results at comparable work. If the two runs processed different data, limit the claim to the observed end-to-end change. A follow-up may ask what measurement would make you abandon your explanation. State it plainly, such as seeing the same speedup when the supposedly expensive operator is bypassed in both versions.

### Reconstruct an impact claim from the measurements

**Interview prompt.** You say a training change made epochs 30 percent faster. The original run processed 120,000 examples in 100 minutes. The new run processed 72,000 examples in 70 minutes. Both used the same hardware. What would you say when asked how much faster the training code became?

**Worked answer.** The epoch's wall-clock time fell by $(100-70)/100=30$ percent. It also covered 40 percent fewer examples. The old run processed $120{,}000/100=1{,}200$ examples per minute. The new run processed $72{,}000/70\approx1{,}029$ per minute. Per-example throughput fell by about $(1{,}200-1{,}029)/1{,}200=14.3$ percent. If examples have different costs, count tokens, steps or other units tied to the work and compare the actual sample mix. These two runs establish a shorter epoch at reduced coverage. To isolate the code change, replay identical examples in the same order, compare processed tokens and wall-clock time, and check quality on the same validation split.

In a project discussion, you might say, “I reported shorter epochs before checking equal work. When I traced the loader, I found that the new run omitted 48,000 examples. I revised the claim, restored the intended data coverage, and reran the old and new implementations on the same manifest.” Use that last sentence only if it reflects the work you actually did. If a colleague found the omission, credit them and describe how you verified it.

```python
from fractions import Fraction

old_rate = Fraction(120_000, 100)
new_rate = Fraction(72_000, 70)
assert Fraction(100 - 70, 100) == Fraction(3, 10)
assert new_rate / old_rate == Fraction(6, 7)
```

## Motivation, values and safety questions

"Why this company?" and "why this role?" are evaluated seriously, particularly at mission-driven organisations. A good answer connects specific aspects of the company's work (a product, a research agenda, a published principle) with specific experiences of yours, and is honest about what you hope to learn. At AI laboratories, expect questions about the risks of AI systems and how you would act when a launch, a result or a request conflicts with safety or with your judgement; the interviewers want to see that you have thought about the trade-offs and would raise concerns through appropriate channels. There is no single right opinion to recite; there is a requirement to be thoughtful, specific and consistent.

## Common mistakes

Common mistakes are: speaking only as "we", so that the interviewer cannot tell what you did; stories with no conflict or difficulty, which give nothing to evaluate; blaming others for failures; "failures" that are disguised strengths ("I work too hard"); vague results ("it went well"); stories so old or so small that they show little; running over five minutes before the first follow-up; and failing to answer the question asked (a question about a disagreement answered with a story about a technical challenge).

## Questions to ask, and the offer

At the end of most interviews, the candidate is invited to ask questions. Good questions show interest and help you decide: what the team will work on in the next year and how success is measured; how research or engineering priorities are set; how the team handles disagreement about launches or results; what the on-call or support load is; what a new member's first three months typically involve; how the interviewer's own work has changed since joining.

After the loop, a hiring committee or the hiring manager decides, sometimes with a levelling recommendation. If an offer is made, it usually has components (base salary, bonus, equity with a vesting schedule, sign-on payments), and the level matters for long-term compensation more than small differences in any one component. Competing offers and evidence of scope (the level of responsibility in your current role) are the main levers in negotiation. Ask for the offer in writing, ask what is negotiable, and be courteous and factual; recruiters negotiate every day and respond to evidence, not pressure.

## Research leadership: roadmaps, milestones and mentoring

Senior research roles ask for experience tech-leading a team: setting a research roadmap, mentoring researchers, driving technical decisions, breaking ambiguous programme goals into staged milestones, and delivering from research concept to shipped product. Interviewers probe these with questions such as "tell me about a research direction you set and how it turned out" or "how did you decide to stop a project?", and they listen for the reasoning behind decisions as much as the outcomes.

**Setting a roadmap.** A research roadmap connects a goal that matters (a product capability, a scientific question) to a sequence of bets, each with a hypothesis, the evidence that would confirm or refute it, its cost, and what it unlocks if it succeeds. Good roadmaps mix a few ambitious directions with near-term work that de-risks them, and say explicitly what the team will not do. The useful question for each bet is "what is the cheapest experiment that could tell us this is wrong?", because research time is mostly lost on directions that could have been killed earlier.

**Staged milestones.** Ambiguous goals ("make telepresence work with two cameras", "understand week-long video") are broken into stages whose completion is measurable: a feasibility result on a small benchmark, a prototype meeting a latency budget on target hardware, a quality bar on held-out real data, a pilot with users, a production launch. Each stage has entry and exit criteria agreed with the people who depend on it, so that "done" is not argued after the fact, and each stage produces something usable even if later stages fail (a dataset, an evaluation suite, a component). Decision points between stages are where projects are continued, redirected or stopped on evidence; stopping a project that has failed its criteria, and saying so clearly, is part of the job.

**Driving technical decisions.** Leaders gather options and evidence, invite disagreement before deciding, make the decision explicit with its rationale and the evidence that would reverse it (a short design or decision record, Chapter 151), and revisit it when that evidence appears. Reversible choices are made quickly; irreversible ones (a data collection that takes a year, a hardware commitment, a public claim) get more scrutiny.

**Mentoring researchers.** Mentoring means helping others become independent: giving them problems slightly beyond their current level with support, reviewing experimental design before experiments run (where feedback is cheapest), teaching how to write and present results, giving credit visibly, and giving direct feedback early. Interview stories should describe a specific person, what they needed, what you did, and how they grew.

**Communicating with technical and non-technical audiences.** The same result is explained differently to researchers (method, evidence, limitations), engineers (interfaces, costs, failure modes) and product or executive audiences (what changes for users, what it costs, the risks, and the decision needed from them). A useful discipline is to state the conclusion first, then the evidence, then the uncertainty, in language the audience uses; and to show one well-chosen figure rather than many. Being able to explain why a promising idea should not ship yet is as valuable as presenting a success.

**From research to product.** Research ideas reach products when someone carries them across the gap: reproducing the result on product data, simplifying the method to what the ablations show is necessary, meeting latency, memory and robustness requirements, building the evaluation the product team trusts, and staying involved through the launch. Stories that show this carrying, including the parts that were unglamorous, are the strongest evidence of end-to-end delivery.

## Exercises

**Exercise 146.1.** Write a table of ten real experiences against the ten competencies above, marking which competencies each story can support. Identify the competencies with fewer than two stories and find additional experiences for them.

*Solution.* There is no fixed answer; a good bank covers every competency at least twice, includes at least two failures or mistakes, at least two disagreements, and at least three stories with quantified results, and no story is used for more than three competencies in one loop.

**Exercise 146.2.** Take one of your stories and write it in STAR form in at most 300 words. Then write five follow-up questions an interviewer could ask, and your answers.

*Solution.* Check the draft against the proportions above (context about a fifth, actions more than half), that every action is attributed ("I", or a named colleague), that the result has a number or a concrete outcome, and that the follow-ups include "what would you do differently", "what was the hardest decision", "what did others think", "how did you measure the result", and "what happened afterwards".

**Exercise 146.3.** An interviewer asks: "Tell me about a time you disagreed with your manager and turned out to be wrong." Explain what this question is designed to reveal and outline a strong answer.

*Solution.* It tests intellectual honesty and the ability to update on evidence, and it screens out candidates who cannot admit error. A strong answer describes a real disagreement where you held a reasoned position, the evidence that showed you were wrong, how you acknowledged it, and what you learned about your own judgement (for example, that you over-weighted offline metrics or under-estimated an operational constraint).

**Exercise 146.4.** An interviewer's ratings correlate 0.30 with later performance, and two interviewers' ratings of the same candidate correlate 0.09. Under the bivariate-normal model of this chapter, how good are the hires if a company takes the top 20 percent by one rating, and what is the validity of the mean of four independent interviewers?

*Solution.* With $z=\Phi^{-1}(0.8)\approx0.84$, the hires average $0.30\varphi(0.84)/0.2\approx0.42$ standard deviations above the applicant mean. Four independent interviewers give $0.30\sqrt{4/(1+3\times0.09)}\approx0.53$. The gain depends on the interviewers' errors being independent: if they confer before rating, part of the error is shared and does not average away.

**Exercise 146.5.** A team lets any single interviewer veto a candidate "to keep the bar high". Using the chapter's simulation, explain what this does to the quality of hires and to the rejection of good candidates, and when a veto is still justified.

*Solution.* Ranking by the lowest of four ratings selected hires 0.64 standard deviations above average against 0.79 for the mean, because one noisy low rating outweighs three accurate ones; good candidates are rejected whenever any one interviewer has a bad draw. A veto is justified for evidence that the mean would wrongly dilute, such as an integrity or safety concern, and it should then be a documented, specific reason rather than a low overall score.

## Fundamentals and follow-up

### Explaining individual contributions

**Fundamentals.** Your team shipped a project. What makes the sentence “we improved performance” hard for an interviewer to assess?

**Follow-up.** A bottleneck fix helped your benchmark but not real traffic. Outline a credible project answer.

### Worked solutions

**Fundamentals.** It omits who made which decision, the starting point, the measurement and the result. Give the relevant context and name your own contribution.

**Follow-up.** Describe the original hypothesis and benchmark result, then explain the discrepancy seen in production. Name the instrumentation or comparison you used, how you changed the design, and the eventual outcome. Credit collaborators and state one decision you would change with the evidence you now have.

## Further reading

Amazon's [Leadership Principles](https://www.amazon.jobs/content/en/our-workplace/leadership-principles) and its interview preparation pages describe what its behavioural questions assess; Google's [re:Work guide to structured interviewing](https://rework.withgoogle.com/guides/hiring-use-structured-interviewing/steps/introduction/) explains the method from the interviewer's side. Frank Schmidt and John Hunter, "The validity and utility of selection methods in personnel psychology" (Psychological Bulletin, 1998), and Paul Sackett, Charlene Zhang, Christopher Berry and Filip Lievens, "Revisiting meta-analytic estimates of validity in personnel selection: addressing systematic overcorrection for restriction of range" (Journal of Applied Psychology, 2022), are the two syntheses discussed in this chapter; the second revises the first. Michael Campion, David Palmer and James Campion, "A review of structure in the selection interview" (Personnel Psychology, 1997), and Julia Levashina, Christopher Hartwell, Frederick Morgeson and Michael Campion, "The structured employment interview: narrative and quantitative review of the research literature" (Personnel Psychology, 2014), describe the components of structure; Paul Taylor and Bruce Small (Journal of Occupational and Organizational Psychology, 2002) and Allen Huffcutt, James Conway, Philip Roth and Ute-Christine Klehe (International Journal of Selection and Assessment, 2004) compare behavioural and situational questions; Julia Levashina and Michael Campion (Journal of Applied Psychology, 2007) study faking. Laszlo Bock, *Work Rules!* (2015), reports Google's internal findings on the number of interviews. Gayle Laakmann McDowell's *Cracking the Coding Interview* (6th edition, 2015) and *Cracking the PM Interview* contain chapters on behavioural preparation. Chapter 103 summarises the publicly reported loop formats of the companies in this book, and Chapter 62 the research-discussion skills used in deep dives.
